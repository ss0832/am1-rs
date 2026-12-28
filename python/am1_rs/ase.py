# SPDX-License-Identifier: GPL-3.0-or-later
"""ASE calculator for the AM1 family (AM1, RM1).

Uses ASE's convention throughout: energies in **eV**, forces in **eV/Å**, positions in
**Å**, stress in **eV/Å³**. Internally it calls the native API and converts at this boundary.

Periodic and molecular systems go through the same class. Which one you get is decided by
``atoms.pbc`` — the same rule ASE itself uses — so a structure read from a CIF is periodic and
one read from an XYZ is not, without a separate calculator or a flag to remember.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np

try:
    from ase.calculators.calculator import (
        Calculator,
        PropertyNotImplementedError,
        all_changes,
    )
    from ase.data import atomic_masses
    from ase.units import Debye
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The AM1 ASE calculator requires ASE. Install with `pip install am1-rs-python[ase]`."
    ) from exc

from . import native


def _join_complex(result: dict, names) -> dict:
    """Fold ``<name>_re`` / ``<name>_im`` pairs into one complex ndarray under ``<name>``.

    The native layer returns the halves separately because it hands back plain nested lists and
    has no complex type to put them in. Nothing above it wants two arrays, so this boundary —
    where numpy is already a hard dependency — is where they get joined. Absent keys are skipped,
    which is the case when the caller did not ask for eigenvectors.
    """
    for name in names:
        re = result.pop(f"{name}_re", None)
        im = result.pop(f"{name}_im", None)
        if re is None or im is None:
            continue
        result[name] = np.asarray(re, dtype=float) + 1j * np.asarray(im, dtype=float)
    return result


def _plain(value):
    """`value` with every array as nested lists, whose `repr` says all of it."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return np.asarray(value).tolist()
    return value


class AM1(Calculator):
    """AM1/RM1 semiempirical calculator (ASE units: eV, eV/Å, Å, eV/Å³).

    Parameters
    ----------
    charge : float
        Total charge. For a periodic cell this is the charge **per cell**.
    multiplicity : int
        Spin multiplicity (2S+1); fixes the α/β electron counts. Initial magnetic moments on the
        atoms are **not** read: a structure that carries some while this is 1 gets a warning, and
        so does one with initial charges that do not add up to ``charge``.
    reference : str
        SCF reference, independent of the multiplicity: ``"auto"`` (default — RHF for a
        closed-shell singlet, UHF for an open shell), ``"rhf"`` (force restricted; requires a
        closed shell), or ``"uhf"`` (force unrestricted, even for a singlet).
    method : str
        ``"am1"`` (default) or ``"rm1"``.
    kpts : tuple of three int, or int, or None
        Monkhorst–Pack mesh for periodic systems. Entries along a non-periodic direction are
        ignored, so ``kpts=(8, 8, 8)`` on a chain is an 8-point mesh, not 512. A molecule has no
        Brillouin zone and ignores it; :meth:`get_phonons` samples through its supercell instead.
    smearing : float or None
        Fermi–Dirac width kT in **eV**. ``None`` is 0, sharp filling, for a cell and 0.05 with
        ``divide_conquer``, whose common Fermi level needs a little; an explicit 0 is 0 in both.
        A metal will not converge without a finite width. Not for the molecular SCF.
    realspace_cutoff, exchange_cutoff : float
        Periodic real-space sum and exchange cutoffs in **Bohr**; no effect on a molecule. See
        ``docs/pbc.md``. The exchange is never summed beyond half the distance over which the
        density sampled on ``kpts`` repeats, so in a small cell the mesh decides.
        ``stress`` is the derivative at the cutoff in force; for energies that follow it exactly
        while the cell changes, give an ``exchange_cutoff`` below that limit.
    e_tol, p_tol, max_scf, mixing : float / int or None
        SCF controls. ``None`` keeps the default of each calculation: 1e-8 eV, 1e-7 and 200
        iterations for the energy and forces of a molecule, 300 iterations for those of a cell,
        tighter for the periodic responses. ``mixing`` is not
        used by the molecular SCF.
    cphf_max_iter, cphf_tol : int / float or None
        The coupled-perturbed solve behind any Hessian, spectrum or response.
    allow_fractional_occupations : bool
        Run a periodic **response** on a ground state whose levels are fractionally occupied
        instead of raising. The response equations have no term for a change of occupation, so
        the answer is then missing one. ``smearing`` as such is no obstacle: what counts is the
        converged occupations, and a gapped system smeared well below its gap has whole ones.
    divide_conquer : bool
        Solve with divide-and-conquer instead of one global diagonalization, for energies, forces,
        stress and :meth:`optimize`. For large systems only — the crossover against the full SCF
        is a few hundred atoms. ``core_size`` and ``buffer_radius`` (Bohr) control it; increase
        ``buffer_radius`` until the property you care about stops moving. A ``RuntimeWarning``
        is raised if the system turns out to have too small a gap for the method's assumption
        that the density matrix decays with distance. Everything else (Hessians, phonons, k
        points) needs the full SCF and says so. See :func:`am1_rs.native.divide_conquer`.
    core_size, buffer_radius, gap_warn_ev, multipole_cutoff
        The settings of ``divide_conquer``; ``multipole_cutoff`` (Bohr) works for the molecular SCF
        too.
    field : sequence of three float or None
        Uniform external electric field in **V/Å**. Under a cell it has to be orthogonal to every
        periodic lattice vector; along one, see :meth:`get_finite_field`.

    An unknown keyword is an error. A setting that would change the answer and that a method
    cannot honour is an error too, never ignored.

    ``charge``, ``multiplicity``, ``reference``, ``method`` and ``field`` may be supplied
    **either** here (the default for every structure this calculator evaluates) **or** per
    structure via ``atoms.info`` under the same names, which wins. Changing any setting, here
    with ``set`` or there, invalidates every cached result.

    Populates ``results`` with ``energy`` (eV), ``free_energy`` (eV), ``forces`` (eV/Å),
    ``charges`` (Mulliken, e) and, for a molecule not divided, ``dipole`` (e·Å). Periodic structures also
    get ``stress`` (Voigt 6-vector, eV/Å³).

    Notes
    -----
    ``free_energy`` is E − TS, and equals ``energy`` whenever ``smearing`` is zero. ASE's
    optimizers and molecular-dynamics drivers use ``free_energy`` because that — not E — is the
    quantity whose derivative the forces are.

    ``stress`` is ASE's: the strain derivative of the energy over the volume of the cell, for a
    slab or a chain too, where the volume counts the vacuum. That is what ASE's cell filters and
    barostats multiply back out. The components touching a non-periodic axis are exactly zero.
    ``results["stress_per_measure"]`` is the same per unit of what is periodic (eV/Å² for a slab,
    eV/Å for a chain), which does not depend on the vacuum.
    """

    implemented_properties = [
        "energy",
        "free_energy",
        "forces",
        "charges",
        "dipole",
        "stress",
    ]

    default_parameters = {
        "charge": 0.0,
        "multiplicity": 1,
        "reference": "auto",
        "method": "am1",
        "kpts": (1, 1, 1),
        "smearing": None,
        "realspace_cutoff": 40.0,
        "exchange_cutoff": 20.0,
        "e_tol": None,
        "p_tol": None,
        "max_scf": None,
        "mixing": None,
        "cphf_max_iter": None,
        "cphf_tol": None,
        "allow_fractional_occupations": False,
        "divide_conquer": False,
        "core_size": 12,
        "buffer_radius": 11.0,
        "gap_warn_ev": 0.5,
        "multipole_cutoff": None,
        "field": None,
    }

    #: ``Calculator.set`` then drops the results of the old parameters.
    discard_results_on_any_change = True

    #: The model's own Bohr and Hartree, so that a field in V/Å is the field the model applies.
    _BOHR = native.constants()["bohr_to_angstrom"]
    _HARTREE = native.constants()["hartree_to_ev"]

    def __init__(self, **kwargs):
        if kwargs.get("restart") is not None:
            raise TypeError("AM1 has no restart files; save the Atoms, which carry the results")
        # Last state actually used, for cache invalidation against per-structure `atoms.info`
        # overrides, which ASE's own machinery cannot see.
        self._last_state = None
        self._warned: set[str] = set()
        # The lazy `get_*` results. Deliberately *not* `self.results`: see `_cached`.
        self._extra_cache: dict = {}
        # Set by `set_atoms`, which ASE calls from `atoms.calc = calc`.
        self._bound_atoms = None
        super().__init__(**kwargs)

    def set(self, **kwargs):
        """Change parameters. Returns the ones that changed, and drops all results if any did."""
        unknown = sorted(set(kwargs) - set(self.default_parameters))
        if unknown:
            raise TypeError(
                f"AM1 has no parameter {', '.join(map(repr, unknown))}; it has "
                f"{', '.join(self.default_parameters)}"
            )
        return super().set(**kwargs)

    def set_atoms(self, atoms):
        """ASE calls this from ``atoms.calc = calc``; that is the only reason it exists.

        Kept in its **own** attribute rather than assigned to ``self.atoms``. ASE's
        ``Calculator.calculate`` deliberately stores a *copy* there, because ``check_state``
        compares it against the live object to decide whether the geometry moved.
        """
        self._bound_atoms = atoms

    # ------------------------------------------------------------------ parameter resolution
    @property
    def charge(self) -> float:
        return float(self.parameters["charge"])

    @property
    def multiplicity(self) -> int:
        return self.parameters["multiplicity"]

    @property
    def reference(self) -> str:
        return str(self.parameters["reference"])

    @property
    def method(self) -> str:
        return str(self.parameters["method"])

    def _au(self, field):
        """A field in V/Å, ASE's unit, as Hartree per e·Bohr, the native one."""
        f = np.asarray(field, dtype=float)
        if f.shape != (3,):
            raise ValueError(f"field must have three components, got shape {f.shape}")
        return tuple((f * self._BOHR / self._HARTREE).tolist())

    def _resolve_state(self, atoms):
        """Effective ``(charge, multiplicity, reference, method, field)`` for ``atoms``.

        Per-structure ``atoms.info`` entries take precedence over the calculator's parameters.
        The field, in atomic units, is included because it changes the answer exactly as the
        charge does.
        """
        given = {
            name: self.parameters[name]
            for name in ("charge", "multiplicity", "reference", "method", "field")
        }
        info = getattr(atoms, "info", None) or {}
        given.update({name: info[name] for name in given if name in info})
        reference = str(given["reference"]).strip().lower()
        names = {
            "auto": ("auto", ""),
            "rhf": ("rhf", "r", "restricted"),
            "uhf": ("uhf", "u", "unrestricted"),
        }
        for name, spellings in names.items():
            if reference in spellings:
                reference = name
                break
        else:
            raise ValueError(
                f"invalid reference {given['reference']!r}: expected 'auto', 'rhf' or 'uhf'"
            )
        multiplicity = given["multiplicity"]
        if multiplicity != int(multiplicity) or multiplicity < 1:
            raise ValueError(f"multiplicity must be 1, 2, 3, ..., got {multiplicity!r}")
        if reference == "rhf" and multiplicity > 1:
            raise ValueError(
                f"reference='rhf' has no unpaired electrons, and multiplicity {multiplicity} has"
            )
        return (
            float(given["charge"]),
            int(multiplicity),
            reference,
            str(given["method"]),
            None if given["field"] is None else self._au(given["field"]),
        )

    def _kpts(self):
        kpts = self.parameters["kpts"]
        if kpts is None:
            return (1, 1, 1)
        if np.ndim(kpts) == 0:
            kpts = (kpts,) * 3
        return native._counts(kpts, "kpts")

    def _given(self, *names):
        """The parameters among ``names`` that were given; the others keep the native default."""
        return {n: self.parameters[n] for n in names if self.parameters[n] is not None}

    def _warn_once(self, kind, message):
        """Once per calculator, not once per step: a warning repeated on every step of a
        molecular dynamics run is a warning nobody reads."""
        if kind not in self._warned:
            self._warned.add(kind)
            warnings.warn(message, RuntimeWarning, stacklevel=3)

    def _check_state_of(self, r):
        """Warn of what a result says about its own state."""
        if r.get("charged_cell_warning"):
            self._warn_once("charge", r["charged_cell_warning"])
        if r.get("stable") is False:
            self._warn_once(
                "stable",
                "this is not the electronic ground state: a lower one exists that the SCF did not "
                "reach",
            )

    def _molecular_settings(self, atoms):
        """The arguments of every molecular calculation on ``atoms``."""
        if self.parameters["smearing"]:
            raise ValueError(
                "the molecular SCF has whole occupations; smearing is for a periodic cell or "
                "divide_conquer=True"
            )
        charge, multiplicity, reference, method, field = self._resolve_state(atoms)
        return dict(
            numbers=atoms.get_atomic_numbers(),
            positions=atoms.get_positions(),
            charge=charge,
            multiplicity=multiplicity,
            reference=reference,
            method=method,
            electric_field=field,
            **self._given("max_scf", "e_tol", "p_tol", "multipole_cutoff"),
        )

    def _cell_settings(self, atoms):
        """The arguments of every periodic calculation on ``atoms``."""
        charge, multiplicity, reference, method, field = self._resolve_state(atoms)
        if self.parameters["multipole_cutoff"] is not None:
            raise ValueError("multipole_cutoff is for molecules")
        return dict(
            numbers=atoms.get_atomic_numbers(),
            positions=atoms.get_positions(),
            cell=self._cell(atoms),
            pbc=atoms.pbc,
            kpts=self._kpts(),
            charge=charge,
            multiplicity=multiplicity,
            unrestricted=reference == "uhf",
            method=method,
            smearing_ev=self.parameters["smearing"] or 0.0,
            realspace_cutoff=self.parameters["realspace_cutoff"],
            exchange_cutoff=self.parameters["exchange_cutoff"],
            electric_field=field,
            **self._given("e_tol", "p_tol", "max_scf", "mixing"),
        )

    @staticmethod
    def _cell(atoms):
        cell = np.asarray(atoms.get_cell(), dtype=float)
        for axis in range(3):
            if not atoms.pbc[axis] and np.linalg.norm(cell[axis]) < 1e-8:
                raise ValueError(
                    f"lattice vector {axis} has zero length. A non-periodic direction still "
                    "needs a vector: give it a length large enough to separate the images "
                    "(e.g. atoms.cell[2] = [0, 0, 30] for a slab)."
                )
        return cell

    def _divide_conquer_settings(self, atoms):
        charge, multiplicity, reference, method, field = self._resolve_state(atoms)
        settings = dict(
            numbers=atoms.get_atomic_numbers(),
            positions=atoms.get_positions(),
            charge=charge,
            multiplicity=multiplicity,
            reference=reference,
            method=method,
            core_size=self.parameters["core_size"],
            buffer_radius=self.parameters["buffer_radius"],
            gap_warn_ev=self.parameters["gap_warn_ev"],
            multipole_cutoff=self.parameters["multipole_cutoff"],
            electric_field=field,
            e_tol=1.0e-8,
            p_tol=1.0e-7,
        )
        settings.update(self._given("e_tol", "p_tol", "max_scf", "mixing"))
        if self.parameters["smearing"] is not None:
            settings["smearing_ev"] = self.parameters["smearing"]
        if atoms.pbc.any():
            if any(n > 1 for n, periodic in zip(self._kpts(), atoms.pbc) if periodic):
                raise ValueError("divide_conquer samples Γ only; use a larger cell, not kpts")
            settings.update(
                cell=self._cell(atoms),
                pbc=atoms.pbc,
                realspace_cutoff=self.parameters["realspace_cutoff"],
                exchange_cutoff=self.parameters["exchange_cutoff"],
            )
        return settings

    def check_state(self, atoms, tol=1e-15):
        """Force a recompute when an ``atoms.info`` override changes even if geometry does not.

        Parameters are handled by :meth:`set`, and geometry, cell and ``pbc`` by ASE's own
        comparison. Only the ``atoms.info`` overrides are invisible to both.
        """
        system_changes = super().check_state(atoms, tol=tol)
        if (
            self._last_state is not None
            and "charge" not in system_changes
            and self._resolve_state(atoms) != self._last_state
        ):
            system_changes = system_changes + ["charge"]
        return system_changes

    # ------------------------------------------------------------------------------ calculate
    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        state = self._resolve_state(self.atoms)
        moments = self.atoms.get_initial_magnetic_moments()
        if state[1] == 1 and np.any(np.abs(moments) > 1e-8):
            self._warn_once(
                "moments",
                "the initial magnetic moments of this structure are not used: the calculation is "
                "for a singlet. Set multiplicity, here or in atoms.info, for an open shell.",
            )
        total = float(np.sum(self.atoms.get_initial_charges()))
        if abs(total - state[0]) > 0.01 and np.any(self.atoms.get_initial_charges()):
            self._warn_once(
                "initial charges",
                f"the initial charges of this structure add up to {total:g} and are not used: the "
                f"calculation is for a total charge of {state[0]:g}. Set charge, here or in "
                "atoms.info.",
            )
        if self.parameters["divide_conquer"]:
            self._calculate_divide_conquer(properties)
        elif self.atoms.pbc.any():
            self._calculate_periodic()
        else:
            self._calculate_molecular(properties)
        self._last_state = state

    def _stress(self, atoms, r):
        """ASE's stress is per volume, the native one per volume, area or length."""
        periodic = np.asarray(atoms.cell)[atoms.pbc]
        measure = np.sqrt(np.linalg.det(periodic @ periodic.T))
        native_stress = np.asarray(r["stress_voigt"], dtype=float)
        self.results["stress_per_measure"] = native_stress
        self.results["stress"] = native_stress * measure / abs(np.linalg.det(atoms.cell))

    def _calculate_divide_conquer(self, properties):
        gradient = "forces" in properties or "stress" in properties
        r = native.divide_conquer(forces=gradient, **self._divide_conquer_settings(self.atoms))
        self.results["energy"] = r["energy_ev"]
        self.results["free_energy"] = r["free_energy_ev"]
        if gradient:
            self.results["forces"] = np.asarray(r["forces_ev_per_angstrom"], dtype=float)
        if "stress_voigt" in r:
            self._stress(self.atoms, r)
        self.results["charges"] = np.asarray(r["charges"], dtype=float)
        self.results["heat_of_formation_kcal"] = r["heat_of_formation_kcal"]
        self.results["fermi_energy"] = r["fermi_energy_ev"]
        self.results["subsystems"] = r["subsystems"]
        self.results["largest_subsystem_aos"] = r["largest_subsystem_aos"]
        self.results["homo_lumo_gap"] = r["homo_lumo_gap_ev"]
        if r["small_gap_warning"]:
            self._warn_once("gap", r["small_gap_warning"])
        self._check_state_of(r)

    def _calculate_molecular(self, properties):
        # One SCF either way: the gradient path returns the SCF properties too, so asking for
        # forces does not cost a second pass over the same geometry.
        settings = self._molecular_settings(self.atoms)
        if "forces" in properties:
            r = native.gradient(**settings)
            self.results["forces"] = -np.asarray(r["gradient_ev_per_angstrom"], dtype=float)
        else:
            r = native.single_point(**settings)
        self._check_state_of(r)
        self.results["energy"] = r["energy_ev"]
        self.results["free_energy"] = r["energy_ev"]
        self.results["charges"] = np.asarray(r["charges"], dtype=float)
        self.results["dipole"] = np.asarray(r["dipole_debye"], dtype=float) * Debye
        self.results["heat_of_formation_kcal"] = r["heat_of_formation_kcal"]

    def _calculate_periodic(self):
        r = native.pbc_point(**self._cell_settings(self.atoms))
        self.results["energy"] = r["energy_ev"]
        # E - TS is what the forces differentiate; with no smearing the two coincide.
        self.results["free_energy"] = r["free_energy_ev"]
        self.results["forces"] = np.asarray(r["forces_ev_per_angstrom"], dtype=float)
        self._stress(self.atoms, r)
        self.results["charges"] = np.asarray(r["charges"], dtype=float)
        self.results["fermi_energy"] = r["fermi_energy_ev"]
        self.results["entropy"] = r["entropy_ev"]
        self.results["k_points"] = r["k_points"]
        self.results["iterations"] = r["iterations"]
        self.results["max_image_overlap"] = r["max_image_overlap"]
        self._check_state_of(r)

    # ------------------------------------------------------------------------------ extras
    def get_stress(self, atoms=None):
        """Stress as an ASE Voigt 6-vector.

        Raises ``PropertyNotImplementedError`` for a non-periodic structure, which is ASE's
        convention: a molecule in free space has no stress, and returning zeros would let a
        variable-cell optimizer run happily on nothing.
        """
        if atoms is None:
            atoms = self._bound_atoms if self._bound_atoms is not None else self.atoms
        if atoms is None or not atoms.pbc.any():
            raise PropertyNotImplementedError(
                "stress is only defined for a periodic structure; set atoms.pbc and atoms.cell"
            )
        return self.get_property("stress", atoms)

    def get_dipole_moment(self, atoms=None):
        """Dipole moment in e·Å. Not defined under periodic boundary conditions."""
        if atoms is None:
            atoms = self._bound_atoms if self._bound_atoms is not None else self.atoms
        if atoms is not None and atoms.pbc.any():
            raise PropertyNotImplementedError(
                "the dipole of a periodic cell is not defined by the charge distribution "
                "alone (it depends on the choice of unit cell); use the Berry phase "
                "polarization instead"
            )
        return self.get_property("dipole", atoms)

    # ------------------------------------------------------------------------ parity surface
    #
    # Everything below mirrors `am1_rs.native`, in ASE units, so that choosing one of the two is a
    # choice of unit convention and not of capability.
    #
    # All of these are **explicit methods, never computed by `calculate()`**. A Hessian, a phonon
    # band or an infrared spectrum costs orders of magnitude more than an energy, and a property
    # that appeared merely because something touched `atoms.calc.results` would be a trap.

    def _require_atoms(self, atoms, who):
        """The structure to work on: the one given, else the one this calculator is attached to."""
        if atoms is None:
            # `self.atoms` is a copy made at the last energy, which the attached structure may
            # have moved away from since.
            atoms = self._bound_atoms if self._bound_atoms is not None else self.atoms
        if atoms is None:
            raise ValueError(
                f"{who} requires an Atoms object: pass one explicitly, e.g. "
                f"calc.{who}(atoms=atoms), or attach the calculator with atoms.calc = calc."
            )
        return atoms

    def _full_scf_only(self, who):
        if self.parameters["divide_conquer"]:
            raise PropertyNotImplementedError(
                f"{who} needs the full SCF; there is no divide-and-conquer version of it. Use a "
                "calculator without divide_conquer."
            )

    def _molecular_only(self, atoms, who):
        self._full_scf_only(who)
        if atoms.pbc.any():
            raise PropertyNotImplementedError(
                f"{who} is implemented for molecular systems; clear atoms.pbc, or use the "
                "periodic equivalents (get_phonons, get_born_charges, get_dielectric_tensor)."
            )

    def _periodic_only(self, atoms, who, instead, axes=1):
        self._full_scf_only(who)
        if np.count_nonzero(atoms.pbc) < axes:
            raise PropertyNotImplementedError(f"{who} {instead}")

    @staticmethod
    def _standard_masses(atoms, who):
        """Frequencies are for the natural isotope mixture, whose masses the crate has."""
        masses = atoms.get_masses()
        if not np.allclose(masses, atomic_masses[atoms.numbers], rtol=0.0, atol=1e-2):
            raise NotImplementedError(
                f"{who} uses the standard atomic masses, and this structure has others. "
                "get_hessian() does not depend on them and can be weighted with any."
            )

    @staticmethod
    def _geometry_key(atoms):
        """An exact key for one geometry: species, positions, cell and periodicity, as bytes.

        Bytes rather than values so the comparison is bit-for-bit — a geometry differing in the
        last bit misses, which is the conservative direction for a cache.
        """
        return (
            atoms.get_atomic_numbers().tobytes(),
            np.ascontiguousarray(atoms.get_positions(), dtype=float).tobytes(),
            np.ascontiguousarray(atoms.cell[:], dtype=float).tobytes(),
            tuple(bool(p) for p in atoms.pbc),
        )

    def _cached(self, name, atoms, function, settings, **arguments):
        """Run a native calculation once per geometry, settings and arguments.

        Not kept in ``self.results``: that is cleared by ``Calculator.get_property``, which these
        methods never go through, so moving the atoms and asking again would return the answer for
        the old geometry. The caller gets a copy, which is theirs to change.
        """
        kept = {k: v for k, v in settings.items() if k not in ("numbers", "positions", "cell")}
        geometry = self._geometry_key(atoms)
        if self._extra_cache.get("geometry") != geometry:
            self._extra_cache = {"geometry": geometry}
        key = (name, repr(sorted(_plain(kept | arguments).items())))
        if key not in self._extra_cache:
            r = self._extra_cache[key] = function(**settings, **arguments)
            if isinstance(r, dict):
                self._check_state_of(r)
        return copy.deepcopy(self._extra_cache[key])

    def _response(self, name, atoms, function, **arguments):
        """A periodic response with all the settings of this calculator."""
        settings = self._cell_settings(atoms)
        settings.update(self._given("allow_fractional_occupations"))
        if function is not native.dfpt:  # which has its own, the `cpscf_` ones
            settings.update(self._given("cphf_max_iter", "cphf_tol"))
        return self._cached(name, atoms, function, settings, **arguments)

    def reset(self):
        """Drop the lazy cache along with `results`, so `Calculator.reset()` means what it says."""
        super().reset()
        self._extra_cache = {}

    # ------------------------------------------------------------------- one solve, many answers
    def _vibrational(self, atoms, want_response=False, want_density=False):
        """The Hessian, the normal modes, the atomic polar tensor and the intensities, together.

        All four are contractions of one CPHF solve. See :func:`am1_rs.native.vibrations`. The two
        large sections are fetched when asked for, because `u_ov` and the response densities are
        `O(ndof · n_ov)` and `O(ndof · nao²)`.
        """
        settings = self._molecular_settings(atoms)
        settings.update(self._given("cphf_max_iter", "cphf_tol"))
        return self._cached(
            "vibrational",
            atoms,
            native.vibrations,
            settings,
            orbital_response=want_response,
            response_density=want_density,
        )

    def get_hessian(self, atoms=None):
        """Analytic (CPHF) Cartesian Hessian in **eV/Å²** (ASE convention).

        Returns the ``3N × 3N`` matrix of second energy derivatives as a NumPy array; row/column
        ``3*i + k`` is atom ``i``, axis ``k`` (0=x, 1=y, 2=z). Evaluate at a relaxed geometry for a
        physically meaningful force-constant matrix.

        For a periodic structure this returns the **k-point** force constants at ``q = 0``, in the
        same ``3N × 3N`` Cartesian form, using ``kpts``.
        """
        atoms = self._require_atoms(atoms, "get_hessian")
        self._full_scf_only("get_hessian")
        if atoms.pbc.any():
            h = self._response("pbc_hessian", atoms, native.pbc_hessian)
        else:
            # Shares the solve with get_frequencies / get_ir_spectrum / get_dipole_derivatives.
            h = self._vibrational(atoms)
        return np.asarray(h["hessian_ev_per_angstrom2"], dtype=float)

    def get_frequencies(self, atoms=None):
        """Harmonic vibrational frequencies in cm⁻¹, from the analytic (CPHF) Hessian.

        Evaluate at a relaxed geometry. Negative values denote imaginary modes.
        """
        atoms = self._require_atoms(atoms, "get_frequencies")
        self._molecular_only(atoms, "get_frequencies")
        self._standard_masses(atoms, "get_frequencies")
        return np.asarray(self._vibrational(atoms)["frequencies_cm"], dtype=float)

    def get_ir_spectrum(self, atoms=None):
        """Infrared spectrum: frequencies (cm⁻¹), intensities (km/mol) and the raw tensor.

        **This runs an analytic Hessian**, so it costs orders of magnitude more than an energy.
        Returns the dict of :func:`am1_rs.native.vibrations`, with
        ``dipole_derivatives`` the ``3 × 3N`` atomic polar tensor in units of ``e``.
        """
        atoms = self._require_atoms(atoms, "get_ir_spectrum")
        self._molecular_only(atoms, "get_ir_spectrum")
        self._standard_masses(atoms, "get_ir_spectrum")
        return self._vibrational(atoms)

    def get_dipole_derivatives(self, atoms=None):
        """The atomic polar tensor ``∂μ_α/∂R_{a,β}`` as a ``3 × 3N`` array, in units of ``e``.

        Same cost as :meth:`get_ir_spectrum` — it is where most of that cost goes.
        """
        atoms = self._require_atoms(atoms, "get_dipole_derivatives")
        self._molecular_only(atoms, "get_dipole_derivatives")
        r = self._vibrational(atoms)
        return np.asarray(r["dipole_derivatives"], dtype=float)

    def get_orbitals(self, atoms=None):
        """Orbital energies (eV), coefficients and occupations.

        Returns the dict from :func:`am1_rs.native.orbitals`. Energies are given in both Hartree
        and eV; ASE has no convention for orbital coefficients, so those are passed through as
        they are — rows are atomic orbitals, columns molecular orbitals.
        """
        atoms = self._require_atoms(atoms, "get_orbitals")
        self._molecular_only(atoms, "get_orbitals")
        return self._cached("orbitals", atoms, native.orbitals, self._molecular_settings(atoms))

    def get_orbital_response(self, atoms=None, response_density=False):
        """First-order orbital response ``U^j_{ai}`` from the CPHF equations.

        **Runs an analytic Hessian.** The Hessian comes back in the same dict, so asking for both
        costs one calculation.
        """
        atoms = self._require_atoms(atoms, "get_orbital_response")
        self._molecular_only(atoms, "get_orbital_response")
        return self._vibrational(atoms, want_response=True, want_density=response_density)

    def write_molden(self, path, atoms=None, **options):
        """Write the wavefunction to `path` in Molden format.

        ``options`` are those of :func:`am1_rs.native.molden`: ``basis``, ``primitives`` and
        ``deorthogonalize``.
        """
        atoms = self._require_atoms(atoms, "write_molden")
        self._molecular_only(atoms, "write_molden")
        text = native.molden(**self._molecular_settings(atoms), **options)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def get_am1_bcc_charges(self, atoms=None):
        """AM1-BCC partial charges for AMBER, in ``e``.

        Returns the dict of :func:`am1_rs.native.am1_bcc`. Fixed to the AM1 parameterization by the increments themselves — they were fitted to AM1
        Mulliken charges, so applying them to an RM1 density would not be AM1-BCC. **Check the
        returned warnings**: a non-empty list means some bond kept its raw Mulliken charge, which
        is a difference of tenths of an electron rather than a rounding.
        """
        atoms = self._require_atoms(atoms, "get_am1_bcc_charges")
        self._molecular_only(atoms, "get_am1_bcc_charges")
        settings = self._molecular_settings(atoms)
        if settings.pop("method").strip().lower() != "am1":
            raise ValueError("AM1-BCC charges are defined for method='am1' only")
        if settings.pop("electric_field") is not None:
            raise ValueError("AM1-BCC charges are those of the free molecule, without a field")
        settings.pop("reference")
        return self._cached("am1_bcc", atoms, native.am1_bcc, settings)

    def optimize(
        self, atoms=None, apply=True, relax_cell=False, pressure=0.0, max_iter=200, gtol=1.0e-3
    ):
        """L-BFGS geometry optimization on the analytic gradient.

        Returns the optimized positions in Å. With ``apply`` (the default) the positions are
        written back into `atoms`, which is what ASE users expect from an in-place relaxation;
        pass ``apply=False`` to leave the structure alone.

        When ``atoms.pbc`` has any true entry this drives on the k-point forces, and with
        ``relax_cell`` on the analytic stress as well, at an optional target ``pressure`` (eV per
        Bohr^d). The relaxed cell is written back into ``atoms`` along with the positions — with
        ``relax_cell`` the positions alone do not describe the structure.

        A strain component is a variable only when both of its axes are periodic, so a slab's
        vacuum direction and a chain's two transverse directions stay put by construction.

        It stops when the largest gradient component is below ``gtol`` (eV/Bohr), or after
        ``max_iter`` steps with a ``RuntimeWarning``, at the last geometry.

        ASE has its own optimizers and filters, and for anything beyond a plain relaxation they
        are the better choice. **Constraints** need them: a structure that has any is refused.
        """
        atoms = self._require_atoms(atoms, "optimize")
        if atoms.constraints:
            raise ValueError(
                "optimize() moves every atom and this structure has constraints; use one of ASE's "
                "optimizers, or a copy without them"
            )
        periodic = bool(atoms.pbc.any())
        if not periodic and (relax_cell or pressure):
            raise ValueError("relax_cell and pressure need a periodic cell; this structure has none")
        if self.parameters["divide_conquer"]:
            if relax_cell or pressure:
                raise ValueError("divide_conquer relaxes the atoms only, not the cell")
            r = native.divide_conquer(
                forces=False,
                optimize=True,
                opt_max_iter=max_iter,
                opt_gtol=gtol,
                **self._divide_conquer_settings(atoms),
            )
            converged, how = r["opt_converged"], r["opt_termination"]
        else:
            if periodic:
                r = native.pbc_optimize(
                    relax_cell=bool(relax_cell),
                    pressure=pressure,
                    max_iter=max_iter,
                    gtol=gtol,
                    **self._cell_settings(atoms),
                )
            else:
                r = native.optimize(
                    max_iter=max_iter, gtol=gtol, **self._molecular_settings(atoms)
                )
            converged, how = r["converged"], r["termination"]
        self._check_state_of(r)
        if not converged:
            warnings.warn(f"the optimization did not converge: {how}", RuntimeWarning, stacklevel=2)
        positions = np.asarray(r["positions_angstrom"], dtype=float)
        if apply:
            if "cell_angstrom" in r:
                atoms.set_cell(np.asarray(r["cell_angstrom"], dtype=float))
            atoms.set_positions(positions)
            # `reset()`, not `results.clear()`, which would leave `self.atoms` holding the
            # geometry before the optimization.
            self.reset()
        return positions

    # ---------------------------------------------------------------------- periodic response

    def get_phonons(self, atoms=None, supercell=None, q_points=None, eigenvectors=False):
        """Phonon frequencies (cm⁻¹) from supercell force constants.

        ``supercell`` is the convergence knob and controls two things at once: how far ``Φ(T)``
        is resolved, and — since Γ on an ``n``-fold supercell is the primitive cell at ``n``
        k-points — the k-sampling underneath, in place of ``kpts``. The default is 2 along each
        periodic axis. Cost grows as the supercell's atom count cubed.

        ``eigenvectors=True`` adds the mode vectors, as **complex ndarrays** of shape
        ``(n_q, 3N, 3N)`` — this layer joins the real and imaginary halves that
        :func:`am1_rs.native.phonons` returns separately, since an ASE caller has numpy anyway:

        ``polarization``
            the orthonormal eigenvectors ``e(q)`` of the mass-weighted dynamical matrix. Use
            these to sum over modes — intensities, Debye–Waller, occupations.
        ``displacements``
            ``e_a / √m_a``, what the atoms actually do. Use these to *move* a structure along a
            mode; they are not renormalized, so heavy and light atoms keep their true relative
            amplitude::

                r = atoms.calc.get_phonons(atoms, eigenvectors=True)
                u = r["displacements"][0][:, 6].real.reshape(-1, 3)   # mode 6 at the first q
                atoms.positions += 0.1 * u / np.abs(u).max()

        Columns are modes in both, ordered like ``frequencies_cm[iq]``, three components per atom
        in x, y, z order. Off by default: a band structure over a few hundred q points is a large
        array and most callers want only the frequencies.
        """
        atoms = self._require_atoms(atoms, "get_phonons")
        self._periodic_only(
            atoms, "get_phonons", "needs a periodic cell; use get_frequencies() for a molecule"
        )
        self._standard_masses(atoms, "get_phonons")
        settings = self._cell_settings(atoms) | self._given("cphf_max_iter", "cphf_tol")
        # Γ of the supercell is what samples the zone here, and its SCF does not mix.
        del settings["kpts"]
        settings.pop("mixing", None)
        r = self._cached(
            "phonons",
            atoms,
            native.phonons,
            settings,
            supercell=supercell,
            q_points=q_points,
            eigenvectors=bool(eigenvectors),
        )
        return _join_complex(r, ("polarization", "displacements"))

    def get_dfpt_frequencies(
        self,
        q_points,
        atoms=None,
        long_range="auto",
        cpscf_tol=1.0e-8,
        cpscf_max_iter=200,
        cpscf_mixing=0.7,
    ):
        """Phonons at **arbitrary** ``q`` by density-functional perturbation theory.

        No supercell: the response couples ``k`` to ``k + q`` on the primitive cell directly.
        ``q_points`` are fractional coordinates of the primitive reciprocal lattice.

        On a 3D cell this is the **full** ``D(q)``, long-range monopole channel included, so its
        ``q → 0`` limit is direction dependent — which is the physics. Do **not** also apply
        :meth:`get_lo_to_frequencies`, which exists to give that same physics to the supercell
        route :meth:`get_phonons`. Use one or the other, not both.
        """
        atoms = self._require_atoms(atoms, "get_dfpt_frequencies")
        self._periodic_only(atoms, "get_dfpt_frequencies", "needs a periodic cell")
        self._standard_masses(atoms, "get_dfpt_frequencies")
        return self._response(
            "dfpt",
            atoms,
            native.dfpt,
            q_points=q_points,
            long_range=long_range,
            cpscf_tol=cpscf_tol,
            cpscf_max_iter=cpscf_max_iter,
            cpscf_mixing=cpscf_mixing,
        )

    def get_lo_to_frequencies(
        self,
        direction=(1.0, 0.0, 0.0),
        q_points=None,
        supercell=(2, 2, 2),
        atoms=None,
        enforce_acoustic_sum_rule=True,
    ):
        """Supercell phonons in cm⁻¹ with the **LO–TO splitting** restored.

        **Three-dimensional cells only**: ``4π(q·Z*)²/(Ω q·ε_∞·q)`` is the 3D form and ``Ω`` has
        to be a volume, so a chain or a slab is refused rather than given the wrong units.

        :meth:`get_phonons` alone returns the transverse branches at ``Γ`` and misses the
        longitudinal shift, because a truncated real-space ``Φ(T)`` cannot carry the
        dipole–dipole tail. ``direction`` is required because the ``q → 0`` limit is direction
        dependent — that is what the splitting is.

        Returns the same dict the native API does, including ``frequencies_cm_no_lo_to`` so the
        size of the shift is visible. Not combinable with :meth:`get_dfpt_frequencies`, which
        already carries the long-range channel.
        """
        atoms = self._require_atoms(atoms, "get_lo_to_frequencies")
        self._periodic_only(
            atoms,
            "get_lo_to_frequencies",
            "is three-dimensional: it needs a cell periodic along all three axes, because the "
            "non-analytic term divides by the cell volume",
            axes=3,
        )
        self._standard_masses(atoms, "get_lo_to_frequencies")
        return self._response(
            "lo_to",
            atoms,
            native.lo_to_frequencies,
            supercell=supercell,
            direction=direction,
            q_points=q_points,
            enforce_acoustic_sum_rule=enforce_acoustic_sum_rule,
        )

    def get_born_charges(self, atoms=None):
        """Born effective charges ``Z*_{a,αβ}`` as an ``(nat, 3, 3)`` array, in ``e``."""
        atoms = self._require_atoms(atoms, "get_born_charges")
        self._periodic_only(
            atoms,
            "get_born_charges",
            "needs a periodic cell; the molecular equivalent is get_dipole_derivatives()",
        )
        r = self._response("born_charges", atoms, native.born_charges)
        return np.asarray(r["born_charges"], dtype=float)

    def get_dielectric_tensor(self, atoms=None):
        """Electronic dielectric tensor ``ε_∞`` as a 3×3 array.

        **Three-dimensional cells only**: ``ε_∞ = 1 + 4πα/Ω`` needs ``Ω`` to be a volume, and a
        chain or a slab is refused rather than divided by a length. The clamped-ion
        polarizability is :meth:`get_polarizability`.

        For a slab or a chain, :meth:`get_dielectric_tensor_with_extent` does the conversion once
        you say how thick the material is.
        """
        atoms = self._require_atoms(atoms, "get_dielectric_tensor")
        self._periodic_only(
            atoms,
            "get_dielectric_tensor",
            "is three-dimensional; a chain or a slab needs a thickness, which the cell does not "
            "fix -- pass one to get_dielectric_tensor_with_extent(), or use get_polarizability() "
            "/ get_dielectric_function(), which need no such choice",
            axes=3,
        )
        r = self._response("dielectric", atoms, native.dielectric)
        return np.asarray(r["epsilon_infinity"], dtype=float)

    def get_dielectric_tensor_with_extent(
        self, slab_thickness=None, wire_cross_section=None, atoms=None, full=False
    ):
        """``ε_∞`` for a **slab or a chain**, given the extent you assign the material.

        Parameters
        ----------
        slab_thickness : float, optional
            Thickness in **Angstrom**, for a cell periodic in two directions.
        wire_cross_section : float, optional
            Cross-sectional area in **Angstrom²**, for a cell periodic in one. The section is
            taken to be circular, which is what fixes the transverse depolarization factor at 1/2.
        full : bool
            Return the whole dict rather than just the tensor.

        Exactly one extent is required and there is no default: a supercell says where the atoms
        are, not where the material stops, and every choice here changes ``eps``. What does *not*
        depend on the choice comes back in the dict (``full=True``) as ``sheet_susceptibility``
        and ``inverse_sheet_response``, both in Bohr, and for a slab ``rytova_keldysh_length``.
        Those are scalars averaged over the two-dimensional half; the same identities hold per
        direction against the returned tensor, which is where to look if the direction matters.

        The conversion carries the depolarization factor of the assumed body, so the out-of-plane
        law is ``1/(1 - 4*pi*chi)`` and not ``1 + 4*pi*chi``: the polarizability this crate
        computes is the response to the *external* field, with the depolarizing field of the
        induced charges already inside it.
        """
        atoms = self._require_atoms(atoms, "get_dielectric_tensor_with_extent")
        self._periodic_only(
            atoms, "get_dielectric_tensor_with_extent", "needs a cell with a periodic direction"
        )
        if atoms.pbc.all():
            raise ValueError(
                "this cell is periodic in three dimensions, where the volume is the cell's own "
                "and nothing has to be assigned -- use get_dielectric_tensor()"
            )
        # Angstrom in, Bohr out: a thickness is a length and a cross-section is an area, so they
        # convert with different powers. Getting that wrong is a silent factor of ~0.28.
        r = self._response(
            "dielectric_extent",
            atoms,
            native.dielectric_with_extent,
            slab_thickness=None if slab_thickness is None else slab_thickness / self._BOHR,
            wire_cross_section=(
                None if wire_cross_section is None else wire_cross_section / self._BOHR**2
            ),
        )
        if full:
            return r
        return np.asarray(r["epsilon_infinity"], dtype=float)

    def get_polarizability(self, atoms=None):
        """Clamped-ion polarizability as a 3x3 array, Bohr^3.

        Works for a chain and a slab as well as a crystal -- it is a *response*, and a response is
        well defined whatever the cell is periodic in. ``get_dielectric_tensor`` is the one that is
        three-dimensional, because ``eps_inf = 1 + 4*pi*alpha/V`` needs ``V`` to be a volume.

        Divide by the cell measure yourself if you want a susceptibility, and mind what it is:
        dimensionless in 3D, a **length** for a slab, an **area** for a chain.
        """
        atoms = self._require_atoms(atoms, "get_polarizability")
        self._periodic_only(atoms, "get_polarizability", "needs a periodic cell")
        r = self._response("polarizability", atoms, native.polarizability)
        return np.asarray(r["polarizability_bohr3"], dtype=float)

    def get_dielectric_function(self, q, atoms=None, chain_radius=None):
        """Macroscopic longitudinal dielectric function ``eps(q)`` along ``q``.

        ``q`` is a Cartesian wavevector in **inverse Angstrom** here, matching the rest of the ASE
        surface; the native layer takes inverse Bohr and the conversion happens at this boundary.

        Three dimensions gives a constant and ``get_dielectric_tensor`` returns it directly. A slab
        and a chain do **not**: ``eps(q) -> 1`` at long wavelength, because a sheet or a wire does
        not screen a field whose wavelength exceeds its own extent -- the same fact as a slab
        having no LO-TO splitting at Gamma.

        ``chain_radius`` (in Angstrom) is required for a chain and ignored otherwise: the 1D
        Coulomb kernel is a logarithm and has no value without a reference length.
        """
        atoms = self._require_atoms(atoms, "get_dielectric_function")
        self._periodic_only(
            atoms, "get_dielectric_function", "needs a periodic cell; a molecule has none"
        )
        # A wavevector is an inverse length, so it converts the other way from a position.
        return self._response(
            "dielectric_function",
            atoms,
            native.dielectric_function,
            q=np.asarray(q, dtype=float) * self._BOHR,
            chain_radius=None if chain_radius is None else chain_radius / self._BOHR,
        )

    def _closed_shell_cell(self, atoms, who):
        """The settings of the Berry-phase functions, which have no spin."""
        settings = self._cell_settings(atoms)
        if settings.pop("multiplicity") != 1 or settings.pop("unrestricted"):
            raise ValueError(f"{who} is for closed shells: multiplicity 1, not reference='uhf'")
        return settings

    def get_polarization(self, atoms=None, strings: int = 8):
        """Berry-phase polarization as a 3-vector, ``e/Bohr²``.

        **Three-dimensional, restricted cells only.** ``strings`` is the number of k points per
        Berry-phase string, resampled independently of ``kpts``.

        Defined **modulo the quantum** ``e a_α/Ω``: only differences between two states on a
        common branch are physical, so comparing two geometries means reducing both to one branch
        rather than subtracting these numbers directly.

        The full dictionary -- electronic and ionic halves, the phases in turns, the quantum -- is
        available from ``am1_rs.native.polarization``, and ``am1_rs.native.polarization_difference``
        takes the difference of two of them on one branch.
        """
        atoms = self._require_atoms(atoms, "get_polarization")
        self._periodic_only(
            atoms,
            "get_polarization",
            "is three-dimensional; a chain or a slab is polarized along its periodic directions "
            "only, which this does not separate out",
            axes=3,
        )
        settings = self._closed_shell_cell(atoms, "get_polarization")
        r = self._cached("polarization", atoms, native.polarization, settings, strings=strings)
        return np.asarray(r["polarization"], dtype=float)

    def get_finite_field(self, field, atoms=None):
        """Solve in a finite field **along** a periodic direction, by the Berry-phase enthalpy.

        ``field`` is in **V/Å**, matching ``AM1(field=...)`` and the rest of the ASE surface; the
        native layer takes atomic units and the conversion happens here.

        ``F·R`` is unbounded along a periodic direction, so this minimizes ``E - Ω E·P`` with ``P``
        the Berry phase. For a field **orthogonal** to every lattice vector -- normal to a slab,
        transverse to a chain -- pass ``AM1(field=...)`` instead and call ``get_potential_energy``:
        that case is an ordinary calculation and needs none of this machinery.

        Returns the native dictionary, which carries ``enthalpy_ev`` (the quantity minimized),
        ``energy_ev``, and the polarization it converged to.
        """
        atoms = self._require_atoms(atoms, "get_finite_field")
        self._periodic_only(
            atoms,
            "get_finite_field",
            "is three-dimensional; for a field along a non-periodic direction use "
            "AM1(field=...), which needs none of this",
            axes=3,
        )
        settings = self._closed_shell_cell(atoms, "get_finite_field")
        return self._cached(
            "finite_field", atoms, native.finite_field, settings, field=self._au(field)
        )


__all__ = ["AM1"]
