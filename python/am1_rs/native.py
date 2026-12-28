# SPDX-License-Identifier: GPL-3.0-or-later
"""The native interface: numbers in, dictionaries out.

Coordinates and cell vectors are in **ångström** and cutoffs in **Bohr**. The molecular functions
return atomic units (Hartree, Bohr), the periodic ones and :func:`divide_conquer` eV and ångström;
the unit is in the name of every key. :mod:`am1_rs.ase` is the same model behind ASE's calculator
interface.

Bad input raises ``ValueError`` and a calculation that did not converge does too, with the reason;
no function returns numbers from an SCF that did not converge. An optimization that ran out of
steps returns, with ``converged`` false and ``termination`` saying why. Ctrl-C stops a running
calculation at its next iteration.

**Further settings.** Beyond the arguments in its signature every function takes, by name, the
settings of the calculation behind it. An unknown one is refused with the list of those there are.

======================================  ==========================================================
molecules                               ``max_scf``, ``e_tol``, ``p_tol``, ``multipole_cutoff``,
                                        ``check_stability``; :func:`optimize` also ``max_iter``
                                        and ``gtol``
cells                                   ``limit_exchange_to_mesh``, ``ewald``,
                                        ``klopman_ohno_tail``, ``mixing``, ``diis_history``,
                                        ``adaptive``, ``check_stability``,
                                        ``allow_odd_electrons``, ``electric_field``, and
                                        ``smearing_ev`` and ``unrestricted`` where the signature
                                        does not have them
the response of a cell                  those and ``cphf_max_iter``, ``cphf_tol``;
                                        :func:`phonons`, whose supercell is run like a molecule,
                                        has no ``mixing``, ``diis_history``, ``adaptive`` or
                                        ``allow_odd_electrons``; :func:`dfpt` has ``cpscf_…`` in
                                        its signature in place of ``cphf_…``
:func:`divide_conquer`                  ``search_states``, ``limit_exchange_to_mesh``, ``ewald``,
                                        ``klopman_ohno_tail``
======================================  ==========================================================

They are described with the fields of the same names in the Rust documentation
(``Am1Options``, ``pbc::PbcOptions``, ``DcOptions``).
"""

from __future__ import annotations

import functools
import operator
import warnings
from typing import Sequence

import numpy as np

from . import _native


class _Checked:
    """The compiled module, with a count that is negative or too large for it a ``ValueError``."""

    def __getattr__(self, name: str):
        function = getattr(_native, name)

        @functools.wraps(function)
        def call(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except OverflowError as exc:
                bad = [k for k, v in kwargs.items() if isinstance(v, int) and not 0 <= v < 2**63]
                name = " and ".join(bad) or "a count"
                raise ValueError(f"{name} is negative or far too large: {exc}") from None

        return call


_rust = _Checked()


def _numbers(value, name: str) -> np.ndarray:
    """An array of real numbers, refusing what numpy would drop on the way to one."""
    if np.ma.is_masked(value):
        raise ValueError(f"{name} has masked entries")
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real numbers, not complex ones")
    return np.asarray(value, dtype=float)


def _as_lists(numbers, positions):
    """Atomic numbers and positions as plain lists, exactly as they were given.

    Nothing is reshaped: a transposed ``(3, N)`` array has the right number of entries and is a
    different molecule.
    """
    if np.ma.is_masked(numbers):
        raise ValueError("numbers has masked entries")
    z = np.asarray(numbers)
    if z.ndim != 1:
        raise ValueError(f"numbers must be one-dimensional, got shape {z.shape}")
    whole = z.astype(np.int64, copy=False) if z.dtype.kind in "iu" else None
    if whole is None:
        as_float = z.astype(float)
        if z.dtype.kind == "b" or not np.all(as_float == np.rint(as_float)):
            raise ValueError("numbers must be atomic numbers, whole numbers from 1 on")
        whole = np.rint(as_float).astype(np.int64)
    if whole.size and not (1 <= whole.min() and whole.max() <= 118):
        raise ValueError("numbers must be atomic numbers from 1 to 118")
    p = _numbers(positions, "positions")
    if p.size == 0 and whole.size == 0:
        p = p.reshape(0, 3)
    if p.shape != (whole.size, 3):
        raise ValueError(
            f"positions must have shape ({whole.size}, 3) for {whole.size} atoms, got {p.shape}"
        )
    return whole.tolist(), p.tolist()


def _three(value, name: str):
    """Three numbers as a plain list."""
    v = _numbers(value, name)
    if v.shape != (3,):
        raise ValueError(f"{name} must have three components, got shape {v.shape}")
    return v.tolist()


def _field(electric_field):
    """An external field as a plain list, or ``None``. **Atomic units** (Hartree per e·Bohr)."""
    return None if electric_field is None else _three(electric_field, "electric_field")


def _counts(value, name: str) -> tuple[int, int, int]:
    """Three whole numbers, each at least one: a k mesh or a supercell."""
    try:
        n = tuple(operator.index(v) for v in value)
    except TypeError:
        raise ValueError(f"{name} must be three whole numbers, got {value!r}") from None
    if len(n) != 3 or min(n) < 1:
        raise ValueError(f"{name} must be three whole numbers of at least 1, got {value!r}")
    return n


def _warn_if_saddle(result: dict) -> dict:
    if not result["reference_stable"]:
        warnings.warn(
            "this supercell has an electronic state below the one in which every primitive cell "
            "is alike; the force constants are those of the symmetric state, a saddle point. "
            "Compare a larger supercell",
            RuntimeWarning,
            stacklevel=3,
        )
    return result


def _q_points(q_points):
    """Wavevectors as a list of three-component lists; a single one may be given bare."""
    q = _numbers(q_points, "q_points")
    if q.shape == (3,):
        q = q.reshape(1, 3)
    if q.ndim != 2 or q.shape[1] != 3:
        raise ValueError(f"q_points must have shape (M, 3), got {q.shape}")
    return q.tolist()


def _cell_and_pbc(cell, pbc):
    """Three lattice vectors as rows and three flags; one flag stands for all three."""
    c = _numbers(cell, "cell")
    if c.shape != (3, 3):
        raise ValueError(f"cell must be three lattice vectors as rows, got shape {c.shape}")
    flags = np.asarray(pbc)
    if flags.ndim == 0:
        flags = np.repeat(flags, 3)
    if flags.shape != (3,):
        raise ValueError(f"pbc must be one flag or three, got shape {flags.shape}")
    # Every text is true, "none" and "F" included.
    if flags.dtype.kind not in "biu" or not np.isin(flags, (0, 1)).all():
        raise ValueError(f"pbc must be True or False, or three of them, got {pbc!r}")
    return c.tolist(), [bool(x) for x in flags]


def constants() -> dict:
    """The model's unit conversions, as the Rust crate defines them.

    They are the CODATA 2018 values that MOPAC uses, to the digit. Anything on this side that
    converts between the crate's units should take the factor from here rather than write it down,
    so the two cannot drift apart.

    Keys: ``hartree_to_ev``, ``ev_to_hartree``, ``angstrom_to_bohr``, ``bohr_to_angstrom``,
    ``ev_to_kcal``, ``kcal_to_ev``, ``au_dipole_to_debye``; and for infrared intensities
    ``ir_intensity_km_per_mol`` (from D²/(Å²·amu)) and ``e_to_debye_per_angstrom``.
    """
    return _rust.constants()


def polarization_difference(before: dict, after: dict) -> list[float]:
    """``after − before`` for two results of :func:`polarization`, on the branch nearest zero.

    A polarization is defined modulo the ``quantum``, so the plain difference of two of them is
    off by a multiple of it whenever they come out on different branches. This removes it; the
    change has to be smaller than half a quantum along every lattice direction.
    """
    delta = np.asarray(after["polarization"]) - np.asarray(before["polarization"])
    quanta = np.asarray(before["quantum"])
    return (delta - np.rint(np.linalg.solve(quanta.T, delta)) @ quanta).tolist()



def single_point(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    **settings,
) -> dict:
    """Single-point energy and properties.

    Parameters
    ----------
    numbers : sequence of int
        Atomic numbers, one per atom.
    positions : array-like, shape (N, 3)
        Cartesian coordinates in **Ångström**.
    charge : float
        Total molecular charge (electrons = Σ Z_valence − charge).
    multiplicity : int
        Spin multiplicity (2S+1); fixes the α/β electron counts.
    reference : str
        SCF reference, independent of the multiplicity: ``"auto"`` (default — RHF for a
        closed-shell singlet, UHF for an open shell), ``"rhf"`` (force restricted; requires a
        closed shell), or ``"uhf"`` (force unrestricted, even for a singlet).
    method : str
        NDDO parameterization: ``"am1"`` (default) or ``"rm1"``. RM1 shares AM1's functional
        form, so only the parameters differ; it covers H, C, N, O, P, S, F, Cl, Br, I. Asking
        for an element the chosen method does not parameterize is an error naming both.
    electric_field : array-like of three floats, or None
        Uniform external electric field in **atomic units** (Hartree per e·Bohr). The energy
        becomes ``E = E₀ − μ·F`` with the model's own dipole.

    Returns
    -------
    dict with keys:
        ``energy_hartree`` (float) — total energy in Hartree;
        ``energy_ev`` (float) — the same energy in eV (the method's native unit);
        ``heat_of_formation_kcal`` (float) — heat of formation, kcal/mol;
        ``electronic_ev``, ``core_ev`` (float) — electronic and core–core parts, eV;
        ``field_nuclear_ev`` (float) — the nuclear half of ``−μ·F``; the electronic half is
        already inside ``electronic_ev``. Zero without a field;
        ``charges`` (list[float]) — Mulliken net atomic charges, e;
        ``dipole_debye`` (list[float]) — dipole vector [x, y, z] in Debye;
        ``homo_ev``, ``lumo_ev`` (float or None) — frontier orbital energies, eV;
        ``homo_beta_ev``, ``lumo_beta_ev`` (float or None) — the β channel, unrestricted only;
        ``dipole_magnitude`` (float) — its length, Debye;
        ``unrestricted`` (bool), ``iterations`` (int), ``converged`` (bool, always true);
        ``stable`` (bool or None) — whether the state was checked to be a minimum: no small change
        of its orbitals lowers the energy, among states of its kind (a restricted singlet is not
        tested against an unrestricted one). ``None`` if ``check_stability`` was off;
        ``method`` (str) — the parameterization actually used.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.single_point(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        **settings,
    )


def gradient(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    **settings,
) -> dict:
    """Energy and analytic nuclear gradient.

    Coordinates in **Ångström**; see :func:`single_point` for the keyword arguments.

    The SCF properties come back too (``charges``, ``dipole_debye``), because computing the
    gradient already converged an SCF: a caller that wants forces *and* charges at one geometry
    should not pay for two.

    Returns
    -------
    dict with the keys of :func:`single_point` and:
        ``gradient_hartree_per_bohr`` (list[[float, float, float]]) — dE/dR in atomic units;
        ``gradient_ev_per_angstrom`` (list[[float, float, float]]) — dE/dR in eV/Å (forces = −gradient);
        ``max_gradient_hartree_per_bohr`` (float) — the largest component.

    With ``electric_field`` the force on atom ``a`` gains ``+Q_a F``; see :func:`single_point`.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.gradient(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        **settings,
    )


def pbc_point(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    kpts=(1, 1, 1),
    charge: float = 0.0,
    multiplicity: int = 1,
    unrestricted: bool = False,
    smearing_ev: float = 0.0,
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    method: str = 'am1',
    e_tol: float = 1e-08,
    p_tol: float = 1e-07,
    max_scf: int = 300,
    mixing: float = 0.3,
    electric_field=None,
    **settings,
) -> dict:
    """Periodic single point: energy, analytic forces and analytic stress.

    Unlike the molecular functions in this module this one returns **eV / Å** directly. A
    periodic result is consumed by ASE, and a stress tensor converted twice is an easy way to
    be quietly wrong.

    Parameters
    ----------
    cell : array-like, shape (3, 3)
        The three lattice vectors as **rows**, in Ångström (ASE's ``atoms.cell`` convention).
    pbc : sequence of three bool
        Which lattice directions are periodic. One entry point covers a chain
        (``[True, False, False]``), a slab (``[True, True, False]``) and a crystal
        (``[True, True, True]``); the non-periodic rows still have to be given as vectors, and
        they should be long enough to separate the images.
    kpts : tuple of three int
        Monkhorst–Pack mesh. Entries along a non-periodic direction are ignored (folded to 1).
    smearing_ev : float
        Fermi–Dirac smearing width kT, eV. Zero means sharp aufbau filling, which is what a
        gapped system wants; a metal needs a finite width to converge at all.
    realspace_cutoff : float
        Largest lattice translation |T| included in the real-space sums, **Bohr**.
    electric_field : sequence of three float, optional
        Uniform external field in **atomic units** (Hartree per e·Bohr), matching the molecular
        functions in this module rather than ASE's V/Å. It must be **orthogonal to every lattice
        vector** — normal to a slab, transverse to a chain: ``F·R`` shifts by ``F·T`` under
        translation by ``T``, so the perturbation is lattice-periodic exactly when ``F·T = 0``. A
        component along a periodic direction raises, naming itself.
    exchange_cutoff : float
        Distance, in **Bohr**, over which the two-centre exchange is tapered off. See
        ``docs/pbc.md``: NDDO exchange decays only as fast as the density matrix it contracts,
        which at Γ does not decay at all. The exchange is also never summed beyond half the
        distance over which the sampled density repeats (``limit_exchange_to_mesh``), so with a
        small cell the k mesh decides; a mesh whose limit would cut a bond is refused.
    e_tol, p_tol : float
        SCF convergence thresholds on the energy change (eV) and the density RMS change. The
        defaults are chosen for dynamics, where the geometry moves every step. **Tighten them
        for a finite difference**: differentiating an energy that is only converged to 1e-8
        with a step of 1e-4 leaves the SCF's own convergence error in the answer, and it does
        not cancel between the two displaced points because they converge differently.
    max_scf : int
        Iteration limit. Not converging raises rather than returning an unconverged result.
    mixing : float
        Linear mixing fraction for the real-space density between iterations.

    Returns
    -------
    dict with keys:
        ``energy_ev``, ``energy_hartree`` (float) — total energy per cell;
        ``electronic_ev``, ``core_ev``, ``band_energy_ev`` (float) — its parts, and the sum of the
        occupied band energies;
        ``free_energy_ev`` (float) — E − TS, the quantity whose derivative is the force;
        ``forces_ev_per_angstrom`` (list[[float, float, float]]);
        ``stress_voigt`` (list[float]) — the six Voigt components ``[xx, yy, zz, yz, xz, xy]``,
        in eV/Å³ for a 3D cell (ASE's convention), eV/Å² for a slab and eV/Å for a chain,
        since the periodic measure is an area or a length there;
        ``stress_matrix`` (list[list[float]]) — the same tensor in full 3×3 form;
        ``stress_voigt_ev_per_bohr`` (list[float]) — the same in eV/Bohr^d;
        ``max_gradient_ev_per_bohr`` (float) — the largest force component;
        ``charges`` (list[float]) — Mulliken charges, e;
        ``fermi_energy_ev``, ``entropy_ev`` (float);
        ``k_points`` (int) — number of k-points actually sampled after folding;
        ``iterations`` (int), ``n_periodic`` (int), ``unrestricted`` (bool), ``method`` (str);
        ``stable`` (bool or None) — see :func:`single_point`;
        ``charged_cell_warning`` (str or None) — what a net charge per cell does to the energy;
        ``max_image_overlap`` (float) — the largest overlap of an orbital of any atom with one of
        the atom's own periodic images, for which NDDO assumes none. See ``docs/pbc.md``.
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.pbc_point(
        n,
        p,
        cell,
        pbc,
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        multiplicity=multiplicity,
        unrestricted=unrestricted,
        smearing_ev=smearing_ev,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        method=method,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        mixing=mixing,
        electric_field=_field(electric_field),
        **settings,
    )


def divide_conquer(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    core_size: int = 12,
    buffer_radius: float = 11.0,
    smearing_ev: float = 0.05,
    e_tol: float = 1e-07,
    p_tol: float = 1e-06,
    max_scf: int = 300,
    mixing: float = 0.4,
    gap_warn_ev: float = 0.5,
    forces: bool = True,
    multipole_cutoff: float | None = None,
    electric_field=None,
    cell=None,
    pbc=None,
    realspace_cutoff: float | None = None,
    exchange_cutoff: float | None = None,
    optimize: bool = False,
    opt_max_iter: int | None = None,
    opt_gtol: float | None = None,
    **settings,
) -> dict:
    """Divide-and-conquer SCF for large systems. Returns eV / Å.

    The atoms are split into disjoint **core** regions, each padded with a **buffer** of nearby
    atoms, and each resulting subsystem is diagonalized on its own. Subsystem size stops growing
    with the molecule, so the diagonalization cost becomes linear in the number of atoms rather
    than cubic. The subsystems share electrons through a single chemical potential, so charge
    still flows between them.

    Parameters
    ----------
    core_size : int
        Target atoms per core region. Smaller cores mean more, smaller diagonalizations, but the
        buffer around each one is then a larger fraction of the work.
    buffer_radius : float
        In **Bohr**. The method's one physical parameter: the distance beyond which the density
        matrix is taken to vanish. Increasing it drives the answer towards the full SCF, though
        not monotonically, and a buffer covering the whole molecule reproduces it exactly.
        Increase it until the property you care about stops moving.
    smearing_ev : float
        Fermi–Dirac width kT, eV, for the common chemical potential. Zero selects sharp aufbau
        filling. A small non-zero value is the default and is not merely defensive: each level
        enters the electron count weighted by the fraction of it that lives on the core, and
        those fractions are not integers, so with sharp filling the frontier would have to be
        resolved by sort order — a discontinuous function of geometry.
    gap_warn_ev : float
        A ``small_gap_warning`` is returned when the smallest subsystem gap falls below this.
        Divide-and-conquer assumes the density matrix decays with distance, which is a property
        of gapped systems; in a metal it does not, and neither the accuracy nor the linear
        scaling survives.
    forces : bool
        Whether to compute the gradient as well.
    optimize : bool
        Relax the geometry first, with divide-and-conquer supplying every energy and gradient,
        and report the result at the relaxed geometry. ``positions_angstrom`` then holds where it
        ended and ``opt_converged``/``opt_iterations``/``max_force_ev_per_bohr`` describe the
        relaxation. A flag rather than a separate ``dc_optimize`` function — unlike the periodic
        pair, where the relaxation takes cell and pressure arguments a single point has no use
        for and returns a stress a single point does not have.
    opt_max_iter, opt_gtol : int, float
        Relaxation step limit (default 200), and convergence on the largest gradient component in
        eV/Bohr (default 1e-3). Only with ``optimize``.
    multipole_cutoff : float or None
        Separation in **Bohr**, at least 12, beyond which a pair interacts only through its atomic
        monopoles, without dipoles, exchange or resonance. ``None`` (default) keeps every pair exact,
        which is what every validated number in this crate was produced against; setting it is an
        explicit accuracy-for-speed trade. Molecules only.
    realspace_cutoff, exchange_cutoff : float or None
        In **Bohr**, 40 and 20 by default. Only with a cell.

    Returns
    -------
    dict with keys:
        ``energy_ev``, ``energy_hartree``, ``free_energy_ev``, ``heat_of_formation_kcal``;
        ``electronic_ev``, ``core_ev``, ``positions_angstrom``;
        ``forces_ev_per_angstrom`` (when ``forces``), and under a cell the stress as in
        :func:`pbc_point`; ``charges`` (Mulliken, e);
        ``fermi_energy_ev``, ``fermi_energies_ev`` (one per spin channel), ``entropy_ev``;
        ``homo_lumo_gap_ev``, ``small_gap_warning`` and ``charged_cell_warning`` (str or None);
        ``subsystems``, ``largest_subsystem_aos``, ``diagonalization_work`` (``Σ n_α³``),
        ``coulomb_work``, ``exchange_work``, ``retained_density_blocks``,
        ``diis_pattern_elements`` and ``dense_triangle_elements`` (the DIIS history's memory, and
        what it would have been dense — linear against quadratic), ``iterations``,
        ``residual`` (of the density), ``unrestricted``, ``method``;
        with ``optimize``: ``opt_converged``, ``opt_iterations``, ``opt_termination`` (str),
        ``max_force_ev_per_bohr``.

    Notes
    -----
    **What is linear and what is not.** The diagonalization, the two-centre exchange and the DIIS
    history are linear in the number of atoms; the two-centre **Coulomb** sum is not, and stays
    quadratic. NDDO's two-centre integrals decay as ``1/R``, so they cannot be dropped by distance
    without changing the answer — ``multipole_cutoff`` keeps their monopole part, which lowers the prefactor without touching the exponent. The counters above
    are returned so this can be checked rather than believed. See ``docs/divide-conquer.md``.

    The gradient is the Hellmann–Feynman gradient at the divide-and-conquer density. That is the
    exact derivative for a variational density; the divide-and-conquer density is not
    variational, so it is exact only in the limit of a buffer covering the system. The residual
    shrinks with ``buffer_radius`` alongside the energy error.

    **Periodic cells.** Pass ``cell`` (3×3, Å) and ``pbc`` together to run under periodic boundary
    conditions: the subsystem buffers are then built from the image-aware pair list, so an atom's
    buffer can wrap through the cell boundary. ``exchange_cutoff`` matters there and not for a
    molecule — at Γ the two-centre exchange integral decays only as ``1/R`` while the density
    matrix does not decay at all, so the image sum needs the taper. ``tests/dc_periodic.rs``
    checks convergence to the full periodic SCF as ``buffer_radius`` grows.
    """
    n, p = _as_lists(numbers, positions)
    if (cell is None) != (pbc is None):
        raise ValueError(
            "cell and pbc must be given together: a lattice without a periodicity flag, or the "
            "reverse, is ambiguous"
        )
    if cell is not None:
        cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.divide_conquer(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        core_size=core_size,
        buffer_radius=buffer_radius,
        smearing_ev=smearing_ev,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        mixing=mixing,
        gap_warn_ev=gap_warn_ev,
        forces=forces,
        multipole_cutoff=multipole_cutoff,
        electric_field=_field(electric_field),
        cell=cell,
        pbc=pbc,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        optimize=optimize,
        opt_max_iter=opt_max_iter,
        opt_gtol=opt_gtol,
        **settings,
    )


def phonons(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    supercell=None,
    q_points=None,
    charge: float = 0.0,
    multiplicity: int = 1,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-10,
    p_tol: float = 1e-09,
    max_scf: int = 500,
    enforce_acoustic_sum_rule: bool = True,
    eigenvectors: bool = False,
    **settings,
) -> dict:
    """Phonon frequencies of a periodic system, via supercell force constants.

    The Γ-point Hessian gives ``Σ_T Φ(0,T)`` — the force constants *summed* over lattice
    translations — which is what ``q = 0`` needs and useless anywhere else, since
    ``D(q) = Σ_T Φ(0,T) e^{iq·T}`` needs them resolved. So ``Φ(T)`` is read off the Γ Hessian of
    a supercell, where the force constant between an atom in the home cell and one in cell ``T``
    is simply a matrix element.

    Parameters
    ----------
    supercell : tuple of three int
        How many primitive cells along each axis; ``None`` is 2 along each periodic axis and 1
        along the others, where nothing else is accepted. **This is the convergence knob**, and it
        controls two things at once: how far ``Φ(T)`` is resolved before truncation, and — since
        Γ on an ``n``-fold supercell is the primitive cell at ``n`` k-points — the k-sampling of
        the electronic structure underneath. Increase it until the frequencies you care about
        stop moving. Cost grows as the supercell's atom count cubed.
    q_points : list of three-component fractional coordinates, or None
        Where to evaluate. ``None`` gives Γ. The returned ``commensurate_q`` lists the points
        this supercell represents **exactly**; anywhere else is an interpolation of a truncated
        ``Φ(T)``.
    enforce_acoustic_sum_rule : bool
        Force the three acoustic modes to exactly zero at Γ by correcting the on-site block.
        This is a correction, not a refinement — it moves the truncation error into the on-site
        term rather than removing it. ``acoustic_sum_rule_error_before`` is the honest measure of
        how much was wrong.
    eigenvectors : bool
        Also return the mode vectors. Off by default because they are ``n_q · (3N)²`` complex
        numbers — a band structure over a few hundred q is a large array, and most callers only
        want the frequencies.

    Returns
    -------
    dict with keys:
        ``q_points`` — the fractional coordinates evaluated;
        ``frequencies_cm`` — one list of ``3·nat`` frequencies per q point, ascending, cm⁻¹;
        negative values denote imaginary modes (the structure is not a minimum along them);
        ``commensurate_q`` — the q this supercell is exact at;
        ``acoustic_sum_rule_error_before``, ``acoustic_sum_rule_error`` — eV/Bohr²;
        ``transpose_asymmetry_before``, ``transpose_asymmetry`` — eV/Bohr², the other sum rule:
        ``Φ(T)`` against the transpose of ``Φ(−T)``;
        ``reference_stable`` — ``False``, with a ``RuntimeWarning``, when the supercell has an
        electronic state below the one in which every primitive cell is alike: the force constants
        are those of the symmetric state, a saddle point. Compare a larger supercell;
        ``supercell``, ``charged_cell_warning`` (str or None), ``method``.

    With ``eigenvectors=True``, four more keys, each ``[n_q][3N][3N]`` real nested lists — the
    real and imaginary halves of two *different* conventions:

    ``polarization_re`` / ``polarization_im``
        the eigenvectors ``e(q)`` of the mass-weighted dynamical matrix, orthonormal. This is
        what anything that sums over modes wants — mode occupations, Debye–Waller factors,
        infrared and Raman intensities.
    ``displacements_re`` / ``displacements_im``
        ``e_a / √m_a``, what the atoms actually do, and what to add to a geometry to follow a
        mode. Deliberately *not* renormalized, so the relative amplitude between a heavy and a
        light atom is right; scale it yourself.

    **Columns are modes** in both, matching ``frequencies_cm``: mode ``k`` at q index ``iq`` is
    ``[iq][:][k]``, and its three components per atom run x, y, z. Complex because the pattern
    carries a Bloch phase from cell to cell. At a ``q`` equal to its own negative (Γ and the zone
    boundary points) there is none, and the vectors are real; elsewhere the largest component of
    each is made real and positive. To recombine::

        e = np.asarray(r["polarization_re"]) + 1j * np.asarray(r["polarization_im"])

    Notes
    -----
    **This function carries no LO–TO splitting.** The non-analytic correction
    ``D_NA ∝ (q·Z*_a)(q·Z*_b)/(q·ε_∞·q)`` cannot come from a truncated real-space ``Φ(T)``, so
    longitudinal and transverse optical branches come out degenerate as ``q → 0``, and in a polar
    crystal they are not. Acoustic branches and non-polar systems are unaffected.

    It is available: :func:`lo_to_frequencies` adds the term from :func:`born_charges` and
    :func:`dielectric`. See ``docs/pbc.md``.
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    if supercell is None:
        supercell = tuple(2 if periodic else 1 for periodic in pbc)
    result = _rust.phonons(
        n,
        p,
        cell,
        pbc,
        supercell=_counts(supercell, "supercell"),
        q_points=None if q_points is None else _q_points(q_points),
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        enforce_acoustic_sum_rule=enforce_acoustic_sum_rule,
        eigenvectors=eigenvectors,
        **settings,
    )
    return _warn_if_saddle(result)


def optimize(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    **settings,
) -> dict:
    """L-BFGS geometry optimization on the analytic gradient.

    Coordinates in **Ångström**; see :func:`single_point` for the keyword arguments.

    Returns
    -------
    dict with keys:
        ``positions_angstrom`` (list[[float, float, float]]) — optimized geometry, Å;
        ``energy_hartree`` (float), ``heat_of_formation_kcal`` (float) — at the optimized geometry;
        ``converged`` (bool), ``iterations`` (int), ``termination`` (str) — whether every criterion
        was met, after how many steps, and otherwise why it stopped. The steps may be changed
        with ``max_iter`` (200) and the criterion with ``gtol`` (largest gradient component,
        eV/Bohr);
        ``max_gradient_ev_per_bohr`` (float), ``scf_iterations`` (int), and the rest of what
        :func:`single_point` returns, at the optimized geometry.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.optimize(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        **settings,
    )


def orbitals(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    **settings,
) -> dict:
    """Orbital energies, coefficients and occupations — the wavefunction as numbers.

    Coordinates in **Ångström**; see :func:`single_point` for the keyword arguments.

    Returns
    -------
    dict with keys:
        ``energies_hartree``, ``energies_ev`` (list[float]) — orbital energies, ascending;
        ``coefficients`` (list[list[float]]) — rows are atomic orbitals, **columns are molecular
        orbitals**, matching ``energies``;
        ``n_occupied`` (int), ``homo_ev``, ``lumo_ev`` (float or None);
        ``ao_labels`` (list[(int, str)]) — the atom index and shell label (``"s"``, ``"px"``,
        ``"py"``, ``"pz"``) of each row, so a coefficient can be identified without rebuilding
        the basis;
        ``unrestricted`` (bool), ``stable`` (see :func:`single_point`), and for an unrestricted run ``beta_energies_hartree``,
        ``beta_energies_ev``, ``beta_coefficients``, ``beta_n_occupied``, ``homo_beta_ev``,
        ``lumo_beta_ev``.

    Notes
    -----
    NDDO **assumes** an orthonormal AO basis, so these coefficients live in an implicitly
    orthogonalized basis rather than in the raw Slater functions. See :func:`molden`.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.orbitals(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        **settings,
    )


def molden(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    basis: str = "gto",
    primitives: int | None = None,
    deorthogonalize: bool = True,
    **settings,
) -> str:
    """The wavefunction as a **Molden**-format string.

    Coordinates in **Ångström**; see :func:`single_point` for the keyword arguments. Write the
    returned text to a file and open it in a viewer::

        text = am1_rs.native.molden(numbers, positions)
        with open("water.molden", "w", encoding="utf-8") as fh:
            fh.write(text)

    The explicit ``encoding`` is not decoration: ``open`` defaults to the locale's codec, which
    is ``cp932`` on a Japanese Windows and ASCII under a ``C`` locale, so a file written without
    it is not portable between machines.

    Parameters
    ----------
    basis : {"gto", "sto"}
        Which basis section to write. ``"gto"`` (the default) writes a fitted Gaussian expansion
        of the Slater shells; ``"sto"`` writes the Slater functions themselves.
    primitives : int
        Gaussians per shell for ``basis="gto"`` (1–10, default 6).
    deorthogonalize : bool
        Write ``S^{-1/2} C`` rather than the raw NDDO coefficients. Default ``True``.

    Notes
    -----
    The AM1 valence basis is genuinely Slater-type, so ``[STO]`` describes it exactly. It is
    nevertheless **not** the default, because almost no viewer reads that section — Jmol, VMD,
    Avogadro and Multiwfn all implement ``[GTO]`` and skip ``[STO]``, and a file whose basis
    section is skipped draws orbitals from nothing. The default is a least-squares Gaussian
    expansion fitted at run time, whose overlap with the Slater function it replaces is written
    into the file's header (better than 0.99999 for every shell in the parameter sets).

    NDDO **assumes** an orthonormal AO basis — its working equations have no overlap matrix — so
    its coefficients are in an implicitly orthogonalized (Löwdin) basis while the functions the
    file lists are the raw, non-orthogonal ones. The two are reconciled: ``deorthogonalize`` transforms the coefficients by ``S^{-1/2}`` so they
    belong to the basis the file declares. Pass ``deorthogonalize=False`` for the 0.2.2
    behaviour, which is what most other NDDO codes emit.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.molden(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        basis=basis,
        primitives=primitives,
        deorthogonalize=deorthogonalize,
        **settings,
    )


def pbc_optimize(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    kpts=(1, 1, 1),
    charge: float = 0.0,
    multiplicity: int = 1,
    unrestricted: bool = False,
    method: str = 'am1',
    smearing_ev: float = 0.0,
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-08,
    p_tol: float = 1e-07,
    max_scf: int = 300,
    relax_cell: bool = False,
    pressure: float = 0.0,
    max_iter: int = 200,
    gtol: float = 0.001,
    stress_tol: float | None = None,
    electric_field=None,
    **settings,
) -> dict:
    """**L-BFGS geometry optimization under periodic boundary conditions.**

    The periodic counterpart of :func:`optimize`. Relaxes the atoms against the k-point forces
    and, with ``relax_cell``, the lattice against the analytic stress. Coordinates and cell
    vectors in **Ångström**, energies in eV, forces in eV/Å.

    ``pressure`` is a target in eV per Bohr^d (``d`` = number of periodic directions): the
    enthalpy ``E + PΩ`` is what gets minimized. It needs ``relax_cell``.

    Returns
    -------
    dict with keys:
        ``positions_angstrom`` (list[[float, float, float]]) and ``cell_angstrom`` (three lattice
        vectors) — the relaxed structure. **Both** are needed with ``relax_cell``: the positions
        alone do not describe it;
        ``pbc`` (list[bool]), ``energy_ev``, ``energy_hartree``, ``free_energy_ev``,
        ``electronic_ev``, ``core_ev`` (float);
        ``forces_ev_per_angstrom`` (list[[float, float, float]]), ``stress_voigt`` (6 floats),
        ``pressure``, ``max_force_ev_per_bohr`` (float);
        ``charges`` (list[float]), ``fermi_energy_ev``, ``entropy_ev`` (float);
        ``converged`` (bool), ``iterations`` (optimizer steps), ``scf_iterations``,
        ``k_points`` (int), ``unrestricted`` (bool), ``max_image_overlap`` (float),
        ``charged_cell_warning`` (str or None), ``method`` (str).

    Notes
    -----
    A strain component is a variable only when both its axes are periodic, so a slab's vacuum
    direction and a chain's two transverse directions are frozen by construction rather than by
    an option. Convergence is on the physical quantities — the largest Cartesian force against
    ``gtol`` and, with ``relax_cell``, the largest free component of ``σ + P I`` against
    ``stress_tol`` (default 1e-5 eV/Bohr^d; only with ``relax_cell``).
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.pbc_optimize(
        n,
        p,
        cell,
        pbc,
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        multiplicity=multiplicity,
        unrestricted=unrestricted,
        method=method,
        smearing_ev=smearing_ev,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        relax_cell=relax_cell,
        pressure=pressure,
        max_iter=max_iter,
        gtol=gtol,
        stress_tol=stress_tol,
        electric_field=_field(electric_field),
        **settings,
    )


def ir_spectrum(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    cphf_max_iter: int | None = None,
    cphf_tol: float | None = None,
    **settings,
) -> dict:
    """Infrared spectrum: the atomic polar tensor and the mode-resolved intensities.

    **Expensive** — this solves the CPHF equations, i.e. it costs an analytic Hessian. It is a
    separate call rather than part of a single point for exactly that reason. Evaluate at a
    **stationary point**: the intensities are defined against harmonic normal modes.

    Returns
    -------
    dict with keys:
        ``dipole_derivatives`` (list[list[float]]) — the raw **atomic polar tensor**
        ``∂μ_α/∂R_{a,β}``, 3 rows by 3N columns, in units of ``e``. Column ``3a + β`` is atom
        ``a``, axis ``β``. This is the molecular counterpart of the Born effective charges;
        ``frequencies_cm`` (list[float]) — harmonic frequencies, cm⁻¹, ascending;
        ``intensities_km_per_mol`` (list[float]) — one per mode;
        ``mode_dipole_derivatives`` (list[list[float]]) — the dense per-mode tensor
        ``∂μ_α/∂Q_k``, 3 by the number of modes, in D·Å⁻¹·amu^(−1/2). The intensity discards the transition
        dipole's *direction*; this keeps it, which is what a polarized measurement sees;
        ``modes`` (list[list[float]]) — mass-weighted normal modes, columns are modes;
        ``rigid_body_count`` (int) — how many translations and rotations were projected out before
        the diagonalization: 6, 5 for a linear molecule, 3 for an atom, and fewer rotations in an
        electric field. The lists above hold the vibrations only, ``3N − rigid_body_count``;
        ``rigid_body_frequencies_cm`` (list[float]) — the curvature along each removed direction,
        which is zero at a stationary point and nowhere else;
        ``translation_rotation_overlap`` (list[float]) — what is left of the rigid-body motions in
        each mode: zero;
        ``all_frequencies_cm``, ``all_eigenvalues`` (list[float]) — the spectrum without the
        projection, ``3N`` long;
        ``vibrational_modes`` (list[int]) — indices whose overlap is below 0.5.

    Notes
    -----
    The tensor satisfies ``Σ_a ∂μ_α/∂R_{a,β} = q δ_αβ`` — translating the molecule moves its net
    charge and nothing else. ``tests/ir.rs`` asserts that, and checks the tensor two further
    independent ways.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.ir_spectrum(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        cphf_max_iter=cphf_max_iter,
        cphf_tol=cphf_tol,
        **settings,
    )


def vibrations(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    hessian: bool = True,
    frequencies: bool = True,
    ir: bool = True,
    orbital_response: bool = False,
    response_density: bool = False,
    cphf_max_iter: int | None = None,
    cphf_tol: float | None = None,
    **settings,
) -> dict:
    """The whole vibrational group from **one** SCF and one CPHF solve.

    :func:`hessian`, :func:`frequencies`, :func:`ir_spectrum`, :func:`dipole_derivatives` and
    :func:`orbital_response` each run the full analytic-Hessian solve and then keep a different
    contraction of it. Asking for several — an infrared spectrum *and* the Hessian it came from,
    which is the ordinary case — used to cost one CPHF per question. They are all contractions of
    the same response, so this returns them together for the price of one.

    Each section is opt-in, because two of them are large: ``orbital_response`` is
    ``O(ndof · n_occ · n_vir)`` and ``response_density`` is ``O(ndof · nao²)``, the biggest array
    in the calculation.

    Parameters
    ----------
    hessian, frequencies, ir, orbital_response, response_density : bool
        Which sections to return. ``ir`` implies ``frequencies``: the spectrum carries the normal
        modes, so asking for both costs one vibrational analysis, not two.

    Returns
    -------
    dict
        The union of the keys the individual functions return, restricted to the sections asked
        for: ``hessian_hartree_per_bohr2`` / ``hessian_ev_per_angstrom2`` /
        ``hessian_ev_per_bohr2``; ``frequencies_cm`` / ``eigenvalues`` / ``modes`` /
        ``cartesian_displacements`` / ``translation_rotation_overlap``; ``dipole_derivatives`` /
        ``intensities_km_per_mol`` / ``mode_dipole_derivatives`` / ``vibrational_modes``;
        ``u_ov`` / ``g_ov`` / ``n_occupied`` / ``n_virtual`` (and the ``beta_*`` counterparts for
        an unrestricted run); ``response_density``. Always ``ndof``, ``method`` and
        ``cphf_iterations``.

    Notes
    -----
    The values are the same ones the individual functions return — the same solve, contracted the
    same ways — so this is a cost change and not a numerical one.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.vibrations(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        hessian=hessian,
        frequencies=frequencies,
        ir=ir,
        orbital_response=orbital_response,
        response_density=response_density,
        cphf_max_iter=cphf_max_iter,
        cphf_tol=cphf_tol,
        **settings,
    )


def dipole_derivatives(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    cphf_max_iter: int | None = None,
    cphf_tol: float | None = None,
    **settings,
) -> dict:
    """The atomic polar tensor ``∂μ_α/∂R_{a,β}`` alone, in units of ``e``.

    Same cost as :func:`ir_spectrum` — it is where most of that cost goes. Use this when the
    normal modes are not wanted.

    cphf_max_iter, cphf_tol : int / float, optional
        Iteration limit and residual threshold of the coupled-perturbed solve; ``None`` keeps the
        defaults (100, 1e-9). It cannot be converged past the density it differentiates.

    Returns
    -------
    dict with keys ``dipole_derivatives`` (3 × 3N) and ``ndof``.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.dipole_derivatives(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        cphf_max_iter=cphf_max_iter,
        cphf_tol=cphf_tol,
        **settings,
    )


def orbital_response(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    response_density: bool = False,
    cphf_max_iter: int | None = None,
    cphf_tol: float | None = None,
    **settings,
) -> dict:
    """First-order orbital response ``U^j_{ai}`` — the CPHF coefficients.

    **Expensive**, and a by-product of the analytic Hessian: the ``U`` returned is the one the
    Hessian already solves for, so nothing is recomputed — but the Hessian does have to run. The
    Hessian itself comes back in the result, so asking for both costs one calculation.

    Parameters
    ----------
    response_density : bool
        Also return the ``3N`` AO-basis first-order densities ``∂P/∂R_j``. Off by default: that
        is the largest array in the calculation, and it is built on demand from ``U``.

    cphf_max_iter, cphf_tol : int / float, optional
        Iteration limit and residual threshold of the coupled-perturbed solve; ``None`` keeps the
        defaults (100, 1e-9). It cannot be converged past the density it differentiates.

    Returns
    -------
    dict with keys:
        ``u_ov`` (list of ``n_virtual × n_occupied`` blocks, one per Cartesian degree of freedom);
        ``g_ov`` — the skeleton derivative Fock in the same blocks;
        ``n_occupied``, ``n_virtual``, ``ndof`` (int);
        ``cphf_iterations`` (list[int]) — what each solve actually did;
        ``hessian_ev_per_bohr2`` (list[list[float]]);
        ``response_density`` when asked for; and the ``beta_*`` equivalents for an unrestricted
        run.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.orbital_response(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        response_density=response_density,
        cphf_max_iter=cphf_max_iter,
        cphf_tol=cphf_tol,
        **settings,
    )


def hessian(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    cphf_max_iter: int | None = None,
    cphf_tol: float | None = None,
    **settings,
) -> dict:
    """AM1 analytic (CPHF) Cartesian Hessian at the given geometry.

    The Hessian is the matrix of second derivatives ∂²E/∂R_i∂R_j. It is meaningful at any
    geometry; evaluate at a **stationary point** (optimize first) for a physical force-constant
    matrix. Coordinates in **Ångström**; see :func:`single_point` for ``charge``/``multiplicity``/``reference``.

    cphf_max_iter, cphf_tol : int / float, optional
        Iteration limit and residual threshold of the coupled-perturbed solve; ``None`` keeps the
        defaults (100, 1e-9). It cannot be converged past the density it differentiates.

    Returns
    -------
    dict with keys:
        ``hessian_hartree_per_bohr2`` (list[list[float]]) — the ``3N × 3N`` Hessian in **atomic
        units** (Hartree/Bohr²), the native surface's convention;
        ``hessian_ev_per_angstrom2`` (list[list[float]]) — the same matrix in eV/Å²;
        ``ndof`` (int) — number of Cartesian degrees of freedom (``3N``).

    Row/column index ``3*i + k`` is atom ``i``, axis ``k`` (0=x, 1=y, 2=z), in input atom order.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.hessian(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        cphf_max_iter=cphf_max_iter,
        cphf_tol=cphf_tol,
        **settings,
    )


def am1_bcc(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    **settings,
) -> dict:
    """AM1-BCC partial charges for AMBER (Jakalian *et al.* 2000/2002).

    Runs the AM1 SCF for Mulliken charges, perceives the molecular graph, assigns the
    antechamber BCC atom types, and applies the exact ``BCCPARM.DAT`` bond charge corrections.
    Coordinates in **Ångström**.

    The method is fixed to AM1 by the parameterization itself: the BCC increments were fitted
    to AM1 Mulliken charges, so applying them to an RM1 density would not be AM1-BCC.

    Returns
    -------
    dict with keys:
        ``charges`` (list[float]) — AM1-BCC net atomic charges, e (Σ = ``charge``);
        ``mulliken`` (list[float]) — the underlying AM1 Mulliken charges before corrections;
        ``atom_types`` (list[str]) — antechamber BCC atom-type codes (``"11"`` … ``"91"``;
        ``"0"`` means no type was assignable);
        ``mol2`` (str) — the molecule with these charges as a mol2 file;
        ``warnings`` (list[str]) — anything the perception or the parameter lookup could not do
        confidently. **Check this.** An empty list means the molecule was fully covered by the
        typing rules; a non-empty one means some bond was left at its raw AM1 Mulliken charge,
        which is a difference of tenths of an electron rather than a rounding.
    """
    n, p = _as_lists(numbers, positions)
    return _rust.am1_bcc(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        **settings,
    )


def frequencies(
    numbers: Sequence[int],
    positions,
    charge: float = 0.0,
    multiplicity: int = 1,
    reference: str = "auto",
    method: str = 'am1',
    electric_field=None,
    cphf_max_iter: int | None = None,
    cphf_tol: float | None = None,
    **settings,
) -> dict:
    """Harmonic vibrational frequencies from the analytic (CPHF) Hessian.

    Evaluate at a **stationary point** (optimize first) for physically meaningful modes.
    Coordinates in **Ångström**; see :func:`single_point` for ``charge``/``multiplicity``/``reference``.

    cphf_max_iter, cphf_tol : int / float, optional
        Iteration limit and residual threshold of the coupled-perturbed solve; ``None`` keeps the
        defaults (100, 1e-9). It cannot be converged past the density it differentiates.

    Returns
    -------
    dict with keys:
        ``frequencies_cm`` (list[float]) — harmonic frequencies in cm⁻¹, ascending; negative
        values denote imaginary modes (saddle point or non-stationary geometry);
        ``eigenvalues`` (list[float]) — mass-weighted Hessian eigenvalues, eV/(Å²·amu);
        ``modes`` (list[list[float]]) — mass-weighted eigenvectors, **columns** are modes and are
        orthonormal;
        ``cartesian_displacements`` (list[list[float]]) — ``M^(−1/2)`` times those, deliberately
        not renormalized;
        ``rigid_body_count`` (int) — how many translations and rotations were projected out before
        the diagonalization: 6, 5 for a linear molecule, 3 for an atom, and fewer rotations in an
        electric field. The lists above hold the vibrations only, ``3N − rigid_body_count``;
        ``rigid_body_frequencies_cm`` (list[float]) — the curvature along each removed direction,
        which is zero at a stationary point and nowhere else;
        ``translation_rotation_overlap`` (list[float]) — what is left of the rigid-body motions in
        each mode: zero;
        ``all_frequencies_cm``, ``all_eigenvalues`` (list[float]) — the spectrum without the
        projection, ``3N`` long."""
    n, p = _as_lists(numbers, positions)
    return _rust.frequencies(
        n,
        p,
        charge=charge,
        multiplicity=multiplicity,
        reference=reference,
        method=method,
        electric_field=_field(electric_field),
        cphf_max_iter=cphf_max_iter,
        cphf_tol=cphf_tol,
        **settings,
    )


def pbc_hessian(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    kpts=(2, 2, 2),
    charge: float = 0.0,
    multiplicity: int = 1,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-11,
    p_tol: float = 1e-10,
    max_scf: int = 500,
    allow_fractional_occupations: bool = False,
    **settings,
) -> dict:
    """Analytic force constants at ``q = 0`` with **k-point sampling** — the periodic Hessian.

    Unlike the Γ-only path this does not lean on the exchange taper: sampling ``k`` makes the
    real-space density matrix decay on its own, so the second derivatives are the ones the
    Hamiltonian implies rather than the ones the taper leaves behind. See ``docs/pbc.md``.

    allow_fractional_occupations : bool
        Run on a ground state with fractionally occupied levels instead of raising. The response
        equations have no term for a change of occupation, so the answer is then missing one.

    Returns
    -------
    dict with ``hessian_hartree_per_bohr2``, ``hessian_ev_per_angstrom2``, ``ndof`` and
    ``charged_cell_warning`` (str or None).
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.pbc_hessian(
        n,
        p,
        cell,
        pbc,
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        allow_fractional_occupations=allow_fractional_occupations,
        **settings,
    )


def born_charges(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    kpts=(2, 2, 2),
    charge: float = 0.0,
    multiplicity: int = 1,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-11,
    p_tol: float = 1e-10,
    max_scf: int = 500,
    allow_fractional_occupations: bool = False,
    **settings,
) -> dict:
    """Born effective charges ``Z*_{a,αβ}``, in units of ``e``.

    ``Z*`` is how much dipole appears when an atom moves — the crystal's counterpart of
    :func:`dipole_derivatives`. It is well defined under periodic boundary conditions even though
    the absolute dipole is not, because charge is conserved and the origin dependence cancels
    term by term.

    allow_fractional_occupations : bool
        Run on a ground state with fractionally occupied levels instead of raising. The response
        equations have no term for a change of occupation, so the answer is then missing one.

    Returns
    -------
    dict with keys:
        ``born_charges`` (list of 3×3 tensors, one per atom);
        ``acoustic_sum_rule_error`` (3×3) — ``Σ_a Z*_a``, which must vanish: translating the
        crystal produces no dipole. Reported rather than left to be recomputed;
        ``charged_cell_warning`` (str or None).
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.born_charges(
        n,
        p,
        cell,
        pbc,
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        allow_fractional_occupations=allow_fractional_occupations,
        **settings,
    )


def polarizability(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    kpts=(2, 2, 2),
    charge: float = 0.0,
    multiplicity: int = 1,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-11,
    p_tol: float = 1e-10,
    max_scf: int = 500,
    allow_fractional_occupations: bool = False,
    **settings,
) -> dict:
    """Clamped-ion polarizability ``alpha`` (Bohr^3), in **any** periodic dimensionality.

    The same ``alpha`` :func:`dielectric` returns, without the ``eps_inf`` conversion -- which is
    why this one works for a chain and a slab and that one does not: ``eps_inf = 1 + 4*pi*alpha/V``
    needs ``V`` to be a volume.

    allow_fractional_occupations : bool
        Run on a ground state with fractionally occupied levels instead of raising. The response
        equations have no term for a change of occupation, so the answer is then missing one.

    Returns
    -------
    dict with ``polarizability_bohr3`` (3x3), ``measure`` (the cell's volume, area or length),
    ``n_periodic`` and ``charged_cell_warning`` (str or None). Divide by ``measure`` yourself, and mind what the result is: dimensionless in
    3D, a **length** for a slab, an **area** for a chain. Turning a slab's into a dielectric
    constant needs a thickness, which is a choice about the material and not something a supercell
    fixes.
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.polarizability(
        n,
        p,
        cell,
        pbc,
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        allow_fractional_occupations=allow_fractional_occupations,
        **settings,
    )


def dielectric_function(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    q,
    chain_radius=None,
    kpts=(2, 2, 2),
    charge: float = 0.0,
    multiplicity: int = 1,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-11,
    p_tol: float = 1e-10,
    max_scf: int = 500,
    allow_fractional_occupations: bool = False,
    **settings,
) -> float:
    """Macroscopic longitudinal dielectric function ``eps(q)``, in any dimensionality.

    ``q`` is a Cartesian wavevector in **inverse Bohr** and must lie in the periodic subspace.

    Three dimensions gives a constant -- the familiar ``eps_infinity``, which ``dielectric``
    returns directly. A slab and a chain do **not**: ``eps(q) -> 1`` at long wavelength, because a
    sheet or a wire does not screen a field whose wavelength exceeds its own extent. That is the
    same fact as a slab having no LO-TO splitting at Gamma, and it is why
    ``eps = 1 + 4*pi*alpha/Omega`` cannot be evaluated there rather than a gap in this code.

    Parameters
    ----------
    chain_radius : float, optional
        Transverse radius in **Bohr**, required for a chain and ignored otherwise. The 1D Coulomb
        kernel is ``2 K0(|q| rho)``, a logarithm at small ``q``, and has no value without one.
        There is no natural choice, so it is required rather than guessed.
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.dielectric_function(
        n,
        p,
        cell,
        pbc,
        q=_three(q, "q"),
        chain_radius=chain_radius,
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        allow_fractional_occupations=allow_fractional_occupations,
        **settings,
    )


def polarization(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    kpts=(2, 2, 2),
    strings: int = 8,
    charge: float = 0.0,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-11,
    p_tol: float = 1e-10,
    max_scf: int = 500,
    **settings,
) -> dict:
    """Berry-phase polarization (King-Smith--Vanderbilt), ``e/Bohr²``.

    **Three-dimensional, restricted cells only.** ``strings`` is the number of k points per
    Berry-phase string, resampled independently of ``kpts``: the two transverse directions use
    ``kpts``, the string's own direction uses ``strings``.

    Returns
    -------
    dict with ``polarization``, ``electronic``, ``ionic`` (each a 3-vector), ``phase_turns``
    (three Berry phases in turns), ``quantum`` (the three ``e a_α/Ω`` vectors),
    ``string_length`` and ``charged_cell_warning`` (str or None: with a net charge the value depends
    on the choice of origin).

    Notes
    -----
    Defined **modulo the quantum**: only differences between two states on a common branch are
    physical, and :func:`polarization_difference` takes them.

    It holds the charges at their atoms and the on-site ``s``--``p`` moments, and its derivatives
    are the Born charges of :func:`born_charges`. The cell has to be an insulator. See
    ``docs/pbc.md``.
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.polarization(
        n,
        p,
        cell,
        pbc,
        kpts=_counts(kpts, "kpts"),
        strings=strings,
        charge=charge,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        **settings,
    )


def finite_field(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    field,
    kpts=(4, 4, 4),
    charge: float = 0.0,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-11,
    p_tol: float = 1e-10,
    max_scf: int = 500,
    max_outer: int = 60,
    outer_tol: float = 1e-08,
    outer_mixing: float = 0.5,
    **settings,
) -> dict:
    """A finite electric field **along** a periodic direction, by the Berry-phase enthalpy.

    ``field`` is in **atomic units** (Hartree per e·Bohr), like every other field in this module.

    ``F·R`` is unbounded along a periodic direction, so this minimizes the electric enthalpy
    ``E - Ω E·P`` with ``P`` the Berry phase instead. The field term couples neighbouring k points,
    so the k points are solved together and an outer loop refreshes the operator.

    For a field **orthogonal** to every lattice vector -- normal to a slab, transverse to a chain
    -- use ``pbc_point(..., electric_field=...)``: that is an ordinary ``F·R`` calculation and
    needs none of this.

    Three-dimensional, restricted, no smearing, and at least three k points along any direction the
    field has a component in.

    Returns
    -------
    dict with ``energy_ev``, ``enthalpy_ev`` (the quantity minimized), ``polarization``,
    ``electronic``, ``ionic``, ``phase_turns``, ``charges``, ``outer_iterations``,
    ``scf_iterations``, ``converged`` and ``charged_cell_warning``.
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.finite_field(
        n,
        p,
        cell,
        pbc,
        field=_three(field, "field"),
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        max_outer=max_outer,
        outer_tol=outer_tol,
        outer_mixing=outer_mixing,
        **settings,
    )


def dielectric(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    kpts=(2, 2, 2),
    charge: float = 0.0,
    multiplicity: int = 1,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-11,
    p_tol: float = 1e-10,
    max_scf: int = 500,
    allow_fractional_occupations: bool = False,
    **settings,
) -> dict:
    """Clamped-ion polarizability ``α`` (Bohr³) and electronic dielectric tensor ``ε_∞``.

    **Three-dimensional cells only.** ``ε_∞ = 1 + 4πα/Ω`` needs ``Ω`` to be a volume; a chain has
    only a length and a slab only an area, and those are refused rather than silently divided by.
    Since 0.2.2 :func:`dielectric_with_extent` handles those, once the caller says how thick the
    material is — and it carries the depolarization factor the low-dimensional case needs.

    allow_fractional_occupations : bool
        Run on a ground state with fractionally occupied levels instead of raising. The response
        equations have no term for a change of occupation, so the answer is then missing one.

    Returns
    -------
    dict with ``polarizability_bohr3`` and ``epsilon_infinity``, each a 3×3, and
    ``charged_cell_warning`` (str or None).

    Notes
    -----
    This is the clamped-ion response to a uniform field: the derivative of the Berry-phase
    polarization with the atoms held in place. The position operator is the derivative with respect
    to ``k``, plus the dipole of each atom. It does not depend on the origin of the cell.
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.dielectric(
        n,
        p,
        cell,
        pbc,
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        allow_fractional_occupations=allow_fractional_occupations,
        **settings,
    )


def dielectric_with_extent(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    slab_thickness=None,
    wire_cross_section=None,
    kpts=(2, 2, 2),
    charge: float = 0.0,
    multiplicity: int = 1,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-11,
    p_tol: float = 1e-10,
    max_scf: int = 500,
    allow_fractional_occupations: bool = False,
    **settings,
) -> dict:
    """``eps_infinity`` for a **slab or a chain**, given the extent you assign the material.

    Parameters
    ----------
    slab_thickness : float, optional
        Bohr, for a cell periodic in two directions. The assigned volume per cell is ``A * d``.
    wire_cross_section : float, optional
        Bohr², for a cell periodic in one. The assigned volume per cell is ``L * S``, and the
        section is taken to be **circular** — which is what fixes the transverse depolarization
        factor at ``1/2``.

    Exactly one is required and neither has a default. A supercell says where the atoms are, not
    where the material stops, and every choice here changes ``eps``.

    Notes
    -----
    The conversion is not a division. ``alpha`` is the response to the **external** field — the
    depolarizing field the induced charges make is already inside it — so::

        eps = 1 + 4*pi*chi / (1 - 4*pi*N*chi),    chi = alpha / (measure * extent)

    with ``N`` the depolarization factor of the assumed body: 0 in a slab's plane and along a
    wire's axis, 1 along a slab normal, 1/2 transverse to a wire. In three dimensions tin-foil
    boundary conditions remove the macroscopic depolarizing field, ``N`` is 0 everywhere, and this
    reduces to :func:`dielectric`'s ``1 + 4*pi*alpha/Omega``.

    allow_fractional_occupations : bool
        Run on a ground state with fractionally occupied levels instead of raising. The response
        equations have no term for a change of occupation, so the answer is then missing one.

    Returns
    -------
    dict
        ``polarizability_bohr3`` and ``epsilon_infinity`` (3×3 each), the ``extent``, ``measure``,
        ``n_periodic`` and ``axis`` that produced it, and the two combinations that do **not**
        depend on the choice: ``sheet_susceptibility`` = ``(eps_par - 1) * extent`` and
        ``inverse_sheet_response`` = ``(1 - 1/eps_perp) * extent``. For a slab
        ``rytova_keldysh_length`` is half the first, which is the layer's intrinsic screening
        length. ``axis_mixing`` reports how much of ``alpha`` couples the distinguished axis to its
        complement — the part the split drops, zero whenever that axis is principal.
        ``charged_cell_warning`` (str or None).

        Those two are **scalars**, and ``alpha_par`` in them is the *mean* over the
        two-dimensional half — the plane for a slab, the transverse pair for a wire. The identities
        hold per direction against the returned tensor and coincide with these scalars only when
        the response is isotropic there, which a real slab's rarely is. Take the tensor when the
        direction matters and these when quoting one number.
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.dielectric_with_extent(
        n,
        p,
        cell,
        pbc,
        slab_thickness=slab_thickness,
        wire_cross_section=wire_cross_section,
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        allow_fractional_occupations=allow_fractional_occupations,
        **settings,
    )


def dfpt(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    q_points,
    kpts=(2, 2, 2),
    charge: float = 0.0,
    multiplicity: int = 1,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-11,
    p_tol: float = 1e-10,
    max_scf: int = 500,
    long_range: str = "auto",
    cpscf_tol: float = 1e-08,
    cpscf_max_iter: int = 200,
    cpscf_mixing: float = 0.7,
    smearing_ev: float = 0.0,
    allow_fractional_occupations: bool = False,
    **settings,
) -> dict:
    """Phonons at **arbitrary** ``q`` by density-functional perturbation theory.

    No supercell. The response is solved on the primitive cell directly, with the perturbation
    coupling ``k`` to ``k + q`` — so a phonon at any ``q`` costs a primitive cell rather than a
    supercell large enough to represent that ``q``.

    Parameters
    ----------
    q_points : array-like, shape (M, 3)
        **Fractional** coordinates of the primitive reciprocal lattice. A component along a
        non-periodic axis is an error: no lattice translation carries that phase.
    kpts : tuple of three int
        Brillouin-zone sampling for both the response **and** the ground state it is built on.
        The two are deliberately the same set: the coupled-perturbed equations assume the
        zeroth-order state satisfies the SCF condition, so a response sampled more finely than
        its own density would be the response of a different functional.
    long_range : str
        ``"auto"`` (default) and ``"require"`` include the long-range monopole term, for a crystal,
        a slab and a chain alike; ``"off"`` leaves it out, for comparison.
    cpscf_tol, cpscf_max_iter, cpscf_mixing : float / int / float
        The coupled-perturbed self-consistent solve, by DIIS; ``cpscf_mixing`` is the step taken
        where that has nothing to extrapolate from. If a dense polar cell does not get to
        ``cpscf_tol`` in ``cpscf_max_iter`` iterations, loosen the one or raise the other.

    allow_fractional_occupations : bool
        Run on a ground state with fractionally occupied levels instead of raising. The response
        equations have no term for a change of occupation, so the answer is then missing one.

    Returns
    -------
    dict with ``q_points``, ``frequencies_cm`` (one list of ``3·nat`` values per q),
    ``charged_cell_warning`` (str or None) and ``method``.

    Notes
    -----
    On a 3D cell this is the **full** ``D(q)``, long-range monopole channel included, so its
    ``q → 0`` limit is direction dependent — which is the physics. Do **not** also apply
    :func:`lo_to_frequencies`, whose job is to give that same physics to the *supercell* route
    (:func:`phonons`), where a truncated ``Φ(T)`` structurally cannot carry it. Use one or the
    other. See ``docs/pbc.md``.
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    return _rust.dfpt(
        n,
        p,
        cell,
        pbc,
        q_points=_q_points(q_points),
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        long_range=long_range,
        cpscf_tol=cpscf_tol,
        cpscf_max_iter=cpscf_max_iter,
        cpscf_mixing=cpscf_mixing,
        smearing_ev=smearing_ev,
        allow_fractional_occupations=allow_fractional_occupations,
        **settings,
    )


def lo_to_frequencies(
    numbers: Sequence[int],
    positions,
    cell,
    pbc,
    supercell=(2, 2, 2),
    direction=(1.0, 0.0, 0.0),
    q_points=None,
    kpts=(2, 2, 2),
    charge: float = 0.0,
    multiplicity: int = 1,
    method: str = 'am1',
    realspace_cutoff: float = 40.0,
    exchange_cutoff: float = 20.0,
    e_tol: float = 1e-11,
    p_tol: float = 1e-10,
    max_scf: int = 500,
    enforce_acoustic_sum_rule: bool = True,
    eigenvectors: bool = False,
    allow_fractional_occupations: bool = False,
    **settings,
) -> dict:
    """Supercell phonons with the **LO–TO splitting** restored, from ``Z*`` and ``ε_∞``.

    **Three-dimensional cells only**: the non-analytic term ``4π(q·Z*)²/(Ω q·ε_∞·q)`` is the 3D
    form and ``Ω`` has to be a volume. A chain or a slab is an error, not a number in the wrong
    units.

    :func:`phonons` alone gives the transverse branches at ``Γ`` and misses the longitudinal
    shift, because a truncated real-space ``Φ(T)`` cannot carry the dipole–dipole tail. This adds
    that piece analytically.

    Parameters
    ----------
    direction : tuple of three float
        The unit vector along which the ``q → 0`` limit is taken. It is required because the
        limit *is* direction dependent — that is what LO–TO splitting means.

    allow_fractional_occupations : bool
        Run on a ground state with fractionally occupied levels instead of raising. The response
        equations have no term for a change of occupation, so the answer is then missing one.

    eigenvectors : bool
        Also return the mode vectors, as :func:`phonons` does, of the matrix with the splitting.

    Returns
    -------
    dict with ``frequencies_cm`` (split), ``frequencies_cm_no_lo_to`` (what :func:`phonons`
    gives), ``reference_stable`` (as there), ``born_charges``, ``dielectric``, ``direction``,
    ``supercell``, ``charged_cell_warning`` (str or None) and ``method``, so the
    size of the shift is visible rather than asserted.

    Notes
    -----
    Do **not** combine this with :func:`dfpt`, which already carries the long-range monopole
    channel inside ``D(q)``; applying both counts it twice.
    """
    n, p = _as_lists(numbers, positions)
    cell, pbc = _cell_and_pbc(cell, pbc)
    result = _rust.lo_to_frequencies(
        n,
        p,
        cell,
        pbc,
        supercell=_counts(supercell, "supercell"),
        direction=tuple(_three(direction, "direction")),
        q_points=None if q_points is None else _q_points(q_points),
        kpts=_counts(kpts, "kpts"),
        charge=charge,
        multiplicity=multiplicity,
        method=method,
        realspace_cutoff=realspace_cutoff,
        exchange_cutoff=exchange_cutoff,
        e_tol=e_tol,
        p_tol=p_tol,
        max_scf=max_scf,
        enforce_acoustic_sum_rule=enforce_acoustic_sum_rule,
        eigenvectors=eigenvectors,
        allow_fractional_occupations=allow_fractional_occupations,
        **settings,
    )
    return _warn_if_saddle(result)
