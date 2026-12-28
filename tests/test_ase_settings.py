# SPDX-License-Identifier: GPL-3.0-or-later
"""The ASE calculator's settings: each reaches every method it applies to, a change of any drops
the old results, and one that cannot be honoured is refused."""

import warnings

import numpy as np
import pytest

pytest.importorskip("ase")
from ase import Atoms  # noqa: E402
from ase.build import molecule  # noqa: E402
from ase.calculators.calculator import PropertyNotImplementedError  # noqa: E402
from ase.constraints import FixAtoms  # noqa: E402
from ase.filters import UnitCellFilter  # noqa: E402

from am1_rs import native  # noqa: E402
from am1_rs.ase import AM1  # noqa: E402

W3 = np.array([[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.24, 0.9279, 0.0]])
TIGHT = dict(e_tol=1e-11, p_tol=1e-10)


def water(**settings):
    atoms = Atoms("OH2", W3)
    atoms.calc = AM1(**settings)
    return atoms


def chain(**settings):
    atoms = Atoms("OH2", W3, cell=[3.2, 24, 24], pbc=[1, 0, 0])
    atoms.calc = AM1(**{"kpts": (3, 1, 1), **settings})
    return atoms


def sheet(**settings):
    atoms = Atoms("OH2", W3, cell=[3.4, 3.4, 24], pbc=[1, 1, 0])
    atoms.calc = AM1(**{"kpts": (3, 3, 1), **settings})
    return atoms


def hessian_from_forces(atoms, h=1e-3):
    """Central differences of the same calculator's forces."""
    columns = []
    for i in range(3 * len(atoms)):
        forces = []
        for sign in (1, -1):
            moved = atoms.copy()
            moved.calc = AM1(**atoms.calc.parameters)
            x = moved.get_positions()
            x.flat[i] += sign * h
            moved.set_positions(x)
            forces.append(moved.get_forces().ravel())
        columns.append((forces[1] - forces[0]) / (2 * h))
    return np.array(columns)


@pytest.mark.parametrize(
    "change",
    [
        dict(kpts=(4, 1, 1)),
        dict(exchange_cutoff=5.0),
        dict(smearing=2.0),
        dict(realspace_cutoff=25.0),
        dict(method="rm1"),
        dict(field=[0, 0, 0.5]),
    ],
)
def test_changing_a_setting_drops_the_old_results(change):
    # A response refuses the fractional occupations of a hot cell unless told otherwise.
    atoms = chain(allow_fractional_occupations=True)
    before = atoms.get_potential_energy(force_consistent=True), atoms.calc.get_polarizability()
    atoms.calc.set(**change)
    after = atoms.get_potential_energy(force_consistent=True), atoms.calc.get_polarizability()
    fresh = chain(allow_fractional_occupations=True, **change)
    assert after[0] == pytest.approx(
        fresh.get_potential_energy(force_consistent=True), abs=1e-7
    )
    assert after[1] == pytest.approx(fresh.calc.get_polarizability(), abs=1e-5)
    assert abs(after[0] - before[0]) > 1e-7


def test_the_lazy_results_notice_a_changed_setting():
    atoms = chain()
    three = atoms.calc.get_polarizability()
    atoms.calc.parameters["kpts"] = (5, 1, 1)  # not through set()
    assert not np.allclose(atoms.calc.get_polarizability(), three, atol=1e-6)


@pytest.mark.parametrize("settings", [dict(field=[0, 0, 1.0]), dict(smearing=0.4), {}])
def test_the_periodic_hessian_is_the_derivative_of_the_forces(settings):
    atoms = chain(**TIGHT, **settings)
    assert np.abs(atoms.calc.get_hessian() - hessian_from_forces(atoms)).max() < 2e-3


@pytest.mark.parametrize("charge", [0, 2])
@pytest.mark.parametrize("structure", [chain, sheet])
def test_the_phonons_are_those_of_the_hessian(structure, charge):
    """The supercell is solved by the molecular SCF and the cell on its k mesh by the periodic."""
    n = {"chain": (3, 1, 1), "sheet": (3, 3, 1)}[structure.__name__]
    atoms = structure(charge=charge, **TIGHT)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hessian = atoms.calc.get_hessian()
    except ValueError as reason:
        pytest.skip(f"no Hessian to compare with: {reason}")
    phonons = atoms.calc.get_phonons(supercell=n)["frequencies_cm"][0]
    weight = np.repeat(atoms.get_masses(), 3) ** -0.5
    eigenvalues = np.linalg.eigvalsh(hessian * np.outer(weight, weight))
    frequencies = np.sign(eigenvalues) * np.abs(eigenvalues) ** 0.5 * 521.4709
    # The acoustic modes, which the sum rule sets to zero in one of the two, are left out.
    far = np.abs(frequencies) > 100
    assert np.asarray(phonons)[far] == pytest.approx(frequencies[far], abs=6.0)


@pytest.mark.parametrize("structure", [chain, sheet])
def test_ase_filters_get_the_stress_they_expect(structure):
    """They multiply it by the volume of the cell, vacuum included."""
    settings = dict(exchange_cutoff=5.0, kpts=(5, 5, 1), **TIGHT)
    atoms = structure(**settings)
    virial = UnitCellFilter(atoms).get_forces()[-3:]
    h = 1e-4
    energies = []
    for sign in (1, -1):
        strained = structure(**settings)
        strained.set_cell(atoms.cell * [1 + sign * h, 1, 1], scale_atoms=True)
        energies.append(strained.get_potential_energy())
    slope = (energies[0] - energies[1]) / (2 * h)
    factor = UnitCellFilter(atoms).cell_factor
    assert virial[0, 0] * factor == pytest.approx(-slope, abs=1e-4)
    assert not virial[2].any()
    # And what does not depend on the vacuum.
    wider = atoms.copy()
    wider.cell[2, 2] = 40.0
    wider.calc = AM1(**settings)
    wider.get_stress(), atoms.get_stress()
    assert wider.calc.results["stress_per_measure"] == pytest.approx(
        atoms.calc.results["stress_per_measure"], abs=1e-6
    )


def test_what_a_method_cannot_honour_is_refused():
    with pytest.raises(TypeError, match="kpoints"):
        AM1(kpoints=(4, 4, 4))
    with pytest.raises(TypeError, match="smearing_ev"):
        water().calc.set(smearing_ev=0.3)
    with pytest.raises(TypeError, match="restart"):
        AM1(restart="nofile")
    with pytest.raises(ValueError, match="smearing"):
        water(smearing=0.1).get_potential_energy()
    with pytest.raises(ValueError, match="kpts"):
        chain(divide_conquer=True).get_potential_energy()
    with pytest.raises(PropertyNotImplementedError, match="full SCF"):
        water(divide_conquer=True).calc.get_hessian()
    with pytest.raises(ValueError, match="smearing"):
        chain(smearing=0.2).calc.get_phonons()
    with pytest.raises(ValueError, match="AM1-BCC"):
        water(method="rm1").calc.get_am1_bcc_charges()
    crystal = Atoms("OH2", W3, cell=[8, 8, 8], pbc=True)
    crystal.calc = AM1(kpts=2, multiplicity=3)
    with pytest.raises(ValueError, match="closed shells"):
        crystal.calc.get_polarization()
    with pytest.raises(ValueError, match="closed shells"):
        crystal.calc.get_finite_field([0, 0, 0.01])


@pytest.mark.parametrize(
    "bad",
    [
        dict(reference="ruhf"),
        dict(reference="rhf", multiplicity=3),
        dict(multiplicity=2.7),
        dict(multiplicity=0),
        dict(kpts=(2.9, 1, 1)),
        dict(kpts=(0, 0, 0)),
        dict(kpts=(2, 2)),
        dict(smearing=-0.1),
        dict(charge=float("nan")),
        dict(charge=-100),
        dict(field=[0, 1]),
        dict(max_scf=1),
        dict(realspace_cutoff=0.0),
    ],
)
def test_a_setting_that_means_nothing_is_refused(bad):
    with pytest.raises(ValueError):
        chain(**bad).get_potential_energy()


def test_the_scf_settings_reach_a_molecule_and_a_response():
    with pytest.raises(ValueError, match="after 2 iterations"):
        water(max_scf=2).get_potential_energy()
    with pytest.raises(ValueError, match="converge"):
        chain(max_scf=2).calc.get_hessian()
    with pytest.raises(ValueError, match="converge"):
        water(max_scf=2).calc.optimize()


def test_an_explicit_zero_smearing_is_zero(monkeypatch):
    seen = {}
    real = native.divide_conquer
    monkeypatch.setattr(native, "divide_conquer", lambda **k: seen.update(k) or real(**k))
    water(divide_conquer=True, smearing=0).get_potential_energy()
    assert seen["smearing_ev"] == 0
    seen.clear()
    water(divide_conquer=True).get_potential_energy()
    assert "smearing_ev" not in seen


def test_without_atoms_the_attached_structure_is_meant():
    atoms = water()
    atoms.get_potential_energy()
    atoms.positions[1] *= 1.1
    assert np.array_equal(atoms.calc.get_frequencies(), atoms.calc.get_frequencies(atoms))
    start = atoms.get_positions()
    atoms.calc.optimize()
    assert np.abs(atoms.get_positions() - start).max() > 0.01
    assert np.abs(atoms.get_forces()).max() < 5e-3


def test_optimize_says_what_it_cannot_do_and_did_not_do():
    atoms = water()
    atoms.set_constraint(FixAtoms([0]))
    with pytest.raises(ValueError, match="constraints"):
        atoms.calc.optimize()
    for structure in (water, chain):
        with pytest.warns(RuntimeWarning, match="did not converge"):
            structure().calc.optimize(max_iter=1)
    with pytest.raises(ValueError, match="periodic cell"):
        water().calc.optimize(relax_cell=True)


def test_optimize_relaxes_on_the_surface_of_the_calculator():
    """With divide-and-conquer it used to relax on the full one."""
    settings = dict(divide_conquer=True, core_size=1, buffer_radius=3.0)
    atoms = molecule("CH3OH")
    atoms.calc = AM1(**settings)
    before = np.abs(atoms.get_forces()).max()
    atoms.calc.optimize()
    assert np.abs(atoms.get_forces()).max() < min(0.5 * before, 0.2)
    periodic = chain(field=[0, 0, 0.5])
    periodic.calc.optimize()
    assert np.abs(periodic.get_forces()).max() < 5e-3


def test_isotopes_are_refused_rather_than_ignored():
    atoms = water()
    atoms.set_masses([15.999, 2.014, 2.014])
    for method in ("get_frequencies", "get_ir_spectrum"):
        with pytest.raises(NotImplementedError, match="masses"):
            getattr(atoms.calc, method)()
    # What does not depend on them still works, and the default masses are no isotopes.
    assert atoms.calc.get_hessian().shape == (9, 9)
    atoms.set_masses("defaults")
    assert len(atoms.calc.get_frequencies()) == 3


def test_magnetic_moments_that_are_not_used_are_mentioned():
    oxygen = molecule("O2")
    oxygen.calc = AM1()
    with pytest.warns(RuntimeWarning, match="magnetic moments"):
        singlet = oxygen.get_potential_energy()
    oxygen.info["multiplicity"] = 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert oxygen.get_potential_energy() < singlet - 0.5


def test_the_same_crystal_from_any_images():
    """Which image of an atom is listed used to change the energy, and a bond across the boundary
    of a cell longer than the cutoff was not there at all."""
    rng = np.random.default_rng(7)
    small = Atoms(
        "OH2OH2",
        np.vstack([W3 + [0.2, 0.1, 0.0], W3 + [0.3, 0.4, 3.1]]),
        cell=np.eye(3) * 6.0,
        pbc=True,
    )
    long = Atoms("OH2", W3 + [0.5, 3, 3], cell=[22, 24, 24], pbc=[1, 0, 0])
    for atoms in (small, long):
        atoms.calc = AM1()
        energy, forces = atoms.get_potential_energy(), atoms.get_forces()
        shift = rng.integers(-3, 4, size=(len(atoms), 3)) * atoms.pbc
        moved = atoms.copy()
        moved.positions += shift @ np.asarray(atoms.cell) + [-0.9, 0, 0]
        moved.calc = AM1()
        assert moved.get_potential_energy() == pytest.approx(energy, abs=1e-6)
        assert moved.get_forces() == pytest.approx(forces, abs=1e-5)
        moved.wrap()
        assert moved.get_potential_energy() == pytest.approx(energy, abs=1e-6)


@pytest.mark.parametrize("divide_conquer", [False, True])
def test_a_charged_cell_is_pointed_out(divide_conquer):
    settings = {"divide_conquer": True, "kpts": (1, 1, 1)} if divide_conquer else {}
    atoms = sheet(charge=1, multiplicity=2, **settings)
    with pytest.warns(RuntimeWarning, match="net charge"):
        atoms.get_potential_energy()


def test_initial_charges_that_are_not_used_are_pointed_out():
    atoms = water()
    atoms.set_initial_charges([0, 0, 1])
    with pytest.warns(RuntimeWarning, match="initial charges"):
        atoms.get_potential_energy()
    for charges, charge in (([0, 0, 1], 1), ([-0.4, 0.2, 0.2], 0)):
        atoms = water(charge=charge, multiplicity=1 + charge)
        atoms.set_initial_charges(charges)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            atoms.get_potential_energy()


@pytest.mark.parametrize(
    "ask",
    [
        lambda c: c.get_born_charges(),
        lambda c: c.get_polarizability(),
        lambda c: c.get_hessian(),
        lambda c: c.get_dfpt_frequencies([[0, 0, 0]]),
        lambda c: c.get_phonons(supercell=(2, 1, 1)),
    ],
)
def test_a_response_of_a_charged_cell_is_pointed_out(ask):
    atoms = chain(charge=2)
    with pytest.warns(RuntimeWarning, match="net charge"):
        ask(atoms.calc)


@pytest.mark.parametrize("structure, function", [(water, "single_point"), (chain, "pbc_point")])
def test_a_state_that_is_not_the_lowest_is_pointed_out(monkeypatch, structure, function):
    real = getattr(native, function)
    monkeypatch.setattr(native, function, lambda **k: real(**k) | {"stable": False})
    with pytest.warns(RuntimeWarning, match="not the electronic ground state"):
        structure().get_potential_energy()


def test_the_free_energy_belongs_to_the_forces():
    """`E - TS`, which is what an optimizer and a molecular dynamics run need."""
    atoms = Atoms("Be", cell=[2.1, 24, 24], pbc=[1, 0, 0])
    atoms.calc = AM1(kpts=(8, 1, 1), smearing=1.0)
    r = native.pbc_point(
        [4], [[0, 0, 0]], atoms.cell[:].tolist(), (True, False, False), kpts=(8, 1, 1),
        smearing_ev=1.0,
    )
    assert r["entropy_ev"] > 1e-3
    free = atoms.get_potential_energy(force_consistent=True)
    assert free == pytest.approx(r["energy_ev"] - r["entropy_ev"], abs=1e-9)

    two = Atoms("OH2OH2", np.vstack([W3, W3 + [2.9, 0, 0]]))
    two.calc = AM1(divide_conquer=True, smearing=3.0)
    energy = two.get_potential_energy()
    free = two.get_potential_energy(force_consistent=True)
    assert free < energy - 1e-4


def test_the_dielectric_function_takes_inverse_angstrom():
    bohr = 0.529177210903
    atoms = chain()
    cell = atoms.cell[:].tolist()
    settings = dict(kpts=(3, 1, 1))
    given = atoms.calc.get_dielectric_function([0.3, 0, 0], chain_radius=1.5)
    r = native.dielectric_function(
        [8, 1, 1], W3.tolist(), cell, (True, False, False), q=[0.3 * bohr, 0, 0],
        chain_radius=1.5 / bohr, **settings,
    )
    assert given > 1.0 and given == pytest.approx(r, rel=1e-8)
