# am1-rs

A Rust-native implementation of the **AM1** (Austin Model 1) and **RM1** semiempirical NDDO
quantum-chemistry methods. It provides heats of formation, Mulliken and **AM1-BCC** partial
charges (for AMBER), analytic gradients and CPHF Hessians, L-BFGS geometry optimization,
**periodic boundary conditions** with k-points and analytic stress, and a **divide-and-conquer**
solver for large systems — with Rust, Python-native and ASE front ends.

AM1 is a genuine NDDO self-consistent-field method (Roothaan–Hall over a density matrix
with the Dewar–Sabelli–Klopman semiempirical two-electron integrals).

> **Feature-complete.** am1-rs is feature-complete as of 1.0.0. No further features will be added.

## Scope

| | |
|---|---|
| Methods | **AM1** (21 elements) and **RM1** (10 elements) |
| Molecules | RHF and UHF, ground-state search, analytic gradients and Hessians, frequencies, infrared spectra, optimization, electric fields, Molden output, **AM1-BCC** charges |
| Periodic systems | chains, slabs and crystals at Γ or on a k mesh; forces, stress, cell relaxation, phonons (supercell and DFPT), Born charges, `ε_∞`, LO–TO, Berry-phase polarization, finite fields |
| Large systems | divide-and-conquer SCF, gradient, stress and optimization, with a diagonalization linear in the number of atoms |
| Interfaces | Rust, Python, ASE `Calculator`, command line |

[`docs/scope.md`](docs/scope.md) is the full matrix, with what is partial or missing.

**Accuracy.** The reference is MOPAC 23.2.6. In the same SCF state, heats of formation agree to
0.002 kcal/mol; water at the geometry of `examples/water.xyz` is −59.226 kcal/mol in both. For
radicals, triplets and small gaps the two programs do not always end in the same state, and MOPAC's
molecular-mechanics correction for peptide bonds is not implemented.
[`docs/methods.md`](docs/methods.md#agreement-with-mopac) has the comparison, mismatches included.

## Build

```
cargo build --release            # library + CLI (am1_rs_cli)
cargo test                       # unit + validation tests
```

Linear algebra uses **[faer](https://faer-rs.github.io/)** (a pure-Rust symmetric
eigensolver and LU — no LAPACK/BLAS) and hot loops are parallelized with **rayon** (gradient
displacements, pair-integral construction, Hessian columns). `pyo3` is pulled in only for the
Python extension (`--features python`).

## Units

The semiempirical block is computed in **eV with distances in Bohr**, using the CODATA 2018 constants
that MOPAC uses. At the API boundary:

- The **Rust API** is eV and Bohr.
- The **Python API** takes positions in Å and returns **Hartree and Bohr** from the molecular
  functions, and **eV and Å** from `pbc_point`, `pbc_optimize` and `divide_conquer`.
- The **ASE `Calculator`** returns **eV / Å / eV Å⁻³** throughout.
- Heat of formation is additionally reported in **kcal/mol**.

## Parameters

The standard published AM1 parameter set (`U_ss … alpha` plus the AM1 core-core Gaussian
`K/L/M` triples) is embedded from `src/data/am1_parameters.csv`; isolated-atom energies and
experimental atomic heats of formation reproduce MOPAC's `calpar.f`/`block.f`. No external
parameter file is required.

**Provenance / attribution.** The AM1 parameter values are published scientific constants
(Dewar *et al.* 1985 + the element-extension papers, consolidated in MOPAC). The specific
machine-readable table, and the integral/overlap/Fock formulas that `am1-rs` was ported
from, come from the **PySEQM** reference implementation (LANL, **BSD-3-Clause**). Every
parameter's origin is documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), the
retained license at `third_party/pyseqm/LICENSE`, the CSV header, and the module doc-comments
that name the corresponding PySEQM source for each ported piece.

## CLI

`pip install am1-rs-python` puts the command line on `PATH` as **`am1-rs`** (`python -m am1_rs` works
too); `cargo build` makes the same program as `am1_rs_cli`.

```
am1-rs energy      examples/water.xyz              # ΔHf, charges, dipole, HOMO/LUMO
am1-rs gradient    examples/methane.xyz            # energy + gradient (Hartree/Bohr)
am1-rs optimize    examples/water.xyz --opt-output opt.xyz
am1-rs frequencies opt.xyz                         # 3N−6 vibrations (cm^-1)
am1-rs ir          opt.xyz                         # frequencies and intensities
am1-rs orbitals    opt.xyz --orbital-coefficients  # energies, occupations, MO matrix
am1-rs molden      opt.xyz --molden-output opt.molden
am1-rs charges     examples/ethanol.xyz --mol2-output ethanol.mol2   # AM1-BCC
am1-rs charges     examples/ethanol.xyz --mulliken                   # raw AM1 charges
```

`am1-rs --help` lists every option with the modes it belongs to. An option that the mode or the
structure would not use is refused, not ignored. The exit status is 0 when the
calculation finished, 1 when it failed or the SCF did not converge, and 2 when a geometry optimization
stopped short, with its last geometry written.

### Periodic boundary conditions on the command line

A cell comes from an extended-XYZ `Lattice="…"` comment line, or from `--cell` — 1, 3, 6 or 9
numbers (cube; `a b c`; `a b c α β γ`; or three lattice vectors). Which axes are periodic is set
by `--pbc x|y|z|xy|xyz|none`, or **one axis at a time** with `--pbc-x` / `--pbc-y` / `--pbc-z`,
which accumulate. `--no-pbc` drops the cell and runs the contents of it as a molecule. `--cell` replaces the
cell of the file together with its `pbc=`, and is periodic in all three directions unless told otherwise.

```
am1-rs energy      slab.xyz --cell 8.0 --pbc-x --pbc-y --kpts 4 4 1
am1-rs gradient    chain.xyz --kpts 1 1 8               # forces and stress
am1-rs optimize    chain.xyz --kpts 1 1 8 --relax-cell  # atoms and lattice
am1-rs frequencies chain.xyz --kpts 1 1 8             # phonons at q = 0
am1-rs phonons     chain.xyz --supercell 1 1 4 --qpath 0 0 0 0 0 0.5
```

`energy`, `gradient`, `optimize` and `frequencies` take the periodic path whenever a cell is
present; `charges`, `ir`, `orbitals` and `molden` are molecular only and refuse one. `--kpts` is the
SCF's Monkhorst–Pack mesh; `phonons` takes `--supercell` and then either `--qpoints` (a list) or
`--qpath` with `--qpath-points`, defaulting to the `q` the supercell represents exactly.
`--realspace-cutoff` and `--exchange-cutoff` are in Å, `--pressure` in Hartree/Bohr³ (or Bohr², Bohr
for a slab or chain), with `--relax-cell`.

### Large systems on the command line

`--dc` runs the linear-scaling divide-and-conquer SCF instead of the full one, on `energy`,
`gradient` and `optimize`. `--dc-core N` sets the target atoms per core region (12) and
`--dc-buffer R` the buffer radius in Ångström (5.82); either implies `--dc`.

```
am1-rs energy   cluster.xyz --dc --dc-buffer 7.0
am1-rs optimize cluster.xyz --dc --opt-output relaxed.xyz
```

The buffer radius is the accuracy knob: increase it until the property you care about stops moving.
See [`docs/divide-conquer.md`](docs/divide-conquer.md).

## Rust API

Energies are in eV and positions in Bohr; heats of formation in kcal/mol. `Am1Options` carries
`charge`, `multiplicity` (2S+1), `reference` (`Auto`/`Restricted`/`Unrestricted`), SCF tolerances and
limits. A charge or multiplicity given to the `Molecule` counts too; if both are given and disagree,
that is an error.

```rust
use am1_rs::{
    Molecule, Am1Parameters, Am1Calculator, Am1Options,
    closed_form_gradient, optimize, vibrational_analysis, am1_bcc_charges,
    OptOptions,
};

let params = Am1Parameters::standard()?;          // embedded AM1 parameter set
let mol = Molecule::from_xyz_file("examples/water.xyz", 0.0)?;   // charge = 0.0
let opts = Am1Options::default();                 // neutral singlet

// Single point: energy, Mulliken charges, dipole, HOMO/LUMO, ΔHf.
let r = Am1Calculator::with_options(params.clone(), opts.clone()).calculate(&mol)?;
println!("ΔHf = {:.3} kcal/mol   dipole = {:.3} D", r.heat_of_formation_kcal, r.dipole_magnitude);

// Analytic nuclear gradient (eV/Bohr in `.gradient`, forces = −gradient).
let g = closed_form_gradient(&mol, &params, &opts)?;
println!("|grad|max = {:.3e} eV/Bohr", g.max_gradient);

// L-BFGS geometry optimization.
let optd = optimize(&mol, &params, &opts, &OptOptions::default())?;
println!("relaxed ΔHf = {:.3} kcal/mol", optd.scf.heat_of_formation_kcal);

// Analytic Hessian → harmonic frequencies (evaluate at a minimum).
let vib = vibrational_analysis(&optd.molecule, &params, &opts, 1.0e-3)?;
println!("highest mode = {:.1} cm^-1", vib.frequencies_cm.last().copied().unwrap_or(0.0));

// AM1-BCC partial charges for AMBER.
let bcc = am1_bcc_charges(&mol, &params, &opts)?;
println!("BCC charges = {:?}", bcc.charges);
```

## Python / ASE

The distribution is `am1-rs-python` (import module `am1_rs`):

```bash
pip install am1-rs-python
```

Where no wheel matches, `pip` builds the crate from the sdist, which needs Rust 1.85 or newer. The
shipping profile (fat LTO, one codegen unit) takes about 2 GB of memory; on a smaller machine choose
thin LTO and more codegen units:

```bash
CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 pip install am1-rs-python
```

For development, build with maturin (`maturin develop --features python`).

**ASE calculator** (eV / Å convention; `multiplicity > 1` selects UHF):

```python
from am1_rs.ase import AM1
from ase.build import molecule

atoms = molecule("H2O")
atoms.calc = AM1(charge=0.0, multiplicity=1)   # ASE convention: eV, Å
print(atoms.get_potential_energy())            # eV
print(atoms.get_forces())                      # eV/Å
print(atoms.get_charges())                     # Mulliken, e
print(atoms.calc.get_hessian(atoms))           # analytic Hessian, eV/Å²
```

Charge, multiplicity and reference may be given at construction (e.g.
`AM1(reference="uhf")`) or per structure at calculation time via `atoms.info["charge"]` /
`atoms.info["multiplicity"]` / `atoms.info["reference"]` (`"auto"`/`"rhf"`/`"uhf"`).

**Native API** — atomic units (Hartree, Bohr); input coordinates in Å. Each call takes
`(numbers, positions, charge=0.0, multiplicity=1, reference="auto")` (`reference` = `"auto"` /
`"rhf"` / `"uhf"`) and returns a dict (keys documented in each function's docstring):

```python
import am1_rs

Z = [8, 1, 1]
xyz = [[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.24, 0.9278, 0.0]]

sp   = am1_rs.single_point(Z, xyz)          # energy_hartree, heat_of_formation_kcal, charges, dipole_debye, homo/lumo_ev…
grad = am1_rs.gradient(Z, xyz)              # gradient_hartree_per_bohr, gradient_ev_per_angstrom
opt  = am1_rs.optimize(Z, xyz)              # positions_angstrom, energy_hartree, converged, iterations
freq = am1_rs.frequencies(Z, opt["positions_angstrom"])   # frequencies_cm (evaluate at a minimum)
hess = am1_rs.hessian(Z, xyz)               # hessian_hartree_per_bohr2, hessian_ev_per_angstrom2, ndof
bcc  = am1_rs.am1_bcc(Z, xyz)               # charges (AM1-BCC), mulliken, atom_types
print(sp["heat_of_formation_kcal"], bcc["charges"])
```

### Periodic systems

Dimensionality follows `atoms.pbc`, exactly as in ASE — one calculator covers chains, slabs and
crystals. Read [`docs/pbc.md`](docs/pbc.md) before using this in anger.

```python
import numpy as np
from ase import Atoms
from am1_rs.ase import AM1

crystal = Atoms("OH2", positions=xyz, cell=np.eye(3) * 6.0, pbc=True)
crystal.calc = AM1(kpts=(2, 2, 2))
print(crystal.get_potential_energy())   # eV per cell
print(crystal.get_stress())             # Voigt, eV/Å³
```

`tests/test_ase_pbc_md.py` runs real NVE / NPT / NVT ensembles and is the best worked example.

### Large systems: divide-and-conquer

```python
atoms.calc = AM1(divide_conquer=True, core_size=12, buffer_radius=11.0)
```

Increase `buffer_radius` until the property you care about stops moving; a buffer covering the
whole molecule reproduces the full SCF exactly. See
[`docs/divide-conquer.md`](docs/divide-conquer.md).

## AM1-BCC charges for AMBER

`am1-rs charges` runs the AM1 SCF for Mulliken charges, perceives the molecular graph,
assigns antechamber **BCC atom types** (the numeric 11–91 scheme of `ATOMTYPE_BCC.DEF`), and
applies the additive bond charge corrections from the **exact antechamber `BCCPARM.DAT`** (405
parameters, embedded from AmberTools, GPL-3). The corrections are
those of antechamber itself for the 383 molecules and ions of the test suite, and warnings are printed
for anything the perception is not sure of; see
[`docs/scope.md`](docs/scope.md#am1-bcc). Net charge is preserved.

## Documentation

[**`docs/`**](docs/README.md) has an index that routes by question rather than by file. The
documents themselves:

- [`docs/python-api.md`](docs/python-api.md) — complete Python API (native functions + ASE calculator).
- [`docs/rust-api.md`](docs/rust-api.md) — complete Rust API (every public type and function, with examples).
- [`docs/scope.md`](docs/scope.md) — feature matrix, known gaps, units contract.
- [`docs/methods.md`](docs/methods.md) — AM1 vs RM1, element coverage, agreement with MOPAC.
- [`docs/pbc.md`](docs/pbc.md) — periodic boundary conditions: setup, conventions, **and the
  limitations, which matter**.
- [`docs/divide-conquer.md`](docs/divide-conquer.md) — the formulation, and a precise statement
  of what became linear.
- [`docs/theory.md`](docs/theory.md) — equations, CPHF, and references.


## References

- **AM1** — M. J. S. Dewar, E. G. Zoebisch, E. F. Healy, J. J. P. Stewart,
  *J. Am. Chem. Soc.* **107**, 3902 (1985).
- **MNDO integrals / core-core** — M. J. S. Dewar, W. Thiel,
  *J. Am. Chem. Soc.* **99**, 4899 (1977).
- **AM1-BCC** — A. Jakalian, B. L. Bush, D. B. Jack, C. I. Bayly,
  *J. Comput. Chem.* **21**, 132 (2000); A. Jakalian, D. B. Jack, C. I. Bayly,
  *J. Comput. Chem.* **23**, 1623 (2002).
- **ASE** — A. Hjorth Larsen *et al.*, "The Atomic Simulation Environment — a Python library
  for working with atoms," *J. Phys.: Condens. Matter* **29**, 273002 (2017).
- Reference integral/rotation formulas cross-checked against the PySEQM implementation
  (Zhou, Nebgen *et al.*), which reproduces MOPAC.

## License

```
Copyright (C) 2024-2026 ss0832

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with
this program. If not, see <https://www.gnu.org/licenses/>.
```

The full text is in [`LICENSE`](LICENSE), kept verbatim. Bundled third-party material — the
PySEQM-derived parameter tables (BSD-3-Clause), the antechamber `BCCPARM.DAT` and
`ATOMTYPE_BCC.DEF` (GPL-3), and the MOPAC-derived RM1 parameters and per-element reference tables
(Apache-2.0) — is documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), with the
retained licence and a per-work provenance note under `third_party/`.

The linked Rust crates are a separate and larger set — over a hundred of them end up statically
inside `am1_rs._native` and the CLI binary — and their notices are in
[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md), generated from the resolved dependency graph
by `tools/collect_dependency_licenses.py`.

Every one of those files ships inside the wheel, under `dist-info/licenses/`, and in the sdist and
the `.crate`: MIT requires its copyright and permission notice to accompany a copy and a statically
linked binary is one, BSD-3-Clause clause 2 says the same of a binary redistribution, and
Apache-2.0 §4(a)–(c) want the licence text, the retained attribution and the statement of changes.
`tests/attribution.rs` fails if the inputs that determine them drift.
