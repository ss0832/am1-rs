# Scope / feature matrix

The canonical capability list for `am1-rs`. Where a capability is partial, the partial part is named.
Numbers are measured by the tests in `tests/`.

## Methods and elements

| | Status |
|---|---|
| **AM1** (Dewar *et al.* 1985) | ✅ 21 elements: H, Be, B, C, N, O, F, Al, Si, P, S, Cl, Zn, Ge, As, Se, Br, Sb, Te, I, Hg |
| **RM1** (Rocha *et al.* 2006) | ✅ 10 elements: H, C, N, O, F, P, S, Cl, Br, I; the same code path |
| **SAM1** | ⛔ a different integral engine, not a reparameterization |

The reference implementation is MOPAC 23.2.6. What agrees with it and what does not is in
[methods.md](methods.md#agreement-with-mopac).

## Molecules

| Capability | Status |
|---|---|
| RHF and UHF SCF, A-DIIS → CDIIS, direct minimization when that stalls | ✅ |
| Ground-state search: stability analysis, descent, several starts for open shells and small gaps | ✅ a search, not a proof; `stable` in the result says what it found |
| Mulliken charges, dipole, orbital energies and coefficients of both spins | ✅ |
| Analytic gradient, RHF and UHF, all elements | ✅ within 10⁻⁷ eV/Bohr of a finite difference |
| Analytic Hessian (CPHF), RHF and UHF, all elements | ✅ |
| Harmonic frequencies with translations and rotations projected out | ✅ linear molecules, single atoms and a molecule in a field each lose what they should |
| L-BFGS optimization | ✅ reports why it stopped |
| Uniform electric field: energy, gradient, Hessian | ✅ |
| Infrared intensities, atomic polar tensor, first-order orbital response | ✅ |
| Molden output, Gaussian (default) or Slater functions | ✅ |
| AM1-BCC charges and mol2 export | ✅ see [below](#am1-bcc) |

## Periodic systems

One, two or three periodic directions. See [pbc.md](pbc.md) for the conventions and the limitations.

| Capability | Status |
|---|---|
| Energy, analytic forces and stress at Γ or on a k mesh, RHF and UHF | ✅ |
| Exchange limited to half the repeat of the sampled density; a mesh too coarse for the bonds is refused | ✅ |
| Fermi–Dirac smearing, entropy, extrapolation to zero temperature | ✅ |
| Ewald summation of the monopole channel in 1D, 2D and 3D, with the `R⁻³` part of the kernel | ✅ higher multipoles are summed to `realspace_cutoff` |
| Net charge per cell | ✅ in 3D; in 1D and 2D the absolute energy depends on a convention this code has not chosen, and a warning says so |
| Relaxation of atoms and cell, at a target pressure | ✅ |
| Force constants at `q = 0` with k sampling, RHF and UHF | ✅ |
| Phonons at any `q` from supercells (closed shell), and from DFPT (RHF and UHF) | ✅ with eigenvectors; DFPT includes the long-range term in every dimensionality |
| Born charges, polarizability | ✅ in every dimensionality |
| `ε_∞` | ✅ in 3D; `ε(q)` in every dimensionality; `ε_∞` of a slab or wire of a **given** extent |
| LO–TO splitting | ✅ in 3D; there is none at Γ below three dimensions |
| Berry-phase polarization, finite field along a periodic direction | ✅ 3D, closed shell |
| Uniform field orthogonal to every lattice vector | ✅ |
| Response of a metal, or of any ground state with fractional occupations | ⛔ refused: the equations have no term for it |

Infrared spectra, Molden files, orbitals and AM1-BCC charges are molecular only, and refuse a cell.

## Divide-and-conquer

See [divide-conquer.md](divide-conquer.md), and its first section before quoting a scaling figure.

| Capability | Status |
|---|---|
| Energy and gradient, RHF and UHF, charged systems | ✅ converge to the full SCF with the buffer radius, not always monotonically |
| Periodic systems at Γ, with analytic stress | ✅ exact once the buffer reaches half the cell |
| Geometry optimization | ✅ atoms only, not the cell |
| Diagonalization, exchange and DIIS memory | ✅ linear in the number of atoms |
| Coulomb | `O(N²)`; `multipole_cutoff` lowers the prefactor. `farfield::FarField::tree` is a Barnes–Hut evaluation for molecules, opt-in, with an energy that is not continuous where an atom crosses the acceptance angle |

## Interfaces

| | Status |
|---|---|
| Rust | ✅ [rust-api.md](rust-api.md) |
| Python | ✅ [python-api.md](python-api.md); interruptible with Ctrl-C, usable after `fork`, unknown keywords refused |
| ASE `Calculator` | ✅ every capability above, in ASE units |
| Command line | ✅ one implementation, run by both `am1_rs_cli` and `am1-rs`; an option that a mode would not use is refused |

Expensive properties (Hessians, spectra, phonons, responses) never run from an energy call. In the
ASE calculator they are `get_*()` methods, cached until the structure or a setting changes.

## AM1-BCC

The correction values are antechamber's `BCCPARM.DAT`, and the atom types come from interpreting its
`ATOMTYPE_BCC.DEF`, rules and order included. All nine bond types of the parameter file are used:

| bond type | what selects it |
|---|---|
| 1, 2, 3 | single, double, triple |
| 6 | N–O of a nitroso compound, a nitrone or an aromatic N-oxide |
| 7, 8 | an aromatic bond that is single or double in the Kekulé structure |
| 9 | carboxylate, nitro, phosphate, sulfonate; the bond of any O⁻ or S⁻ |
| 10 | an aromatic bond with no resolved single or double character |
| 11 | both ends the same atom type, where no other code is tabulated |

The perception underneath is written anew from the rules of antechamber's `bondtype`: the same
penalties for unusual valences (`APS.DAT`), the same idea of an aromatic ring (any ring of sp² atoms
without a double bond to the outside, planar or not), the same exceptions. It is checked against
**antechamber itself**: `tests/antechamber_reference.rs` compares the corrections of 383 molecules
and ions with those of AmberTools 26.0, atom by atom, to its three decimals.

Where the two differ:

- **Several equally good structures.** antechamber takes the first it finds, so its charges for an
  enolate, a guanidinium or a sulfonamide anion depend on the order of the atoms in the file. Here
  the corrections are averaged over all of them, those with the most aromatic rings if they differ
  in that and then those with the fewest bonds that have no correction, and the result does not depend
  on the order or on the bond lengths. (One exception, with a warning: a proton halfway between two
  atoms is given to one of them.)
- **N–O bonds of type 6.** antechamber gives a nitroso compound, a nitrone or a pyridine N-oxide type
  6 if the oxygen comes before the nitrogen in the file, and type 2 or 9 if not. Here it is always 6,
  which reproduces the HF/6-31G\* dipole moment that the corrections were made for (pyridine N-oxide
  4.58 against 4.61 D; with type 9 it is 2.93).
- **Structures antechamber gives up on** (a diazo compound, an oxonium or pyrylium ion, a carbocation,
  a radical) are typed as well as the table allows, with a warning.
- charges of atoms equivalent in the graph are **not** averaged, as `antechamber -c bcc` does;
- the corrections were fitted to AM1 charges, so RM1 is refused.

Anything the perception is not sure of, and any bond without a parameter, is in
`BccResult::warnings`. Read them.

## Units at the boundary

- Internally: eV and Bohr, with the CODATA 2018 constants that MOPAC uses.
- Rust: eV and Bohr; heats of formation in kcal/mol, dipoles in Debye.
- Python: Hartree and Bohr for molecular functions, with `*_ev` and `*_angstrom` conveniences;
  **eV and Å** for `pbc_point`, `pbc_optimize` and `divide_conquer`. Input coordinates are in Å.
- ASE `Calculator`: eV, Å, eV/Å³.
- Command line: Hartree and Bohr, as printed beside each number; input in Å.
