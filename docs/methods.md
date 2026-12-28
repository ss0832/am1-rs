# Methods: AM1 and RM1

Both methods share the same NDDO functional form, so they share the same code path entirely —
only the parameters differ. Select with `method="am1"` (default) or `method="rm1"` on the
Python functions, or `Am1Parameters::for_method(NddoMethod::Rm1)` in Rust.

```python
import am1_rs
from am1_rs.ase import AM1

am1_rs.single_point(numbers, positions, method="rm1")
atoms.calc = AM1(method="rm1")
```

```rust
let params = Am1Parameters::for_method(NddoMethod::Rm1)?;
```

The method travels **with the parameter set**, not in the options struct. That is deliberate:
every downstream branch — the core–core correction terms, element coverage, the method name in
error messages — follows from one argument, and there is no way to pair RM1 parameters with an
AM1 code path. The one exception is AM1-BCC, whose corrections were fitted to AM1 charges: it takes no
`method` in Python and refuses RM1 elsewhere.

---

## Element coverage

| | Elements |
|---|---|
| **AM1** | H, Be, B, C, N, O, F, Al, Si, P, S, Cl, Zn, Ge, As, Se, Br, Sb, Te, I, Hg (21) |
| **RM1** | H, C, N, O, P, S, F, Cl, Br, I (10) |

Asking for an element the chosen method does not parameterize is an error naming both the
element and the method, rather than a silent fallback.

The `zeta_d` column in the parameter CSVs is read but unused: this implementation has no `d`
orbitals, and the column is retained so the files stay comparable with published tables.

---

## The functional form

Both methods are NDDO with the Dewar–Sabelli–Klopman multipole expansion for the two-centre
two-electron integrals, connected by the Klopman–Ohno kernel

```
γ = 1 / √(R² + (ρ_a + ρ_b)²)
```

and both add the same Gaussian core–core correction on top of the MNDO core repulsion:

```
E_core(A,B) = Z_A Z_B γ_AB (1 + f_A + f_B)  +  (Z_A Z_B / R) Σ_i K_i exp(−L_i (R − M_i)²)
```

with the MNDO N–H and O–H special cases using `R·e^{−αR}` in place of `e^{−αR}` in `f`. AM1
gives carbon four Gaussians and nitrogen three; RM1 refits all of them.

Because the form is identical, everything built on it — analytic gradients, CPHF Hessians,
periodic boundary conditions with k-points, analytic stress, divide-and-conquer — works
unchanged for both.

---

## RM1

Rocha, Freire, Simas & Stewart, *J. Comput. Chem.* **27**, 1101 (2006).

RM1 ("Recife Model 1") is a reparameterization of AM1 against a larger and more carefully
curated reference set, targeting heats of formation, dipole moments, ionization potentials and
geometries for the ten main-group elements most common in organic and biological chemistry.

The bundled parameters are extracted from MOPAC's RM1 parameter block; see
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) §3 for the provenance, the licence and
the exact commit, and `tools/extract_rm1_parameters.py` for the extraction.

RM1 and AM1 differ modestly per parameter but meaningfully in aggregate — carbon's `U_ss`, for
instance, differs by 0.30 eV — and give clearly different energies. `tests/rm1.rs` checks the
parameter set against published values and the resulting properties against MOPAC.

---

## SAM1

**Not implemented.** SAM1 (Dewar, Jie & Yu, *Tetrahedron* **49**, 5003 (1993)) replaces the multipole
expansion with two-centre integrals computed from an STO-3G Gaussian basis and then scaled. It is a
different engine rather than a reparameterization, and does not fit the code path AM1 and RM1 share.

---

## Agreement with MOPAC

MOPAC 23.2.6 is the reference. The physical constants are the ones it uses by default (CODATA 2018).
`tests/mopac_points.rs` runs the comparison on every test run, against numbers that
`tools/mopac_reference.py` produced with a MOPAC executable; none of them comes from this crate.

**What agrees.** Two sets of single points, in AM1 and RM1. The first is in the test suite: every pair
of the supported elements, a hydride of each, and the G2 molecules as given, distorted, ionized and in
triplet states. The second was run once for this release: the same pairs with charges −1, 0 and +1 as
singlets, doublets and triplets, the G2 molecules in the same states, and 34 larger molecules.

| | test suite | second set |
|---|---|---|
| single points | 1239 | 2445 |
| heat of formation within 0.002 kcal/mol of MOPAC's | 1111 | 1851 |
| this crate in a **lower** SCF state than MOPAC | 128 | 594 |
| this crate in a **higher** SCF state | 0 | 0 |

Half of the second set are radicals and triplets of two atoms, where MOPAC's iteration often stops at
an excited state.

Where both programs are in the same state the charges agree to 3 × 10⁻⁴ e and the gradient to
0.015 kcal/mol/Å. For 58 closed-shell molecules started away from the minimum, the optimized heat of
formation agrees to 0.002 kcal/mol and every harmonic frequency to 1.5 cm⁻¹.

**What does not, and why.**

- **Lower states.** A radical, a triplet or a small-gap molecule has several self-consistent
  solutions. MOPAC reports the one its iteration reaches; this crate looks for lower ones. The energy
  is variational within the model, so the lower state is the better answer to the same question, but
  it is a different number.
- **Higher states.** The search is not exhaustive; see [theory.md](theory.md) for how often it misses.
  Closed shells with a wide gap are not searched at all, and `stable` is true for a state that is a
  minimum, not the lowest one. For a lone beryllium atom that keeps 2s² (76.96 kcal/mol, as in MOPAC),
  although AM1 has a 2p² singlet 34 kcal/mol lower. Known to come out above MOPAC because of this:
  B₂²⁺ at 2.108 Å (5.3 kcal/mol), C₂⁴⁺ (34) and CB³⁺ (40), and a triangle of beryllium atoms (0.15).
  Of 2525 further molecules and ions, most of them random clusters of elements that nobody would
  combine, five came out above MOPAC: NBeSeC (17), PSbGeTe (6.9), SCBeN (6.1), SeGeAsZn⁻ (1.9) and
  ONISe³⁺ (0.8).
- **Dipoles of ions.** The dipole of an ion is about its center of mass, and MOPAC has slightly other
  atomic masses for Zn, Ge, Se and Sb (this crate: the IUPAC values 65.38, 72.63, 78.971 and 121.76).
  That is less than 0.01 D.
- **Peptides.** MOPAC adds a molecular-mechanics correction to the C–N torsion of an amide unless
  the keyword `NOMM` is given. It is an addition to AM1, and this crate does not have it: acetamide
  differs by 0.3 to 0.6 kcal/mol, and agrees with `NOMM`.
- **Electric field.** The two programs give `FIELD` opposite signs: this crate's `(x, y, z)`, whose
  energy is `−μ·F`, is MOPAC's `FIELD=(-x,-y,-z)`, in V/Å there and in atomic units here.
- **Periodic systems.** MOPAC treats a solid as a Γ-point cluster with its own cutoffs, so there is
  nothing to compare a k-point calculation with number by number. The periodic code is held to the
  same MOPAC values through molecules alone in a long cell, and beyond that to finite differences,
  sum rules, supercell identities, Madelung constants and independence of every numerical parameter.

---

## What is proven, and what is only tested

Almost everything in this crate is floating-point arithmetic and is tested. Some of the integer
bookkeeping that it rests on is proven: [Kani](https://model-checking.github.io/kani/) turns the code
into a formula over every input in the range given here and shows that no assertion, index, overflow
check or `unwrap` in it can fail. The harnesses are in `src/proofs.rs`. They were run with Kani 0.69.0:

```bash
cargo kani -Z unstable-options --ignore-global-asm
```

| Statement | For |
|---|---|
| The table that packs an orbital pair is the formula it stands for | the 16 pairs of an s and p shell |
| Two orbital pairs share a place exactly if they are the same pair, inside `n(n+1)/2` places | indices below 4096 |
| Of `(i, j, T)` and `(j, i, −T)` the neighbour list keeps exactly one, and never an atom with itself | all indices and translations but `i32::MIN` |
| A number of k points or images is exact or refused, never wrapped around | exact for extents below 2¹⁰, no panic for any |
| A mesh of k points holds the negative of each of its points, and no point twice | up to 24 points along an axis |
| Atoms of a supercell have places of their own | up to 128 atoms and 128 cells |
| A packed symmetric or antisymmetric matrix comes back equal | 2 × 2 and 3 × 3, any numbers but NaN |
| Every atom has a bond-order valence to start from, the first one free or the cheapest | every element, up to 255 neighbours |
| The occupation reported as furthest from whole is the one that is | up to 4 bands of two electrons |

Nothing about the chemistry, about convergence or about rounding is proven.
