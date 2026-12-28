# Periodic boundary conditions

Energies, analytic forces and analytic stress for chains (1D), slabs (2D) and crystals (3D),
at Γ or on a Monkhorst–Pack k-point mesh, restricted or unrestricted.

The long-range **monopole** electrostatics is summed by Ewald summation, under the tin-foil
boundary condition; the higher multipole channels are still summed in real space to a cutoff.
**Read [Limitations](#limitations) before using this for production work** — that split is what
decides which numbers are converged and which are not.

---

## Setting up a cell

The dimensionality comes from which lattice directions are marked periodic — the same rule ASE
uses. A non-periodic direction still needs a lattice vector; make it long enough to separate the
images.

### ASE

```python
from ase import Atoms
from am1_rs.ase import AM1

# 3D crystal
crystal = Atoms("OH2", positions=..., cell=[[6, 0, 0], [0, 6, 0], [0, 0, 6]], pbc=True)
crystal.calc = AM1(kpts=(2, 2, 2))

# 2D slab: periodic in x and y, vacuum along z
slab = Atoms("OH2", positions=..., cell=[[3.4, 0, 0], [0, 3.4, 0], [0, 0, 24]],
             pbc=[True, True, False])
slab.calc = AM1(kpts=(4, 4, 1))

# 1D chain: periodic along x only
chain = Atoms("OH2", positions=..., cell=[[3.2, 0, 0], [0, 24, 0], [0, 0, 24]],
              pbc=[True, False, False])
chain.calc = AM1(kpts=(8, 1, 1))
```

Mesh entries along a non-periodic direction are ignored: `kpts=(8, 8, 8)` on a chain is an
8-point mesh, not 512. The defaults of the Python and ASE layers sample Γ alone; a small cell needs
a mesh, and a mesh too coarse to hold the chemical bonds is refused with an error that says how
many points are missing (see [the exchange](#the-exchange-and-the-mesh)). A slab has no dispersion normal to its surface, and sampling it would be
sampling nothing.

### Extended XYZ

`Molecule::from_xyz_str` reads the extended-XYZ comment line:

```
3
Lattice="6.0 0.0 0.0 0.0 6.0 0.0 0.0 0.0 6.0" pbc="T T T"
O  0.000  0.000  0.000
...
```

### Rust

```rust
use am1_rs::{Lattice, Molecule, Vec3, run_pbc_scf, pbc_energy_and_gradient, PbcOptions, KMesh};

let molecule = molecule.with_cell(
    Lattice::from_vectors(
        Vec3::new(a, 0.0, 0.0),
        Vec3::new(0.0, b, 0.0),
        Vec3::new(0.0, 0.0, c),
        [true, true, false],   // a slab
    )?
);
let (scf, grad) = pbc_energy_and_gradient(&molecule, &params, &PbcOptions {
    kmesh: KMesh::MonkhorstPack([4, 4, 1]),
    ..PbcOptions::default()
})?;
```

Lattice vectors are in **Bohr** in the Rust API and **Ångström** in the Python and ASE APIs, in
each case matching the rest of that surface.

---

## How it works

### Γ is the molecular assembly over image pairs

The Bloch phase `e^{ik·T}` is 1 at `k = 0`, so the Γ-point Hamiltonian

```
H(Γ)_μν = Σ_T H_μν(0, T)
```

is the ordinary molecular assembly run over image pairs. There is no second implementation to
keep in step with the molecular one. Two details the molecular code could take for granted:
contributions **accumulate** (several translations connect the same pair of home-cell atoms),
and a pair may be an atom with **its own image** (`a == b`, `T ≠ 0`).

### k-points

```
H(k) = Σ_T e^{ik·T} H(0,T)
P(0,T) = Σ_k w_k e^{−ik·T} Σ_i f_i(k) C*(k) C(k)ᵀ
```

Because NDDO assumes an **orthonormal AO basis**, `S(k) = I`: this is a standard Hermitian
eigenproblem, not a generalized one, and there is no Pulay term in the gradient. Complex
Hermitian matrices are diagonalized through a real `2n × 2n` symmetric embedding, reusing the
real solver.

Monkhorst–Pack meshes fold `k` and `−k` together by default (exact for a real Hamiltonian,
roughly halving the count) and collapse non-periodic axes to a single point.

Occupations are decided **across all k-points at once** against a single Fermi level, not per
k-point. A band occupied at one `k` and empty at another is the normal case. Set `smearing` for
a metal; a gapped system does not need it.

### Truncation is by lattice translation, not by pair distance

This distinction is the correctness of the sum, not a tuning choice.

NDDO's electrostatics is three `1/R` pieces that cancel: electron–core attraction,
electron–electron Coulomb, and core–core repulsion. For a neutral cell their monopole parts sum
to `Σ_ab Q_a Q_b γ` with `Σ_a Q_a = 0`, so the leading term vanishes and what remains is a
rapidly decaying multipole series. That cancellation is a statement about a **whole image**: it
needs every atom pair of a given translation, or none of them.

A cutoff on the pair *distance* slices through image shells — it keeps an oxygen's contribution
and drops its hydrogens' — and the monopoles then no longer cancel. Early versions of this code
did exactly that, and a 12 Bohr water cell came out 36 Hartree too low. `realspace_cutoff`
therefore bounds `|T|`, and every pair of an admitted translation is included.

---

## Which phonon route to use, and why it matters

There are two, and they do **not** share an SCF:

| route | SCF | k-sampling | smearing |
|---|---|---|---|
| frozen phonon (`phonons`, `ForceConstants::from_supercell`) | the **molecular** solver, run on a supercell | Γ of the supercell only | **none**: `Am1Options` has no smearing |
| DFPT (`dfpt`) | the **k-point** solver | whatever `kpts` says | `smearing_ev` |

For a **molecular** solid the frozen-phonon route is the right one. For a **dense inorganic** solid
it is Γ of a supercell, and a supercell of affordable size is a coarse mesh. An ionic `Φ(T)` also has
an `R⁻³` dipole tail that no affordable supercell holds. Use DFPT there:

```python
r = am1_rs.dfpt(Z, xyz, cell, pbc, q_points=[[0, 0, 0]], kpts=(6, 6, 6))
```

Energies per primitive cell against the mesh, which is the first thing to converge (lattice
constants 5.4635, 3.6157 and 3.567 Å, no smearing):

| crystal | 2×2×2 | 4×4×4 | 6×6×6 |
|---|---|---|---|
| zincblende AlP | −177.3884 eV | −178.5739 eV | −178.6151 eV |
| cubic BN | −277.2416 eV | −279.2638 eV | −279.3292 eV |
| diamond | −254.5901 eV | −255.8329 eV | −255.8612 eV |

At 1×1×1 all three are refused, because the mesh cannot hold a bond.

**The supercell route keeps every primitive cell alike.** `Φ(T)` exists only then. A small supercell
can have a lower electronic state that breaks the translation symmetry (2×2 graphene at Γ has a
bond-alternating one, 4 meV per cell below). The force constants are still those of the symmetric
state, and `reference_stable` is `False`, with a warning. Compare a larger supercell.

**Reading an acoustic branch.** Three frequencies are zero at `q = 0`, guaranteed by the sum rule
— but they are not necessarily the three *lowest*. A structure that is not a minimum has genuinely
imaginary modes that sort below them. Check for three entries **at** zero, not at the front of the
sorted list.

**Where AM1 itself runs out.** `max_image_overlap` is the diagnostic: NDDO's working equations
assume an atom has no overlap with its own periodic images, and it is 0.17 for graphene, 0.15 for
diamond, 0.20 for silicon and 0.21 for AlP. A model fitted to molecules is being asked about a
covalent solid, and that number is the size of the assumption it breaks.

**Following a mode.** Both routes return eigenvectors — `eigenvectors=True` on
`phonons`, `ForceConstants::modes` in Rust — in two conventions, `polarization` (orthonormal, for
sums over modes) and `displacements` (`e_a/√m_a`, for moving a structure). Use `displacements` to
follow an imaginary mode downhill and re-relax.

## The SCF when it will not converge

Every pass diagonalizes at each k point, fills the bands, and builds the Fock matrix of the density
that comes out. The next one is chosen by

1. **energy interpolation** (EDIIS) far from the solution: the energy is quadratic in the density, so
   the best mixture of the densities seen so far is known exactly;
2. **commutator extrapolation** (Pulay's DIIS) once `[F, P]` is small;
3. when neither makes progress (`PbcOptions::adaptive`, on by default), **direct minimization** over
   orbital rotations if every band is full or empty, or **optimal damping** if some are partly filled.
   No step of either may raise the energy.

A converged state can still be a saddle point. Where that is possible at all (open shells, small gaps)
the lowest curvature is computed and the SCF goes on downhill from there; open shells are also started
over from other densities, and the lowest state wins. `PbcResult::stable` says what was found, and
`check_stability = false` turns it off.

With partly filled bands there is no such analysis, and `stable` is `None`. The SCF is then started
over from the state it finds without smearing, from hotter ones and from scrambled densities, and
the one of lowest free energy is returned. Without that a chain whose gap closes over the first guess
stayed in a metallic state up to 1.8 eV too high. In a cell where a run costs nothing (up to 160
orbitals × k points) this goes on until the lowest state has come up several times; in a larger one it
is four starts, and a state may be missed.

Without smearing a k mesh gets no such search: a converged state with whole bands is left if it is a
saddle point, compared with a few scrambled starts and with electrons moved between bands, and that
is all. Where the gap is small there can be several minima, and which one is found then depends on
how the lattice vectors are written. Of 40 sheets tried, three do: phosphorus on a 4 × 4 mesh has
states 0.03 eV apart, BAl on 5 × 5 0.04 eV and B₂ on 4 × 4 0.02 eV, each reported with `stable` true.
For such a system compare a run with some smearing, which is searched further.

`PbcResult::fallback` reports what was needed: `minimized_passes`, `damped_passes`, `diis_resets` and
`descents`. The requested smearing is never changed on the way.

`mixing` acts only on plain linear mixing, that is with `diis_history` below 2. An SCF that does not
converge is an error in the Python and ASE layers. More k points usually help more than smearing.

### Fractional occupations are refused, not approximated

A converged ground state is not enough to make a **response** meaningful. Every response path here
— the `q = 0` Hessian, `Z*`, `ε_∞`, the polarizability, DFPT — is derived at fixed integer
occupation. There is no `∂f/∂ε` term anywhere in the coupled-perturbed equations, so the Fermi
surface cannot redistribute charge under the perturbation, and a partially filled band is a term
the equations **do not have** rather than a small error in the answer.

Each path would otherwise go wrong in its own quiet way:

| path | what it does with a partially filled band |
|---|---|
| CPHF (`pbc_hessian`, `born_charges`, `dielectric`, `polarizability`) | classifies each band as occupied (`f > full − 1e-6`) or virtual (`f < 1e-6`); a band between the two is **neither**, so it is dropped from the response entirely |
| DFPT | keeps every band pair, but weights each by a **frozen** `f_n(k) − f_m(k+q)` |

Both now raise `Am1Error::FractionalOccupation` (a `ValueError` in Python), naming the k-point, the
band, the occupation and the smearing.

A band that is full may also *touch* an empty one: two levels that symmetry makes equal differ by a
rounding, and one of them is filled. The occupations are then whole and the response is still that of
a metal, so bands closer than 1e-3 eV at the Fermi level are refused as well, over `k` and `k + q`
together.

**Smearing is not what is refused.** A small-gap ground state may need it. The judgement is on the *converged
occupations*, not on `smearing_ev > 0`: a gapped system's conduction band holds about
`exp(−gap/2kT)` electrons, which crosses `1e-6` only when the gap falls under roughly `27·kT`.
`tests/fractional_occupations.rs` holds cases on both sides: cubic BN with `kT = 0.2` is
accepted, zincblende AlP with `kT = 0.2` is refused.

A refusal at a small occupation looks like a threshold worth loosening, and it is not. The classifier puts that
band in neither set, so the CPHF response omits **the whole band**; the cut is not an accuracy
tolerance but the point at which the code stops being able to represent the level, which is why
`INTEGER_OCCUPATION_TOL` is a constant and the way out is a yes/no. The remedy is less smearing, on a
finer mesh if the ground state needs it.

**If you want the old number anyway**, `PbcOptions::require_integer_occupations = false`, or
`allow_fractional_occupations=True` on the Python response entry points, or
`AM1(allow_fractional_occupations=True)`. It is a boolean and not a tolerance because the choice is
between an error and a known-wrong answer, not between two accuracies.

## Limitations

### The exchange and the mesh

NDDO carries a genuine two-centre **exchange** term whose integral decays only as `1/R`. The sum over
images is finite because the density-matrix element it contracts against decays with separation. A
density matrix sampled on `N` k points does not decay for ever: it **repeats** every `N` cells. Past
half of that repeat the same element would be counted again. At Γ it repeats in every cell, and one
water molecule in a 6 Å cube came out 138 eV too low through 0.2.3.

So the exchange is summed out to `min(exchange_cutoff, L/2)`, with `L` the shortest repeat of the
sampled density: the mesh times the cell. Three consequences:

* **The mesh is the convergence parameter.** A finer mesh reaches further. `exchange_cutoff`
  (20 Bohr by default) only matters once the mesh supports it.
* **A mesh whose limit would cut through a chemical bond is refused**, with an error that names the
  k points needed.
* **Forces, stress and response are derivatives at the cutoff in force.** Under a strain `L/2` changes
  too, and the analytic stress does not follow that. A cell relaxation holds the cutoffs while it
  descends, and settles them anew when the cell has changed by enough to matter and at the end, so
  its last energy is that of a fresh calculation. To compare a stress with a finite difference, set `exchange_cutoff` below `L/2`.

`limit_exchange_to_mesh = false` restores the unlimited sum, for studying it.

The cutoff is a **quintic smoothstep** from `0.8·r_off` to `r_off`, not a step: a discontinuous
weight would make the energy discontinuous in geometry, and molecular dynamics would stop
conserving energy. Its derivative is carried through the analytic gradient and stress. It acts by
**distance alone**, not by whether the partner is a periodic image, so that a supercell agrees with
its own primitive cell.

### Phonons at arbitrary `q`

Two routes, and they answer different questions.

`ForceConstants::from_supercell` reads `Φ(T)` off an `n`-fold supercell's Γ Hessian and Fourier
transforms it. Exact at every `q` the supercell can represent, an interpolation in between, and
the cost of a finer `q` is the cost of a larger supercell.

`dynamical_matrix_dfpt` solves the response at one `q` directly, at the cost of a primitive cell,
for any `q`. What makes it a different solver rather than the same one with a phase: displacing
atom `b` in cell `L` by `u e^{iq·L}` is not lattice periodic, so it connects `k` to `k + q` and
the whole response becomes a rectangle between the two. Three things follow, each of which is a
separate way to be wrong and each invisible at `q = 0` — the phase on a contribution depends on
which *block* it lands in and not only on which atom moves; the response kernel picks up
`e^{±iq·T}` on its Coulomb couplings, so it cannot be the real Fock builder run on the real and
imaginary parts separately; and the response runs over every band pair rather than occupied ×
virtual, because the empty→occupied half is the antiresonant term and dropping it halves the
answer.

Validated against identities rather than by inspection, because a wrong phase leaves the matrix
Hermitian and the frequencies real:

| check | result |
|---|---|
| `q = 0` against the `q = 0` k-point Hessian | 4 × 10⁻⁹ eV/Bohr², imaginary part exactly 0 |
| the same, on a **shifted** Monkhorst–Pack mesh | 1.3 × 10⁻⁹ relative |
| `q = 0` against a 2-fold supercell frozen phonon | 4.4 × 10⁻¹³ relative |
| `q = ½` against the same | 2.9 × 10⁻⁴ relative |
| `q = ⅓` against a 3-fold supercell | 1.4 × 10⁻⁴ relative |
| an explicit k-list against the mesh it enumerates | 0 (exactly) |
| `D(−q) = D(q)*` | 5 × 10⁻¹⁸ |
| continuity in `q` | 2 cm⁻¹ over `Δq = 0.01` |

The `q = ½` residual is not roundoff and is not any of the usual suspects: it is unchanged when
the real-space cutoff goes from 40 to 90 Bohr, when the long-range correction is switched off on
both sides, and when the degeneracy floor drops by four orders. It is recorded at the size it
has.

**The mesh must match the supercell** when comparing the two routes — a supercell at Γ *is* the
primitive cell at exactly `n` k-points.

#### Choosing `k` as well as `q`

`DfptOptions` takes an arbitrary `KMesh` or an explicit list of k points, and `DfptResult`
returns the band energies, occupations and first-order densities at every `(k, k+q)` pair.

The k set drives the **ground state too**, and that is deliberate rather than an implementation
shortcut: the coupled-perturbed equations assume the zeroth-order state satisfies the SCF
condition, so a response sampled more finely than the density it was built on would be the
response of a different functional, and the frozen-phonon identity would stop holding exactly.
Asking for a finer mesh therefore re-runs the SCF on it. `PbcOptions::kpoints` exists so that the
two share one *resolved* list rather than two independent resolutions of the same description.

Two things are refused rather than worked around. A **time-reversal-folded** mesh: folding pairs
`k` with `−k`, exact for the ground state and a different pairing from `k → k + q`. And a `q`
with a component along a **non-periodic axis**: no lattice translation carries that phase.

#### The long-range term in the response

`LongRange::Auto`, the default, includes it on any periodic cell: the phased kernel dispatches to the
three-dimensional, Parry and one-dimensional forms. `LongRange::Require` errors only on a molecule.

The phased kernel is `EwaldSum::phased_pair_potential`, which returns the value, gradient and
Hessian of

```text
Δ(q; d) = Σ_T e^{iq·T} erfc(α|d+T|)/|d+T|
        + (4π/V) Σ_{k ≠ 0} e^{−|k|²/4α²} e^{ik·d} / |k|²  − π/(α²V)·δ_{q≡0},   k = G − q
```

in one pass. Poisson summation with the phase carried through puts the reciprocal sum on the
lattice **shifted by `−q`**, not on `G` — so the shell that truncates it is centred on `q` too.

**Which element is dropped is `k = 0`, not `G = 0`.** `k = 0` occurs only when `q` is itself a reciprocal lattice vector, i.e.
when `q` folds to Γ, and there it is exactly the divergent term the neutralizing background
cancels — so the rule reduces to this module's tin-foil `Σ_{G≠0}` at `q = 0`. Dropping the
long-wavelength element `k = −q` instead is the tempting alternative, because it keeps the
direction-dependent part out of `D(q)` so that a post-hoc LO–TO term can supply it. It was
implemented, tested and **rejected on two counts**: that rule is not periodic in `q` (shifting
`q` by a reciprocal vector changes which element is dropped), and it has no well-defined answer
at a zone boundary, where several `k` tie for smallest and dropping one of them breaks the
crystal symmetry of `D(q)`.

The consequence follows directly, and it is a change of contract: `D(q)` here is the **full**
dynamical matrix, long-range monopole channel included, so its `q → 0` limit is direction
dependent — which is the physics. It must therefore **not** be combined with
`frequencies_with_lo_to`, whose job is to restore that same physics to the *supercell* route,
where a truncated `Φ(T)` structurally cannot carry it. Use one or the other, not both.

The acoustic sum rule survives because the fixed-charge second derivative carries the phase on
the pair term only, never on the self term:

```text
C(q)_{a,b} = δ_ab [ Q_a Σ_c Q_c Δ'(0; d_ac) ] − Q_a Q_b Δ'(q; d_ab)
```

At `q = 0` the two collapse into `Σ_b` of one bracket and cancel identically.

A phase error here would leave the dynamical matrix Hermitian and the frequencies real, so the
term is validated by identities rather than by inspection:

| check | result |
|---|---|
| `q = 0` reproduces the unphased kernel — value / gradient / Hessian | 2.8 × 10⁻¹⁴, 3.4 × 10⁻¹⁴, 5.8 × 10⁻¹⁴ eV; imaginary part 2.3 × 10⁻¹⁹ |
| gradient and Hessian against finite differences at finite `q` | 6.5 × 10⁻¹⁰ … 4.2 × 10⁻¹⁰ |
| `Δ(−q) = Δ(q)*` | 1.5 × 10⁻¹⁵ |
| `Δ(q + G) = Δ(q)` — the test that rejected the `k = −q` rule | 9.2 × 10⁻¹⁴ |
| **independence of the real-space cutoff at `q = ¼`** | **2.2 × 10⁻¹⁶**, against 1.4 × 10⁻¹ for the truncated sum alone |
| the same at `q = 0` | 4.4 × 10⁻¹⁶, against 1.8 × 10⁻³ |
| at Γ, `D` with the term on against `pbc_hessian` | 1.7 × 10⁻⁸ relative, the term itself being 3.6 × 10⁻² eV/Bohr² |
| acoustic sum rule with the term on | 1.2 × 10⁻⁹ of 1.4 × 10¹ |
| `D(−q) = D(q)*` on a 3D cell | 3.2 × 10⁻¹⁵ |

The cutoff-independence rows are the sharp ones: the correction is *defined* as the exact
lattice sum minus what the pair list already counted, so moving the cutoff moves work between
the two halves and the total must not budge. It does not, to machine precision, at finite `q`.

The assembled `D(q)` also carries the slower tails that the monopole correction does not cover, at
the phases of `q`; see [the lattice sums](#what-the-lattice-sums-cover-and-what-is-left-to-realspace_cutoff).
With them a zone-boundary phonon of BN from the primitive cell and from a doubled one agree to
0.3 cm⁻¹.

The response is **streamed**: each of the `3N` perturbations is solved, contracted into `C(q)`,
and dropped, with the perturbations running in parallel. Resident response memory is therefore
`O(threads · n_k · nao²)` rather than `O(3N · n_k · nao²)`, which was the largest array in the
calculation. `DfptOptions::keep_response` opts back into retaining all of it — that is what
*creates* the array, not merely what returns one — and a test asserts that asking for it leaves
`C(q)` bit-identical.

The contraction is **sparse**, which is the other half of the same problem. `h_j(k)` is held as
its nonzero entries grouped by translation rather than as a dense `nao²` matrix: displacing one
atom changes the Hamiltonian only where that atom appears — `O(1)` blocks — plus, on a 3D cell,
the on-site diagonal of *every* atom, because `∂Δ(q; R_b − R_a)/∂R_a` is nonzero for all `b`.
That last channel is why the structure needs a per-atom entry and not just a neighbour list.

Contracting every pair of perturbations against `O(N)` entries instead of `nao²` makes assembling
`C(q)` **`O(N³ n_k)` rather than `O(N⁴ n_k)`**. `DfptResult` returns `bare_nonzeros` and
`bare_dense_elements` so the claim is checkable from the result rather than believed. Measured on
a chain grown by repeating its cell, the contraction's extent scales as `N^-0.04` against
`N^2.00` for the dense form it replaces, and is already 4.2× smaller at twelve atoms — though
*larger* below about eight, which the test prints rather than hides.

The response solve is **DIIS-accelerated**. It is a linearly mixed fixed point, and without
acceleration a polar 3D cell did not converge inside 200 iterations at all — a water crystal
stalled at 5.6 × 10⁻⁹ against a 10⁻¹⁰ tolerance. Each iteration is a real-space two-electron
build plus a diagonalization per k point, so the count is the cost. `cpscf_tol`,
`cpscf_max_iter` and `cpscf_mixing` are options.

### Response properties: `Z*`, `ε_∞`, LO–TO

`born_charges` returns the Born effective charge tensor of each atom, `Z*_{a,αβ} =
∂(ΩP_α)/∂u_{a,β}` — the dipole a cell acquires per unit displacement of one atom. The cell's
*absolute* polarization is not well defined under periodic boundary conditions, but its
derivative is: charge is conserved, so `Σ_b ∂Q_b/∂u_a = 0` and every origin-dependent piece
cancels. The check that follows from the same argument, `Σ_a Z*_a = 0`, holds to 10⁻¹⁶.

`dielectric_tensor` returns the polarizability and `ε_∞` with the atoms held in place, from a
uniform-field CPHF. The position operator between Bloch states is the derivative with respect to `k`
plus the dipole of each atom, so `α` is the derivative of the Berry-phase polarization with respect to
the field, and does not depend on the origin of the cell: `dielectric_origin_sensitivity` shifts the
cell by (1.7, −0.9, 2.3) Bohr and moves `ε_∞` by 9.5 × 10⁻¹⁵ relative.

Its **magnitude** is checked separately. Origin-independence, symmetry and positive-definiteness all
constrain `α`'s *shape*, and a value wrong by a constant factor satisfies every one of them. The check
compares against the same molecule's *finite-field* polarizability with no cell — an independent
route, sharing only the SCF and the dipole operator — as the box grows:

| box | periodic mean `α` | distance from the isolated molecule |
|---|---|---|
| 7 Å | 3.4075 Bohr³ | 0.85 % |
| 9 Å | 3.3924 Bohr³ | 0.40 % |
| 12 Å | 3.3846 Bohr³ | **0.17 %** |

against 3.3789 Bohr³ isolated. 

Together those give **LO–TO splitting**, via `ForceConstants::frequencies_with_lo_to`.
`frequencies` leaves it out and is the right function for a non-polar system. The non-analytic
term needs the *direction* along which `q → 0` is being taken, because at exactly `q = 0` it is
undefined — that is the physics, and it is refused rather than guessed.

#### These three are three-dimensional

```text
ε_∞ = 1 + 4πα/Ω          D_NA(q) ∝ (4π/Ω) (q·Z*_a)(q·Z*_b) / (q·ε_∞·q)
```

Both need `Ω` to be a **volume**, and `Lattice::measure` is a *length* for a chain and an *area* for a
slab, so `dielectric_tensor` and `frequencies_with_lo_to` refuse a cell that is not fully periodic.

That is not a gap. `4π/(Ω q·ε·q)` is the Fourier transform of the dipole–dipole interaction in three
dimensions. Below three, the `q²` that charge conservation puts in front of the kernel takes the
non-analytic term to zero, as `|q|` in two dimensions and as `q² ln(1/q)` in one: there is no LO–TO
splitting at Γ to add. At **finite** `q` the low-dimensional long-range term is summed, by the phased
Parry and one-dimensional kernels.

Measured on a polar molecular crystal (one water per 4.5 Å cubic cell): the added term equals its
closed form to 2 × 10⁻¹⁵, it raises eigenvalues by up to 3 × 10⁻³ eV/(Å²·amu) and lowers none
(a rank-one positive-semidefinite update cannot), and the `q → 0` limit differs by 1.04 cm⁻¹
between two approach directions. On a homonuclear crystal, where inversion symmetry and the
acoustic sum rule force `Z* = 0` — measured at 4 × 10⁻¹⁴ e — it is identically zero.

### What the lattice sums cover, and what is left to `realspace_cutoff`

The `1/R` **monopole** term is summed exactly by Ewald summation (`ewald: true`, the default): the
three-dimensional sum for a crystal, the Parry sum for a slab, and a real-space plus Hurwitz-zeta sum
for a chain. The `R⁻³` part that the Klopman–Ohno kernel adds to the same channel is summed as well
(`klopman_ohno_tail`, see [below](#the-r3-tail)).

The other multipoles of the Dewar–Sabelli–Klopman series are summed pair by pair, over every
translation with `|T| ≤ realspace_cutoff`. In a polar crystal that is not enough: a charge meets the
sp dipole of its neighbours, `R⁻²` for each pair, and a sphere of translations is not centred on
every pair. So the images beyond the cutoff are not dropped but replaced by their multipoles, and
those are summed over the lattice too: charge with dipole, charge with quadrupole, dipole with dipole,
in the energy, the forces, the stress and the response at any `q`. As points, at the very separation of
each pair (`pbc/surface.rs`), so the sum does not depend on which image of an atom is listed; and for
what their extent changes, to first order in the separation (`pbc/tail.rs`).

Zincblende AlP, `a` = 5.4635 Å, 3×3×3 k points:

| `realspace_cutoff` (Bohr) | energy per cell (eV) | force that symmetry makes zero (eV/Å) |
|---|---|---|
| 40 (default) | −178.40859 | 4 × 10⁻⁵ |
| 60 | −178.40862 | 8 × 10⁻⁶ |
| 80 | −178.40862 | 2 × 10⁻⁶ |

Without those sums the first row was 2 meV and 0.03 eV/Å off.

The cutoff is raised by itself where 40 Bohr is too little for the cell: by the larger of the
extent of its contents and half its diagonal, in steps of 10 Bohr. What remains is small: 0.05 meV per
cell between 40 and 100 Bohr for eight molecules of hydrogen fluoride in 24 × 3 × 3 Å, 0.2 meV between
40 and 70 Bohr for eight waters in a 6.2 Å cube. The energy still steps, by some 0.02 meV, where the
automatic cutoff does, and by a thousandth of that where an atom moves past the point at which another
of its images is nearer; the force steps there by some 1e-4 eV/Å. For differences on that scale set the cutoff yourself.

### Charged cells

A net charge per cell is supported in three dimensions, under the tin-foil boundary condition that a
neutralizing background implies. The electron count, the density, the Mulliken charges, the forces and
the total energy are consistent with each other. Without Ewald summation the monopole lattice sum
`Σ_T Q²/|T|` diverges. A +1 water cell in an 8 Å cube:

| `realspace_cutoff` (Bohr) | default (eV) | `klopman_ohno_tail` off (eV) | `ewald` off (eV) |
|---|---|---|---|
| 40 | −338.8429 | −339.2134 | −298.309 |
| 60 | −338.8429 | −339.2507 | −252.571 |
| 90 | −338.8429 | −339.2929 | −137.214 |
| 130 | −338.8429 | −339.3286 | **+72.220** |

In one and two dimensions the *neutralizing background* is a convention rather than a calculation: a
charged slab's energy depends on where the compensating sheet is placed, and the potential of a
charged line diverges logarithmically. So the absolute energy of a charged slab or chain is not
defined, nor are its stress and its equilibrium cell, and `relax_cell` is refused; densities, charges
and forces are usable. The numbers returned take the line's charge to be neutralized at 1 Bohr from it
and do not depend on how many cells are counted as one. A
periodic SCF, divide-and-conquer included, carries a `charged_cell_warning` that says which case it
is; so does every dictionary that Python returns for a charged cell. The ASE calculator raises it as
a `RuntimeWarning`, and the command line prints it.

#### Two consequences of the tin-foil convention

**A polar molecule in a box never reaches its gas-phase energy.** Its dipole interacts with the
infinite lattice of its own images, and that interaction is `−2π|p|²/3V` — it falls as `L⁻³`
rather than vanishing at any finite cell. Water in a 45/60/90 Bohr cube sits 1.17/0.49/0.15 ×
10⁻⁴ eV below the molecular result, and `d·L³` is constant to 0.6 %. The relevant dipole is the
**point-charge** one built from the net atomic charges, since the monopole correction never sees
the sp-hybridisation contribution to the reported AM1 dipole.

**Switching Ewald off changes the convention, not just the accuracy.** A spherically truncated
real-space sum silently imposes the vacuum (`ε = 1`) convention instead of tin-foil (`ε = ∞`).
The two differ by exactly that surface term, which is why the neutral-cell energy shifts by
3 × 10⁻³ eV when the flag is toggled.

<a id="the-r3-tail"></a>

### The `R⁻³` tail

The kernel is not `1/R` but the Klopman–Ohno form `γ_η(R) = 1/√(R² + η²)`, with `η = ρ_a + ρ_b`
depending on the pair. Ewald summation takes care of `1/R` and leaves `γ_η(R) − 1/R`, which behaves
as `−η²/2R³`. `Σ_T |T|⁻³` is logarithmically divergent in three dimensions, and neutrality does not
rescue it: with `Σ_a Q_a = 0`, `Σ_ab Q_a Q_b η_ab² = 2(Σ_a Q_a ρ_a)²`, which is not zero.

**The one thing that genuinely needs a convention is the logarithm, and only in 3D.** Everything
else about `Σ_{|T|>r_c} [γ_η(|T|) − 1/|T|]` is an ordinary convergent sum that can simply be
evaluated. So:

1. **Sum the dropped images explicitly**, out to three cutoffs from the pair and not from the cell,
   with the *exact* `γ_η(R) − 1/R` rather than its `−η²/2R³` expansion. This is the part where a
   continuum approximation is worst, because it is where the lattice is least like a uniform density.
2. **Hand over to a continuum remainder** past that, with a quintic taper so the energy, the force
   and the stress stay differentiable across the handover. The taper starts at a third of the
   distance, so that the remainder sees no shell of the lattice.
3. **The remainder's integrand is per-dimensionality**: `4πr²/V` for a crystal, `2πr/A` for a slab,
   `2/L` for a chain. Only the crystal's is logarithmically divergent — `Σ_T |T|⁻³` *converges* in
   one and two dimensions — and only there does a reference length appear, 1 Bohr, as
   for the line of charge of a charged chain.

**Measured**, on the +1 water cell from 40 to 130 Bohr:

| | residual per unit `ln r_c` (eV) | energy spread (eV) |
|---|---|---|
| no Ewald | — | 370.5 |
| Ewald, no tail | −0.092, −0.104, −0.097 — constant, i.e. the logarithm | 0.115 |
| Ewald + tail | 0.000, −0.000, −0.000 | 3e-6 |

Three numbers rather than one, because a *constant* increment per unit `ln r_c` is what identifies
the residual as the logarithm rather than as something else; asserting a small number would not
distinguish the two.

The tail depends on the vector between the two atoms, so it has a gradient, a second derivative and a
strain derivative, and all three are used.

In the **response** at a finite `q` the images carry their phases and the sum converges by itself, so
there the continuum remainder is left out, together with its reference length: it belongs to `q = 0`
and to those `q` that a reciprocal lattice vector makes equal to it. Between the two the response
varies as `(4π/V) η² ln q`, which is weak beside the `4π/(V q²)` of the monopoles, the LO–TO
splitting.

### What is not implemented

- **A metal's response.** Smearing converges a ground state; the coupled-perturbed equations above it
  carry no `∂f/∂ε` term, so every response property is defined only for a gapped system, and refused
  otherwise. See [Fractional occupations](#fractional-occupations-are-refused-not-approximated).
- **An unrestricted Berry phase**, and the finite field along a periodic direction built on it. Both
  are three-dimensional and closed-shell. The `q = 0` Hessian, the Born charges, DFPT and the
  polarizability do have open-shell versions.
- **A neutralizing background for a charged slab or chain**, as above.
- **LO–TO splitting at Γ below three dimensions**, because there is none: the long-range kernel
  diverges in every dimensionality, but its contribution to `D(q)` carries `q²` from charge
  conservation, and only the three-dimensional one stays finite.
- **A dielectric constant below three dimensions without a chosen extent.** `ε(q) → 1` at long
  wavelength for a sheet or a wire. `polarizability` and `dielectric_function` need no choice;
  `dielectric_tensor_with_extent` takes the thickness or cross-section as a required argument.
- **SAM1**, which needs a different integral engine. AM1 and RM1 are available.

### Polarization and finite fields along a periodic direction

`polarization` is the King-Smith–Vanderbilt Berry phase, with the on-site `s`–`p` moment in the links.
It is defined modulo the quantum `e a_α/Ω`, so only the difference between two states on one branch
means anything; `polarization_difference` takes it. It needs a filled manifold at every k point of a
regular mesh, and refuses a mesh on which neighbouring links are singular. The polarization of a
charged cell depends on the origin and carries a warning.

`finite_field` minimizes the electric enthalpy `E − Ω 𝓔·P`, with at least three k points along any
direction the field has a component in. A field too strong for the gap over the length of the string
has no solution, and that is an error. A field **orthogonal** to every lattice vector needs none of
this: it is `electric_field` on `pbc_point`.

### The conversion is a depolarization problem

`pbc::dielectric_tensor_with_extent` takes a thickness (slab, Bohr) or a cross-section (wire,
Bohr²) and returns `ε_∞`. The obvious step would be `ε = 1 + 4πα/(measure · extent)`. That is
right along directions where the induced polarization creates no macroscopic field, and **wrong
along the others**, because the `α` this crate computes is the response to the *external* field:
the induced charges interact through the same Coulomb operator the SCF uses, so for a slab
polarized along its normal the depolarizing field is already inside `α`. Dividing and adding one
would count the screening once and the shape not at all.

With `χ = α/(measure · extent)` and `N` the depolarization factor of the assumed body,

```text
ε = 1 + 4πχ / (1 − 4πNχ)
```

| body | axis | `N` | `ε` |
|---|---|---|---|
| slab | in plane | 0 | `1 + 4πχ` |
| slab | along the normal | 1 | `1/(1 − 4πχ)` |
| wire | along the axis | 0 | `1 + 4πχ` |
| wire | transverse, circular section | ½ | `(1 + 2πχ)/(1 − 2πχ)` |
| crystal | any | 0 | `1 + 4πχ` — which is `dielectric_tensor` |

The crystal row is not bolted on. Three-dimensional tin-foil boundary conditions remove the
macroscopic depolarizing field, so `α` there is already the response to the internal macroscopic
field and `N = 0` is the correct entry; feeding a crystal's `α` through the `N = 0` branch
reproduces `dielectric_tensor` to 1e-13.

**Which direction the inverse law runs** is worth stating, because both readings sound right. At
fixed `α`, `ε_⊥ > ε_∥`: the same external response needs a stronger intrinsic one to overcome the
depolarization. At fixed `ε`, `α_⊥ < α_∥`, which is the observable statement — and it saturates,
`4πα_⊥/A < d` for any material at all, because a slab cannot expel more field than a perfect
conductor. That bound is why the out-of-plane law has a pole, and why an extent smaller than the
computed response implies is an error rather than a negative `ε`.

`tests/pbc_dielectric_extent.rs` measures the premise rather than asserting it. Tightening a
two-dimensional methane lattice from 14 Å to 6.5 Å moves the two channels in **opposite**
directions — `α_xx` 8.293 → 8.439 Bohr³, `α_zz` 8.230 → 7.920 — which is what a sheet of induced
dipoles does and what an internal-field response would not show at all.

#### What survives the choice

The thickness is a choice, so `ε` is a choice. Two combinations are not:

```text
(ε_∥ − 1) · d = 4π α_∥ / A            (1 − 1/ε_⊥) · d = 4π α_⊥ / A
```

Half the first is the Rytova–Keldysh screening length. Read the other way round these are
capacitor stacking — a layer of thickness `d₁` padded with vacuum out to `d₂` is `d₂ε(d₂) =
d₁ε(d₁) + (d₂ − d₁)` in parallel and `d₂/ε(d₂) = d₁/ε(d₁) + (d₂ − d₁)` in series — so the two
formulas are *forced* once the thickness is named. That is an independent derivation and is tested
as one. The first also has to agree with `dielectric_function`, which reaches the same sheet
susceptibility through a reciprocal-space Coulomb kernel instead of a real-space capacitor: the
measured ratio is 2.0000000000.

Both are returned alongside `ε` by the Python and ASE entry points, as `sheet_susceptibility` and
`inverse_sheet_response`.

---

## Stress

`σ_αβ = (1/measure) ∂E/∂ε_αβ` at fixed fractional coordinates.

The **measure** is a volume in 3D, an **area** in 2D and a **length** in 1D, because a
non-periodic direction has no extent to divide by. So the units are eV/Å³, eV/Å² and eV/Å
respectively. That is what the Rust and native Python layers return. The ASE calculator's `stress`
is always per **volume of the ASE cell**, vacuum included, which is what ASE's cell filters expect,
and `results["stress_per_measure"]` holds the other.

Stress components touching a non-periodic axis are **exactly zero** (`0.0`, not small).

Verified against a strain finite difference to 5 × 10⁻⁹ eV/Bohr³ in Rust and, through the ASE
boundary in ASE's own Voigt order and units, to 3 × 10⁻⁸ eV/Å³ on all six components.

```python
crystal.get_stress()              # Voigt: [xx, yy, zz, yz, xz, xy]
crystal.get_stress(voigt=False)   # full 3x3
```

A molecular structure raises `PropertyNotImplementedError` rather than returning zeros — a
molecule in free space has no stress, and zeros would let a variable-cell optimizer run happily
on nothing.

---

## The ZDO diagnostic: `max_image_overlap`

NDDO *assumes* an orthonormal AO basis. Under a periodic cell that assumption says an AO is
orthogonal to its own image one cell away, which is not defensible in a small cell.

Every periodic result reports `max_image_overlap`: the largest overlap of an orbital of any atom with
one of the atom's own images, over all directions of the orbitals. A molecule that is meant to be
alone in its box should give nothing: water gives 0.014 in a cube of 3.4 Å, 0.001 at 5 Å and less than
10⁻⁴ at 8 Å. A crystal in its primitive cell gives what its second neighbours overlap, 0.2 for
silicon, and an atom bonded to its own image, as in a chain of one atom per cell, more than that. That
is not wrong in itself. It says how much the cell relies on NDDO between atoms that are not bonded in
the molecules it was fitted to. Bonds between different atoms across the edge of the cell do not
count.

---

## Molecular dynamics

`tests/test_ase_pbc_md.py` runs real ensembles as an acceptance test, and is the best worked
example of the API.

Measured there:

- **NVE** conserves energy in 1D, 2D and 3D, with drift 0.1–0.2 % of the potential energy
  exchanged during the run. This is the sharpest check on the forces: a dropped image pair, a
  missing taper derivative or a wrong Bloch phase all leave the single-point energy intact and
  make the total energy walk away.
- **NPT** (Parrinello–Rahman with a Nosé–Hoover thermostat, `ase.md.npt.NPT`) runs and stays
  bounded, and the cell volume responds monotonically to the applied pressure. ASE's `NPT`
  requires an upper-triangular cell, so reduce or triangularize first.
- **NVT** on a chain and a slab runs, with no stress in the non-periodic directions.

Use a timestep suited to the stiffest mode: unconstrained O–H stretches have a period of about
9 fs, so 1 fs is already too coarse and 0.25–0.5 fs is appropriate.

**Tighten `e_tol`/`p_tol` before differentiating the energy numerically.** The defaults suit
dynamics, where the geometry moves every step and the convergence error is common to consecutive
steps. Two geometries `1e-4` apart converge along different paths, and the error does not cancel
between them — an apparently large stress "error" is usually this. The other usual cause is
an exchange cutoff that follows the strain; see [the exchange](#the-exchange-and-the-mesh).

---

## Options reference

The names are those of `PbcOptions`. The Python functions take the common ones as arguments and the rest
as further keyword arguments under the same names; `kmesh` is `kpts` there. The ASE calculator calls
`smearing_ev` `smearing`.

| Option | Default | Meaning |
|---|---|---|
| `kmesh` | Γ | Monkhorst–Pack mesh; non-periodic axes collapse to 1 |
| `smearing_ev` | `0.05` in Rust, `0.0` in Python and ASE | Fermi–Dirac width kT (eV). A metal needs it |
| `realspace_cutoff` | `40.0` Bohr | Largest lattice translation `\|T\|` included |
| `exchange_cutoff` | `20.0` Bohr | Where two-centre exchange is tapered off, if the mesh reaches that far |
| `limit_exchange_to_mesh` | `true` | Never sum the exchange past half the repeat of the sampled density |
| `ewald`, `klopman_ohno_tail` | `true` | The long-range sums of the monopole channel |
| `charge` | `0.0` | Charge **per cell**; see [Charged cells](#charged-cells) |
| `multiplicity` | `1` | Fixes the α/β electron counts |
| `unrestricted` | `false` | Force the unrestricted path for a closed shell |
| `allow_odd_electrons` | `false` | Accept an odd electron count per cell with multiplicity 1, as a half-filled band |
| `e_tol`, `p_tol` | `1e-8`, `1e-7` | SCF thresholds; tighten for finite differences |
| `max_scf` | `300` | Iteration limit |
| `adaptive` | `true` | Direct minimization or optimal damping when DIIS stalls |
| `check_stability` | `true` | Look for a lower state next to the converged one |
| `diis_history` | `8` | DIIS depth; below 2 is plain linear mixing |
| `mixing` | `0.3` | The fraction taken at each pass of plain linear mixing only |
| `cphf_max_iter`, `cphf_tol` | `200`, `1e-8` | The **response** solve's limits |
| `require_integer_occupations` | `true` | Refuse a response on fractional occupations |
| `electric_field` | `None` | Orthogonal to every lattice vector |
