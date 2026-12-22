# Independent anisotropic-cell reference

To measure forward and width-gradient costs on the active JAX device, run

```bash
uv run --extra jax python -m benchmarks.validation.anisotropic_cell rcwa --case hbn --orders 2 3 4 --output /tmp/hbn-timing.json
```

Each RCWA row records device kind, dtype, first-call time (including compilation
when needed) and the median of three synchronized warm calls. The gradient timing
includes the forward work required by reverse mode. Warm throughput counts
synchronized calls per second. On Linux and macOS, `process_peak_rss_bytes`
is cumulative host process memory, including prior orders, compilation and
validation. Use a fresh process per order to isolate peaks. GPU device
memory requires separate profiling. The overall seconds include
validation and setup. Each phase also records cumulative peak device bytes
where supported, with null on the tested CPU. These small orders are for timing and gradient diagnostics
only. Compare at matched accuracy for performance claims.

`anisotropic_cell.py` compares RCWA with a separate 3D NGSolve Maxwell FEM
implementation. The FEM path imports no hyperbolic-optics code. It uses
[periodic boundaries](https://docu.ngsolve.org/latest/i-tutorials/unit-2.12-periodicity/periodicity.html),
quadratic curl-conforming elements and outgoing impedance boundaries beyond
vacuum spacers. The latter are exact for the propagating zeroth order; the
spacer-distance check measures sensitivity to reflected evanescent orders.

The cell is a 300 × 200 × 300 nm rectangular pillar on a 600 nm square lattice,
in air, at 1550 nm and normal incidence. Its permittivity is
`Rz(23°) Ry(31°) Rx(17°) diag(2.25, 3.24, 4) Rᵀ`; permeability is identity.
Both incident polarizations are solved. Complex reflection and transmission
matrices use p/s conventions and reference planes at the pillar faces.

The stored `anisotropic_cell_reference.json` contains the numerical results,
solver versions and controls. NGSolve 6.2.2607 gives:

| Check | Maximum absolute discrepancy |
|---|---:|
| Empty domain versus analytic propagation | 7.2e-5 |
| Isotropic film versus analytic Airy amplitudes | 4.8e-4 |
| FEM mesh size 90 → 80 nm, complex amplitudes | 3.9e-5 |
| Vacuum spacer 1.5 → 1.0 µm, including remeshing | 7.9e-5 |
| Finest FEM, `r†r + t†t − I` | 1.1e-5 |

Against the finest FEM result, JAX 0.11.2 RCWA gives:

| Harmonics | Maximum complex-amplitude difference |
|---:|---:|
| 25 | 0.00316 |
| 81 | 0.00291 |
| 169 | 0.00116 |
| 289 | 0.00113 |
| 441 | 0.00098 |
| 625 | 0.00064 |

At 25–289 harmonics the width derivative of converted power agrees with
centred finite differences (step 1e-5 µm) within 3e-8 relative. The derivative
still changes by 0.62% between 169 and 289 harmonics: an accurate derivative
of a truncated solve is not proof of convergence.

Reproduce from the repository root (FEM needs a separate optional dependency):

```bash
uv run --no-project --with ngsolve==6.2.2607 --with numpy python benchmarks/validation/anisotropic_cell.py fem --output /tmp/fem.json
uv run python benchmarks/validation/anisotropic_cell.py rcwa --output /tmp/rcwa.json
uv run python benchmarks/validation/anisotropic_cell.py rcwa --orders 10 12 --forward-only --output /tmp/rcwa-fine.json
```

`tests/test_external_reference.py` checks RCWA against the stored FEM data
without requiring NGSolve. Its 0.002 amplitude tolerance allows the measured
Fourier truncation error. These are refinement measurements for one positive
biaxial dielectric cell, not rigorous error bounds or independent validation
of other media, magnetic tensors or a finite lens.

## Lossy hyperbolic cell

`--case hbn` is an hBN pillar (1.24 × 0.83 × 0.41 µm on a 2.48 µm lattice, the
same 17°, 31°, 23° rotation) at 1560 cm⁻¹, in its upper Reststrahlen band,
where the tilted crystal is hyperbolic and lossy. The FEM is refined inside the
crystal (mesh 0.06 → 0.045 → 0.035, in units of λ/1.55): the last step changes
the amplitudes by 0.004, and energy balances to 2e-5. Stored as `hbn_fem`.

| Harmonics | Maximum complex-amplitude difference | p absorption (FEM 0.128) |
|---:|---:|---:|
| 81 | 0.041 | 0.053 |
| 169 | 0.177 | 0.331 |
| 289 | 0.039 | 0.094 |
| 441 | 0.014 | 0.111 |
| 625 | 0.019 | 0.115 |

RCWA converges erratically on a hyperbolic inclusion: at 169 harmonics a
spurious resonance of the truncated model triples the absorption. Check such
designs at several truncations. `tests/test_external_reference.py` checks
441 harmonics against the FEM to 0.02.

```bash
uv run --no-project --with ngsolve==6.2.2607 --with numpy python benchmarks/validation/anisotropic_cell.py fem --case hbn --meshes 0.12 0.09 --crystal-meshes 0.06 0.045 0.035 --output /tmp/hbn.json
```

The FEM `--meshes`, `--crystal-meshes` and spacer sizes are expressed in
coordinate units of `wavelength / 1.55`; each record includes this scale in µm.
Local crystal refinement leaves the vacuum mesh fixed. The spacer comparison
also remeshes the domain, so its discrepancy includes mesh sensitivity.

## Width sensitivity of the hBN pillar

The objective is transmitted s power for p incidence. Vary the second side
length in µm. Hold the normal-field grid and doubling depth fixed while
changing Fourier order. Laurent factorization ignores the grid.

```bash
uv run --extra jax python -m benchmarks.validation.anisotropic_cell rcwa --case hbn --orders 3 4 5 6 --grid 64 64 --doublings 20 --factorization normal --output /tmp/normal.json
uv run --extra jax python -m benchmarks.validation.anisotropic_cell rcwa --case hbn --orders 3 4 5 6 --grid 64 64 --doublings 20 --factorization laurent --output /tmp/laurent.json
uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case hbn --meshes 0.14 --crystal-meshes 0.065 0.055 --width-steps-um 0.01 0.005 --output /tmp/width.json
```

The December CPU sweep gave these slopes in inverse µm. The sign matters
because changing it reverses the direction an optimizer would take.

| Harmonics | Normal | Laurent |
|---:|---:|---:|
| 49 | 0.003432 | 0.011001 |
| 81 | 0.001251 | 0.000313 |
| 121 | 0.000930 | 0.006148 |
| 169 | 0.019528 | -0.001591 |

Each slope agreed with its own central difference at a 0.00001 µm step
within 0.000001 per µm. Neither sequence settled. At 169 harmonics the
respective absorptances were 0.312 and 0.093 with this fixed grid.

The independent FEM calculation remeshes both width perturbations. At
crystal mesh 0.055 and padding 1.5 the 10 nm and 5 nm half-steps gave
0.00191 and 0.00151 per µm. Changing padding to 1.0 and remeshing gave
-0.00104 and -0.00435. These are diagnostics only. Resolve mesh sensitivity
before using these slopes to validate gradients or select a factorization.

To isolate the effect of changing mesh connectivity between perturbations,
use a single mesh for both widths. The displacement moves the two pillar
faces by opposite half-steps and vanishes at the periodic y boundaries.
The benchmark checks the displaced crystal volume against the requested
dimensions. Use small steps to limit element distortion.

```bash
uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case hbn --meshes 0.14 --crystal-meshes 0.065 0.055 0.045 --width-steps-um 0.01 0.005 --shared-mesh --output /tmp/shared.json
```

| Crystal mesh | Padding | Slope at 10 nm (µm⁻¹) | Slope at 5 nm (µm⁻¹) |
|---:|---:|---:|---:|
| 0.065 | 1.5 | 0.000841 | 0.000841 |
| 0.055 | 1.5 | -0.000234 | -0.000234 |
| 0.045 | 1.5 | -0.000357 | -0.000359 |
| 0.045 | 1.0 | -0.000061 | -0.000060 |

Halving the step now changes the slope by less than 0.000002 per µm on
each mesh. Refining the crystal still changes the sign, and the last two
rows differ by a factor of six. A stable step size alone cannot establish
the physical derivative.

## Matched width comparison

Save the complex matrices and absorption operator at the nominal width and
at ±5 nm. Compare each Fourier order to every FEM mesh, including the shorter
spacer. The comparator checks that the tensors, geometry, incidence and
width steps match. It skips the analytic controls.

```bash
uv run --extra jax python -m benchmarks.validation.anisotropic_cell rcwa --case hbn --orders 3 4 5 6 --grid 64 64 --doublings 20 --width-steps-um 0.005 --output /tmp/rcwa-width.json
uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case hbn --meshes 0.14 --crystal-meshes 0.055 0.045 0.035 --width-steps-um 0.005 --shared-mesh --output /tmp/fem-width.json
uv run python -m benchmarks.validation.compare_widths /tmp/rcwa-width.json /tmp/fem-width.json
```

For crystal mesh 0.035, padding 1.5, the maximum absolute entry differences
over all three widths were as follows. The last column is the RCWA central
difference of transmitted s power for p incidence.

| Harmonics | Reflection | Transmission | Absorption | Slope (µm⁻¹) |
|---:|---:|---:|---:|---:|
| 49 | 0.09290 | 0.09436 | 0.12380 | 0.003310 |
| 81 | 0.04014 | 0.04025 | 0.07269 | 0.001217 |
| 121 | 0.03724 | 0.03717 | 0.06693 | 0.000789 |
| 169 | 0.17360 | 0.17123 | 0.18622 | 0.003525 |

FEM at crystal mesh 0.035 gives −0.000127 per µm at padding 1.5 and
−0.000268 at 1.0. Both disagree in sign with all four RCWA slopes.
At 169 harmonics even the RCWA 5 nm difference is far from the local
autodiff slope of 0.019528. Avoid using this order for design decisions.

### Higher-order FEM check

```sh
uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case hbn --element-order 3 --meshes .14 --crystal-meshes .065 .055 .045 --width-steps-um .005 --shared-mesh --output /tmp/cubic-width.json
```

The cubic curl elements use static condensation with reconstruction of
interior fields. Integrate the loss at order at least twice the element
order. The default quadrature left a spurious 0.0092 power imbalance
on the 0.065 mesh. Higher quadrature changes that diagnostic independently
of the transmission calculation. Rechecking all four nominal meshes
with sixth-order integration gave a maximum power imbalance of 1.17e−6.
The complex amplitudes were unchanged within 1e−10. Empty and homogeneous
film controls had maximum analytic errors of 1.36e−7 and 8.54e−7.

| Local mesh | Padding | Quadratic slope (µm⁻¹) | Cubic slope (µm⁻¹) |
|---:|---:|---:|---:|
| 0.065 | 1.5 | 0.000841 | 0.000048 |
| 0.055 | 1.5 | −0.000234 | −0.000026 |
| 0.045 | 1.5 | −0.000359 | 0.000160 |
| 0.045 | 1.0 | −0.000060 | −0.000419 |

At 0.045 changing element order reverses the slope at padding 1.5.
Changing padding also remeshes the crystal and reverses the cubic
slope. The observed spread cannot bound the continuum error. Keep
this case out of gradient regression targets.

### Hold the crystal mesh fixed while varying the spacer

```bash
uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case hbn --width-steps-um .005 --shared-mesh --element-order 1 --brick-cells 1 2 3 --output /tmp/brick1.json
uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case hbn --width-steps-um .005 --shared-mesh --element-order 2 --brick-cells 1 2 --output /tmp/brick2.json
```

For N cells through the height, use 2N across each lateral crystal
dimension, N between each sidewall and its periodic boundary and N
through 0.2 of adjacent vacuum on either side along z. Change only the
number of 0.1 layers of outer vacuum. Lengths here use the scaled FEM
unit of 4.136 µm. Average the tangential fields at the outer boundaries
and remove the spacer propagation phase. The shared mesh moves both
sidewalls by ±2.5 nm for the ±5 nm width difference. The optional NGSolve
test in `tests/test_width_validation.py` verifies the displaced volume
and second moments in x,y,z and compares integrated loss with port power.

| Element order | N | Slope at padding 1.5 (µm⁻¹) | Slope at padding 1.0 (µm⁻¹) |
|---:|---:|---:|---:|
| 1 | 1 | +0.00038305 | +0.00038304 |
| 1 | 2 | −0.00035081 | −0.00035080 |
| 1 | 3 | −0.00037150 | −0.00037149 |
| 2 | 1 | −0.00041444 | −0.00041444 |
| 2 | 2 | −0.00044313 | −0.00044313 |

The empty and homogeneous controls at N = 1 have maximum amplitude
errors below 0.00089 for order 1 and 0.0000027 for order 2. Use at
least 2p+2 for volume-loss quadrature on order-p bricks. Order 5
underestimates the loss by 0.01327 on the coarsest quadratic mesh.
Rechecking the four nominal quadratic cases at order 6 reduced the
largest imbalance to 6.90e−10. The port calculation is independent
of this loss quadrature. The largest slope change across spacers
was 1.67e−8 per µm. At padding 1.5 the two finest first-order and
quadratic results (N = 3 and 2 respectively) differ by 7.16e−5 per µm.
The finer meshes agree on a negative sign within this mesh family.
The coarsest mesh reverses sign at order 1. Refinement still changes
the magnitude and these samples cannot establish an error bound.

### Independent reciprocal width derivative

Use the same `rcwa-width.json` as above with the backward pass enabled.
The following runs work in separate environments. The first checks
the discrete derivative against moving-mesh finite differences. The
second computes the derivative directly without a width sweep.

```bash
uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case hbn --adjoint --element-order 1 --brick-cells 1 2 --brick-padding 0.4 --width-steps-um 0.0001 --shared-mesh --output /tmp/check.json
uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case hbn --adjoint --element-order 1 --brick-cells 3 4 --brick-padding 0.6 --output /tmp/adjoint.json
uv run python -m benchmarks.validation.compare_widths --adjoint /tmp/rcwa-width.json /tmp/adjoint.json
```

At normal incidence the discrete reciprocal problem has a complex
symmetric matrix. Reuse its factorization for a reverse s-polarized
launch from the output. Pair that field with the forward p field
without complex conjugation. The width displacement moves the two
y faces symmetrically, vanishes at the lateral period boundaries,
and tapers linearly in vacuum to zero at the ports. The finite
difference with `--adjoint --shared-mesh` uses this same taper.
This differs from the untapered historical mesh sweeps in vacuum.

Let D be the Jacobian of the displacement per µm of width. Pulling
back the curl and dielectric terms gives the respective derivatives
D + Dᵀ − tr(D)I and tr(D)ε − Dε − εDᵀ. Divide the paired weak-form
derivative by 2ik times the cell area to obtain dt_ps/dw with both
port phases removed. The power slope is 2 Re[conj(t_ps) dt_ps/dw].
The command records both derivatives and checks their consistency
when comparing with RCWA autodiff.

For N = 1 and 2 at padding 0.4 the largest discrepancy with ±0.1 nm
differences was 3.6e−8 per µm in complex amplitude derivative and
1.1e−10 per µm in power slope. This checks the derivative of each
discrete problem. It does not establish mesh convergence.

At padding 0.6 repeat the second command with
`--element-order 2 --brick-cells 1 2` and
`--element-order 3 --brick-cells 1 2`, retaining separate output files.

| Element order | N | Adjoint power slope (µm⁻¹) |
|---:|---:|---:|
| 1 | 3 | −0.00037147 |
| 1 | 4 | −0.00036252 |
| 2 | 1 | −0.00041588 |
| 2 | 2 | −0.00044313 |
| 3 | 1 | −0.00042949 |
| 3 | 2 | −0.00021393 |

The largest port versus volume power imbalance was below 1.6e−6.
The 181368-degree-of-freedom cubic run halves the slope magnitude
relative to the coarser cubic mesh. This sensitivity prevents treating
the first two element orders as an uncertainty interval. Meanwhile
the 49 through 169 harmonic RCWA autodiff slopes were all positive
(+0.003432, +0.001251, +0.000930 and +0.019528 per µm). The disagreement
therefore persists without a finite-difference step in either method.

### Sensitivity to mesh motion

An adjoint brick run with N ≥ 2 also computes a second derivative of
the same observable with a different mesh displacement. In both cases
the two sidewalls move at ±½ per unit full width and the displacement
vanishes at the ports. For the second calculation the central part of
the pillar stays fixed. The displacement increases linearly from an
existing mesh plane to each face. Both use the same nominal fields
and factorization. The continuum width derivative should be independent
of this internal motion. The difference measures one source of numerical
sensitivity and cannot bound all discretization errors.

```bash
for material in dielectric hbn; do
  uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case "$material" --adjoint --element-order 2 --brick-cells 2 --brick-padding 0.6 --output "/tmp/$material-motion.json"
done
uv run python -m benchmarks.validation.compare_widths --adjoint /tmp/rcwa-width.json /tmp/hbn-motion.json
```

| Case | Whole width (µm⁻¹) | Central half fixed (µm⁻¹) | Relative change in slope magnitude |
|---|---:|---:|---:|
| Dielectric | +0.002095830 | +0.002096071 | +0.012% |
| Tilted hBN | −0.000443128 | −0.000471716 | +6.45% |

The comparator reports both signed slopes, a sign reversal flag and
the magnitude of the change in complex amplitude derivative. The optional
NGSolve test checks both motions with ±0.1 nm differences on a graded
hBN mesh at order 1, N = 2 and padding 0.4.

### Edge refinement at fixed element count

```bash
for g in 1 1.5 2; do
  uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case hbn --adjoint --element-order 1 --brick-cells 3 4 --brick-padding 0.6 --grading "$g" --output "/tmp/graded-$g.json"
done
```

Raise normalized distances from each face to the exponent g, separately
inside the pillar and in adjacent vacuum. The outer z spacer is unchanged.
The default exponent 1 retains uniform subdivisions in each region.
At fixed N this trades interior resolution for finer interface spacing.

| Exponent | N = 3 slope (µm⁻¹) | N = 4 slope (µm⁻¹) |
|---:|---:|---:|
| 1 | −0.00037147 | −0.00036252 |
| 1.5 | −0.00031421 | −0.00036010 |
| 2 | −0.00032320 | −0.00056680 |

At N = 4 all three runs use 130152 degrees of freedom. The strongest
grading changes the magnitude by 56% from uniform spacing even though
the port versus volume power imbalance stays below 1.7e−6. All six
whole-width derivatives are negative. This mesh family alone cannot
establish the sign or a continuum uncertainty interval.

### Dielectric gradient control

Regenerate `dielectric_adjoint.json` from the repository root with

```bash
uv run --no-project --with ngsolve==6.2.2607 --with numpy python -m benchmarks.validation.anisotropic_cell fem --case dielectric --adjoint --element-order 2 --brick-cells 1 2 --brick-padding 0.6 --output benchmarks/validation/dielectric_adjoint.json
uv run --extra jax python -m benchmarks.validation.anisotropic_cell rcwa --case dielectric --orders 3 4 5 6 --grid 64 64 --doublings 20 --output /tmp/dielectric-grad.json
uv run python -m benchmarks.validation.compare_widths --adjoint /tmp/dielectric-grad.json benchmarks/validation/dielectric_adjoint.json
```

The quadratic N = 1 and N = 2 signed power derivatives are +0.00211053
and +0.00209583 per µm. A cubic N = 1 check gives +0.00209856 per µm.
The table compares JAX autodiff with quadratic N = 2.

| Harmonics | RCWA derivative (µm⁻¹) | Relative difference |
|---:|---:|---:|
| 49 | +0.00195750 | −6.60% |
| 81 | +0.00206094 | −1.66% |
| 121 | +0.00204700 | −2.33% |
| 169 | +0.00199957 | −4.59% |

The regression in `tests/test_external_reference.py` covers all four
orders with empirical tolerances. The agreement in sign is useful,
but increasing the Fourier order did not consistently reduce the
discrepancy. This control cannot validate the hyperbolic case.

### Diagnosing the hBN slope discrepancy

Run `compare_widths` above with the RCWA width file and `brick2.json`.
For each solver let m be the complex mean of the two endpoint values
of t_ps and d their complex centered difference divided by the full
width increment. The finite difference of power is exactly 2 Re(m* d),
where * denotes conjugation. The report checks this identity and splits
the RCWA (R) minus FEM (F) power slope into two additive terms.

- `from_mean_per_um` is Re[(m_R − m_F)* (d_R + d_F)].
- `from_derivative_per_um` is Re[(m_R + m_F)* (d_R − d_F)].

For ±5 nm, quadratic N = 2 and padding 1.5, the replay gives

| Harmonics | Absolute mean difference | Absolute d difference (µm⁻¹) | Mean term (µm⁻¹) | Derivative term (µm⁻¹) |
|---:|---:|---:|---:|---:|
| 49 | 0.01728 | 0.18672 | +0.000641 | +0.003112 |
| 81 | 0.00035 | 0.11632 | +0.000004 | +0.001656 |
| 121 | 0.00939 | 0.04380 | +0.000765 | +0.000467 |
| 169 | 0.00997 | 0.36281 | +0.004186 | −0.000218 |

At 81 harmonics the endpoint mean is close while its width response
disagrees. At 169 both complex quantities disagree and the signed
terms partially cancel. These terms depend on matching phase conventions.
They compare two discretizations and supply no bound on continuum error.

Repeat the forward calculation above with `--orders 7 8 9 10 --forward-only`
on each grid. Keep 20 doublings and ±5 nm. These are finite differences
of cross-polarized power per µm. No backward pass was run for these orders.

| Harmonics | 64 × 64 grid | 128 × 128 grid |
|---:|---:|---:|
| 225 | −0.00061341 | −0.00050998 |
| 289 | −0.00389745 | −0.00385854 |
| 361 | −0.00162408 | −0.00154052 |
| 441 | +0.00046783 | +0.00044546 |

Both grids show three consecutive negative slopes then a positive
one. At 441 on the finer grid the magnitude agrees within 1% with
the quadratic N = 2 estimate of −0.00044313 despite the reversed sign.
Comparisons must preserve the sign. The nominal amplitude regression
at 441 alone cannot qualify this gradient for optimization.

## Factorization and edge smoothing

At 49 harmonics, use `--orders 3 --grid 64 64 --doublings 20` as the baseline
for each `--case`. Change just one option per column. The metal fixture uses
synthetic principal permittivities (−8+i, −6+1.5i, −10+2i) in the same
rotated frame and geometry as the dielectric. The first five numerical
columns are width slopes in inverse µm. The last is the largest complex
amplitude change between smoothed and hard polygons at nominal width.

| Case | Normal | Laurent | Grid 96² | 16 doublings | Edge 0.04 | Hard check |
|---|---:|---:|---:|---:|---:|---:|
| dielectric | 0.001958 | 0.002603 | 0.001958 | 0.001958 | 0.001938 | 0.000231 |
| metal | 0.039925 | 0.030732 | 0.040018 | 0.039925 | 0.013014 | 0.051541 |
| hbn | 0.003432 | 0.011001 | 0.003091 | 0.003432 | 0.004670 | 0.007882 |

```bash
uv run --extra jax python -m benchmarks.validation.anisotropic_cell rcwa --case metal --orders 3 --grid 64 64 --doublings 20 --edge-width 0.04 --output /tmp/metal.json
```

The benchmark automatically reruns unfiltered geometry when smoothing is
requested. At this order the metal slope changes by about two thirds with
smoothing. Keep filtering opt-in and check more orders before drawing
conclusions about which rule performs best.

## MoO₃ layout origin

After running the 100-step converter example, reproduce the geometry
comparison from the repository root with

```bash
uv run --extra gdsfactory python -m benchmarks.validation.moo3_geometry examples/output/moo3_convergence.json
```

For the December design (ellipse radii 1.825029 and 1.688446 µm), at 855 cm⁻¹
and 81 harmonics, 48 and 64 unsnapped vertices gave cross-polarized powers
0.408426 and 0.408629. Snapping the latter to 1 nm gave 0.401954. Extraction
moves the origin by (0.242, 0.242) µm. With a fixed sampling grid this
changed the power to 0.743679. Anchoring the normal-field grid to the area
centroid and restoring harmonic phases reduced the translation error below
4 × 10⁻¹¹ for both polygons at 855, 907.5 and 910 cm⁻¹. The largest layout
error over 45 frequencies fell to 0.006472. The Fourier spread at 855 cm⁻¹
was still 0.37333 over 81, 121 and 225 harmonics.

## Finite-width strip modes

Compare a 960 × 560 nm core of index 2 with index 1.45 cladding at 1550 nm.
Both calculations use a 4 × 3.2 µm window. The Fourier method uses a
periodic window with 20 nm samples. Femwell uses first-order triangular
elements with its default outer boundary. Refine the window separately
before inferring isolated-guide accuracy.

```bash
uv run --no-project --with femwell==0.1.12 python -m benchmarks.validation.strip_modes fem
uv run --extra jax python -m benchmarks.validation.strip_modes fourier
```

| Method | Highest index | Second index |
|---|---:|---:|
| Femwell 40 nm | 1.707598 | 1.664263 |
| Femwell 20 nm | 1.707915 | 1.664450 |
| Fourier order 3 | 1.696603 | 1.663697 |
| Fourier order 5 | 1.711053 | 1.674202 |
| Fourier order 7 | 1.710220 | 1.673425 |

The second mode differs by 0.009 at order 7. These are development
checks. The agreement is insufficient for phase-sensitive device design.

## Staggered-grid modes and an independent tensor FEM check

Run the sparse Yee solve with the same strip as above. The FEM and Yee
calculations use different outer boundaries. Compare two window sizes
at fixed spacing to check the effect of periodic images.

```bash
uv run --extra jax python -m benchmarks.validation.strip_modes yee
uv run --extra jax python -m benchmarks.validation.rib_modes yee --sweep
uv run --no-project --with scikit-fem --with scipy python -m benchmarks.validation.rib_modes fem --sweep
```

| Strip grid | Window (µm) | First index | Second index |
|---|---|---:|---:|
| 40 nm | 4 × 3.2 | 1.707903 | 1.665387 |
| 40 nm | 4.8 × 4 | 1.707895 | 1.665368 |
| 20 nm | 4 × 3.2 | 1.707993 | 1.664760 |
| 20 nm | 4.8 × 4 | 1.707985 | 1.664741 |

The model rib uses a 1 µm wide ridge in a 400 nm X-cut film with a 200 nm
etch. The surrounding index is 1.444. At 1550 nm the optical axis lies
35° from propagation in the wafer plane. The comparison shares the material
function. The independent FEM implementation solves a quadratic electric
field eigenproblem with transverse Nédélec and longitudinal nodal elements
and natural outer boundaries. The Yee solve uses a periodic transverse mesh.
Polarization is the fraction of transverse electric intensity along y.
Repeat either rib command with `--window 5 4` to enlarge the window.

| Rib method | Window (µm) | First index | Second index | y fractions |
|---|---|---:|---:|---|
| FEM 50 nm | 4 × 3 | 1.828416 | 1.701434 | 0.9942, 0.1750 |
| Yee 50 nm | 4 × 3 | 1.828249 | 1.705268 | 0.9955, 0.1453 |
| FEM 25 nm | 4 × 3 | 1.829242 | 1.701759 | 0.9951, 0.1784 |
| Yee 25 nm | 4 × 3 | 1.829219 | 1.702857 | 0.9954, 0.1825 |
| FEM 25 nm | 5 × 4 | 1.829253 | 1.702189 | 0.9951, 0.2171 |
| Yee 25 nm | 5 × 4 | 1.829208 | 1.703151 | 0.9954, 0.2144 |

The fundamental mode is stable against changing the window at this scale.
The second mode's polarization shifts appreciably. Check its confinement
before using it in a compact model.

The `--sweep` option uses the fundamental mode and central differences at
±100 nm width and ±1° orientation. These are finite-interval responses,
not infinitesimal moving-boundary derivatives.

| Method | Width (µm⁻¹) | Orientation (degree⁻¹) |
|---|---:|---:|
| FEM 50 nm | 0.105018 | −0.00093908 |
| Yee 50 nm | 0.104414 | −0.00093837 |
| FEM 25 nm | 0.105283 | −0.00094066 |
| Yee 25 nm | 0.105086 | −0.00094056 |

For the slab limit, run the Yee benchmark with `--window 8 3 --steps 0.05
--angle 90` and vary `--width` through 1, 2 and 4 µm. The fundamental
indices 1.789060, 1.837188 and 1.855714 approach the uniform 400 nm
slab result 1.865144 from `modes.slab_modes`. The second branch changes
polarization across this sweep. Index ordering alone cannot track it.

### Independent mode tracking

```sh
uv run --no-project --with scikit-fem --with scipy --with jax==0.11.2 --with matplotlib python -m benchmarks.validation.rib_modes overlap
```

Area-average the three complex electric components on both FEM triangles
in each Yee cell. At 35° match the first two FEM modes against four Yee
candidates by absolute normalized electric-field inner product. Within
each solver track each branch to 34° and 36° using field overlap.
The slopes below are index changes per degree in the 4 × 3 µm window.

| Grid | Branch | Overlap | FEM slope | Yee slope |
|---|---:|---:|---:|---:|
| 50 nm | 1 | 0.999936 | −0.00093908 | −0.00093837 |
| 50 nm | 2 | 0.998054 | −0.00002155 | +0.00001114 |
| 25 nm | 1 | 0.999943 | −0.00094066 | −0.00094056 |
| 25 nm | 2 | 0.998215 | −0.00002360 | −0.00002212 |

The second-mode slope changes sign in the Yee refinement despite high
field overlap. The two fine-grid slopes still differ by 6.3% relative.
These overlaps compare shapes and exclude absolute power normalization.

### Moving rib walls

```sh
uv run --no-project --with scikit-fem --with scipy python -m benchmarks.validation.rib_modes fem --steps .05 .025 --boundary
uv run --extra jax python -m benchmarks.validation.rib_modes yee --steps .05 .025 .02 --boundary
```

For the 35° X-cut rib the independent FEM mesh moves both sidewalls
by half the requested width change and linearly adjusts the remaining
coordinates to fixed outer boundaries. This preserves mesh connectivity
even at subcell perturbations. The Yee calculation uses one nominal mode
per mesh and the interface integral documented in the modes guide.

| Nominal mesh | FEM ±10 nm | FEM ±2 nm | Yee sidewall slope (µm⁻¹) |
|---|---:|---:|---:|
| 50 nm | 0.104003 | 0.103998 | 0.106145 |
| 25 nm | 0.104638 | 0.104633 | 0.105590 |
| 20 nm | — | — | 0.105473 |

At 25 nm the sidewall estimate differs from the ±2 nm FEM slope by
0.91%. The FEM result itself shifts by 0.61% with mesh refinement.
The test suite also compares both polarizations of an isotropic slab
against width derivatives of the analytic dispersion relation.

## Finite slab grating

Run these commands from the repository root.

```sh
uv run --no-project --with scikit-fem --with scipy python -m benchmarks.validation.finite_grating fem --steps .1 .05
uv run --extra jax python -m benchmarks.validation.finite_grating fd --steps .05 .025 .0125
uv run --extra gdsfactory python -m examples.finite_grating_gdsfactory
uv run --extra jax python -m benchmarks.validation.grating_tolerances
```

At 1.55 µm the incident mode propagates along +x in a 400 nm slab
with indices 2.0 and 1.45. Six periods of 800 nm each have a 400 nm
ridge and a 100 nm top etch. Both solvers allow 1.5 µm beyond the
device ends and 1 µm above and below the slab before 1 µm absorbing
layers. Quadratic triangular FEM uses an analytic incident slab mode,
separate volume forcing and a direct Fourier sum. The finite difference
solver (FD) uses a discrete incident mode and FFT. Its scattered field
samples sit half a cell below the FEM observation line.

The guided amplitudes remove uniform lead propagation. Powers are
fractions of incident power for a centered 1.5 µm waist Gaussian and
an LP01 diameter cut with 1 µm radius and indices 1.52 and 1.44.

| Method | Polarization | Reflection | Transmission | Gaussian | LP01 cut |
|---|---|---|---|---:|---:|
| FEM 100 nm | TE | 0.02302−0.01067i | 0.71638−0.63726i | 0.010748 | 0.011057 |
| FEM 50 nm | TE | 0.02311−0.01041i | 0.72112−0.63779i | 0.010754 | 0.011063 |
| FD 25 nm | TE | 0.02322−0.00923i | 0.71980−0.63895i | 0.011139 | 0.011403 |
| FD 12.5 nm | TE | 0.02315−0.01010i | 0.72104−0.63812i | 0.010849 | 0.011148 |
| FEM 100 nm | TM | −0.00366−0.00154i | 0.70896−0.68339i | 0.000675 | 0.000891 |
| FEM 50 nm | TM | −0.00350−0.00144i | 0.71558−0.68187i | 0.000675 | 0.000892 |
| FD 25 nm | TM | −0.00276−0.00041i | 0.71656−0.68132i | 0.000707 | 0.000927 |
| FD 12.5 nm | TM | −0.00330−0.00117i | 0.71665−0.68120i | 0.000684 | 0.000903 |

The finest two methods agree within 0.002 in complex guided amplitude
and 1.3% relative in LP01 cut power. The TM transmission still moves
by about 0.007 between FEM meshes. These differences measure agreement
for one isotropic 2D device. They exclude lateral confinement and give
no bound on absolute fiber efficiency.

The GDS example widens the overlap aperture to 4 µm padding on each
side at 25 nm spacing. At 1500, 1550 and 1600 nm the centered normal
TE powers are 0.01655, 0.01140 and 0.00680. TM gives 0.00189, 0.000925
and 0.000423. At 1550 nm tilting the TE target from −10° through 0°
to +10° gives 0.02130, 0.01140 and 0.00114. Translating it by −0.5,
0 and +0.5 µm at normal incidence gives 0.01212, 0.01140 and 0.01105.

The guided TE table uses 1.5 µm padding. Direct solves at all 20
midpoints of the 5 nm intervals gave a maximum complex amplitude
interpolation error of 0.002042 at 1502.5 nm. The largest singular
value across the 21 samples was 0.97219 and the maximum difference
between through amplitudes was 0.0000091. Two identical devices in
SAX 0.18.2 agreed with the analytic multiple-reflection cascade on
the sampled grid. The circuit retains only the fundamental guided ports.

### Illustrative process variation

The tolerance script assumes independent global ridge width and etch
errors of −25, 0 and +25 nm with probabilities ¼, ½ and ¼ for each.
The pitch and ridge starts stay fixed. At 1550 nm require at least 1%
centered normal TE slice power and 90% guided through power. At both
25 and 12.5 nm spacing all three 75 nm etches miss the coupling target
and all three 125 nm etches miss the through target. All 100 nm etches
pass. Their combined probability is 50% under these assumptions. The
finer grid gives 1.103–1.114% slice power and 92.64–92.88% through for
the passing cases. This discrete example has no measured process data.

## Internal CPU and GPU batch suite

Use a Python environment with the package and JAX installed for the
intended device. Run the following separately on each host.

```bash
python -m benchmarks.validation.batch_suite --backend cpu benchmarks/output/batch-cpu.json
python -m benchmarks.validation.batch_suite --backend gpu benchmarks/output/batch-gpu.json
```

The runner starts a fresh interpreter per fixture. It covers the
four internal planar cases below and four batching strategies each
for the anisotropic film and binary grating. It checks double precision,
device identity, synchronized timings, independent power and thickness
derivative errors and, on GPU, positive peak device allocation for both
phases. The backend argument checks the actual default backend. It
does not change JAX device selection. The output is written only after
all twelve cases pass. Use a new path for each run to avoid confusing
a previous report with a failed attempt. The peak is cumulative within
each process, so the gradient figure includes the preceding forward run.
Keep external packages in the separate environments described below.

## Planar batch timing and gradient memory

Run each case in a fresh process. On a GPU host install the appropriate
JAX accelerator package in the same environment and confirm the backend
in the JSON. The CPU commands used here are

```sh
uv run --extra jax python -m benchmarks.validation.planar_batch bcm
uv run --extra jax python -m benchmarks.validation.planar_batch bcm --stack bilayer
uv run --extra jax python -m benchmarks.validation.planar_batch bcm --stack bilayer --chunk 256
uv run --extra jax python -m benchmarks.validation.planar_batch bcm --stack bilayer --chunk 256 --remat
uv run --no-project --with tmmax==1.1.4 --with jax==0.11.2 --with matplotlib python -m benchmarks.validation.planar_batch tmmax
uv run --no-project --with tmmax==1.1.4 --with jax==0.11.2 --with matplotlib python -m benchmarks.validation.planar_batch tmmax --stack bilayer
```

The shared task is s reflectance at 30° from air onto a lossless
180 nm film of index 2, optionally followed by a 270 nm film of index
1.375, on an index 1.5 substrate. The objective is mean reflectance
over 4096 wavelengths from 1450 to 1650 nm. A separate NumPy Fresnel
recursion and ±0.000001 µm thickness differences check each result.
The maximum absolute tolerances are 1e−5 in power and 1e−4 per µm in
each derivative. TMMax includes constant-index table interpolation in
its coherent kernel. BCM uses constant tensors and its general anisotropic
solver at 20 doublings. The two kernels use different precision.

Apple M5 CPU, macOS 27.3 arm64, Python 3.12.14, JAX and jaxlib 0.11.2.
Times are first synchronized call including compilation / median of five
warm calls. Memory is cumulative peak process RSS after the gradient
run, including compilation. Temporary bytes are compiler estimates
for the gradient executable. The script also reports samples per second
and device peaks where available.

| Stack and solver | Forward (ms) | Gradient (ms) | RSS (MB) | Temp (MB) | Maximum power / slope error |
|---|---:|---:|---:|---:|---:|
| Single, TMMax 1.1.4 float32 | 228 / 1.73 | 223 / 3.04 | 332 | 1.11 | 1.39e−7 / 5.14e−8 |
| Single, BCM float64 | 353 / 121 | 563 / 286 | 445 | 122 | 8.89e−16 / 7.92e−12 |
| Bilayer, BCM float64 | 506 / 230 | 964 / 570 | 582 | 237 | 8.89e−16 / 1.03e−11 |
| Bilayer, BCM chunks of 256 | 563 / 275 | 1302 / 707 | 617 | 250 | 8.89e−16 / 1.03e−11 |
| Bilayer, BCM chunks of 256 with checkpointing | 575 / 281 | 1229 / 714 | 382 | 14.8 | 8.89e−16 / 1.03e−11 |

For this batch, chunking alone retained intermediates across chunks.
Checkpointing reduced the estimated gradient temporary storage about
16-fold relative to the original batch and increased warm gradient time
by about 25%. A repeat gave 370 MB RSS and 743 ms. Measure the trade-off
on the target workload before enabling this strategy.

The TMMax 1.1.4 bilayer run failed both accuracy thresholds (0.07506
and 0.61098 per µm). At 1550 nm its coherent kernel gave 0.25320 versus
0.32412 from the recursion. A diagnostic below isolates a difference
between applying its second scan step and multiplying the two individual
layer matrices. The installed kernel builds a matrix with a trailing
singleton dimension. Exclude these bilayer timings from comparisons.

```python
import jax.numpy as jnp
from tmmax.cascaded_matmul import coh_matmul

identity = jnp.eye(2, dtype=jnp.complex64)
first = jnp.array([1.412981, 0.20377666, 1.2037766], dtype=jnp.complex64)
second = jnp.array([1.4018985, -0.04947707, 0.95052296], dtype=jnp.complex64)
a, _ = coh_matmul(identity, first)
b, _ = coh_matmul(identity, second)
combined, _ = coh_matmul(a, second)
print((a @ b)[0, 1], combined[0, 1])  # 0.21904+0.01190j vs 0.13484+0.00149j
```

## Matched anisotropic and periodic batches

These commands exercise one solver per fresh process. Run at the repository
root. The external backends remain isolated from the package dependencies.

```sh
uv run --extra jax python -m benchmarks.validation.matched_batch bcm --size 4096
uv run --extra jax python -m benchmarks.validation.matched_batch rcwa --size 128 --order 3
uv run --no-project --with torch==2.9.1 --with 'difftmm @ git+https://github.com/AI4Optics/DiffTMM@7671270bf6c08ba377c380d1c512def80e21659e' --with matplotlib --with jax==0.11.2 python -m benchmarks.validation.matched_batch difftmm --size 4096
uv run --no-project --with fmmax==1.7.1 --with matplotlib --with jax==0.11.2 python -m benchmarks.validation.matched_batch fmmax --size 128 --order 3
```

Both problems use a 370 nm layer between air and an index 1.5 substrate.
Report the spectrum from 1450 to 1650 nm and the derivative of its mean
with respect to thickness in µm. As in the isotropic benchmark the checks
require absolute errors below 1e−5 in power and 1e−4 per µm in slope.
The reference slopes use central differences with a 1e−6 µm half-step.

- The film converts s to p on reflection at normal incidence. Its
  extraordinary axis lies 30° from x in the interface plane. The ordinary
  and extraordinary indices are 2.2 and 2.0. Two scalar Airy amplitudes
  rotated to lab axes give the independent solution. The benchmark checks
  the rotated tensor before timing [DiffTMM](https://github.com/AI4Optics/DiffTMM).
- The binary grating reflects s into s at 15° incidence. It has index 2
  ridges in air, 50% fill and 800 nm pitch. Compare specular power with
  seven retained harmonics. [FMMAX](https://github.com/mfschubert/fmmax)
  uses 2048 samples and FFT factorization. The NumPy reference directly
  solves the scalar Fourier eigenproblem with analytic coefficients and
  matches both interfaces in one linear system. This checks the truncated
  problem. Higher harmonic counts are needed to assess convergence.

Apple M5 CPU, macOS 27.3 arm64, Python 3.12.14. JAX and jaxlib 0.11.2
use float64 inputs. DiffTMM 0.2.0 uses PyTorch 2.9.1 with float32 inputs
and complex64 tensors. First call includes any compilation during the
call. Warm time is the median of five synchronized calls. Setup and
reference calculation are outside the timer. Peak RSS includes both.
These are workload measurements with different precision and kernels.

| Solver | First / warm forward (ms) | First / warm gradient (ms) | Warm samples/s forward / gradient | Peak RSS (MB) | Max power / slope error |
|---|---:|---:|---:|---:|---:|
| BCM | 373 / 119 | 525 / 249 | 34494 / 16431 | 440 | 3.91e−17 / 6.79e−12 |
| DiffTMM | 9.08 / 4.02 | 45.3 / 26.5 | 1019698 / 154365 | 272 | 1.05e−8 / 1.84e−8 |
| RCWA | 652 / 41.7 | 802 / 104 | 3071 / 1231 | 614 | 1.37e−15 / 5.61e−11 |
| FMMAX | 1194 / 5.66 | 394 / 7.15 | 22611 / 17913 | 388 | 4.29e−8 / 5.44e−7 |

### Gradient accumulation

Repeat the BCM command with `--chunk 256` and the RCWA command with
`--chunk 16`. Run each once with chunking alone, once adding `--remat`
and once adding `--accumulate`. The latter differentiates each block
inside the loop and sums the derivatives using `batching.mean_value_and_grad`.
Temporary storage is the compiler estimate for the gradient executable.

| Case | Warm gradient (ms) | Peak RSS (MB) | Temporary storage (MB) |
|---|---:|---:|---:|
| BCM full | 249 | 440 | 122 |
| BCM chunk | 316 | 482 | 125 |
| BCM checkpoint | 484 | 334 | 7.61 |
| BCM accumulate | 289 | 333 | 7.62 |
| RCWA full | 104 | 614 | 186 |
| RCWA chunk | 137 | 653 | 204 |
| RCWA checkpoint | 129 | 487 | 23.5 |
| RCWA accumulate | 127 | 464 | 23.5 |

All variants passed the same accuracy criteria. On the five-frequency
MoO₃ example, two Adam steps at 81 harmonics with `--chunk-size 2`
reproduced all six design parameters and both objective values to within
1e−8 of the full batch. This checks the optimizer implementation only.
The separate resolution checks remain necessary.

No accelerator was visible on this host. On a GPU host use environments
with the accelerator builds installed, run the same modules and verify
the reported backend. The JSON includes peak device allocation when
the backend provides it. A null value indicates missing telemetry.

## Periodic Fourier modes and finite ports

Run `uv run --extra jax python -m benchmarks.validation.fourier_ports`.
The device, reference planes and FEM amplitudes are those of the
six-ridge case above. The Fourier solver uses 2M+1 harmonics across
the height and a cubic complex stretch in each absorbing strip.
Absolute errors below remove the uniform numerical lead phase from
transmission. The unabsorbed calculation balances all propagating
channel powers but suffers from radiation returning across the box.

| Height (µm) | M | Strip (µm) | TE reflection | TE transmission | TM reflection | TM transmission |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 30 | 0 | 0.00857 | 0.03521 | 0.00151 | 0.00697 |
| 12 | 60 | 0 | 0.02408 | 0.04009 | 0.00436 | 0.00963 |
| 6 | 30 | 1.5 | 0.000067 | 0.000453 | 0.000083 | 0.005169 |
| 6 | 60 | 1.5 | 0.000016 | 0.000313 | 0.000025 | 0.000519 |
| 8 | 80 | 2 | 0.000016 | 0.000313 | 0.000025 | 0.000521 |
| 8 | 120 | 2 | 0.000022 | 0.000327 | 0.000024 | 0.000646 |
| 10 | 150 | 2.5 | 0.000022 | 0.000326 | 0.000024 | 0.000644 |

The periodic estimate below uses the field multiplier λ from the
one-cell scattering eigenproblem, raising |λ| to twice the period
count. The finite Fourier calculation cascades all channels before
projecting onto the slab fundamental. Compare both launch directions
with the 25 nm finite-difference solver at 1550 nm. The final column
is the largest complex entry error between finite two-port matrices,
including the propagation phase.

| Periods | Polarization | Periodic power | Finite Fourier | Finite difference | Matrix error |
|---:|---|---:|---:|---:|---:|
| 1 | TE | 0.98894 | 0.97786 | 0.97762 | 0.00027 |
| 1 | TM | 0.99792 | 0.99038 | 0.99044 | 0.00033 |
| 3 | TE | 0.96717 | 0.95679 | 0.95631 | 0.00080 |
| 3 | TM | 0.99378 | 0.98075 | 0.98064 | 0.00061 |
| 6 | TE | 0.93542 | 0.92733 | 0.92638 | 0.00167 |
| 6 | TM | 0.98760 | 0.97768 | 0.97765 | 0.00125 |
| 12 | TE | 0.87501 | 0.86754 | 0.86578 | 0.00320 |
| 12 | TM | 0.97535 | 0.96585 | 0.96555 | 0.00250 |

The GDS example checks the Fourier two-port against every exported TE
sample before saving. The largest complex entry difference over the
21 samples was 0.001793 at 1500 nm, below the 0.005 example tolerance.
The separate 20 midpoint checks test interpolation of the sampled table.

## Anisotropic strip to fiber butt joint

Use a 960 × 560 nm strip with ε = 4I − 0.35 uuᵀ and u at 35° from
propagation in the xy plane. At 1550 nm a circular fiber of radius
480 nm and index 1.85 meets its end face. Both claddings have index
1.45. The second case moves the fiber 320 nm along y.

```sh
uv run --no-project --with scikit-fem --with scipy python -m benchmarks.validation.butt_joint fem
uv run --extra jax python -m benchmarks.validation.butt_joint fourier --orders 6 8 10
uv run --extra jax python -m benchmarks.validation.butt_joint fourier --window 5.6 --orders 11
uv run --extra jax python -m benchmarks.validation.butt_joint yee --window 3.2 --steps .16 .12 --dz .14
uv run --extra gdsfactory python -m examples.fiber_joint_gdsfactory
```

The isolated step-index HE11 characteristic equation gives 1.630892.
The two fiber modes on the 20 nm mixed-element FEM mesh have indices
1.631175 and 1.631140. The corresponding order-10 Fourier pair gives
1.632523. The small FEM splitting reflects the triangular discretization.
The independent FEM quadrature integrates both transverse fields over
the entire facet, with the magnetic trace from the curl of E. A flux
Gram matrix accounts for the choice of fiber polarization basis.

| Method | Centered squared overlap, modes 1 / 2 | Offset squared overlap, modes 1 / 2 |
|---|---|---|
| FEM 40 nm | 0.97164 / 0.99489 | 0.70469 / 0.72872 |
| FEM 20 nm | 0.97151 / 0.99487 | 0.70374 / 0.72855 |
| Fourier 6 | 0.97220 / 0.99374 | 0.70729 / 0.72427 |
| Fourier 8 | 0.97127 / 0.99252 | 0.70691 / 0.72366 |
| Fourier 10 | 0.97140 / 0.99277 | 0.70610 / 0.72485 |
| Fourier 11, 5.6 µm | 0.97128 / 0.99270 | 0.70689 / 0.72362 |

The default 4 µm square window uses 20 nm material samples for the Fourier
calculation. Order M retains (2M+1)² transverse harmonics. The two strip
indices at order 10 are 1.68407 and 1.66741 against FEM 1.68201 and
1.65965. The higher mode remains more sensitive to discretization.

### Scattering at the facet

The staggered check uses a separate Yee operator and solves for the
interface electric field via the two surface admittances. It integrates
reflected flux directly and projects onto outgoing fiber modes. It
uses 32 × 32 subcell samples for the fiber material in each cell.
Widths are rounded to even cell counts to keep the strip aligned.
The two Yee windows are 3.20 × 3.08 and 3.12 × 3.08 µm. These are
coarse checks with a different radiation discretization.

| Method | Centered guided power, modes 1 / 2 | Offset guided power, modes 1 / 2 |
|---|---|---|
| Yee 160 × 140 nm | 0.96583 / 0.98623 | 0.69486 / 0.71635 |
| Yee 120 × 140 nm | 0.96595 / 0.98578 | 0.69615 / 0.71897 |
| Fourier 6 | 0.97529 / 0.99057 | 0.70542 / 0.71771 |
| Fourier 8 | 0.97474 / 0.99010 | 0.70400 / 0.71821 |
| Fourier 10 | 0.97474 / 0.99014 | 0.70319 / 0.71922 |
| Fourier 11, 5.6 µm | 0.97274 / 0.98990 | 0.70244 / 0.71937 |

The first centered mode has reflected power 0.00161 at Fourier order 8,
0.00216 on the larger window and 0.00379 on the second Yee mesh.
Agreement in guided transmission within one percentage point here
does not establish accurate small reflections. Power conservation and
reciprocity apply to the full propagating matrix including box modes.
Tests also exercise the normal-incidence Fresnel limit, an identical
anisotropic joint and a two-polarization SAX cascade. This 3D model
only addresses an abrupt joint between longitudinally uniform leads.

## Vector surface grating

Run `uv run --extra jax python -m benchmarks.validation.vector_grating`.
The strip and cladding match the butt joint above. Etch 160 nm from
the top of each groove, with six 800 nm periods and 50% fill. Launch
1 W in the highest-index mode at 1550 nm. The monitor at z = 1.02 µm
projects the scattered field onto a y-polarized radial LP01 target
centered at (2.4,0) µm with the same indices and radius as the slab test.
The script reports box width and height, orders, absorber thickness,
padding samples per end, two indices, same-mode reflected and transmitted
powers, upward, downward and projected powers. The material grid is 40 nm
and monitor dx is 25 nm. Here the monitor covers just the grating.

| Box (µm) | Orders | Absorber (µm) | Through (W) | Up (W) | Down (W) | Projected (mW) |
|---|---|---:|---:|---:|---:|---:|
| 4 × 4 | 4,6 | 0.92 | .91331 | .04007 | .000650 | 5.102 |
| 4 × 4 | 5,8 | 0.92 | .90736 | .03934 | .000047 | 5.075 |
| 4 × 4 | 6,10 | 0 | .95488 | .04229 | .034356 | 1.676 |
| 4 × 4 | 6,10 | 0.92 | .90768 | .03933 | .000034 | 4.942 |
| 5.6 × 4 | 8,10 | 0.92 | .90693 | .03910 | .000062 | 5.026 |
| 4 × 4.8 | 6,12 | 1.24 | .90687 | .03940 | .000028 | 4.965 |
| 5.6 × 4.8 | 8,12 | 1.24 | .90701 | .03935 | .000062 | 5.068 |

At orders 4,6 with absorption, adding 0.75, 1.5, 3 and 6 µm to
each end gives 4.949, 4.970, 4.965 and 4.967 mW. Total upward power
moves from 40.07 to 45.58 mW across the full padding sweep. Lateral
images remain. Neither power balance nor agreement across these boxes
validates the absolute efficiency of an isolated 3D grating.

`tests/test_vector_grating.py` checks the independent slab FEM fixture
above with a 6 µm vertical box, 1.5 µm absorbers and monitor padding,
10 nm vertical samples and a plane 5 nm below the FEM observation line.
The layered inverse rule enforces continuity of normal displacement
in the Fourier projection. Convert the TM target from Hy to Ex per
plane wave and flip the TM reflected amplitude to compare Hy.

| Polarization | Vertical order | De-embedded transmission | LP01 cut |
|---|---:|---|---:|
| TE | 30 | .721105−.638204i | .011132 |
| TE | 60 | .721438−.637829i | .011069 |
| TM | 30 | .712087−.685784i | .000911 |
| TM | 60 | .716081−.681835i | .000894 |

Direct projection at order 60 gave .000944 for TM. With the inverse
rule, both order-60 powers agree with 50 nm FEM within 0.2% relative.
This check applies only to the single-y-sample layered limit.

## Independent 3D grating check with Meep

Use the [single-prism check](#single-prism-reference) for new runs.
The commands below reproduce the earlier mask-based diagnostics.
The 25 cells/µm mask failed a material check and is excluded from
reference values.

Use an isolated environment for the FDTD runs. The example below uses
conda-forge Meep 1.36.0, Python 3.12 and the serial build. Run the
analysis in the repository environment with the JAX extra.

```bash
conda create -n ho-meep -c conda-forge python=3.12 'pymeep=1.36.0=nompi*' scipy pytest
for r in 10 15 20 25; do
  conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --mask --resolution "$r" "/tmp/gr$r.npz"
done
for r in 10 15; do
  conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --mask --resolution "$r" --lateral "/tmp/gr${r}l.npz"
done
uv run --extra jax python -m benchmarks.validation.compare_grating /tmp/gr10.npz /tmp/gr15.npz /tmp/gr20.npz /tmp/gr25.npz /tmp/gr10l.npz /tmp/gr15l.npz
for fill in 0.375 0.625; do
  for r in 15 20; do
    conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --mask --resolution "$r" --fill "$fill" "/tmp/f$fill-$r.npz"
  done
  uv run --extra jax python -m benchmarks.validation.compare_grating --fill "$fill" "/tmp/f$fill-15.npz" "/tmp/f$fill-20.npz"
done
```

Meep constructs the rotated lossless tensor and etched blocks independently.
An MPB fundamental source launches a pulse centered at 1550 nm. Record
the complex tangential fields in the cladding and at a transverse plane
1.6 µm beyond the device. Normalize by the straight-guide power at that
plane and project onto the straight output using the symmetrized flux.
Subtract the straight fields on the upper monitor. Both methods sample
a 7.8 × 4 µm aperture at z = 1.02 µm. The 15 cells/µm grid includes
one x endpoint and excludes the other. For the field comparison, linearly
interpolate the Fourier solution at Meep points and remove one global
phase across Ex, Ey, Z₀Hx and Z₀Hy. The independent Cartesian plane-wave
sum uses the same LP01 target as the production FFT. The printed columns
are transmission power, phase relative to a straight guide, upward and
downward powers, then y-polarized projections at −0.4, 0 and +0.4 µm.
All powers refer to a 1 W launch.

| 400 nm ridge | Guided T | Phase (rad) | Up (mW) | Center (mW) | Field correlation | Relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| Fourier 6,10 | .90768 | −.7510 | 43.49 | 4.815 | 1 | 0 |
| Meep 10/µm periodic | .91477 | −.7782 | 37.61 | 4.419 | .9790 | .215 |
| Meep 15/µm periodic | .90816 | −.7794 | 44.44 | 5.279 | .9921 | .126 |
| Meep 20/µm periodic | .90951 | −.7542 | 42.05 | 4.599 | .9956 | .094 |
| Meep 25/µm periodic | .92429 | −.7029 | 36.56 | 4.081 | .9957 | .126 |
| Meep 10/µm lateral PML | .91488 | −.7775 | 36.11 | 4.444 | .9645 | .284 |
| Meep 15/µm lateral PML | .90809 | −.7789 | 42.89 | 5.343 | .9786 | .207 |

Field comparisons use the periodic Fourier solution throughout. At 15/µm
adding 1 µm of lateral PML beyond each edge of the same monitor raises
the centered power by 1.2% and lowers measured upward power by 3.5%.
The through change is below 0.0001. These numbers include the change
in lateral boundary treatment and source truncation. They apply to this
aperture and synthetic geometry only. The 15 to 20/µm centered power
shift is 12.9%. The high field correlation still permits a 9.4% relative
field error at 20 cells/µm and 12.6% at 25 cells/µm. The table uses
a post-source time of 35. Absolute efficiency remains uncertain.

### Cost of ranking layouts

Run `uv run --extra jax python -m benchmarks.validation.grating_screen`.
On the M5 CPU, the three widths took a median 2.094 s separately and
0.827 s with shared section modes. These are three warm repeats in
alternating order, with concurrent FDTD work. Both paths use complex128,
orders 4,6, a 40 nm transverse grid, 25 nm monitor spacing and 1.5 µm
padding. The script compares all guided amplitudes and tangential fields.
This measures the solve alone. It excludes GDS extraction and beam
projection. It cannot establish a speed ratio to a broadband FDTD run.

### Does the screen preserve a design decision?

Each entry is the minimum projected power in mW over −0.4, 0 and
+0.4 µm lateral offsets at the grating midpoint for a 1 W launch.
The GDS example uses the first row. All Meep rows use periodic sides.

| Method | 300 nm | 400 nm | 500 nm |
|---|---:|---:|---:|
| Fourier 4,6 integrated | 3.198 | 3.933 | 3.549 |
| Fourier 4,6 | 3.234 | 3.975 | 3.586 |
| Fourier 6,10 | 3.099 | 3.848 | 3.507 |
| Meep 15/µm | 3.242 | 4.237 | 3.869 |
| Meep 20/µm | 2.967 | 3.675 | 3.394 |

The highest minimum is at 400 nm in all five rows. The largest
guided transmission is at 500 nm instead. The ranking is useful
for selecting a candidate to refine in this example. Coupling into
this target is below 1% throughout. This is a synthetic test of the
screen, with no claim of a useful production coupler efficiency.

### Separate time, aperture and grid placement

Use the unshifted files above, then repeat at twice the post-source
time and with the source, geometry and monitors translated together
by half a vertical cell relative to the mesh. The absorbers stay fixed.
`--apertures` crops the original fields to 4.8, 5.8, 6.8 and 7.8 µm
along x and recomputes the propagating spectrum and beam norm.

```bash
for r in 15 20; do
  conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --mask --resolution "$r" --decay 70 "/tmp/gr${r}long.npz"
  conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --mask --resolution "$r" --shift-cells .5 "/tmp/gr${r}shift.npz"
  uv run --extra jax python -m benchmarks.validation.compare_grating --apertures "/tmp/gr$r.npz" "/tmp/gr${r}long.npz" "/tmp/gr${r}shift.npz"
done
```

| Cells/µm | Original mask (mW) | Longer decay (mW) | Shifted (mW) | Original cropped to 6.8 µm (mW) |
|---:|---:|---:|---:|---:|
| 15 | 5.279 | 5.236 | 4.835 | 5.283 |
| 20 | 4.599 | 4.617 | 4.668 | 4.602 |

Doubling the time changes the centered estimate by less than 0.9%
at either resolution. Extending the aperture from 6.8 to 7.8 µm
changes it by less than 0.1%. Moving the structure relative to the
grid changes the 15 cells/µm answer by 8.4% and reduces the discrepancy
between resolutions to 3.5%. The source, absorber separation and
monitor interpolation also enter this shift test.

### Geometrically equivalent Meep inputs

Use three descriptions of the same ideal grating to check sensitivity
to the sampled interfaces. The original mask removes grooves by overwriting
the upper 160 nm with cladding. Extend the mask upward by 200 nm into
identical cladding with `--overcut .2`. Alternatively, `--split` draws
a 400 nm base plus 160 nm ridges and splits the reference guide at
the same height. Both lead and device geometries are invariant in
the continuum. Intersecting and coincident block faces can produce
different discrete material samples.

```bash
for r in 15 20; do
  conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --resolution "$r" --split "/tmp/gr${r}matched.npz"
  conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --resolution "$r" --overcut .2 "/tmp/gr${r}ext.npz"
  uv run --extra jax python -m benchmarks.validation.compare_grating --apertures "/tmp/gr${r}matched.npz" "/tmp/gr${r}ext.npz"
done
```

| Cells/µm | Original mask (mW) | Extended mask (mW) | Split blocks (mW) |
|---:|---:|---:|---:|
| 15 | 5.279 | 5.417 | 4.344 |
| 20 | 4.599 | 4.627 | 4.839 |

The extended mask alone moves the 15 cells/µm result by 2.6%.
The split-block shift changes sign between resolutions. This test
also changes how the reference guide is discretized. At 25 cells/µm
the original mask result falls again to 4.081 mW despite nominal alignment
of the physical interfaces on a 40 nm mesh. The onset of convergence
is unresolved. Do not treat the 20 cells/µm result as ground truth.

### Single-prism reference

The default Meep fixture extrudes one x,z polygon along y. The same
construction produces the straight reference, with no grooves. This
avoids internal interfaces and coincident mask faces. Use the environment
above with pytest installed for the optional geometry tests.

```bash
conda run -n ho-meep python -m benchmarks.validation.grating_material
conda run -n ho-meep python -m pytest -q -o addopts='' tests/test_grating_material.py
for r in 15 20 25; do
  conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --resolution "$r" "/tmp/gr${r}prism.npz"
done
conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --resolution 25 --overcut .2 /tmp/gr25ext.npz
uv run --extra jax python -m benchmarks.validation.compare_grating /tmp/gr15prism.npz /tmp/gr20prism.npz /tmp/gr25prism.npz /tmp/gr25ext.npz
```

The material check reads diagonal inverse-permittivity entries on
the three staggered electric grids in a smaller box with the same
grid origin modulo one cell. It checks one interior period. In the
flat regions it compares the normal entry with the volume average
of inverse permittivity at the horizontal interface. In the groove
it checks every component more than half a cell inside the glass.

At 25 cells/µm the original mask has an erroneous tangential layer
at z = 0.28 µm. For example the y entry at (0.52, 0.02, 0.28) µm
is 0.3343 instead of 1/1.45² = 0.4756. Its averaging cell lies
entirely in glass. Extending the mask above the strip or using a
single prism removes the layer. At 15, 20 and 25 cells/µm the prism
has zero detected glass error and maximum absolute planar normal
entry error below 0.000003. This does not test every tensor entry
near corners.

| Geometry | Cells/µm | Guided T | Phase (rad) | Up (mW) | Center (mW) | Field correlation | Relative L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prism | 15 | .91012 | −.7694 | 42.27 | 4.824 | .9944 | .106 |
| Prism | 20 | .90876 | −.7602 | 42.78 | 4.743 | .9960 | .089 |
| Prism | 25 | .90943 | −.7584 | 42.31 | 4.604 | .9965 | .085 |
| Extended mask | 25 | .90964 | −.7546 | 42.64 | 4.791 | .9961 | .089 |

Relative to the single prism at 25 cells/µm the extended mask
changes centered power by 4.1%, versus 11.4% for the legacy mask.
The prism change from 20 to 25 cells/µm is 2.9%. The Fourier 6,10
result is 4.6% above the finest prism value and differs by 0.00175
in guided power. The upper monitor projections at lateral positions
−0.4, 0 and +0.4 µm are 3.679, 4.604 and 3.781 mW for that prism.
The numerical tests check this particular device. Differences between
geometries and grids remain too large to infer absolute efficiency
to percent accuracy.

### Grating corner check

The flat-interface test misses errors where two or three faces meet.
For each electric sample, intersect a cube of side one grid step with
the exact six-period core to obtain its material fraction. For positive
lossless dielectrics the diagonal of a locally homogenized inverse
tensor should lie between the same diagonals of the inverse mean
permittivity and the mean inverse permittivity. Compute the two
averages in the principal frame and rotate back. This checks consistency
with local volume averaging, without assuming a unique corner normal.
It cannot validate off-diagonal entries or optical convergence.

At 25 cells/µm the cube centered at (0.4, 0.02, 0.28) µm contains
25% core. The extended mask gives the bulk core yy inverse value
0.25789 there. The prism gives 0.39255. Using 1e−5 absolute tolerance,
the extended mask fails at 114, 152 and 118 diagonal samples in the
interior test period at 15, 20 and 25 cells/µm. The prism passes
all three. Moving x and z by half a cell at 25 cells/µm reduces the
mask count to 36 and removes all yy failures in that period.

```bash
conda run -n ho-meep python -m benchmarks.validation.grating_material --resolutions 25 --shift .5 0 .5
conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --resolution 25 --shift-x .5 --shift-cells .5 /tmp/gr25xzprism.npz
conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --resolution 25 --shift-x .5 --shift-cells .5 --overcut .2 /tmp/gr25xzext.npz
conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --resolution 25 --overcut .2 --repair /tmp/gr25bounds.npz
uv run --extra jax python -m benchmarks.validation.compare_grating /tmp/gr25xzprism.npz /tmp/gr25xzext.npz /tmp/gr25bounds.npz
```

The shift moves both the reference and etched runs, including the
source and monitors. Stored coordinates are relative to the device.
As a separate experiment, `--repair` changes only outlying diagonal
entries near the grooves to the midpoint between the bounds. It uses
the serial Meep 1.36.0 HDF5 layout and h5py. A temporary structure is
loaded before field initialization. The midpoint is a diagnostic
choice with no claim to be the exact corner response. Keep the single
prism as the reference.

Compare each pair with matching grid offsets. The output includes
the three projections in mW, their signed relative changes, the
absolute through-power change and the wrapped phase difference.

```bash
uv run python -m benchmarks.validation.compare_grating --geometry /tmp/gr25prism.npz /tmp/gr25ext.npz
uv run python -m benchmarks.validation.compare_grating --geometry /tmp/gr25xzprism.npz /tmp/gr25xzext.npz
uv run python -m benchmarks.validation.compare_grating --geometry /tmp/gr25prism.npz /tmp/gr25bounds.npz
```

| Grid at 25 cells/µm | Geometry | Guided T | Phase (rad) | −400 nm (mW) | Center (mW) | +400 nm (mW) |
|---|---|---:|---:|---:|---:|---:|
| Original | Prism | .90943 | −.75835 | 3.679 | 4.604 | 3.781 |
| Original | Extended | .90964 | −.75464 | 3.832 | 4.791 | 3.936 |
| Original | Extended with midpoint replacement | .90930 | −.76010 | 3.682 | 4.607 | 3.784 |
| Half step x,z | Prism | .90675 | −.75686 | 3.744 | 4.684 | 3.848 |
| Half step x,z | Extended | .90671 | −.75686 | 3.749 | 4.689 | 3.853 |

The unshifted diagnostic changes 252 xx, 492 yy and 96 zz entries
across all six periods. This reduces the centered discrepancy from
4.077% to 0.073% and the largest of the three discrepancies to 0.087%.
The change isolates the effect of outlying diagonals while leaving
off-diagonal coefficients unchanged. The same check flags zero entries
in the prism. The shifted pair differs by 0.108% at center and at most 0.130%
over the three lateral offsets. The prism itself shifts by 1.74%
at center, and the Fourier result exceeds the shifted prism by 2.79%.
Agreement between the two geometries on this particular grid cannot
establish percent-level absolute accuracy.

### Separate Fourier order from transverse sampling

```bash
uv run --extra jax python -m benchmarks.validation.vector_grating --cells
uv run --extra jax python -m benchmarks.validation.compare_grating --integrate-cells --order 10 14 /tmp/gr25prism.npz /tmp/gr25xzprism.npz
```

For each harmonic difference (u,v) the exact integral of a constant
pixel multiplies the center-sampled coefficient by sinc(u/ny) sinc(v/nz)
using normalized sinc. The integration also covers the sampled absorber.
With the same 7.8 µm aperture and 0.92 µm absorber, subdivide each pixel
into 3 × 3 to keep the monitor at 1.02 µm. The absorber profile and
fiber target are resampled. The strip and groove boundaries stay fixed.

| Orders | Step (nm) | Projection | Guided T | Center (mW) |
|---|---:|---|---:|---:|
| 6,10 | 40 | Center | .907679 | 4.81477 |
| 6,10 | 13⅓ | Center | .908119 | 4.77402 |
| 6,10 | 40 | Integrated | .908170 | 4.76891 |
| 6,10 | 13⅓ | Integrated | .908173 | 4.76895 |
| 7,11 | 40 | Integrated | .908500 | 4.80564 |
| 8,12 | 40 | Integrated | .908530 | 4.72376 |
| 9,13 | 40 | Integrated | .908623 | 4.66177 |
| 10,14 | 40 | Integrated | .908739 | 4.66333 |

The integrated 6,10 result changes by 0.00085% on subdivision.
The 10,14 projection differs from the original and shifted 25 cells/µm
prisms by +1.30% and −0.44%. The field correlations are 0.99668 and
0.99663 with relative L2 differences of 8.18% and 8.23%. The small
last order step alone gives no error bound. Both the transverse box
and the order sequence still merit independent checks.

### Recheck the layout ranking

To repeat the layout ranking with the single prism, reuse the 400 nm
prism file above and generate the 300 and 500 nm cases.

```bash
for fill in .375 .625; do
  conda run -n ho-meep python -m benchmarks.validation.grating_fdtd --resolution 15 --fill "$fill" "/tmp/prism$fill.npz"
  uv run --extra jax python -m benchmarks.validation.compare_grating --fill "$fill" "/tmp/prism$fill.npz"
done
```

At 15 cells/µm the minimum y-polarized powers across the three lateral
positions are 3.225, 3.865 and 3.631 mW for 300, 400 and 500 nm ridges.
The guided powers are 0.9072, 0.9101 and 0.9255 W. This preserves the
Fourier ranking on this mesh. Only the middle width was checked over
three prism resolutions.
