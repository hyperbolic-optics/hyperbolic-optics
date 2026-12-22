# Development plan for anisotropic photonics

December 2026 working plan. The existing JAX planar, RCWA, slab-mode and
layout integrations are the starting point. The first design target is an
X-cut thin-film lithium niobate phase shifter on a public PDK.

## 1. Establish when an optimized result can be trusted

- [x] Compare fixed observables and gradients at three successive Fourier
  resolutions. Report a failed check when the budget is exhausted.
- [x] Record first-call and synchronized warm CPU timings for forward and
  gradient calculations in the anisotropic-cell benchmark.
- [x] Check the exported MoO₃ spectrum at matching frequencies and record
  the worst discrepancy. Separate geometry changes from truncation error.
  A one-step smoke run at 81, 121 and 225 harmonics exceeded the illustrative
  one percentage point tolerance at 880 and 890 cm⁻¹ inside the design band.
  Revisit those samples first. Repeat after full optimization.
- [x] Compare the two factorizations on hBN at 49 through 169 harmonics.
  The slopes disagree in sign at 169. See `benchmarks/validation/README.md`.
- [x] Add remeshed and shared-mesh FEM width sweeps. Shared meshes reduce
  step-size sensitivity but the sign still changes with mesh refinement.
- [x] Sweep tilted hBN at fixed geometry and at nearby widths. Compare
  absorption and complex amplitudes against independent FEM calculations,
  including mesh refinement. Compare gradients across orders as well as
  against finite differences at each order. The ±5 nm comparison in
  `benchmarks/validation/compare_widths.py` finds opposite slope signs at
  all four RCWA orders versus both finest-mesh FEM spacer runs.
- [x] Repeat the shared-mesh hBN sweep with cubic curl elements.
  At local mesh 0.045 the two spacers gave +0.000160 and −0.000419
  per µm. The sign remains sensitive to discretization.
- [x] Separate spacer effects from changes in mesh connectivity. Aligned
  hexahedra keep the crystal and nearby vacuum identical at both spacings.
  With 1.5 padding the last two first-order meshes give −0.000351 and
  −0.000372 per µm. The two quadratic runs give −0.000414 and −0.000443.
  These are discrete estimates. The disagreement with unstructured FEM
  and RCWA remains. See the aligned-mesh controls in the validation README.
- [x] Split the hBN power-slope difference into contributions from complex
  transmission and its width derivative. At 81 harmonics versus quadratic
  N = 2 bricks the endpoint means differ by only 0.00035 while their
  complex derivatives differ by 0.11632 per µm. Both disagree at 169.
- [x] Extend ±5 nm finite differences to 225, 289, 361 and 441 harmonics
  on 64² and 128² grids. Both give three negative slopes then a positive
  one. At 441 on 128² the slope is +0.00044546 per µm, opposite to the
  quadratic aligned FEM result of −0.00044313. No high-order autodiff run.
- [x] Implement the reciprocal FEM width derivative for aligned bricks
  at normal incidence. Check both complex and power derivatives against
  the same tapered mesh displacement. The five optional NGSolve tests
  and six external-reference tests pass. A stored dielectric reference
  gives the same sign as JAX at 49 through 169 harmonics with 1.66–6.60%
  differences. See the validation README for commands and tolerances.
- [x] Compare hBN derivatives without a finite-difference step. At padding
  0.6 the six aligned FEM runs are negative versus four positive RCWA
  autodiff results. Refining the cubic mesh changes the slope from
  −0.00042949 to −0.00021393 per µm, ruling out a narrow estimate
  based on the first two element orders alone.
- [x] Compare two internal mesh motions for identical face displacement.
  At quadratic N = 2 the power slope changes by 6.45% for tilted hBN
  and 0.012% for the dielectric. Both motions pass finite differences
  on the graded first-order N = 2 test. All seven width tests passed.
- [x] Grade brick spacing toward crystal faces at constant element count.
  For first-order N = 4, exponents 1, 1.5 and 2 give −0.00036252,
  −0.00036010 and −0.00056680 per µm. Strong grading alone does
  not resolve the slope. See the validation README.
- [ ] Establish a resolved hBN slope or a defensible uncertainty interval
  before treating this fixture as a gradient reference.
- [x] Extend the factorization comparison to other materials. Vary grid
  and doubling depth separately. Test edge smoothing only
  with a final hard-geometry check. Keep the current default unless a change
  improves convergence across dielectric, metallic and hyperbolic fixtures.
  At 49 harmonics the synthetic metal slope shifted by 67% with filtering.
  See the settings and hard-polygon comparisons in the validation README.
- [x] Recheck design gradients at independent higher resolutions before
  accepting an optimizer result. Keep order selection outside JIT. On
  failure, optionally retry once at 121 harmonics or flag unresolved.
  The one-step MoO₃ run failed for the major radius and both angles.
  With one retry step, the design-band spread fell from 0.0279 to 0.0161
  while both radii and both angles exceeded the normalized slope tolerance.
  The two checks use different geometries and order schedules.
- [x] Repeat with the full optimizer budget and measure peak memory.
  Two 100-step CPU runs gave the same reported mean powers. The timed
  repeat took 528 s with 7.62 GB peak RSS and 11.30 GB macOS peak memory
  footprint, including plotting and GDS checks. Other jobs shared the CPU.
  Before correcting the origin dependence, at 81 harmonics the design mean was 0.8575 and GDS mean 0.8541. At 225
  the GDS mean was 0.8370. Both radius slopes failed refinement.
  The largest layout shift was 0.3353 at 855 cm⁻¹, where a separate
  81/121/225 GDS recheck gave 0.7437/0.7499/0.7763. The example now
  includes the worst layout frequency in the refinement schedule.
- [x] Separate polygon resolution, grid rounding and origin translation
  in `benchmarks/validation/moo3_geometry.py`. Center the normal grid
  on the motif and restore the phase of each diffraction order. Replaying
  the saved 100-step design gives a maximum layout change of 0.00647,
  with GDS mean 0.8576 at 81 harmonics and 0.8471 at 225. The spectrum
  and radius gradients remain unresolved.

Exit when a public example records input geometry, tolerances, order history,
objective and gradient stability, and flags known under-resolved cases.
A pass measures sensitivity to resolution. Independent checks remain necessary.

## 2. Measure performance and prepare a release

Record hardware, versions, precision, peak memory, compilation, throughput
and accuracy for matched CPU and GPU cases.

- [x] Compare 4096-wavelength CPU sweeps with TMMax 1.1.4. Both
  single-film results pass independent Fresnel and thickness checks.
  The TMMax bilayer failed both, so omit its timing from comparisons.
  See `benchmarks/validation/planar_batch.py` and the validation README.
- [x] Profile planar gradient memory. Chunking alone increased peak RSS.
  With checkpointing the bilayer peak fell from 582 to 382 MB and
  warm gradient time increased from 570 to 714 ms on the M5 CPU.
- [x] Benchmark anisotropic film and periodic grating CPU workloads
  against DiffTMM and FMMAX. All four pass independent power and
  thickness-gradient checks. Both external solvers ran faster on these
  fixtures. See the validation README for precision and timing details.
- [x] Repeat the memory study on anisotropic and periodic workloads.
  Accumulating per-block gradients reduced peak process memory from
  440 to 333 MB for BCM and 614 to 464 MB for RCWA. The two-step MoO₃
  optimizer agrees with the full batch within 1e−8.
- [x] Run all 12 internal batch workloads in isolated processes using
  `benchmarks/validation/batch_suite.py`. The M5 CPU replay passed with
  maximum power and derivative errors 1.37e−15 and 5.61e−11. Concurrent
  FDTD jobs shared the host, so retain the earlier timings. A GPU request
  on this machine correctly failed without writing a CPU report as GPU.
- [ ] Run the same fixtures on GPU and check peak device allocation.
  Only a CPU was available locally.
- [x] Build the 0.3.0 development wheel and smoke-test isolated NumPy and
  integration installs with JAX 0.9.2, gdsfactory 9.51.0 and SAX 0.18.2.
  The integration smoke check also exercises spectral gradients, finite
  guided grating export, Fourier ports, a push-pull null and a Yee sidewall derivative.
- [x] Run the non-golden suite on macOS arm64. 661 passed, 9 skipped,
  18 deselected. A subsequent run excluding slow and golden tests
  passed 693 with 13 skipped, 21 deselected and 28 warnings in 668 s.
  The new signed-slope split test passed separately after collection. A
  separate JAX 0.9.2 run with the public PDK passed all 30 tests in
  test_lnoi_example, test_batching, test_fourier_ports, test_planar_batch
  and test_sax. The updated finite-grating documentation example passed
  separately. Windows, Linux and accelerator runs remain unverified here.
- [x] Run both LNOI400 integration tests against the isolated wheel. These
  cover vertical walls and emit warnings for ignored sidewall parameters.
- [x] Add a minimum-version CI selection covering the public PDK,
  phase shifter, fiber joint, vector grating and SAX connection. All 30
  selected cases passed locally with LNOI400 2.1.1. Hosted CI pending.
- [x] Compare the gdsfactory API against upstream main at 360b268 and
  document migration in CHANGELOG.md. The runnable validation benchmark
  includes a CLI and independent FEM controls. No upstream changes pushed.

## 3. Extend slab calculations to finite-width waveguides

- [x] Implement `hog.guide_section` for local +x propagation, +y left,
  +z up and tensor maps indexed [z, y]. Check a rotated off-centre rib
  and the LNOI400 ridge and cladding using an isolated wheel. The sampler
  uses fixed host-side geometry. Vertical walls are the default.
- [x] Add optional sidewall slices to transverse cuts. Check the reference
  height, scalar bias and angle on an analytic trapezoid. Width gradients
  for sloped walls remain outside the vertical-wall sensitivity formula.
- [x] Audit mode and EME conventions. The checked external interfaces
  accept three diagonal permittivities in (left, up, propagation) order.
  Rotated cuts need off-diagonal entries. Reuse the full-tensor Fourier
  operator, cyclically permuting local axes to (y, z, x).
- [x] Prototype `waveguide.solve_modes`, unit-power fields, overlap tracking
  and fixed-grid material sensitivities. Check the homogeneous tensor,
  analytic slab, orientation derivative and two Femwell strip meshes.
  The second strip mode differs by 0.009 at order 7. See validation README.
- [x] Compare the sparse staggered-grid solver with Femwell at 20 and
  40 nm and vary the window. The second strip mode differs from the
  20 nm reference by 0.00031 on the matching window.
- [x] Start with an isotropic strip, a wide rib approaching the existing slab
  solution, then a rotated X-cut LN rib. Check effective indices, polarizations,
  field normalization and mode tracking against mesh-refined independent FEM.
  See `benchmarks/validation/rib_modes.py` and validation README. The 35°
  fundamental agrees to 0.00005 at 25 nm in two windows. Second-mode
  polarization remains sensitive to window size. Unit-power and tracking
  checks are internal tests, not independent field-by-field validation.
- [x] Add parameter sensitivities for isolated modes and report ambiguous
  crossings. Compare orientation overlap with re-solves. Both independent
  responses agree within 0.2% at 25 nm for ±100 nm width and ±1° orientation.
- [x] Derive the moving vertical sidewall integral and check both
  analytic slab polarizations. On the 35° rib at 25 nm the width
  derivative is 0.105590 per µm versus 0.104633 from independent
  wall-fitted FEM at ±2 nm. See the validation README.
- [x] Compare cell-averaged FEM and Yee electric fields and track two
  modes independently over ±1°. At 25 nm the overlaps are 0.99994 and
  0.99822. Second-mode slopes differ by 6.3% and the 50 nm Yee slope
  has the wrong sign. Avoid relying on the coarse second-mode gradient.

## 4. Demonstrate a lithium-niobate phase shifter

- [x] Solve the electrode electrostatics at unit voltage. Check voltage scaling,
  field direction, units and DC versus optical material data.
- [x] Rotate the electro-optic tensor consistently with the optical axes.
  Compare first-order overlap with directly perturbed optical mode solves.
- [x] Report phase shift per volt and VπL with electrode and drive conventions.
  `examples/lnoi_phase_shifter.py` gives 6.369 and 6.363 V cm for a
  3 µm gap at 50 and 25 nm. The single-arm overlap and direct calculation
  agree within 0.01%. This uses assumed static data and 633 nm coefficients
  at 1550 nm. No metal absorption or substrate leakage is included.
- [x] Check optical and DC windows. The old 12 µm DC box underestimated
  VπL by about 4%. Use 30 µm width and 6 µm air above the electrodes.
  The 42 µm width and 12 µm air result differs by 0.23%. Increasing optical
  width or height separately changed VπL by less than 0.01%.
- [x] Accept sourced electrical inputs in both LNOI examples. Require
  1550 nm data for overrides and record the coefficients in each result.
  Test a synthetic factor-of-two change and a wavelength mismatch.
- [x] Import the public LNOI400 2.1.1 `mzm_unbalanced` layout and solve
  both active arms with a shared ground-signal-ground drive. At 50 and
  25 nm the vertical-wall estimates are 2.915 and 2.910 V cm. Increasing
  the DC half-width from 20 to 30 µm shifts the coarse result by less
  than 0.001%. The PDK compact-model default implies 3.3 V cm at 1550 nm.
  The 12% difference needs measured material and device data to interpret.
  With PDK sidewalls the results are 2.907 and 2.902 V cm respectively.
  See `examples/lnoi_mzm.py` and the modes user guide.
- [x] Differentiate the zero-bias optical tensor with respect to drive
  for each Pockels basis tensor. The 25 nm eight-slice MZM gives 99.55%
  of the signed differential response from r33 at fixed DC inputs.
  The rotated 35° test predicts a changed coefficient set within 0.01%
  of direct re-solves. All six optional LNOI400 tests passed.
- [x] Add an opt-in low-frequency LN reference using Greenlee et al.
  (1550 nm, 1 kHz) for r13 and r33 and Kushibiki et al. for free-crystal
  permittivities. With sloped PDK sidewalls the nominal push-pull
  VπL is 3.371 V cm on a 50 nm grid and 3.366 V cm on a 25 nm grid.
  In `examples/lnoi_materials.py` the 16 endpoint combinations give
  3.000–3.845 V cm at 50 nm. The sources, omitted coefficients and
  assumed oxide are documented in the modes user guide.
- [x] Repeat the single-arm optimization with those inputs. All five
  selected GDS files passed reimport and voltage perturbation checks.
  The 1 µm ridge and 2.4 µm gap still lead with 6.871 V cm nominal
  and 7.073 V cm worst case. Seven public-PDK tests passed, including
  the two extreme material combinations against direct re-solves.
- [ ] Replace remaining assumptions with matched bonded-film, electrode
  and device measurements before making quantitative device claims.
  Add loss only with validated complex material and boundary models.
- [x] Optimize gap and waveguide geometry subject to fabrication constraints.
  `examples/optimize_lnoi.py` evaluated 30 distinct geometries across eight
  candidates. The assumed clearance is 0.6 µm per side after ±100 nm full
  width and gap changes. Re-imported the nominal and four corner GDS files
  and independently recomputed modes and voltage shifts. At 50 nm the
  selected 1 µm ridge and 2.4 µm gap gave 5.926 V cm nominal and 6.099
  worst-case versus 6.559 worst-case at 3 µm. No foundry DRC or loss model.

- [x] Report zero-bias phase sensitivity to ridge width from the extracted
  LN interfaces. The selected geometry gives 0.399 and 0.397 rad per nm
  per mm at 50 and 25 nm grids. Assumes vertical sidewalls.

## 5. Expand to coupling and system design

- [x] Launch slab fundamentals, project scattered fields onto guided modes
  and a propagating angular spectrum, and check flux on a closed contour.
- [x] Compare a six-ridge isotropic 2D grating with independent quadratic
  FEM at 1550 nm. At 12.5 nm the guided amplitudes agree within 0.002
  and LP01 diameter-cut powers within 1.3% relative. See the validation
  README and the 54-point wavelength, polarization and alignment sweep
  in `examples/finite_grating_gdsfactory.py`.
- [x] Connect a periodic Bloch calculation and finite guided ports
  through the same Fourier modal scattering matrix. For 1, 3, 6 and 12
  periods the two-port entries agree within 0.0032 with 25 nm finite
  differences at 1550 nm. Returning radiation in an unabsorbed box
  changed the TE amplitude by up to 0.0401 despite power conservation.
- [x] Validate a finite-width anisotropic butt joint and full-vector fiber
  overlap on the two-dimensional facet of a 3D device. At Fourier order 10
  squared overlaps differ from independent 20 nm FEM by less than 0.004.
  The separate staggered admittance check gives guided powers within
  0.01. Small reflected powers still depend on the box and mesh.
  See `benchmarks/validation/butt_joint.py` and the validation README.
- [x] Export the guided four-port after a GDS round trip and verify
  two connected polarization channels in SAX. The example assumes
  a flat end facet, synthetic lossless strip and direct fiber contact.
- [x] Extend surface gratings to finite-width anisotropic sections with
  a vector angular spectrum on an xy monitor. Vertical absorbers and
  incident subtraction give 4.94–5.07 mW projected for 1 W across four
  window checks. See `benchmarks/validation/vector_grating.py`. In the
  layered limit both TE and TM projections agree with independent FEM
  within 0.2% relative at order 60. The isolated wheel exercises a straight
  section with the layered inverse rule.
- [x] Reimport both grating masks and sample full and etched sections
  using the assumed generic-PDK stack. The 18 projections in
  `examples/vector_grating_gdsfactory.py` cover two target polarizations
  and nine positions. The example extends the full section into both leads.
- [x] Check the finite-width grating against independent 3D fields and
  quantify lateral periodic images. The original Meep 1.36.0 mask at 20 cells/µm gave
  90.95% through power versus 90.77% at Fourier orders 6,10. Upper
  field correlation was 0.9956 with 9.4% relative L2 error. Replacing
  periodic sides with PML at 15 cells/µm changed the centered projection
  by 1.2%. See `benchmarks/validation/grating_fdtd.py` and `compare_grating.py`.
- [x] Reuse both section eigensolves across three GDS ridge widths.
  `benchmarks/validation/grating_screen.py` measures 0.827 s versus
  2.094 s separately on the M5 CPU with matching fields and amplitudes.
  Both Fourier orders and both Meep grids (15 and 20 cells/µm) rank
  400 nm first for worst-case projected power over three lateral offsets,
  followed by 500 and 300 nm. The 500 nm ridge leads for through power.
- [x] Double Meep post-source time and crop the monitor independently.
  Changes are below 0.9% for time and 0.1% for the last aperture step.
  Shifting the guide, source and monitors by half a vertical cell changes
  the 15 cells/µm estimate by 8.4%. See the validation README.
- [x] Compare equivalent dielectric descriptions. At 15 cells/µm,
  drawing separate base and ridge blocks instead of a cladding mask
  changes projected power from 5.279 to 4.344 mW. At 20 cells/µm
  the same change moves 4.599 to 4.839 mW. The 25 cells/µm mask
  case gives 4.081 mW and 92.43% through power. Exclude this case from
  reference values because it failed the glass sampling check below.
- [x] Audit the Meep inverse-permittivity diagonals on staggered grids.
  At 25 cells/µm the original overlapping mask leaves a spurious
  layer in glass. The new single-prism reference passes the glass
  and planar normal checks at 15, 20 and 25 cells/µm. See
  `benchmarks/validation/grating_material.py`.
- [x] Repeat the independent 3D solve with the single-prism geometry
  and an extended mask. The 15, 20 and 25 cells/µm prism projections
  are 4.824, 4.743 and 4.604 mW. At 25 cells/µm Fourier field correlation
  is 0.9965 with 8.5% relative L2 error. The slow regression compares
  de-embedded transmission and three lateral projections.
- [x] Recheck all three ridge widths with the single prism at 15 cells/µm.
  The minimum projected powers are 3.225, 3.865 and 3.631 mW in order
  of increasing width. The screening decision is unchanged on this mesh.
- [x] Isolate the 4.1% prism versus extended-mask discrepancy. At 25 cells/µm
  840 extended-mask diagonal samples fail a local volume-fraction check.
  Replacing only those with the midpoint of the bounds reduces the
  centered discrepancy to 0.073%. Independently shifting both geometries
  half a cell in x and z reduces it to 0.108% without replacement.
  See the grating corner check in the validation README. Eight Meep
  tests pass. Retain the prism as the reference.
- [x] Add exact rectangular pixel integration to the vector grating
  and enable it in the GDS screen. Subdividing each 40 nm pixel into
  nine changes the 6,10 centered power by 0.00085%. At orders 10,14
  the 4.663 mW projection differs from the original and shifted Meep
  prisms by +1.30% and −0.44%. The GDS ranking is unchanged.
- [ ] Resolve the remaining absolute grid sensitivity before percent-level
  quantitative use. The shifted prism changes by 1.74% at center, and
  Fourier orders 6,10 give 2.79% more centered power than this prism.
- [x] Connect signed arm slopes to an ideal four-port SAX push-pull
  interferometer. Check switching, power, reciprocity and JAX voltage
  derivative. The passive path imbalance and RF response are excluded.
- [x] Add a fixed-wavelength lossless phase-shifter SAX model and test
  reciprocity, voltage derivative and a cascaded circuit in SAX 0.18.2.
- [x] Export the reduced TE guided two-port and test a SAX cascade.
  The 1500–1600 nm table at 5 nm spacing passed all 20 midpoint
  comparisons within 0.00205 in complex amplitude. All 21 samples
  agree with the Fourier cascade within 0.0018. No fiber input port.
- [x] Benchmark assumed process variations in `grating_tolerances.py`.
  Nine combinations at two meshes give the same 50% weighted pass
  fraction for illustrative coupling and through thresholds. These
  assumptions cannot predict fabrication yield for a foundry.

The waveguide work can proceed alongside GPU benchmarking. The phase-shifter
demonstration depends on validated finite-width modes. Finite gratings require
a separate finite-device reference. Repository transfer and publication are
separate decisions.
