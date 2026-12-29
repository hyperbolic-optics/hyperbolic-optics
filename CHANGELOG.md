# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/) and this project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

Correctness work. Several of these change numbers that 0.3.0 reported, in
regimes 0.3.0 got wrong; the affected regimes are named in each entry.

### Migration from the development gdsfactory API

- In `hyperbolic_optics.integrations.gdsfactory`, replace `solve_stack`,
  `solve_grating` and `solve_crossed_grating` with `stack_response`,
  `grating_response` and `crossed_grating_response`, respectively. The core
  solvers and the layout-based `simulate_*` names are unchanged.
- For `write_sparameters_stack`, replace `angle_deg` with
  `kx=n_incident * np.sin(np.radians(angle_deg))` and use
  `azimuth=np.radians(azimuth_deg)`. Evaluate the incident index at each
  wavelength for dispersive media. Both writers now use the same convention.
- The cache is keyed by evaluated simulation settings. Replace calls to
  `component_hash` and `get_sparameters_path` with the appropriate writer
  and pass its returned mapping directly to `model_from_npz`.
- `turned` and `metasurface_component` now keep wafer axes fixed by default.
  Set `rotate_materials=True` for crystals that turn with the pattern.
- `rcwa2d.PatternedLayer` accepts an optional fifth field, `edge_width`.
  Access its fields by name when migrating code that unpacked four values.

### Fixed

- Jones and Mueller getters now recompute the output after a change to
  the incident polarization or the addition of an optical component (#67).

- The crossed-grating normal field now follows the area centroid of the
  pattern. A change of cell origin previously shifted the sampling grid
  relative to the polygons and could substantially change resonant powers.
  Harmonic phases are restored in the original layout coordinates.

- **Mode direction sorting** (`Wave.wave_sorting`) for layers carrying both
  propagating and evanescent modes. Two independent defects: the
  forward/backward ordering was built by splicing two sort permutations with
  `np.where`, which is not itself a permutation in the mixed case and silently
  duplicated and dropped modes; and propagating modes were classified by
  `sign(Re kz)` rather than `sign(S_z)`, which is the wrong test in a hyperbolic
  medium, where phase and energy velocity are antiparallel. Together these
  produced unphysical reflectance (`R > 1`) or `NaN` for lossless, hyperbolic
  and anisotropic-permeability media. Every built-in material is lossy and
  therefore unaffected.
- **p/s labelling** (`Wave.sort_poynting_indices`) ranked the two modes by their
  in-plane Poynting fraction descending *or* their field fraction ascending,
  choosing per batch point. The two orders are opposite, so which slot held the
  p-like mode — and hence whether a number was reported as `r_pp` or `r_ss` —
  depended on which branch a point took. The field ratio is now the primary
  criterion, with the flux ratio a tie-break sorted the same way.
- **Amplitude transmission coefficients** were reported in whatever
  normalisation LAPACK returned, scaled over the tangential 4-vector rather than
  over `E` and carrying an arbitrary phase that could flip sign along a sweep.
  Exit modes are now on a fixed basis (`E · E = 1`, dominant transverse
  component real positive), which reproduces the closed-form isotropic exit
  exactly, including past the critical angle. Reflection is unaffected.
- **α-MoO₃ had its [001] and [010] Reststrahlen bands on the wrong axes**, ε∞ on
  [010] was 2.47 rather than 4.47, and two of the three [100] oscillators were
  missing. Parameters are now Álvarez-Pérez et al., *Adv. Mater.* **32**, 1908176
  (2020), Table 1 in full. Because the mis-assignment put [010] — the van der
  Waals stacking axis — in-plane, `examples/layer_resolved_absorption.py` no
  longer needs its compensating `rotationX=90`.
- **hBN** parameters were a mixture of the two references cited; they are now the
  single self-consistent set from Caldwell et al., *Nat. Commun.* **5**, 5221 (2014).
- `Jones.eigenpolarizations` now labels the two states by polarization
  character rather than returning them in `np.linalg.eig` order, which is
  unspecified and swaps across a sweep. Measured on a Calcite dispersion map:
  470 seam edges against 54906 for the obvious `|λ|`-descending alternative.
- `plot_kx_frequency` and the other map plots reject anything but a 2-D array.
  A trailing axis of size 3 or 4 -- which a 3- or 4-point thickness sweep
  produces -- was read by matplotlib as RGB/RGBA and rendered silently.
  `plot_poincare_sphere` can now colour by frequency, which previously raised.
- **Reflection coefficients are no longer invented by cancellation.** Every
  coefficient is a 2×2 minor over a denominator, and a layer carrying a growing
  exponential drives the assembled matrix towards rank 1, where all such minors
  vanish analytically. `r_pp` and `r_ss` survive that — numerator and denominator
  lose precision together and the error cancels in the ratio — but a coefficient
  that is zero by symmetry has no such partner, so its numerator cancels to the
  rounding floor and the noise is returned as a confident value. On the
  `multilayer_incident` battery payload `r_sp` came back as 9e-3 where symmetry
  forbids any p–s conversion, and the stack reflected 1.000076 of the incident
  power. Each subtraction now reports how much of it survived, and the affected
  batch points — 1.5% of that sweep — are recomputed with the Redheffer cascade,
  which reads the same eigenmodes but never forms a growing exponential.
  Well-conditioned points are untouched and bit-identical; the repair is
  best-effort and reports `Structure.repaired_fraction`. Pass
  `calculate_reflectivity(stabilize=False)` for the literal transfer product.
- Omitting `permittivity` on an isotropic exit layer silently produced an
  all-NaN spectrum: `np.float64(None)` is `nan` on NumPy 2, so the guard meant
  to catch it was unreachable.
- **Jones and Mueller exchanged the two cross-polarized channels.** The
  solvers name coefficients input first (`r_ps` is p in, s out), but `Jones`
  built its matrix as `[[r_pp, r_ps], [r_sp, r_ss]]` with rows as outputs, and
  `Mueller` did the same, so every Jones vector, Mueller matrix, Stokes output,
  Jones–Mueller bridge and `compose_jones` product reported p→s conversion as
  s→p and the reverse. It shows wherever the two differ: any anisotropic sample
  whose optic axis is out of the plane of incidence. New tests check each
  channel's converted power against `FieldProfile.polarization_resolved`. 13
  golden snapshots are regenerated; only their Mueller arrays change.
- An angle sweep **starting at normal incidence** with an isotropic exit was
  all-NaN. The exit layer recovered the prism permittivity as `(kx / sin θ)²`
  from the first angle only, which is 0/0 at θ = 0; it now uses the angle
  furthest from normal.
- `FieldProfile` under `backend="scattering"` **raised on any frequency sweep**
  whose first layer is non-dispersive (an isotropic gap, or an arbitrary
  tensor): the prism's amplitudes were joined without broadcasting.
- A plain `uv sync` removed pytest and ruff, which were declared only as the
  `dev` extra; they are now also a `dev` dependency group, which uv installs by
  default.

### Added

- `batching.mean_value_and_grad` accumulates JAX gradients for mean spectral
  objectives. The MoO₃ example accepts an optional optimizer chunk size.
- Experimental finite-width `waveguide` modes, orientation and sidewall
  derivatives, and `electrostatics` for the LNOI400 phase-shifter example.
- `coupling` for finite isotropic 2D slab gratings, guided two-port export
  and radiation overlap with a Gaussian or LP01 diameter cut.
- `fourier_ports` for the guided Bloch multiplier and finite modal
  cascade of a slab grating with absorbing cladding strips.
- Full-vector `butt_coupling` mode matching between finite-width
  anisotropic guides and fibers with a gdsfactory round-trip example.
- Experimental `vector_grating` for finite-width anisotropic surface
  gratings with a scattered-field monitor and upward beam projection.
  `solve_fills` reuses section modes for ridge-width sweeps. The GDS
  example ranks three widths with a separate Meep validation script.
- SAX models for a phase shifter, tabulated guided grating and fiber joint.
- Optional PDK sidewall slicing for guide sections and a public LNOI400
  push-pull modulator example with a differentiable ideal SAX interferometer.

- **Differentiable solvers in JAX** (optional `jax` extra), with exact
  gradients with respect to geometry, tensors, orientations, incidence and
  wavelength:
  - `bcm`: planar stacks of full ε/μ tensors, without eigendecomposition,
    matching the NumPy engine to ~1e-14. `stack_smatrix` gives the
    four-port S-matrix with evanescent channels kept, and `cascade` connects
    two. `stack_fields` gives fields and absorption. `solve_stack_on_crystal`
    handles semi-infinite anisotropic, lossy or hyperbolic substrates.
  - `rcwa`: 1D gratings of full-tensor media (Li's rule, conical incidence,
    `edge_width` smoothing).
  - `rcwa2d`: 2D-periodic polygons of full-tensor media on any Bravais
    lattice, with the normal-vector factorisation generalised to anisotropy.
    `crossed_grating_smatrix` gives a cell's zeroth-order four-port S-matrix.
    The exit may be a crystal: anisotropic, hyperbolic or absorbing, with
    each order's power-normalised modes in place of p and s.
  - `dispersion`: every built-in material in JAX (1e-12 against the NumPy
    classes), and `pockels_tensor` for the Pockels effect.
  - `modes`: full-vector guided modes of anisotropic stacks, and `beams`:
    Goos–Hänchen and Imbert–Fedorov shifts.
- **Birefringent crystals at chip wavelengths**: LiNbO₃, rutile TiO₂, quartz,
  calcite and sapphire (Sellmeier), with SiO₂, Si₃N₄ and Si. Checked against
  published indices to 1e-3.
- **Metasurface design** (`metasurfaces`): compiled, differentiable cell
  libraries, choice of cell per site, geometric phase, and angular-spectrum
  focusing.
- **gdsfactory integration** (`integrations.gdsfactory`, optional
  `gdsfactory` extra):
  - a PDK `LayerStack` read at a point, under a line grating or under a 2D
    pattern, with crystal cuts stated explicitly;
  - grid-snapped PCells, with extraction that refuses anything not exactly
    periodic;
  - metasurfaces whose cells differ site by site, drawn as references
    (`metasurface_component`) and read back (`read_metasurface`) from their
    metadata or through the PDK; `cell_from_pdk` reads one cell, sidewall
    slices included;
  - Jones, Mueller and ellipsometric results;
  - `write_sparameters_stack`, `write_sparameters_cell` and `model_from_npz`,
    gplugins-style; cache keys include evaluated materials and thicknesses.
- **SAX** (`integrations.sax`): models of stacks, payload structures and (with
  `hog.cell_sax_model`) metasurface cells, with polarization as a port mode.
- Examples: `moo3_disc_array_gdsfactory.py` (an anisotropic metasurface from a
  layout), `tfln_gdsfactory.py` (a real PDK), `moo3_metasurface_gdsfactory.py`,
  `metalens_gdsfactory.py`, `sax_otto_calcite.py` and
  `optimize_polarization_converter.py`, with figures in the package's style.
- `plots.plot_map` and `plots.styled_axes` draw any 2D map or line plot in that
  style.
- An independent NGSolve FEM reference for a rotated biaxial periodic cell
  (`benchmarks/validation/`), checked by the tests.
- The optional extras need JAX `>=0.9.2,<0.12` and gdsfactory `>=9.51,<10`.
- **Fully general ε/μ tensors**: `ArbitraryMaterial` accepts all nine components
  of each tensor (`eps_yx`, `eps_zx`, `eps_zy` and the `mu_` counterparts), so
  non-reciprocal media — gyrotropic permeability, magneto-optic permittivity —
  are expressible. Naming only the upper triangle keeps the previous symmetric
  behaviour, so existing payloads are unaffected.
- **`Structure.execute` is idempotent.** `get_layers` appends, so calling
  `execute` twice on one object stacked a second copy of the structure onto the
  first — two layers became four, then six. Reflection survived it (everything
  appended sits behind a semi-infinite exit and contributes nothing), which is
  what made it dangerous: `r_pp` looked correct while `layer_absorption`
  returned an entry per phantom layer, negative values among them, and the
  scattering cascade hit a singular interface. Per-run state is now cleared
  first, so re-running — including switching backend on the same object — works.
- **Misspelled payload keys are rejected.** Layer and `ScenarioData` settings
  are read with `data.get(...)`, so an unrecognised key fell through to the
  default: `rotationy` for `rotationY` left the crystal unrotated and returned a
  different, entirely plausible number with nothing to indicate it. Both are now
  validated against their known keys, with a suggestion (case-insensitive first,
  since a case slip is the likeliest typo of the three rotation keys).
- **Swept angular axes are controllable.** `polar_points` / `azimuthal_points`
  set the resolution (the design is taken from the Rust engine in the companion
  desktop app, which already exposed both), and `incidentAngle` /
  `azimuthal_angle` accept a list of degrees or a `{"min", "max", "points"}`
  dict. Defaults are unchanged. A bare scalar on a swept axis used to be
  accepted and then silently discarded -- a payload that looked like it fixed
  the angle actually swept the full default range -- and now warns.
- Structure **warns when a material is evaluated outside its fitted frequency
  range**. All layers share one grid, so a stack of two dispersive materials
  extrapolates at least one of them, where the factorized form can return
  `Im(ε) < 0` — gain from a passive crystal, seen as negative layer absorptance.
- Structure **warns when the transfer product has lost conditioning** — non-finite
  coefficients, or a passive stack reflecting more than it receives — naming
  `backend="scattering"`.
- **The two backends now agree on transmission into a crystal exit.** A crystal
  layer's modes arrive s-like first while the ambient reorder puts p first, so
  the two ends of the cascade disagreed about which mode was p. Reflection never
  noticed — both its indices are in the prism — but the transmission
  coefficients name the *exit* mode, and `t_pp` carried what `t_ps` should have.
  The suite had excused itself from this by comparing `t` only for an isotropic
  exit; that carve-out is replaced by a real cross-backend assertion.
- **`FieldProfile` works under `backend="scattering"`.** Its power quantities
  previously required the transfer product, so they were unavailable in exactly
  the thick / lossy / evanescent regime that backend exists for. The interface
  fields are now recovered from the Redheffer cascade — splitting the stack at
  each interface and solving `c_f = (I − L₀₁·R₁₀)⁻¹·L₀₀·a` for the mode
  amplitudes — so no growing exponential is ever formed. The two backends agree
  to 1e-15 on the interface fields where both are sound, and on an Otto gap
  thick enough to take the transfer route to `NaN` the cascade returns
  `R = 1.0000000000`. Resolving the field with depth still needs
  `backend="transfer"`, and now says so.
- `tests/test_docs.py` executes every ```python block in the README and docs,
  each page cumulatively in one namespace as a reader would follow it. Several
  were broken: three pages opened with `structure.execute(payload)` where
  `payload` was never defined, a plotting example used an undefined name, and
  config fragments were tagged as Python.
- Test batteries for regimes that had no coverage: lossless, hyperbolic and
  gyrotropic media (`test_general_tensors.py`), passivity and cross-validation
  against the closed-form isotropic path (`test_physical_invariants.py`), and
  shipped materials against their published band edges
  (`test_material_literature.py`) — the first test in the suite to compare a
  material with a literature number.

### Changed

- `check_conservation` / `conservation_residual` are renamed
  `check_flux_bookkeeping` / `flux_bookkeeping_residual`. The old names claimed
  a physics check; the quantity telescopes to zero regardless of the fields.
- `scripts/sync_versions.py` gains a `--check` mode and is wired into the
  release workflow, so a stale `CITATION.cff` or docs citation fails the release
  instead of shipping. It also no longer rewrites the year of the *related
  publication* — it forced every `year={...}` to the current year, silently
  falsifying the reference — and now touches `@software` blocks only.
- The scattering-vs-transfer cross-check now compares elements. It masked on
  `cond(transfer_matrix) < 1e10`, but a semi-infinite exit makes that matrix
  structurally rank-deficient, so `cond` is `inf` and the mask excused every
  point on 10 of 11 payloads. Enabling it exposed a transfer-backend precision
  defect, recorded as a strict `xfail`.
- CI: `ruff` now gates instead of `continue-on-error`. The golden battery stays
  out of CI — it snapshots LAPACK output and is pinned to the machine that
  generated it, so a runner cannot reproduce it at `rtol=1e-7`. What locks
  behaviour on every platform instead are the 83 physics tests added here, which
  assert invariants rather than bit-values.
- Release: `publish.yml` gates on the test suite and verifies the tag matches
  `__version__`. It no longer rewrites the version from `__init__.py` back into
  `__init__.py`, nor commits and pushes to `main` mid-release.

## [0.3.0] - 2026-06-07

A large feature release: power transport, field profiles, polarization analysis,
a stable solver, and more materials. All additions are backwards compatible
(reflection coefficients from `Structure.execute` are unchanged).

### Added

- **Numerical transmission, layer-resolved absorption, and field profiles**
  (`FieldProfile`): power transmittance `T`, per-layer absorptance, and
  `E/H/Sₙ(z)` reconstructed from the propagated field, energy-conserving
  `R + T + ΣA = 1`. Includes amplitude transmission coefficients.
- **Numerically-stable scattering-matrix backend**:
  `Structure.execute(payload, backend="scattering")` — a Redheffer star-product
  solver that stays correct for thick / lossy / evanescent stacks where the
  transfer-matrix product overflows.
- **Layer-thickness as a swept axis**: a list-valued layer `thickness` sweeps a
  fourth canonical batch axis; plus a `ThicknessSweep` helper.
- **Polarization toolkit**: a `Jones` amplitude-level calculus (eigenpolarizations,
  exceptional points, ellipsometric Ψ/Δ), co- vs cross-polarized power, a
  transmission Mueller matrix, Stokes-vs-depth, Lu–Chipman Mueller decomposition,
  `compose_jones` for optical systems in series, and a Poincaré-sphere plot.
- **Materials**: α-MoO₃ (biaxial), AlN, SiC, hBN, GaN; a `BiaxialMaterial` base
  class and a `list_materials()` catalogue.

### Changed

- Canonical batch convention extended to `[A, B, F, T]` via a single parametric
  `axes.canonicalize` adapter.
- Corrected α-MoO₃ high-frequency permittivities to the Álvarez-Pérez values.

### Removed

- Unused `scipy` runtime dependency and the dead `main.py` stub.

## [0.2.3] - 2025-09-30

Baseline release: 4×4 transfer-matrix reflection coefficients for anisotropic
multilayers, Mueller-matrix analysis, the built-in materials library
(Quartz, Calcite, Sapphire, Ga₂O₃), and the Incident / Azimuthal / Dispersion /
Simple / FullSweep scenarios.

[Unreleased]: https://github.com/hyperbolic-optics/hyperbolic-optics/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/hyperbolic-optics/hyperbolic-optics/releases/tag/v0.3.0
[0.2.3]: https://github.com/hyperbolic-optics/hyperbolic-optics/releases
