# Finite slab gratings

Use `hyperbolic_optics.coupling` to launch a guided slab mode into a
finite train of grooves. The two-dimensional model is invariant along y.
It treats real, isotropic, nonmagnetic materials with the same cladding
above and below. The finite calculation uses SciPy with the JAX extra.
It does not require a periodic RCWA simulation.

```python
from hyperbolic_optics.coupling import FiniteGrating, solve, fiber_slice

device = FiniteGrating(period=0.8, fill=0.5, periods=6, thickness=0.4,
                       etch=0.1, core=2.0, clad=1.45)
result = solve(device, wavelength=1.55, polarization="te", step=0.025)
assert abs(result.balance_error) < 1e-8
target = fiber_slice(result.x, 1.55, radius=1., core=1.52, clad=1.44,
                     center=device.length/2, medium=device.clad)
print(abs(result.overlap(target))**2)
```

Lengths are in µm. The first ridge starts at x = 0. Each full-height
ridge is followed by a top etch. Flat leads extend beyond the grating.
Align interfaces with the grid and repeat at finer spacing and larger
padding. TE propagates with electric field along y and TM with magnetic
field along y.

## Interpreting the power

The four flux monitors enclose the device. The incident fundamental
is normalized to one. `left` and `right` include radiation escaping
through the sides. `up` and `down` measure net flux through the horizontal
monitors. The guided reflection and transmission amplitudes are projections
on the fundamental and their powers are already included in the side flux.
Their phase reference removes propagation through a uniform numerical slab.

The upward monitor samples the scattered field in the cladding. The
overlap integrates propagating angular components with normal power
weights. A Gaussian or a weak-guidance LP01 diameter cut models the target.
Use enough padding for the target to decay at both edges. Finite aperture
and reflected fields can bias the projection. This is a **2D overlap**.
It omits the orthogonal transverse dimension, fiber facet reflection and
the finite width of a fabricated grating. Power balance alone cannot
establish accuracy.

## GDS and circuits

Run `uv run --extra gdsfactory python -m examples.finite_grating_gdsfactory`
from the repository root. The example writes and reads six ridges and
extracts count, period and fill. The thickness, etch and material indices
are explicit assumptions. The JSON sweep covers both polarizations, three
wavelengths, three offsets and three tilts.

`guided_matrix` launches from both ends. Its reference planes are the
first and last period boundaries. It restores the analytic slab propagation
phase and checks balance, passivity and reciprocity. It retains only the
fundamental in each lead. Radiation cannot be recaptured by another device
in this circuit representation. There is no fiber input port.

After the example runs, load the TE table as follows.

```py
import numpy as np
from hyperbolic_optics.integrations.sax import guided_grating_model

with np.load("examples/output/finite_grating/guided_te.npz") as data:
    model = guided_grating_model(data["wavelengths_um"], data["matrices"])
through = model(wl=1.5525)["o1", "o2"]
```

The model interpolates complex amplitudes linearly and returns NaN outside
the table. Verify interpolation on additional wavelengths near resonances.
See `benchmarks/validation/README.md` for the independent FEM comparison.

## Periodic cell and finite guided ports

The transverse Fourier solver expands the ridge and groove cross-sections
in z using the RCWA step-profile coefficients. It matches slab modes at
each x interface and retains evanescent channels when cascading periods.
The same one-period scattering matrix supplies a Bloch eigenproblem.
This connects an infinite periodic mode to a finite guided two-port
without interpreting a plane-wave diffraction order as a waveguide port.

```python
import jax
from hyperbolic_optics import fourier_ports

with jax.enable_x64():
    ports = fourier_ports.solve(device, wavelength=1.55, polarization="te", bloch=True)
periodic_estimate = abs(ports.bloch_factor)**(2 * device.periods)
finite_through = abs(ports.matrix[1, 0])**2
print(periodic_estimate, finite_through)
```

The estimate propagates the dominant forward Bloch field alone. The
finite result includes transitions into and out of the grating and
multiple reflections. Use the finite matrix for the circuit. A weak or
ambiguous match to the slab fundamental raises an error when requesting
the Bloch multiplier. Check different orders, box heights and absorbing
strip widths. For the six-ridge example the fundamental TE through
powers are 0.9354 and 0.9273, respectively.

With `absorber=0`, radiation reaches periodic copies of the slab.
`powers` then lists all propagating lead channels and checks their sum.
With the default absorbing strips the artificial modes are nonorthogonal
and `powers` is unavailable. The fundamental is identified by proximity
to the analytic slab propagation constant. The solver drops small
imaginary parts of guided propagation constants below 0.0001 times
the vacuum wavenumber in this lossless model. Check the absorber
separation for weak confinement. The eigensolves and cascades run in
SciPy and NumPy on the CPU. This solver has the same 2D isotropic
geometry restrictions as the finite-difference example.

## Experimental finite-width grating

Use `vector_grating` for a uniform train of alternating cross sections.
Supply real symmetric positive-definite relative permittivity tensors
in x,y,z order, sampled on a z,y grid. The example uses an assumed
uniaxial strip in homogeneous glass. The first section starts at x = 0.
The power-normalized guided amplitudes use reference planes at the two
ends of the device, including propagation phase.

```python
import numpy as np
import jax
from hyperbolic_optics import vector_grating

y = z = (np.arange(100) - 49.5) * 0.04
axis = np.array([np.cos(np.radians(35)), np.sin(np.radians(35)), 0.0])
core = 4 * np.eye(3) - 0.35 * np.outer(axis, axis)
glass = 1.45**2 * np.eye(3)
strip = (abs(y) < 0.48) & (abs(z[:, None]) < 0.28)
lead = np.where(strip[..., None, None], core, glass)
groove = lead.copy()
groove[z > 0.12] = glass
with jax.enable_x64():
    vector = vector_grating.solve(
        lead, groove, 1.55, (0.04, 0.04), (4, 6),
        periods=6, period_um=0.8, fill=0.5, monitor_row=75,
        medium=1.45, absorber_um=0.92, padding_samples=60,
    )
radius = np.hypot(vector.x - 2.4, y[:, None])
beam = fiber_slice(radius, 1.55, 1., 1.52, 1.44)[..., None] * [0., 1.]
projection = vector.project(beam)
assert 0 < projection.coupled < projection.upward
print(projection.coupled, projection.upward, projection.downward)
```

For a 1 W input the coarse example projects about 5 mW onto a
y-polarized LP01 profile. The monitor separates upward and downward
propagating waves in the scattered field using both tangential E and H.
It excludes the unperturbed launch. Place it above both sections in
uniform cladding outside the absorbers. Vary monitor padding, Fourier
orders, grid and transverse window. The lateral boundary is periodic.
Vertical absorbers select confined modes by phase index above the
cladding and discard their small imaginary index below 0.001. Check
weakly confined modes separately. A single y sample invokes the vertical
inverse rule for layered media. Finite-width sections use direct Fourier
projection. The dense CPU solve requires double precision and has no
autodiff support. An independent Meep simulation with a single extruded
strip profile gives 4.82, 4.74 and 4.60 mW at 15, 20 and 25 cells/µm
for the same centered target. The original overlapping-mask fixture
failed a glass material check at 25 cells/µm. The extended mask passes
the glass check but fails a material-fraction check near corners.
Translating the guide and monitors by half a cell in x and z reduces
the difference between the prism and extended mask from 4.08% to 0.11%.
The prism estimate itself changes by 1.74% to 4.68 mW. Use the prism
for screening within the tested range and include grid translations
when checking convergence. The projected power omits reflection from
the fiber facet.

### Reproduce the alignment sweep from GDS

Run `uv run --extra gdsfactory python -m examples.vector_grating_gdsfactory`.
The example writes three layouts with a continuous base and six ridges on separate masks,
imports the flattened GDS and cuts both sections using the assumed
layer stack. The exterior leads repeat the full ridge section. Inspect
`examples/output/vector_grating/alignment.json` for the 18 projections of the 400 nm ridge.
Offsets are relative to the grating center. At zero longitudinal offset,
the y-polarized result changes from 4.92 mW when centered to 3.93 and
4.04 mW at lateral offsets of −0.4 and +0.4 µm. The model uses the
generic PDK and synthetic optical constants. Use these results for
numerical comparisons only.

### Screen ridge widths before a full 3D solve

Read `examples/output/vector_grating/ranking.json` to compare 300,
400 and 500 nm ridges at a fixed 800 nm pitch. Each score is the
lowest y-polarized power for centered longitudinal alignment and
three lateral offsets (−0.4, 0 and +0.4 µm). This is a discrete
screening criterion. It does not cover every intermediate position.

The GDS example enables `integrate_cells=True` to treat each sampled
transverse tensor as constant across its rectangular pixel. This
integrates the pixel contribution to each Fourier coefficient exactly.
It preserves a rectangular mask when pixels are subdivided. Sloped
or curved boundaries still need geometry refinement. The default
uses center sampling for compatibility. Check the number of Fourier
orders separately from the material grid.

Use `solve_fills` when only the fraction occupied by the full section
changes. It reuses the eigenmodes and interface matrices across the
sweep. The example checks the imported layer cuts, pitch and period
count before sharing them. Recompute the sections if the transverse
geometry, wavelength or tensor changes.

```python
with jax.enable_x64():
    candidates = vector_grating.solve_fills(
        lead, groove, 1.55, (0.04, 0.04), (4, 6),
        periods=6, period_um=0.8, fills=[0.375, 0.5, 0.625], integrate_cells=True,
        monitor_row=75, medium=1.45, absorber_um=0.92, padding_samples=60,
    )
print([candidate.project(beam).coupled for candidate in candidates])
```

In this example 400 nm gives the highest minimum projected power.
The 500 nm ridge transmits the most power along the waveguide.
The original mask-based Meep runs at 15 and 20 cells/µm reproduce
both choices. The single-prism check at 15 cells/µm also selects 400 nm
for coupling and 500 nm for transmission.
At 20 cells/µm the worst of the three lateral positions gives 3.675 mW
for 400 nm versus 3.394 mW for 500 nm. The absolute coupling is low.
Use the ranking to select candidates for further simulation.
