# Guided Modes, Pockels Effect and Beam Shifts

## Guided modes of anisotropic stacks

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from hyperbolic_optics import bcm, dispersion, modes

# x-cut LiNbO3, 0.6 µm, optic axis in the plane at 45° to the propagation direction
rotation = bcm.rotation_matrix(0.0, np.radians(90.0), np.radians(45.0))
eps = bcm.rotate_tensor(dispersion.at_wavelength("LiNbO3", 1.55), rotation)[None]
thickness_um = jnp.array([0.6])
found = modes.slab_modes(eps, thickness_um, wavelength_um=1.55, eps_top=1.0,
                         eps_bottom=1.444**2)
z_um, fields = modes.slab_mode_fields(eps, thickness_um, 1.55, 1.0, 1.444**2,
                                      found[0].effective_index)
```

- Any 3 × 3 ε and μ in any layer. In a rotated crystal the modes are hybrid,
  neither TE nor TM. Lossy layers give a complex `n_eff`.
- Modes propagate along x; rotate the tensors to change direction.
- Indefinite tensors need an explicit `index_range` above both cladding
  indices. Unresolved contours raise rather than return a partial list, and
  modes just above cutoff are found (the default search starts 1e-6 above it).
- `slab_mode_fields` returns E and H through the stack and into the
  claddings, normalised to unit power along x.

Tests: `tests/test_modes.py` (analytic slab modes, absorbed power, prism
coupling in the NumPy engine).

## The Pockels effect

`dispersion.pockels_tensor` gives ε under an applied field, for a crystal in
any orientation and a field in any direction. It is differentiable, so a
voltage is a design parameter for every solver here. A mode's index shift is
the change in its root:

```python
ln = dispersion.at_wavelength("LiNbO3", 1.55)
x_cut = bcm.rotation_matrix(0.0, np.radians(90.0), np.radians(90.0))   # axis along y


def index(volts_per_um):
    field = jnp.array([0.0, volts_per_um, 0.0])
    film = dispersion.pockels_tensor(ln, dispersion.LITHIUM_NIOBATE, field, x_cut)[None]
    return modes.slab_modes(film, thickness_um, 1.55, 1.0, 1.444**2)[0].effective_index


dn_per_v_per_um = (index(0.5) - index(-0.5)).real
```

`LITHIUM_NIOBATE` holds the unclamped coefficients measured at 633 nm (Weis &
Gaylord 1985). `trigonal_3m(r13, r22, r33, r51)` builds a tensor from other
data, and any 3 × 3 × 3 tensor is accepted.

## Beam shifts

```python
from hyperbolic_optics import beams

x, y, field = beams.reflected_beam(eps, thickness_um, 1.55, np.radians(40.0), 1.5**2, 1.0,
                                   waist_um=10.0, polarization=np.array([1, 1j]) / np.sqrt(2))
dx, dy = beams.beam_shift(x, y, field)      # Goos–Hänchen and Imbert–Fedorov shifts, µm
```

A Gaussian beam is a superposition of plane waves, each passing through the
stack with its own S-matrix. At total internal reflection the Goos–Hänchen
shift matches Artmann's `−dφ/dq_x`. The Imbert–Fedorov shift flips sign with
the helicity (`tests/test_beams.py`).

## Experimental finite-width waveguides

`waveguide.solve_modes` accepts a lossless, positive-definite relative
permittivity tensor at every point of a uniform transverse grid. Use
`hog.guide_section(...).permittivity(wavelength_um)` for a sampled PDK
cross-section, or supply an array directly. The last two axes are the
tensor in propagation, lateral and vertical coordinates.

```python
from hyperbolic_optics import waveguide

y, z = np.meshgrid((np.arange(200) - 99.5) * 0.02, (np.arange(160) - 79.5) * 0.02)
core = (abs(y) < 0.48) & (abs(z) < 0.28)
tensor = np.where(core, 4.0, 1.45**2)[..., None, None] * np.eye(3)
pair = waveguide.solve_modes(tensor, 1.55, (0.02, 0.02), (5, 5), min_neff=1.45)
print([mode.neff for mode in pair])
```

Spacing and Fourier order are given in (y, z) order. Fields are sampled
as [z, y, component], normalized to 1 W with propagation along +x.
The dense eigenproblem uses periodic boundaries. Vary both the window
and truncation and inspect field decay to reject extended modes. The
index threshold alone cannot establish confinement.

`track_mode(reference, candidates)` compares electric fields on identical
grids and raises for ambiguous matches. Include close competitors.
For isolated modes, `index_sensitivity(mode, delta_eps, spacing_um)`
takes the derivative of the material tensor at fixed geometry. Moving
interfaces need separate treatment. The NumPy eigensolve runs on the host.

### Sparse staggered-grid modes

Use `waveguide.solve_yee(tensor, 1.55, (0.02, 0.02), target_neff=1.8)`
for the same strip on a periodic Yee grid. This CPU solver uses SciPy
shift-invert iteration. It finds the requested number of eigenvalues near
the target and retains positive-power propagating modes. A target above
the anticipated fundamental helps identify that branch. Check both grid
spacing and transverse window size. The returned fields are cell averages.
The material derivative uses staggered samples and discrete power.

### Moving vertical interfaces

Use `waveguide.sidewall_sensitivity(mode, tensor, dz_um, velocity)` on
an isolated Yee mode. Supply the original relative permittivity grid
and a real array of shape `(nz, ny-1)`. Each entry is the displacement
in µm per parameter unit toward +y of the face between columns j and
j+1. For the full width of a centered rib, set the left etched wall
to −0.5 and the right wall to +0.5. Leave the slab and all other faces
at zero. The result is the effective-index slope per µm of width.

The interface traces are tangential E and normal D divided by ε₀.
For each material let t = (Ex, 0, Ez), d = Dy/ε₀ and ε be the relative
tensor. Eliminating Ey at fixed d in the electric energy gives the
partial Legendre transform

$$
G(ε) = t^† ε t - |d - (ε t)_y|^2/ε_{yy}.
$$

Integrate the left minus right jump of G times the signed face velocity
over height and divide by 4 Z₀ for unit discrete power in SI units.
For isotropic media this recovers the tangential permittivity jump
and the negative inverse-permittivity jump for the normal displacement.
The implementation extrapolates staggered Ey toward the wall from each
side where two same-material cells are available. Check mesh convergence,
especially near corners. This estimates the continuous shape derivative.
Differentiating a binary raster directly would miss subcell motion.

### Single-arm phase shifter on LNOI400

From the repository root, run

```bash
uv run --no-project --with lnoi400 --with gdsfactory==9.51.0 --with jax==0.9.2 --with matplotlib python -m examples.lnoi_phase_shifter --step 0.05
uv run --no-project --with lnoi400 --with gdsfactory==9.51.0 --with jax==0.9.2 --with matplotlib python -m examples.lnoi_phase_shifter --step 0.025
```

The example samples the public PDK's straight rib with vertical walls.
It assumes an X-cut wafer with crystal +z pointing along layout +y,
crystal +x pointing down, and light traveling along layout +x.
Two ideal 2 µm wide rails at the TL level have a 3 µm gap. The negative-y
rail is at +0.5 V and the positive-y rail at −0.5 V. The silicon handle
is grounded. Other outer boundaries are insulating. The static model
uses assumed relative permittivities (84, 84, 28) in crystal coordinates,
3.9 in oxide and 1 in air. It solves on a 30 µm wide domain with 6 µm of air above the rails and averages
the field to optical grid cells in V/µm.

The optical calculation uses a 4 × 3 µm periodic dielectric window at
1550 nm. It omits metal absorption and substrate leakage. The model uses
the package's unclamped **633 nm** electro-optic coefficients as an
illustration. Replace these and the static inputs with process and
frequency appropriate measurements before using the result for design.

| Grid | Fundamental index | Phase slope (rad/V/mm) | VπL (V cm) |
|---|---:|---:|---:|
| 50 nm | 1.789079 | −0.04932 | 6.369 |
| 25 nm | 1.789956 | −0.04937 | 6.363 |

The single-arm convention is VπL = λ/(2 |dn_eff/dV|). The example checks
the overlap against a central difference of tracked modes at ±1 V. Mesh
agreement tests the numerical model alone.

The smaller 12 µm wide DC box ending at the electrode tops gave
6.132 V cm at 50 nm. Increasing to 30 µm with 6 µm air gave 6.369 V cm.
A 42 µm box with 12 µm air gave 6.384 V cm. The earlier small window
underestimated VπL by about 4%. The optical window tests at fixed small
DC box changed VπL by less than 0.01% on increasing the width to 5 µm
or the height to 3.6 µm.

### Supplying electrical measurements

Both the single-device and optimization commands accept
`--electrical path/to/measurements.json`. Supply a single JSON object
with the following keys.

| Key | Meaning |
|---|---|
| `source` | Measurement record, sample, temperature and electrical drive conditions |
| `wavelength_nm` | Optical wavelength of the measured coefficients, required to be 1550 |
| `dc_xy`, `dc_z` | Low-frequency relative permittivities transverse and parallel to crystal z |
| `oxide_dc` | Oxide relative permittivity at the same drive frequency |
| `r13`, `r22`, `r33`, `r51` | Signed electro-optic coefficients in pm/V using the crystal convention in `dispersion.trigonal_3m` |

The result records the inputs under `electrical` and identifies defaults
with `uses_default_electrical_data`. A supplied file must match the
optical wavelength. Its provenance, mechanical boundary conditions and
applicability to the process need separate verification. The voltage
solver remains quasi-static. A synthetic test halves all four coefficients
and checks that VπL doubles.

### Layout and corner sweep

```bash
uv run --no-project --with lnoi400 --with gdsfactory==9.51.0 --with jax==0.9.2 --with matplotlib python -m examples.optimize_lnoi
```

The sweep tries 0.8, 1.0 and 1.2 µm ridge widths and 2.4, 3.0 and 3.6 µm
electrode gaps. For each layout it checks the nominal geometry and the four
combinations of ±0.1 µm changes in full width and full gap. It requires
0.6 µm lateral clearance on each side at every corner. These assumptions
are illustrative. The script does not run a foundry design-rule check.

The objective is the smallest worst-case VπL at 50 nm spacing. The
selected 1.0 µm ridge and 2.4 µm gap give 5.926 V cm nominally and
6.099 V cm in the worst tested case (0.9 µm ridge and 2.5 µm gap).
At 25 nm spacing, re-solving those two geometries gives 5.921 and
6.093 V cm. For comparison, at 50 nm the 1.0 µm ridge with a 3.0 µm gap gives 6.559 V cm
in its worst case. This comparison excludes optical loss and RF bandwidth.

For that nominal 1 µm ridge and 2.4 µm gap, the sidewall integral
gives a zero-bias index slope of 0.09846 and 0.09802 per µm at 50 and
25 nm. At 25 nm this corresponds to 0.397 rad of phase per nm of full
ridge width per mm of propagation. This local sensitivity assumes
vertical walls and a uniform width error along the device. It describes
the unbiased optical phase, independently of the voltage response.

The script writes five flattened 10 µm GDS test sections and
`examples/output/lnoi/optimization.json`. It deletes each temporary
export cell, reads the GDS, recovers the rail and ridge dimensions,
and recomputes the optical and DC results without the sweep cache.
Each result includes an independent voltage perturbation check.
The GDS sections omit transitions, contacts and routing.

### Public push-pull modulator

Run the example with the public LNOI400 2.1.1 layout.

```bash
uv run --no-project --python 3.12 --with lnoi400==2.1.1 --with gdsfactory==9.51.0 --with jax==0.9.2 --with matplotlib python -m examples.lnoi_mzm
```

The example flattens and reimports `mzm_unbalanced` and intersects the
slab, ridge and transmission-line masks at the center of the layout.
The two 2.5 µm ridges sit at ±7 µm in the 4 µm gaps of a 10 µm
signal line. The applied voltage is 1 V on the signal with both
grounds and the handle at 0 V. Each optical solve uses a 6 µm wide
window around one arm. Assume negligible optical coupling between arms.

Read `examples/output/lnoi_mzm/push_pull.json` for the extracted intervals,
electrical inputs and signed responses. The lower arm has positive
dn/dV and the upper arm negative. The differential half-wave product
is λ/(2 |dn_upper/dV − dn_lower/dV|). With the default illustrative
inputs this gives 2.915 V cm at 50 nm and 2.910 V cm with `--step 0.025`.
Extending the truncated ground planes with `--dc-half-width 30` changes
the coarse result by less than 0.001%. Use separate `--output` folders
to retain all reports. Supply `--electrical` as in the single-arm example.

For comparison, LNOI400 2.1.1's `models.eo_phase_shifter` defaults to
6.6 V cm at 1550 nm for one arm. Its `mzm_unbalanced` model applies
opposite voltages, giving 3.3 V cm for the differential phase. Our
fine-grid value is about 12% lower. These are two models. Neither
comparison establishes the accuracy of the assumed electrical inputs
for fabricated devices. The default uses vertical walls and ideal
conductors, neglects loss and uses the uniform central section only.
See the [SAX voltage sweep](sax.md#push-pull-modulation).

To include the PDK's 13° sidewalls, add `--sidewall-slices 4` at
50 nm or `--sidewall-slices 8 --step 0.025` at 25 nm. The results
are 2.907 and 2.902 V cm respectively. The angle shifts the 25 nm
estimate by about 0.27%, much less than the difference from the
compact model. Both optical and electrostatic meshes use the sliced
masks. The report omits the vertical-wall width derivative for these
cases. This staircase approximation still needs finer grids if the
sidewall contribution itself is the quantity of interest.

### Which coefficients matter for this layout?

The report gives `dn_dV_per_pm_per_V` for each arm and
`delta_dn_dV_per_pm_per_V` for the arm difference. Each weight is the
zero-bias slope per unit of the named coefficient in pm/V. The example
uses JAX to differentiate the optical tensor at zero field and projects
each derivative onto the unbiased mode. A separate solve at ±1 V checks
the combined slope.

For the 25 nm mesh with eight sidewall slices, multiplying the differential
weights by the illustrative coefficients gives 99.55% of the signed
response from r33, 0.46% from r13, −0.0034% from r51 and negligible r22.
For this orientation, prioritize a measured r33 under the intended drive
conditions at 1550 nm. This breakdown cannot establish the cause of the
gap to the PDK model. Changes in the DC permittivities, crystal orientation
or geometry require new fields and new weights.

To evaluate another coefficient set at fixed fields, use the same
crystal-axis convention and supply all four values in pm/V.

```python
def differential_slope(report, coefficients):
    weights = report["delta_dn_dV_per_pm_per_V"]
    return sum(weight * coefficients[name] for name, weight in weights.items())
```

### Low-frequency measurements at telecom wavelength

Use this comparison for the 90° X-cut layout above. The input file
`examples/data/ln_1550_low_frequency.json` combines measurements from
two separate reference samples.

- [Greenlee et al. (2010)](https://doi.org/10.1063/1.3467847) report
  r13 = 10.22 ± 0.82 and r33 = 26.64 ± 3.22 pm/V at 1550 nm with
  1 kHz modulation. These are the electroded lithium niobate control
  measurements near the end of the paper, separate from its polymer results.
- [Kushibiki et al. (1999), Table IV](https://fileserver-az.core.ac.uk/download/pdf/235797999.pdf#page=6)
  give constant-stress relative permittivities of 83.3 ± 0.8 transverse
  and 28.5 ± 0.3 parallel to the polar axis near 10 kHz and 23 °C.

The comparison assumes the same quasi-static dielectric response at
1 and 10 kHz and an oxide relative permittivity of 3.9. Setting r22
and r51 to zero omits their contributions. These zeros are modeling
choices. Adding their illustrative 633 nm contributions at fixed
fields changes the signed differential slope by less than 0.01%
in this layout. Repeat that sensitivity check before changing orientation.

Run from the repository root. The first command evaluates the nominal
inputs on a 25 nm grid. The second sweeps the reported endpoints on
a 50 nm grid.

```bash
uv run --no-project --python 3.12 --with lnoi400==2.1.1 --with gdsfactory==9.51.0 --with jax==0.9.2 --with matplotlib python -m examples.lnoi_mzm --step 0.025 --sidewall-slices 8 --electrical examples/data/ln_1550_low_frequency.json --output examples/output/lnoi_1550
uv run --no-project --python 3.12 --with lnoi400==2.1.1 --with gdsfactory==9.51.0 --with jax==0.9.2 --with matplotlib python -m examples.lnoi_materials
```

The nominal differential VπL is 3.371 V cm at 50 nm and 3.366 V cm
at 25 nm. The latter is about 2% above the public compact model.
Read `examples/output/lnoi_materials/materials.json` for the signed
responses and all 16 combinations of the four reported ± values.
The script solves each distinct dielectric case, then uses linearity
of the zero-bias slope to vary the two Pockels coefficients. The
50 nm values span 3.000–3.845 V cm. This range describes the sampled
inputs only. It carries no statistical coverage or foundry yield claim.

The studies do not characterize this bonded film, the oxide or the
finished modulator. Mechanical constraints, low-frequency screening
and the actual electrode stack can change the response. Agreement
with a compact model cannot establish device accuracy or RF performance.

For the separate single-arm layout sweep, run

```bash
uv run --no-project --python 3.12 --with lnoi400==2.1.1 --with gdsfactory==9.51.0 --with jax==0.9.2 --with matplotlib python -m examples.optimize_lnoi --electrical examples/data/ln_1550_low_frequency.json --output examples/output/lnoi_opt_1550
```

The same 1 µm ridge and 2.4 µm gap win across eight candidates.
The nominal single-arm result is 6.871 V cm and the worst of its
four geometry corners gives 7.073 V cm. This sweep retains the
vertical-wall approximation and the assumed two-rail layout. For the
five reimported sections, adding the illustrative r22 and r51 terms
at fixed fields changes the slope by 0.16–0.34%. The smaller omission
effect in the wider push-pull device does not transfer to this geometry.
