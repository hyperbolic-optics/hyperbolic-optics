# Fiber butt coupling

Use `hyperbolic_optics.butt_coupling.match` for a flat joint where a
finite-width strip ends at a fiber facet. The strip fills x < 0 and
the fiber fills x > 0. Both leads are uniform along x. Their relative
permittivity tensors are sampled on the same transverse grid indexed
by [z, y], with components in (x, y, z) order. The solver supports
real symmetric positive-definite dielectric tensors and unit permeability.

The example uses a synthetic 960 × 560 nm strip, a 35° in-plane optical
axis and a high-index circular fiber with a 480 nm core radius. These
are illustrative dimensions and material values.

```python
import jax
import numpy as np
from hyperbolic_optics.butt_coupling import match

axis = (np.arange(200) - 99.5) * 0.02
y, z = np.meshgrid(axis, axis)
u = np.array([np.cos(np.radians(35)), np.sin(np.radians(35)), 0.])
core = 4 * np.eye(3) - 0.35 * np.outer(u, u)
mask = (abs(y) < 0.48) & (abs(z) < 0.28)
strip = np.where(mask[..., None, None], core, 1.45**2 * np.eye(3))
fiber = np.where(y**2 + z**2 < 0.48**2, 1.85**2, 1.45**2)[..., None, None] * np.eye(3)

with jax.enable_x64():
    joint = match(strip, fiber, 1.55, (0.02, 0.02), (6, 6), fiber_clad=1.45)
print(joint.transmission[:2], joint.reflection[:2])
```

## Reading the result

The solver expands both transverse directions in Fourier harmonics.
Each lead contributes propagating and evanescent solutions to the
tangential E and H boundary conditions. The returned scattering
matrix retains propagating modes, with time-reversed partners and
unit flux. It checks interface continuity, reciprocity and power balance.
The dense eigensolves run on the CPU and do not support autodiff.

- `transmission` sums power entering fiber modes above the supplied
  cladding index. Inspect the modal indices and their window dependence.
  A finite periodic box can shift a weakly confined mode across cutoff.
- `reflection` includes all propagating channels on the strip side.
  The remaining power enters radiation channels on the fiber side.
- `overlap` is a symmetric flux projection of unperturbed fields.
  It omits reflected and evanescent waves. Its squared magnitude alone
  can exceed one for mismatched impedances.
- `mode_overlap` accepts a pair of unit-power `waveguide.Mode` objects
  sampled at the same coordinates and returns that complex projection.

## GDS and circuit export

Run `uv run --extra gdsfactory python -m examples.fiber_joint_gdsfactory`.
The example reads the strip from a GDS file and applies an illustrative
layer stack. At order 8 the calculated guided transmission for the first
mode is 0.975 centered and 0.704 with 320 nm lateral offset. The second
mode gives 0.990 and 0.718. The JSON under `examples/output/fiber_joint`
stores four-port matrices at 1550 nm.

```python
from hyperbolic_optics.integrations.sax import fiber_joint_model

ports = ["strip_1", "strip_2", "fiber_y", "fiber_z"]
model = fiber_joint_model(joint.guided_matrix(2), ports)
power = sum(abs(model()["strip_1", p])**2 for p in ports[2:])
np.testing.assert_allclose(power, joint.transmission[0])
```

Confirm that the selected strip modes are guided before exporting.
The example aligns the degenerate fundamental polarization pair by
the mean transverse electric field. For a split pair, a higher-order
mode with zero mean, or a wavelength sweep, inspect and track the
fields before assigning labels. Each SAX channel has a separate name.
The omitted radiation channels are treated as matched loads.

The calculation assumes direct contact, flat faces and no gap or taper.
Increase the transverse window and harmonic order independently. The
artificial periodic images affect the radiation channels, especially
reflections. See the validation README for analytic, FEM and staggered-grid
checks. Surface gratings require a different launch and radiation model.
