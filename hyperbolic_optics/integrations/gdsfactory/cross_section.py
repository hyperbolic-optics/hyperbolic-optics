"""Sample a transverse cut through a PDK layout for a guide along local +x."""

from collections.abc import Mapping
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from .materials import MaterialSpec, Oriented, material_tensor, resolve_material
from .stack import _resolve_column, vertical_profile


def _sliced_levels(component, layer_stack, count):
    """Offset each drawn mask once per slice before taking transverse cuts."""
    import gdsfactory as gf
    from gdsfactory.technology.layer_stack import LogicalLayer

    levels = []
    dbu = component.kcl.dbu
    for name, level in layer_stack.layers.items():
        if not level.thickness:
            continue
        low, high = sorted((level.zmin, level.zmin + level.thickness))
        if isinstance(level.layer, LogicalLayer) and gf.get_layer(
            level.layer.layer
        ) == gf.get_layer("WAFER"):
            levels.append((name, level, low, high, None))
            continue
        region = level.layer.get_shapes(component)
        if region.is_empty():
            continue
        if level.z_to_bias is not None or isinstance(level.bias, (tuple, list)):
            raise ValueError("Slicing supports angle and scalar bias only")
        if not np.isfinite(level.sidewall_angle) or abs(level.sidewall_angle) >= 90:
            raise ValueError("Invalid sidewall angle")
        ref = level.zmin + level.width_to_z * level.thickness
        edges = np.linspace(low, high, count + 1 if level.sidewall_angle else 2)
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            bias = (level.bias or 0.0) + (ref - (lo + hi) / 2) * np.tan(
                np.radians(level.sidewall_angle)
            )
            levels.append((name, level, lo, hi, region.sized(round(bias / dbu))))
    return levels


@dataclass(frozen=True)
class GuideSection:
    """Material indices indexed [z, y], with z increasing away from the substrate."""

    y_um: np.ndarray
    z_um: np.ndarray
    indices: np.ndarray
    materials: tuple[MaterialSpec | Oriented, ...]
    azimuth_deg: float

    def permittivity(self, wavelength_um):
        """Return [..., z, y, 3, 3] in (propagation, left, up) coordinates."""
        tensors = jnp.stack(
            [
                material_tensor(spec, wavelength_um, rotation_deg=(0, 0, -self.azimuth_deg))
                for spec in self.materials
            ],
            axis=-3,
        )
        return tensors[..., self.indices, :, :]


def _axis(samples, name):
    axis = np.asarray(samples, dtype=float)
    if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
        raise ValueError(f"{name} must be a finite increasing vector")
    return axis


def guide_section(
    component,
    layer_stack,
    center_um,
    y_um,
    z_um,
    *,
    azimuth_deg=0.0,
    materials: Mapping[str, MaterialSpec | Oriented] | None = None,
    ambient=1.0,
    sidewall_slices=0,
):
    """Sample a straight guide normal to its layout direction at center_um.

    Positive azimuth turns propagation from layout +x toward +y. Lateral
    offsets are positive to the left. Heights are absolute PDK z coordinates.
    The lowest level extends downward. Ambient fills space above each column.
    Interfaces belong to the upper interval. The vertical-wall approximation
    and layout grid rounding follow vertical_profile. With sidewall_slices
    positive, apply the PDK angle and scalar bias at slice midpoints.
    Geometry is host-side.
    """
    y, z = _axis(y_um, "y_um"), _axis(z_um, "z_um")
    center = np.asarray(center_um, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(azimuth_deg):
        raise ValueError("Expected a finite layout point and azimuth")
    angle = np.radians(azimuth_deg)
    left = np.array([-np.sin(angle), np.cos(angle)])
    indices = np.zeros((len(z), len(y)), dtype=int)
    specs = [ambient]
    names = {}
    if not isinstance(sidewall_slices, int) or sidewall_slices < 0:
        raise ValueError("Expected a nonnegative integer slice count")
    if sidewall_slices:
        import kfactory as kf

        levels = _sliced_levels(component, layer_stack, sidewall_slices)
    for j, offset in enumerate(y):
        location = tuple(center + offset * left)
        if sidewall_slices:
            point = kf.kdb.Point(*(round(v / component.kcl.dbu) for v in location))
            present = [
                (name, level, lo, hi)
                for name, level, lo, hi, region in levels
                if region is None or any(p.inside(point) for p in region.each())
            ]
            column = _resolve_column(present, location)
        else:
            column = vertical_profile(component, layer_stack, location)
        for i, interval in enumerate(column):
            mask = z < interval.zmax
            if i:
                mask &= z >= interval.zmin
            if not mask.any():
                continue
            if interval.material not in names:
                names[interval.material] = len(specs)
                specs.append(resolve_material(interval.material, materials))
            indices[mask, j] = names[interval.material]
    return GuideSection(y, z, indices, tuple(specs), float(azimuth_deg))
