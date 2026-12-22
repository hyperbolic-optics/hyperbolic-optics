# Hyperbolic Optics Documentation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/hyperbolic-optics/hyperbolic-optics/blob/main/LICENSE)
[![PyPI version](https://badge.fury.io/py/hyperbolic-optics.svg)](https://badge.fury.io/py/hyperbolic-optics)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

Optics of anisotropic and hyperbolic materials: a 4×4 transfer-matrix engine for multilayers of any crystal, and differentiable JAX solvers for planar stacks, gratings, 2D-periodic metasurfaces and guided modes, read from gdsfactory layouts and usable as SAX circuit models.


## Features

- **Transfer matrix**: 4×4 reflection, transmission and fields of anisotropic multilayers, swept in angle, azimuth, frequency and thickness, with Mueller and Jones analysis
- **Materials**: phonon-polariton crystals (hBN, α-MoO₃, calcite, sapphire, quartz, SiC, Ga₂O₃, …), transparency-window crystals (LiNbO₃, TiO₂, …) and arbitrary ε and μ tensors
- **Differentiable solvers** (`[jax]` extra): [planar stacks](user-guide/differentiable.md), [1D gratings](user-guide/gratings.md), [2D-periodic metasurfaces](user-guide/crossed-gratings.md) and [guided modes](user-guide/modes.md), with exact gradients
- **gdsfactory and SAX** (`[gdsfactory]` extra): [PDK layer stacks and metasurface layouts](user-guide/gdsfactory.md), and [S-matrix models](user-guide/sax.md)
- **Plotting** in one publication style

## Quick Example

```python
from hyperbolic_optics.structure import Structure
from hyperbolic_optics.mueller import Mueller

# Define a simple structure
payload = {
    "ScenarioData": {
        "type": "Simple",
        "incidentAngle": 45.0,
        "azimuthal_angle": 0.0,
        "frequency": 1460.0
    },
    "Layers": [
        {"type": "Ambient Incident Layer", "permittivity": 50.0},
        {"type": "Isotropic Middle-Stack Layer", "thickness": 0.1},
        {
            "type": "Semi Infinite Anisotropic Layer",
            "material": "Calcite",
            "rotationX": 0,
            "rotationY": 90,
            "rotationZ": 0
        }
    ]
}

# Run simulation
structure = Structure()
structure.execute(payload)

# Calculate reflectivities
R_pp = abs(structure.r_pp)**2
R_ss = abs(structure.r_ss)**2

print(f"p-polarized reflectivity: {R_pp:.4f}")
print(f"s-polarized reflectivity: {R_ss:.4f}")
```

## Installation

Install via pip:

```bash
pip install hyperbolic-optics
```

Or using uv (recommended):

```bash
uv add hyperbolic-optics
```

The JAX solvers and gdsfactory integration are extras:
`pip install "hyperbolic-optics[jax]"` or `"hyperbolic-optics[gdsfactory]"`.

## Next Steps

- [Installation Guide](getting-started/installation.md) - Detailed installation instructions
- [Quick Start](getting-started/quickstart.md) - Get up and running quickly
- [User Guide](user-guide/concepts.md) - Learn about core concepts
- [gdsfactory Integration](user-guide/gdsfactory.md) - PDK stacks, metasurfaces and SAX models
- [API Reference](api/structure.md) - Detailed API documentation
- [Examples](examples/basic.md) - See more examples

## Citation

If you use this package in your research, please cite:

```bibtex
@software{cunningham2026hyperbolic,
  title={Hyperbolic Optics Simulation Package},
  author={Mark Cunningham},
  year={2026},
  version={0.3.0},
  doi={10.5281/zenodo.14946556},
  url={https://pypi.org/project/hyperbolic-optics/}
}
```

## Support

- **Issues**: [GitHub Issues](https://github.com/hyperbolic-optics/hyperbolic-optics/issues)
- **Repository**: [GitHub Repository](https://github.com/hyperbolic-optics/hyperbolic-optics)
