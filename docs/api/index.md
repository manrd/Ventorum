# API reference

## Public imports

Use `import ventorum as vt` to access the Python API. Inspect `vt.__all__`
for the names that `from ventorum import *` imports. Use `dir(vt)` to
find names without loading the panel solver or the gradient functions.
A star import loads these names, including the PyTorch dependency of the
gradient functions.

| Task | Names in `ventorum` |
| --- | --- |
| [Run an analysis](../user/solvers.md) | `analyze`, `analyze_sweep`, `VortexLatticeSolver`, `LinearLLTSolver`, `NonlinearLLTSolver`, `FourierSolver`, `PanelMethodSolver` |
| [Read or write an aircraft](../user/geometry.md#save-and-load) | `aircraft_from_json`, `aircraft_to_json`, `load_aircraft_from_json`, `save_aircraft_to_json` |
| [Deform a lattice](../user/geometry.md#deformed-geometry) | `undeformed_nodes`, `displacements_from_section_motion`, `NodeDisplacements` |
| [Compute gradients](../user/how_to_gradients.md) | `gradients`, `gradient_vjp`, `check_gradients`, `GradientResult`, `GradientScopeError` |
| [Handle errors](../user/ground_effect.md) | `VentorumError`, `InputError`, `ValidityError`, `GroundStrikeError` |

Import [agent tools](../agent/index.md) from `ventorum.agent` by their
short names. For example, `ventorum.agent.undeformed_nodes` takes a tool
request and returns a JSON-safe response. The Python function
`vt.undeformed_nodes` takes an aircraft and returns NumPy arrays.
Use `ventorum.agent.__all__` for the complete list of tools and helpers.

## Package reference

The following pages use the NumPy docstrings of the package.

```{eval-rst}
.. autosummary::
   :toctree: generated
   :recursive:

   ventorum.core
   ventorum.geometry
   ventorum.aero
   ventorum.solvers
   ventorum.ground_effect
   ventorum.sensitivity
   ventorum.hardware
   ventorum.gpu
   ventorum.agent
   ventorum.visualization
   ventorum.reference
   ventorum.instance
   ventorum.utils
```

```{eval-rst}
.. autosummary::
   :toctree: generated
   :recursive:
   :template: subpackage.rst

   ventorum.airfoil
   ventorum.panel2d
   ventorum.ibl2d
   ventorum.viscous
   ventorum.panel3d
   ventorum.unsteady
   ventorum.mdo
```

## Time-domain case batches

```{eval-rst}
.. autosummary::
   :toctree: generated

   ventorum.time_response_batch
   ventorum.free_flight_batch
```
