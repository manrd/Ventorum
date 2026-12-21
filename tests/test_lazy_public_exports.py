# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The public names of ventorum load on first access and stay the same objects.

``ventorum/__init__.py`` re-exports the public API. The heavy re-exports load
through the module ``__getattr__`` (PEP 562) on the first access of a name, so
that ``import ventorum`` stays light. These tests pin the public behaviour:
every name of ``__all__`` resolves to the object of the eager import of its
home module, and star imports, ``dir()``, submodule access and pickling work.
The last tests check that the heavy modules are not imported by
``import ventorum``.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import ventorum as vt

ROOT = Path(vt.__file__).resolve().parents[1]

_PARITY = r"""
import importlib
import pickle

import ventorum as vt

names = list(vt.__all__)
assert len(names) == len(set(names)), "a __all__ name is repeated"
assert set(names) <= set(dir(vt)), sorted(set(names) - set(dir(vt)))

for name in names:
    obj = getattr(vt, name)
    assert vars(vt)[name] is obj, name
    # The home module comes from the lazy table, not from the object itself:
    # a table entry that points to a module which re-exports another object
    # under the same name must fail.
    home = vt._LAZY_EXPORTS.get(name, getattr(obj, "__module__", None))
    own = getattr(obj, "__name__", None)
    if home is None:
        continue
    assert getattr(importlib.import_module(home), name, None) is obj, (name, home)
    module = getattr(obj, "__module__", None)
    if module is not None:
        assert module == home or module.startswith(home + "."), (name, home, module)
    # A name has one home. A second table entry for the same name is only
    # valid as an alias that gives the same object: an entry for a module
    # that re-exports another object under the same name (trim in
    # ventorum.agent) must fail.
    for entry, exported in vt._LAZY_IMPORTS:
        if name in exported:
            other = getattr(importlib.import_module(entry), name, None)
            assert other is obj, (name, entry, home)
    if own != name:
        # An alias: the aliased name is public too and gives the same object.
        assert own in names and getattr(vt, own) is obj, (name, own)

namespace = {}
exec("from ventorum import *", namespace)
assert namespace.keys() - {"__builtins__"} == set(names)
for name in names:
    assert namespace[name] is getattr(vt, name), name

for name in names:
    obj = getattr(vt, name)
    if isinstance(obj, type):
        assert pickle.loads(pickle.dumps(obj)) is obj, name

for sub in ("visualization", "unsteady", "agent", "solvers", "sensitivity", "gpu", "hardware",
            "geometry", "aero", "core", "instance"):
    module = getattr(vt, sub)
    assert module.__name__ == "ventorum." + sub, sub
# The public function ground_effect shadows the subpackage of the same name.
assert callable(vt.ground_effect)
assert importlib.import_module("ventorum.ground_effect").__name__ == "ventorum.ground_effect"
print("OK")
"""

_LAZY = r"""
import sys

import ventorum as vt

# dir() and __all__ list the public names without loading their modules.
assert set(vt.__all__) <= set(dir(vt))
assert "visualization" in dir(vt)
heavy = ["torch", "warp", "matplotlib", "ventorum.visualization", "ventorum.unsteady",
         "ventorum.agent", "ventorum.aero.xfoil_runner", "ventorum.solvers",
         "ventorum.ground_effect", "ventorum.instance", "ventorum.hardware"]
loaded = [name for name in heavy if name in sys.modules]
assert not loaded, loaded
for name in ("plot_geometry", "time_response", "call_tool", "run_xfoil", "VortexLatticeSolver",
             "sweep_height", "Ventorum", "tune_machine"):
    getattr(vt, name)
for module in ("ventorum.visualization", "ventorum.unsteady", "ventorum.agent",
               "ventorum.aero.xfoil_runner", "ventorum.solvers", "ventorum.ground_effect",
               "ventorum.instance", "ventorum.hardware"):
    assert module in sys.modules, module
print("OK")
"""


_ANALYZE_SWEEP = r"""
import sys

import numpy as np

import ventorum as vt

wing = vt.LiftingSurface(
    name="wing", semi_span=3.0,
    sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.6)],
)
results = vt.analyze_sweep(wing, np.array([2.0, 4.0]), n_panels=10, n_jobs=1)
assert len(results) == 2
assert "matplotlib" not in sys.modules, "analyze_sweep imported matplotlib"
print("OK")
"""


def _run(code: str) -> subprocess.CompletedProcess:
    """Run *code* in a new process that imports this tree of ventorum."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                          capture_output=True, text=True, env=env, timeout=900)


def _check(proc: subprocess.CompletedProcess) -> None:
    """Assert that the process ended without error and printed OK."""
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert proc.stdout.strip().endswith("OK"), proc.stdout[-4000:]


@pytest.mark.slow
def test_every_public_name_in_a_fresh_process():
    """Each name of __all__ is the eager object of its home module in a new process."""
    _check(_run(_PARITY))


@pytest.mark.slow
def test_import_does_not_load_the_heavy_modules():
    """``import ventorum`` loads no heavy module; the first access of a name loads it."""
    _check(_run(_LAZY))


@pytest.mark.slow
def test_analyze_sweep_does_not_import_matplotlib():
    """An angle sweep without plots does not load matplotlib."""
    _check(_run(_ANALYZE_SWEEP))


_GROUND_EFFECT = r"""
import importlib

import ventorum as vt

{setup}

assert callable(vt.ground_effect), type(vt.ground_effect)
assert vt.ground_effect is importlib.import_module("ventorum.agent").ground_effect
assert importlib.import_module("ventorum.ground_effect").__name__ == "ventorum.ground_effect"
print("OK")
"""

# Import orders that change which module sets the package attribute
# ``ground_effect`` first. The public name must stay the agent tool in all.
_GROUND_EFFECT_ORDERS = {
    "plain": "",
    "wing_first": "vt.wing_analysis",
    "tool_first": "vt.call_tool",
    "agent_first": "import ventorum.agent",
    "submodule_first": "import ventorum.ground_effect",
    "import_sub_after": "vt.wing_analysis\nimport ventorum.ground_effect",
}


@pytest.mark.slow
@pytest.mark.parametrize("order", sorted(_GROUND_EFFECT_ORDERS))
def test_ground_effect_name_does_not_depend_on_the_import_order(order):
    """The public ground_effect stays the agent tool after any import order."""
    _check(_run(_GROUND_EFFECT.format(setup=_GROUND_EFFECT_ORDERS[order])))


def test_agent_reexports_do_not_replace_the_public_names():
    """The agent package also re-exports other objects: the public API keeps its own.

    ``tests/test_public_exports.py`` pins the same names. This test keeps the
    check next to the lazy table, where a wrong table entry would show.
    """
    from ventorum import agent

    for name in ("trim", "derivative_matrix", "time_response", "tune_machine", "undeformed_nodes"):
        assert getattr(vt, name) is not getattr(agent, name), name


def test_public_instance_pickles():
    """Pickling a public instance keeps its class from the home module."""
    aircraft = vt.Aircraft(name="Pickle", surfaces=[
        vt.LiftingSurface(semi_span=5.0, sections=[
            vt.WingSection(y_frac=0.0, chord=1.0),
            vt.WingSection(y_frac=1.0, chord=0.5),
        ]),
    ])
    again = pickle.loads(pickle.dumps(aircraft))
    assert type(again) is vt.Aircraft
    assert again.name == "Pickle" and len(again.surfaces) == 1
    assert again.surfaces[0].semi_span == aircraft.surfaces[0].semi_span


def test_star_import_gives_the_all_names():
    """A star import gives exactly the names of __all__, resolved by __getattr__."""
    namespace: dict = {}
    exec("from ventorum import *", namespace)
    assert namespace.keys() - {"__builtins__"} == set(vt.__all__)
    for name in vt.__all__:
        assert namespace[name] is getattr(vt, name)
