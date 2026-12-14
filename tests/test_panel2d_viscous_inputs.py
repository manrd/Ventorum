"""Input checks at the entry points of the 2D viscous solver."""

import numpy as np
import pytest
import torch

from ventorum.aero import polar_source_v2d as polar
from ventorum.airfoil import AirfoilShape
from ventorum.core.errors import InputError
from ventorum.panel2d import coupling
from ventorum.panel2d import viscous as vs
from ventorum.panel2d import viscous_batch as vb


@pytest.fixture
def section(monkeypatch):
    """Fail if an invalid option reaches the solver or the coupling system."""
    def unexpected(*args, **kwargs):
        pytest.fail("An invalid option reached the solve.")

    monkeypatch.setattr(vs, "_solve_angle", unexpected)
    monkeypatch.setattr(vs, "finish_angle", unexpected)
    monkeypatch.setattr(vb, "_pass", unexpected)
    monkeypatch.setattr(polar, "solve_viscous", unexpected)
    monkeypatch.setattr(coupling, "build_coupling_system", unexpected)
    return AirfoilShape.naca("0012", n_points=41)


_TRANSITION = [
    ("ncrit", np.nan), ("ncrit", np.inf), ("ncrit", 0), ("ncrit", -1), ("ncrit", None),
    pytest.param("ncrit", 10**400, id="ncrit-overflow"),
    ("xtr", 0.4), ("xtr", (0.4,)), ("xtr", (0.4, 0.3, 0.2)), ("xtr", "01"),
    ("xtr", (np.nan, 0.4)), ("xtr", (0.2, np.inf)), ("xtr", (-0.1, 0.6)), ("xtr", (0.2, 1.1)),
    ("xtr", np.array(0.4)), ("xtr", np.array([[0.4], [0.3]])),
]
_NEWTON = [
    ("tol", np.nan), ("tol", np.inf), ("tol", 0), ("tol", -1e-6), ("tol", 0.001001),
    ("max_iter", 0), ("max_iter", -1), ("max_iter", 1.5), ("max_iter", True), ("max_iter", np.nan),
]


@pytest.mark.parametrize("name,value", _TRANSITION + _NEWTON)
@pytest.mark.parametrize("entry", ["single", "sweep", "flap", "batch", "polar", "describe"])
def test_invalid_options_stop_before_solve(section, entry, name, value):
    options = {name: value}
    with pytest.raises(InputError, match=name) as error:
        if entry == "single":
            vs.solve_viscous(section, 2.0, 1e6, **options)
        elif entry == "sweep":
            vs.solve_viscous(section, [0.0, 2.0], 1e6, **options)
        elif entry == "flap":
            vs.solve_viscous_flapped(section, 2.0, 1e6, x_hinge=0.75, deflection_deg=5.0, **options)
        elif entry == "batch":
            cases = [vb.ViscousCase(section, 0.0, 1e6), vb.ViscousCase(section, 2.0, 1e6, **options)]
            vb.solve_viscous_batch(cases, device="cpu")
        elif entry == "polar":
            polar.Ventorum2DPolarSource(cache=False, n_panels=40).polar(section, 1e6, [2.0], **options)
        else:
            polar.Ventorum2DPolarSource(cache=False).describe(**options)
    assert repr(value) in str(error.value)
    if name == "xtr" and np.isscalar(value):
        assert "(upper, lower)" in str(error.value)


@pytest.mark.parametrize("name,value", _TRANSITION)
def test_transition_checked_at_construction_and_setup(section, name, value):
    options = dict(ncrit=9.0, xtr=(1.0, 1.0))
    options[name] = value
    with pytest.raises(InputError, match=name) as error:
        polar.Ventorum2DPolarSource(cache=False, **options)
    assert repr(value) in str(error.value)
    with pytest.raises(InputError, match=name) as error:
        vs.prepare_case(section, 2.0, 1e6, height=None, height_reference="pivot",
                        wake_length=1.0, n_wake=4, **options)
    assert repr(value) in str(error.value)


@pytest.mark.parametrize("step", [0, -0.1, np.nan, np.inf, None])
def test_invalid_continuation_step(section, step):
    with pytest.raises(InputError, match="step_deg") as error:
        vs.solve_viscous_flapped(section, 2.0, 1e6, x_hinge=0.75, deflection_deg=5.0, step_deg=step)
    assert repr(step) in str(error.value)


@pytest.mark.parametrize("step", [0, -0.1, np.nan, np.inf, None, 1.0])
def test_polar_rejects_unknown_options_first(section, step):
    source = polar.Ventorum2DPolarSource(cache=False)
    with pytest.raises(ValueError, match="Unknown Ventorum-2D option.*step_deg"):
        source.polar(section, 1e6, [0.0, 2.0], step_deg=step)
    with pytest.raises(ValueError, match="Unknown Ventorum-2D option.*step_deg"):
        source.describe(step_deg=step, tol=0)


@pytest.mark.parametrize("name,value", _NEWTON)
@pytest.mark.parametrize("entry", ["finish_angle", "restart_false_branches"])
def test_angle_helpers_check_newton_options(monkeypatch, entry, name, value):
    def unexpected(*args):
        pytest.fail("An invalid option reached the angle calculation.")

    monkeypatch.setattr(vs, "ground_contact", unexpected)
    options = {"tol": 1e-6, "max_iter": 50, name: value}
    body = AirfoilShape.naca("0012", n_points=41)
    with pytest.raises(InputError, match=name) as error:
        if entry == "finish_angle":
            vs.finish_angle(body, 2.0, 1e6, None, kw={}, **options)
        else:
            vs.restart_false_branches({}, {}, body, 1e6, kw={}, **options)
    assert repr(value) in str(error.value)


@pytest.mark.parametrize("dtype", [torch.float16, np.dtype("int32"), np.float16, "float16", "int32", "bad"])
def test_invalid_batch_precision(section, dtype):
    with pytest.raises(InputError, match="dtype") as error:
        vb.solve_viscous_batch([vb.ViscousCase(section, 2.0, 1e6)], device="cpu", dtype=dtype)
    assert repr(dtype) in str(error.value)


@pytest.mark.parametrize("name", ["float32", "float64"])
def test_batch_precision_names_and_types(name):
    expected = getattr(torch, name)
    for value in (name, expected, np.dtype(name), np.dtype(name).type):
        assert vb._resolve("cpu", value) == (torch.device("cpu"), expected)


@pytest.mark.parametrize("alias,expected", [("double", torch.float64), ("float", torch.float32)])
def test_batch_precision_aliases(alias, expected):
    assert vb._resolve("cpu", alias) == (torch.device("cpu"), expected)


def test_option_bounds():
    source = polar.Ventorum2DPolarSource(cache=False, xtr=np.array([0.0, 1.0]))
    settings = source.describe(tol=1e-3, max_iter=np.int64(1))["options"]
    assert settings["xtr"] == [0.0, 1.0]
    assert settings["tol"] == 1e-3 and settings["max_iter"] == 1
    assert source.describe()["options"]["tol"] == 1e-6
