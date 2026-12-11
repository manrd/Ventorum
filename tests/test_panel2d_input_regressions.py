"""Regressions for invalid 2D input and unsolved station outputs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ventorum.airfoil import AirfoilShape
from ventorum.ibl2d import march as mr
from ventorum.panel2d import coupling as cp
from ventorum.panel2d import solver as sv
from ventorum.panel2d import vii
from ventorum.panel2d import viscous as vs
from ventorum.panel2d import viscous_batch as vb


@pytest.mark.parametrize("bad", ["clockwise", "repeated"])
@pytest.mark.parametrize("coupled", [False, True])
def test_solver_refuses_invalid_panel_geometry(bad, coupled):
    coords = AirfoilShape.naca("0012", n_points=21).coords
    coords = coords[::-1] if bad == "clockwise" else np.insert(coords, 5, coords[5], axis=0)
    match = "counterclockwise" if bad == "clockwise" else "length|repeated"
    with pytest.raises(ValueError, match=match):
        if coupled:
            cp.build_coupling_system(coords, 2, n_wake=4)
        else:
            sv.solve_inviscid(coords, 2, height=0.5)


@pytest.mark.parametrize("offset", [0, 0.01])
@pytest.mark.parametrize("backend", ["numpy", "torch", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_mixed_march_start_equals_separate_rows(offset, backend):
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    s = np.linspace(0, 0.2, 7) + offset
    ue = np.stack([5 * (s - s[0]), np.ones_like(s)])
    kwargs = {} if backend == "numpy" else {"xp": torch, "device": "cuda" if backend == "cuda" else "cpu"}
    batch = mr.march_direct_batch(s, ue, [1e6, 1e6], **kwargs)
    for k in range(2):
        single = mr.march_direct_batch(s, ue[k:k + 1], [1e6], **kwargs)
        for name in ("theta", "delta_star", "H", "Cf", "N", "separated"):
            actual, expected = getattr(batch, name)[k], getattr(single, name)[0]
            if backend != "numpy":
                actual = actual.cpu().numpy()
                expected = expected.cpu().numpy()
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14, equal_nan=True)


class _BoundedFirst(float):
    """Abort the old unbounded bracket search without a timer or subprocess."""

    def __mul__(self, other):
        self.calls = getattr(self, "calls", 0) + 1
        if self.calls > 16:
            raise RuntimeError("wake spacing reached the search with invalid inputs")
        return super().__mul__(other)


@pytest.mark.parametrize("n,total", [(0, 1), (1, 1), (-2, 1), (2.5, 1),
                                     (3, 0), (3, -1), (3, np.nan), (3, np.inf)])
def test_wake_spacing_refuses_invalid_inputs(n, total):
    with pytest.raises(ValueError, match="n_wake|wake_length"):
        cp.wake_spacing(_BoundedFirst(0.01), total, n)


@pytest.mark.parametrize("entry", ["single", "flapped", "batch", "trace"])
@pytest.mark.parametrize("key,value", [("n_wake", 0), ("n_wake", 1), ("wake_length", 0),
                                      ("wake_length", np.nan), ("alpha", np.nan),
                                      ("alpha", np.inf), ("height", np.nan),
                                      ("height", np.inf)])
def test_viscous_entry_refuses_invalid_inputs_before_assembly(monkeypatch, entry, key, value):
    def no_assembly(*args, **kwargs):
        raise RuntimeError("invalid input reached assembly")

    monkeypatch.setattr(sv, "system_matrix", no_assembly)
    monkeypatch.setattr(vs, "_solve_angle", no_assembly)
    monkeypatch.setattr(vs, "finish_angle", no_assembly)
    coords = AirfoilShape.naca("0012", n_points=21)
    alpha = value if key == "alpha" else 0
    kwargs = {} if key == "alpha" else {key: value}
    with pytest.raises(ValueError, match="alpha_deg|height|n_wake|wake_length"):
        if entry == "single":
            vs.solve_viscous(coords, alpha, 1e6, **kwargs)
        elif entry == "flapped":
            vs.solve_viscous_flapped(coords, alpha, 1e6, x_hinge=0.75, deflection_deg=0, **kwargs)
        elif entry == "batch":
            vb.solve_viscous_batch([dict(coordinates=coords, alpha=alpha, Re=1e6, **kwargs)], device="cpu")
        else:
            if "n_wake" in kwargs:
                kwargs["n_wake_panels"] = kwargs.pop("n_wake")
            vs.trace_wake_streamline(coords, alpha, **kwargs)


def test_flat_plate_leading_edge_skin_friction_is_undefined():
    s = np.linspace(0, 0.1, 5)
    result = mr.march_direct(s, np.ones_like(s), 1e6)
    assert np.isnan(result.Cf[0])
    assert np.isfinite(result.Cf[1:]).all()


def test_dropped_stagnation_thickness_is_undefined():
    coords = AirfoilShape.naca("0012", n_points=21).coords
    setup = vs.prepare_case(coords, 0, 1e6, ncrit=9, xtr=(1, 1), height=None,
                            height_reference="pivot", wake_length=1, n_wake=4)
    state = vii.initial_state(setup, sweeps=0)
    assert state.drop >= 0
    ue, _, _ = vii.host_edge(setup, state)
    out = vii.case_outputs(setup, state, ue)
    assert np.isnan(out["theta"][state.drop])


@pytest.mark.parametrize("stage", ["prepare_case", "warm_state"])
def test_singular_host_warm_start_returns_a_failed_row(monkeypatch, stage):
    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError("test singular host system")

    monkeypatch.setattr(vs, "ground_contact", lambda *args: None)
    monkeypatch.setattr(vs, "prepare_case", lambda *args, **kwargs: object())
    monkeypatch.setattr(vs, stage, singular)
    plan = {"case": SimpleNamespace(Re=1e6), "body": np.zeros((5, 2)),
            "prev": (object(), object()), "kw": {}, "rows": {}}
    vb._pass([(plan, 2)], {"xp": np}, upward=True)
    assert not plan["rows"][2]["converged"]
    assert "singular" in plan["rows"][2]["reason"]
