# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests of the reference build of the adjoint gradients.

The chordwise fractions of a lattice (``_recover_xi``) are recovered in one
pass per base (uniform, then cosine) over all strips. These tests compare
the result bit for bit with the per-strip loop that the pass replaces, on
production lattices and on synthetic strips that match one base, both
bases, a base with a hinge node, or no base.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum.sensitivity import adjoint


def _recover_xi_loop(lattice, aircraft=None) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Return the chordwise fractions with the per-strip loop (the replaced form, for reference)."""
    from ventorum.geometry.lattice import _chordwise_fractions

    cache = lattice.geom_cache
    fitted = cache.get("flap_field", {}).get("strip_xi", cache.get("strip_xi"))
    if fitted is not None:
        return fitted.copy()
    n_s = int(lattice.n_strips)
    n_c = int(lattice.n_chord)
    chord = np.asarray(lattice.chord, dtype=float)
    length = np.asarray(lattice.panel_length, dtype=float).reshape(n_s, n_c)
    d = length / np.where(chord > 0.0, chord, 1.0)[:, None]
    xi = np.zeros((n_s, n_c + 1))
    xi[:, 1:] = np.cumsum(d, axis=1)
    xi[:, -1] = 1.0
    hinge = [None] * n_s
    if aircraft is not None and str(lattice.collocation) == "vlm" and n_c >= 2:
        for k, v in enumerate(adjoint._strip_controls(aircraft, lattice)):
            if v is not None and v[1] is not None:
                hinge[k] = float(v[1])
        field = lattice.geom_cache.get("flap_field")
        if field is not None:
            for k in np.flatnonzero(np.isfinite(field["hinge"])):
                if hinge[int(k)] is None:
                    hinge[int(k)] = float(field["hinge"][k])
    bases = [_chordwise_fractions(n_c, "uniform"), _chordwise_fractions(n_c, "cosine")]
    for s in range(n_s):
        for base in bases:
            cand = base.copy()
            if hinge[s] is not None and n_c >= 2:
                kh = 1 + int(np.argmin(np.abs(base[1:n_c] - hinge[s])))
                cand[kh] = hinge[s]
            tol = adjoint._XI_NODE_RTOL * float(np.min(np.diff(cand)))
            if tol > 0.0 and float(np.max(np.abs(cand - xi[s]))) <= tol:
                xi[s] = cand
                break
    return xi


def _assert_bitwise(new: np.ndarray, ref: np.ndarray) -> None:
    assert new.shape == ref.shape and new.dtype == ref.dtype
    assert new.tobytes() == ref.tobytes()


def _flap_wing(hinge: float, n_chord: int) -> vt.Aircraft:
    sec = vt.LinearAirfoil(name="Sec", a0=2.0 * np.pi, alpha_L0=np.radians(-2.0), Cd0=0.008, Cm0=-0.05)
    w = vt.LiftingSurface(
        name="Wing", semi_span=5.0, dihedral=np.radians(3.0),
        sections=[vt.WingSection(y_frac=0.0, chord=2.0, airfoil=sec),
                  vt.WingSection(y_frac=1.0, chord=1.0, airfoil=sec)],
        controls=[vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.55, hinge_x_c=hinge,
                                    deflection=np.radians(5.0), symmetric=True),
                  vt.ControlSurface(name="ail", eta_start=0.6, eta_end=0.9, hinge_x_c=0.7,
                                    deflection=np.radians(-3.0), symmetric=False)])
    return vt.Aircraft(name="Wing", surfaces=[w])


def _swept_wing() -> vt.Aircraft:
    w = vt.LiftingSurface(
        name="W", semi_span=5.0, sweep_le=np.radians(20.0),
        sections=[vt.WingSection(y_frac=0.0, chord=1.5), vt.WingSection(y_frac=1.0, chord=0.6)])
    return vt.Aircraft(name="W", surfaces=[w])


_LATTICES = {
    "vlm_uniform": (_swept_wing, dict(solver_type="vlm", n_panels=24, n_chord=6)),
    "vlm_cosine": (_swept_wing, dict(solver_type="vlm", n_panels=12, n_chord=5, chord_spacing="cosine")),
    "vlm_two_rows": (_swept_wing, dict(solver_type="vlm", n_panels=10, n_chord=2)),
    "vlm_flap_on_node": (lambda: _flap_wing(0.75, 4), dict(solver_type="vlm", n_panels=10, n_chord=4)),
    "vlm_flap_fitted": (lambda: _flap_wing(0.7, 5), dict(solver_type="vlm", n_panels=10, n_chord=5)),
    "vlm_flap_cosine": (lambda: _flap_wing(0.7, 6),
                        dict(solver_type="vlm", n_panels=10, n_chord=6, chord_spacing="cosine")),
    "linear": (_swept_wing, dict(solver_type="linear", n_panels=40)),
    "linear_flap": (lambda: _flap_wing(0.75, 1), dict(solver_type="linear", n_panels=12)),
}


def _lattice(key: str):  # type: ignore[no-untyped-def]
    from ventorum.solvers.factory import make_solver

    make, kw = _LATTICES[key]
    ac = make().clone()
    ac.compute_reference_values()
    st = vt.SolverSettings(**kw)
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    return make_solver(kw["solver_type"]).build(ac, st, cond), ac


@pytest.mark.parametrize("key", sorted(_LATTICES))
def test_recover_xi_equals_the_strip_loop_on_production_lattices(key: str) -> None:
    """The one-pass recovery gives bitwise the fractions of the per-strip loop on production lattices."""
    lattice, ac = _lattice(key)
    _assert_bitwise(adjoint._recover_xi(lattice, ac), _recover_xi_loop(lattice, ac))
    _assert_bitwise(adjoint._recover_xi(lattice), _recover_xi_loop(lattice))


def _synthetic_strips(n_c: int, seed: int) -> tuple[SimpleNamespace, list]:
    """Return a lattice-like object whose strips match a base, a base with a hinge node, or no base."""
    from ventorum.geometry.lattice import _chordwise_fractions

    rng = np.random.default_rng(seed)
    uni = _chordwise_fractions(n_c, "uniform")
    cos = _chordwise_fractions(n_c, "cosine")
    rows, hinges = [], []
    kinds = ["uniform", "cosine", "uniform_hinge", "cosine_hinge", "near", "far", "random", "zero_chord",
             "nan_hinge", "hinge_no_match"]
    for k in range(4 * len(kinds)):
        kind = kinds[k % len(kinds)]
        base = uni if k % 2 == 0 else cos
        xi = (uni if kind.startswith("uniform") else cos if kind.startswith("cosine") else base).copy()
        h = None
        if kind.endswith("_hinge") and n_c >= 2:
            h = float(rng.uniform(0.55, 0.85))
            kh = 1 + int(np.argmin(np.abs(xi[1:n_c] - h)))
            xi[kh] = h
        elif kind == "near":
            xi[1:-1] += 1e-9 * rng.normal(size=n_c - 1) * np.min(np.diff(base))
        elif kind == "far":
            xi[1:-1] += 1e-4 * np.min(np.diff(base))
        elif kind == "random":
            xi = np.concatenate(([0.0], np.sort(rng.uniform(0.0, 1.0, n_c - 1)), [1.0]))
        elif kind == "nan_hinge" and n_c >= 2:
            h = float("nan")
        elif kind == "hinge_no_match" and n_c >= 2:
            h = 0.3337
        rows.append(xi)
        hinges.append(h)
    xi = np.array(rows)
    n_s = xi.shape[0]
    chord = rng.uniform(0.5, 2.0, n_s)
    chord[[k for k in range(n_s) if kinds[k % len(kinds)] == "zero_chord"]] = 0.0
    length = np.diff(xi, axis=1) * np.where(chord > 0.0, chord, 1.0)[:, None]
    lattice = SimpleNamespace(geom_cache={}, n_strips=n_s, n_chord=n_c, chord=chord,
                              panel_length=length.reshape(-1), collocation="vlm")
    return lattice, hinges


@pytest.mark.parametrize("n_c", [1, 2, 3, 4, 6, 9])
def test_recover_xi_equals_the_strip_loop_on_synthetic_strips(n_c: int, monkeypatch) -> None:
    """The one-pass recovery gives bitwise the loop result for every kind of strip, with and without hinges."""
    lattice, hinges = _synthetic_strips(n_c, 100 + n_c)
    _assert_bitwise(adjoint._recover_xi(lattice), _recover_xi_loop(lattice))
    # Hinge nodes of the controls and of the joins (flap field) of the strips.
    controls = [None if h is None or k % 3 == 0 else (object(), h) for k, h in enumerate(hinges)]
    field_hinge = np.array([h if (h is not None and k % 3 == 0) else np.nan for k, h in enumerate(hinges)])
    lattice.geom_cache["flap_field"] = {"hinge": field_hinge}
    monkeypatch.setattr(adjoint, "_strip_controls", lambda aircraft, lat: controls)
    new = adjoint._recover_xi(lattice, object())
    ref = _recover_xi_loop(lattice, object())
    _assert_bitwise(new, ref)
    if n_c >= 2:
        # The hinge strips took their hinge candidates (the test covers that path).
        hit = [k for k, h in enumerate(hinges) if h is not None and np.isfinite(h) and h != 0.3337]
        assert any(np.any(new[k] == hinges[k]) for k in hit)


def test_recover_xi_takes_the_base_at_the_exact_tolerance_border(monkeypatch) -> None:
    """A strip whose largest deviation from the base equals the tolerance takes the base, as in the strip loop."""
    from ventorum.geometry.lattice import _chordwise_fractions

    n_c = 4
    base = _chordwise_fractions(n_c, "uniform")
    xi = base.copy()
    xi[2] += 3e-9
    chord = np.array([1.0])
    length = np.diff(xi)[None, :] * chord[:, None]
    lattice = SimpleNamespace(geom_cache={}, n_strips=1, n_chord=n_c, chord=chord,
                              panel_length=length.reshape(-1), collocation="vlm")
    recovered = np.zeros(n_c + 1)
    recovered[1:] = np.cumsum(length[0])
    recovered[-1] = 1.0
    dev = float(np.max(np.abs(base - recovered)))
    step = float(np.min(np.diff(base)))
    rtol = dev / step
    for _ in range(64):
        if rtol * step == dev:
            break
        rtol = float(np.nextafter(rtol, np.inf if rtol * step < dev else -np.inf))
    assert dev > 0.0 and rtol * step == dev
    monkeypatch.setattr(adjoint, "_XI_NODE_RTOL", rtol)
    new = adjoint._recover_xi(lattice)
    _assert_bitwise(new, _recover_xi_loop(lattice))
    _assert_bitwise(new[0], base)


def test_recover_xi_returns_a_copy_of_the_fitted_grid() -> None:
    """A lattice with stored fractions returns a copy of them (no recovery)."""
    lattice, _ = _synthetic_strips(4, 3)
    stored = np.linspace(0.0, 1.0, 5)[None, :].repeat(lattice.n_strips, axis=0)
    lattice.geom_cache["strip_xi"] = stored
    out = adjoint._recover_xi(lattice)
    _assert_bitwise(out, stored)
    assert out is not stored


# --- one layout for the two reference builds of a gradient call ---------------------------


def _same(x, y, path: str = "") -> None:  # type: ignore[no-untyped-def]
    """Assert that two build values are bitwise equal (tensors, arrays, containers)."""
    import torch

    if isinstance(x, torch.Tensor):
        assert isinstance(y, torch.Tensor) and x.dtype == y.dtype and tuple(x.shape) == tuple(y.shape), path
        assert x.device == y.device, path
        xa, ya = x.detach().cpu().numpy(), y.detach().cpu().numpy()
        assert np.ascontiguousarray(xa).tobytes() == np.ascontiguousarray(ya).tobytes(), path
    elif isinstance(x, np.ndarray):
        assert isinstance(y, np.ndarray) and x.dtype == y.dtype and x.shape == y.shape, path
        assert np.ascontiguousarray(x).tobytes() == np.ascontiguousarray(y).tobytes(), path
    elif isinstance(x, dict):
        assert isinstance(y, dict) and list(x) == list(y), path
        for k in x:
            _same(x[k], y[k], f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        assert type(x) is type(y) and len(x) == len(y), path
        for k, (u, v) in enumerate(zip(x, y)):
            _same(u, v, f"{path}[{k}]")
    elif isinstance(x, float):
        assert isinstance(y, float) and np.float64(x).tobytes() == np.float64(y).tobytes(), path
    elif x is None or isinstance(x, (bool, int, str, np.integer, np.bool_)):
        assert x == y and type(x) is type(y), path
    else:
        assert x is y or x == y, path


def _cases():  # type: ignore[no-untyped-def]
    from ventorum.bodies import SlenderBody

    wing = _swept_wing()
    flap = _flap_wing(0.75, 4)
    body = SlenderBody(name="F", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0], height=[0.0, 1.0, 1.0, 0.0])
    bodies = vt.Aircraft(surfaces=[vt.LiftingSurface(name="Wing", semi_span=5.0)], ref_point=[0.5, 0.0, 0.0],
                         bodies=[body])
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=np.radians(2.0))
    sym = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    ground = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.5)
    return {
        "vlm": (wing, sym, vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4), ("alpha", "nodes")),
        "vlm_flap_beta": (flap, cond, vt.SolverSettings(solver_type="vlm", n_panels=10, n_chord=4),
                          ("alpha", "controls")),
        "vlm_ground": (wing, ground, vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=3), ("alpha", "h")),
        "vlm_planform": (wing, sym, vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=3),
                         ("alpha", "planform")),
        "linear": (wing, sym, vt.SolverSettings(solver_type="linear", n_panels=12), ("alpha", "nodes")),
        "nonlinear": (wing, sym, vt.SolverSettings(solver_type="nonlinear", n_panels=12, tolerance=1e-12),
                      ("alpha",)),
        "bodies": (bodies, sym, vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2), ("alpha", "nodes")),
    }


@pytest.fixture
def _float32_cpu():  # type: ignore[no-untyped-def]
    from ventorum import gpu

    old_dev, old_prec = gpu.get_device(), gpu._precision
    gpu.set_device("cpu")
    gpu.set_precision("float32")
    try:
        yield
    finally:
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)


def _prep(key: str) -> dict:
    import warnings

    geom, cond, st, wrt = _cases()[key]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return adjoint._prepare_case(geom, cond, st, "body", wrt, ("CL",))


@pytest.mark.parametrize("key", sorted(_cases()))
def test_shared_layout_gives_bitwise_the_same_reference_builds(key: str, _float32_cpu) -> None:
    """Both reference builds and the float64 check system are bitwise the same with the shared layout."""
    prep = _prep(key)
    layout = prep["reference_layout"]
    args = (prep["aircraft"], prep["condition"], prep["settings"], prep["lattice"], prep["axes"],
            prep["device"])
    for precision in ("float32", "float64"):
        shared = adjoint.build_reference(*args, precision, prep["symmetric"], layout=layout)
        alone = adjoint.build_reference(*args, precision, prep["symmetric"])
        _same(shared[0].b, alone[0].b, f"{key}:{precision}:b")
        _same(shared[1], alone[1], f"{key}:{precision}:base")
    fresh = adjoint.float64_check_system(dict(prep, reference_layout=None), with_terms=True)
    _same(adjoint.float64_check_system(prep, with_terms=True, layout=layout), fresh, f"{key}:system")
    # Without a layout argument the check takes the layout of the prepared case.
    _same(adjoint.float64_check_system(prep, with_terms=True), fresh, f"{key}:system default")
    # The builds do not share arrays with the layout or with each other.
    model, base = adjoint.build_reference(*args, "float64", prep["symmetric"], layout=layout)
    assert not np.shares_memory(base["a0"], layout["section_values"]["a0"])
    assert not np.shares_memory(model.b["surfaces"][0]["base_le"], layout["surfaces"][0]["base_le"])


def test_layout_of_other_objects_is_not_used(_float32_cpu) -> None:
    """A layout of another lattice, aircraft, settings or symmetry flag is not used: the build follows its inputs."""
    import copy

    prep = _prep("linear")
    layout = prep["reference_layout"]
    ref = adjoint.float64_check_system(prep, with_terms=True)
    # A copy of the lattice with other section zero-lift angles (an edited input).
    other = dict(prep)
    other["lattice"] = copy.deepcopy(prep["lattice"])
    other["lattice"].alpha_L0 = np.asarray(other["lattice"].alpha_L0, dtype=float) + np.radians(1.0)
    with_old = adjoint.float64_check_system(other, with_terms=True, layout=layout)
    _same(with_old, adjoint.float64_check_system(dict(other, reference_layout=None), with_terms=True),
          "edited lattice")
    _same(adjoint.float64_check_system(other, with_terms=True), with_old, "edited lattice, layout of the case")
    assert not np.array_equal(with_old[1].numpy(), ref[1].numpy())
    # Other settings and aircraft objects (equal values) and another symmetry flag make a new layout.
    for name in ("settings", "aircraft"):
        moved = dict(prep)
        moved[name] = copy.deepcopy(prep[name])
        assert not adjoint._layout_fits(layout, moved["aircraft"], moved["settings"], moved["lattice"],
                                        moved["symmetric"])
        _same(adjoint.float64_check_system(moved, with_terms=True, layout=layout), ref, name)
    assert adjoint._layout_fits(layout, prep["aircraft"], prep["settings"], prep["lattice"], prep["symmetric"])
    assert not adjoint._layout_fits(layout, prep["aircraft"], prep["settings"], prep["lattice"],
                                    not prep["symmetric"])
    flipped = adjoint.build_reference(prep["aircraft"], prep["condition"], prep["settings"], prep["lattice"],
                                      prep["axes"], prep["device"], "float64", not prep["symmetric"], layout=layout)
    fresh = adjoint.build_reference(prep["aircraft"], prep["condition"], prep["settings"], prep["lattice"],
                                    prep["axes"], prep["device"], "float64", not prep["symmetric"])
    _same(flipped[0].b, fresh[0].b, "flipped symmetry")


@pytest.mark.parametrize("key", ["vlm", "linear", "nonlinear"])
def test_wrong_boundary_condition_still_raises_with_the_shared_layout(key: str, _float32_cpu) -> None:
    """A state with a 0.01 deg error in one boundary condition fails the float64 check of the gradient pass."""
    import torch

    prep = _prep(key)
    A64, rhs64, _ = adjoint.float64_check_system(prep)
    e = np.zeros(A64.shape[0])
    e[3] = np.radians(0.01) * float(np.max(np.abs(rhs64.numpy())))
    bad = np.asarray(prep["g_unknown"], dtype=float) + np.linalg.solve(A64.numpy(), e)
    prep["g_unknown"] = bad
    model = prep["model"]
    t = adjoint.make_input_tensors(model, prep["base"], (), prep["device"], prep["precision"], prep)
    g = torch.as_tensor(bad, dtype=model.b["dtype"], device=model.b["device"])
    with torch.no_grad():
        outputs, A, rhs = model.forward(t, g)
    # The outputs of the reference copy at this state are the production values here, so only the
    # boundary-condition checks act: the coarse check accepts the state, the float64 check refuses it.
    prod = {k: float(outputs[k]) for k in adjoint.SCALAR_OUTPUTS}
    assert adjoint._residual_check(prep, A, rhs, g) <= adjoint._RESIDUAL_TOL_FLOAT32
    with pytest.raises(RuntimeError, match="float64 system"):
        adjoint._forward_check(prep, outputs, prod, (), A, rhs, g)
    # The correct state passes the same checks.
    good = _prep(key)
    t = adjoint.make_input_tensors(good["model"], good["base"], (), good["device"], good["precision"], good)
    g = torch.as_tensor(good["g_unknown"], dtype=good["model"].b["dtype"], device=good["model"].b["device"])
    with torch.no_grad():
        outputs, A, rhs = good["model"].forward(t, g)
    prod = {k: float(outputs[k]) for k in adjoint.SCALAR_OUTPUTS}
    adjoint._forward_check(good, outputs, prod, (), A, rhs, g)
    assert good["bc_backward_error_float64"] <= adjoint._float64_check_limit(good)


def test_gradient_call_makes_one_layout_for_both_reference_builds(monkeypatch, _float32_cpu) -> None:
    """A float32 gradient call makes the layout once; the float64 check build takes it."""
    import warnings

    calls = []
    real = adjoint._reference_layout

    def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(adjoint, "_reference_layout", counting)
    geom, cond, st, wrt = _cases()["vlm"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = vt.gradients(geom, cond, st, wrt=wrt, outputs=("CL", "Cm"))
    assert res.precision_gradient == "float32"
    assert any("float64 assembly" in n for n in res.notes)
    assert calls == [1]


def test_planform_port_is_built_only_for_planform_inputs(monkeypatch, _float32_cpu) -> None:
    """A gradient without the planform input does not build the planform port; with it, one build per pass."""
    import warnings

    from ventorum.sensitivity import planform as PF

    calls = []
    real = PF.build_planform

    def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(PF, "build_planform", counting)
    geom, cond, st, _ = _cases()["vlm_planform"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vt.gradients(geom, cond, st, wrt=("alpha", "nodes"), outputs=("CL", "Cm"))
        assert calls == []
        vt.gradients(geom, cond, st, wrt=("alpha", "planform"), outputs=("CL", "Cm"))
    assert calls == [1]
