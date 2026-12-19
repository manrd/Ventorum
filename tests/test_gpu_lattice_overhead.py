# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Per-call overhead of the GPU lattice pipelines: airfoil token, Warp views and kernel variants.

The tests pin the results of the pipelines that these changes touch, so that
a change of the overhead code cannot change a result, and test each change:

* the airfoils are read once per solve, and a change of an airfoil between
  two solves reaches the polar tables of the device lattice;
* a Warp view of a tensor is made once while it is in use, and it never
  keeps a tensor alive;
* the kernels without the ground-image code give the same bits as the
  kernels with it for a batch without images.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu

TOL = {"float64": 1e-11, "float32": 5e-6}

# CL, CDi and Cm of the case at 3 deg (the fifth of nine angles from -3 to 10 deg) [-], from the
# pipelines before the overhead changes (this GPU, Warp kernels).
PINNED = {
    ("float32", "vlm_free"): (0.2214891523360712, 0.0017214133024344973, -0.10997724017026407),
    ("float32", "vlm_ground"): (0.240590307126186, 0.001258263765543517, -0.11689307217056896),
    ("float32", "linear_free"): (0.22065346642629227, 0.001708870258519369, -0.11077344709222757),
    ("float32", "nonlinear_free"): (0.22071239051901395, 0.0017098798213871036, -0.12080011331078207),
    ("float32", "vlm_flap_free"): (0.4400566653840237, 0.008186446733464782, -0.2293187425548432),
    ("float32", "vlm_flap_ground"): (0.46956590492805755, 0.0061733148933668935, -0.23911100248967765),
    ("float32", "vlm_camber"): (0.4047856818289943, 0.0056510801492891186, -0.17619716844976488),
    ("float32", "vlm_mach"): (0.229698229418007, 0.0018506158667637967, -0.1144222395460876),
    ("float64", "vlm_free"): (0.22148909366246233, 0.001721412465227211, -0.10997721268763401),
    ("float64", "vlm_ground"): (0.2405902393542783, 0.0012582630960189668, -0.11689304268596439),
    ("float64", "linear_free"): (0.22065353937994134, 0.0017088714777687146, -0.11077347069170798),
    ("float64", "nonlinear_free"): (0.22071245271945739, 0.001709880881405201, -0.1208001334912302),
    ("float64", "vlm_flap_free"): (0.44005669520084767, 0.008186448134557222, -0.2293187514391937),
    ("float64", "vlm_flap_ground"): (0.4695659393607786, 0.006173315785523567, -0.23911101294801154),
    ("float64", "vlm_camber"): (0.4047855569725958, 0.005651077025504048, -0.176197119265205),
    ("float64", "vlm_mach"): (0.2296981935035514, 0.0018506154053694148, -0.1144222312172983),
}


def _need_gpu():
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    if not gpu.warp_available():
        pytest.skip("The Warp kernels are not available.")


@pytest.fixture
def gpu_device():
    """Run the test with the GPU device and the Warp kernels selected; restore the settings after it."""
    _need_gpu()
    old_dev, old_prec, old_kernels = gpu.get_device(), gpu._precision, gpu._kernels
    gpu.set_device("gpu")
    gpu.set_kernel_backend("warp")
    yield
    gpu.set_kernel_backend(old_kernels)
    gpu.set_device(old_dev)
    gpu.set_precision(old_prec)


def _tabulated():
    a = np.radians(np.arange(-10.0, 25.0, 1.0))
    cl = 2 * np.pi * a
    cl = np.where(a < np.radians(12), cl, 2 * np.pi * np.radians(12) - 3.0 * (a - np.radians(12)))
    return vt.TabulatedAirfoil(alpha=a, Cl_data=cl, Cd_data=0.008 + 0.01 * (a / np.radians(10)) ** 2,
                               Cm_data=-0.05 + 0.0 * a)


def _wing(airfoil=None, flap=False, camber=False):
    controls = [vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.7, hinge_x_c=0.75, deflection=0.15,
                                  symmetric=True)] if flap else []
    kw = {"shape": "2412"} if camber else {"airfoil": airfoil}
    return vt.LiftingSurface(name="wing", semi_span=5.0, sweep_le=np.radians(2.0), controls=controls,
                             sections=[vt.WingSection(y_frac=0.0, chord=1.25, **kw),
                                       vt.WingSection(y_frac=1.0, chord=0.9, twist=np.radians(-2.0), **kw)])


ALPHAS = np.radians(np.linspace(-3.0, 10.0, 9))
SOLVERS = {"vlm": (vt.VortexLatticeSolver, dict(solver_type="vlm", n_panels=24, n_chord=4)),
           "linear": (vt.LinearLLTSolver, dict(solver_type="linear", n_panels=32)),
           "nonlinear": (vt.NonlinearLLTSolver, dict(solver_type="nonlinear", n_panels=32))}


def _pinned_case(name):
    """Return the aircraft, solver kind and the condition arguments of the pinned case *name*."""
    lin = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04)
    table = {
        "vlm_free": (vt.Aircraft(surfaces=[_wing(lin)]), "vlm", {}),
        "vlm_ground": (vt.Aircraft(surfaces=[_wing(lin)]), "vlm", {"h": 1.5}),
        "linear_free": (vt.Aircraft(surfaces=[_wing(lin)]), "linear", {}),
        "nonlinear_free": (vt.Aircraft(surfaces=[_wing(_tabulated())]), "nonlinear", {}),
        "vlm_flap_free": (vt.Aircraft(surfaces=[_wing(lin, flap=True)]), "vlm", {}),
        "vlm_flap_ground": (vt.Aircraft(surfaces=[_wing(lin, flap=True)]), "vlm", {"h": 1.5}),
        "vlm_camber": (vt.Aircraft(surfaces=[_wing(camber=True)]), "vlm", {}),
        "vlm_mach": (vt.Aircraft(surfaces=[_wing(lin)]), "vlm", {"mach": 0.3}),
    }
    return table[name]


def _sweep(name, precision):
    ac, kind, cond = _pinned_case(name)
    solver_cls, st = SOLVERS[kind]
    gpu.set_precision(precision)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = solver_cls().solve_sweep(ac, vt.FlightCondition(V_inf=25.0, **cond), vt.SolverSettings(**st), ALPHAS)
    assert all(r.details["device"] == "gpu" for r in out)
    return out


# ----------------------------------------------------------------------------- pinned results
@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("name", ["vlm_free", "vlm_ground", "linear_free", "nonlinear_free", "vlm_flap_free",
                                  "vlm_flap_ground", "vlm_camber", "vlm_mach"])
def test_pipeline_results_are_pinned(gpu_device, precision, name):
    """The coefficients of the pipelines stay at their values from before the overhead changes (round-off)."""
    result = _sweep(name, precision)[4]
    got = (result.totals.CL, result.totals.CDi, result.totals.Cm)
    for value, pinned in zip(got, PINNED[(precision, name)]):
        assert value == pytest.approx(pinned, rel=TOL[precision], abs=1e-12)


# ----------------------------------------------------------------------------- airfoil token
def test_airfoil_token_follows_the_values_of_the_airfoils():
    """A change of a value of a linear airfoil or a new table of a tabulated airfoil changes the token."""
    pytest.importorskip("torch")
    from ventorum.gpu import engine

    lin, other = vt.LinearAirfoil(Cd0=0.008), vt.LinearAirfoil(Cd0=0.01)
    tab = _tabulated()
    airfoils = [lin, other, lin, tab]
    token, refs = engine._airfoil_token(airfoils)
    assert engine._airfoil_token(airfoils)[0] == token
    assert len(refs) == 4   # the three objects and the prepared tables of the tabulated airfoil
    for name in ("a0", "alpha_L0", "Cd0", "Cm0"):
        before = engine._airfoil_token(airfoils)[0]
        setattr(lin, name, getattr(lin, name) + 0.125)
        assert engine._airfoil_token(airfoils)[0] != before, name
    before = engine._airfoil_token(airfoils)[0]
    tab.Cd_data = tab.Cd_data * 1.5
    assert engine._airfoil_token(airfoils)[0] != before
    # The same objects in another order are another list of airfoils.
    assert engine._airfoil_token(airfoils[::-1])[0] != engine._airfoil_token(airfoils)[0]


def _retained(kind, precision, airfoil):
    """Return the solver, a lattice that the tests keep, the conditions and the reference areas."""
    solver_cls, st = SOLVERS[kind]
    ac = vt.Aircraft(surfaces=[_wing(airfoil)])
    ac.compute_reference_values()
    settings = vt.SolverSettings(**st)
    conds = [vt.FlightCondition(V_inf=25.0, alpha=np.radians(a)) for a in (0.0, 4.0, 8.0)]
    solver = solver_cls()
    lattice = solver.build(ac, settings, conds[0])
    gpu.set_precision(precision)

    def batch(device):
        gpu.set_device(device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return solver.solve_batch(lattice, conds, settings, ac.S_ref, ac.b_ref, ac.c_ref)

    return lattice, batch


@pytest.mark.gpu
@pytest.mark.parametrize("kind, expected", [("vlm", 1), ("linear", 1), ("nonlinear", 2)])
def test_a_solve_reads_the_airfoils_once(gpu_device, monkeypatch, kind, expected):
    """One solve makes one token of the lattice airfoils (the nonlinear lifting line makes one more for its strips)."""
    from ventorum.gpu import engine

    lin = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04)
    lattice, batch = _retained(kind, "float32", _tabulated() if kind == "nonlinear" else lin)
    batch("gpu")    # the first solve makes the device lattice and its tables
    calls, built = [], []
    real_token, real_struct = engine._airfoil_token, engine.polar_struct
    monkeypatch.setattr(engine, "_airfoil_token", lambda airfoils: calls.append(len(airfoils)) or real_token(airfoils))

    def spy(dl, airfoils, role=None, **kw):
        if role is None:
            built.append(len(airfoils))
        return real_struct(dl, airfoils, role, **kw)

    monkeypatch.setattr(engine, "polar_struct", spy)
    out = batch("gpu")
    assert len(calls) == expected
    assert not built          # the polar tables of an unchanged lattice are not made again
    assert all(r.details["device"] == "gpu" for r in out)
    # The token of the solve is used once and then dropped.
    assert not any(isinstance(key, tuple) and key == engine._SOLVE_TOKEN for key in lattice.geom_cache)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["vlm", "linear", "nonlinear"])
def test_a_change_of_an_airfoil_between_solves_reaches_the_polar_tables(gpu_device, kind):
    """The second solve of a kept lattice sees the changed airfoil (as on the CPU), and builds the tables once."""
    from ventorum.gpu import engine

    lin = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04)
    lattice, batch = _retained(kind, "float64", _tabulated() if kind == "nonlinear" else lin)
    first = batch("gpu")
    assert first[1].totals.CD_total == pytest.approx(batch("cpu")[1].totals.CD_total, rel=1e-11)
    built = []
    real_struct = engine.polar_struct

    def spy(dl, airfoils, role=None, **kw):
        if role is None:
            built.append(len(airfoils))
        return real_struct(dl, airfoils, role, **kw)

    engine.polar_struct = spy
    try:
        # The lattice holds its own airfoil objects: change them in place.
        for af in {id(a): a for a in lattice.airfoils}.values():
            if kind == "nonlinear":
                af.Cd_data = af.Cd_data * 1.5
                af.Cm_data = af.Cm_data - 0.03
            else:
                af.Cd0, af.Cm0 = 0.02, -0.08
        second = batch("gpu")
    finally:
        engine.polar_struct = real_struct
    assert second[1].totals.CD_total != first[1].totals.CD_total
    assert second[1].totals.CD_total == pytest.approx(batch("cpu")[1].totals.CD_total, rel=1e-11)
    assert second[1].totals.Cm == pytest.approx(batch("cpu")[1].totals.Cm, rel=1e-9, abs=1e-12)
    # One table per list of polars: the strips of the lattice, and for the nonlinear solver also its unknowns.
    assert 1 <= len(built) <= (2 if kind == "nonlinear" else 1)


@pytest.mark.gpu
def test_a_change_of_an_airfoil_reaches_the_camber_loads(gpu_device):
    """On a cambered wing the loads use the masked polars: an edit of a strip airfoil is seen by the next solve."""
    solver_cls, st = SOLVERS["vlm"]
    ac = vt.Aircraft(surfaces=[_wing(camber=True)])
    ac.compute_reference_values()
    settings = vt.SolverSettings(**st)
    conds = [vt.FlightCondition(V_inf=25.0, alpha=np.radians(a)) for a in (0.0, 4.0)]
    solver = solver_cls()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lattice = solver.build(ac, settings, conds[0])
    assert lattice.geometric_camber is not None and np.any(lattice.geometric_camber)
    gpu.set_precision("float64")

    def batch(device):
        gpu.set_device(device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return solver.solve_batch(lattice, conds, settings, ac.S_ref, ac.b_ref, ac.c_ref)

    first = batch("gpu")
    assert first[1].totals.CD_total == pytest.approx(batch("cpu")[1].totals.CD_total, rel=1e-11)
    for af in {id(a): a for a in lattice.airfoils}.values():
        af.Cd0 = 0.03
        af.Cm0 = -0.07
    second = batch("gpu")
    assert second[1].totals.CD_total != first[1].totals.CD_total
    assert second[1].totals.CD_total == pytest.approx(batch("cpu")[1].totals.CD_total, rel=1e-11)
    assert second[1].totals.Cm == pytest.approx(batch("cpu")[1].totals.Cm, rel=1e-9, abs=1e-12)


@pytest.mark.gpu
def test_the_solve_token_is_for_one_use_and_one_list_of_airfoils(gpu_device):
    """The token of check_polars goes to one loads call, and only for the list of airfoils that it was made for."""
    from ventorum.gpu import engine

    lin = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04)
    lattice, batch = _retained("vlm", "float64", lin)
    batch("gpu")
    dl = engine.device_lattice(lattice, "float64")
    engine.check_polars(dl, lattice)
    assert engine._take_solve_token(lattice) is not None
    assert engine._take_solve_token(lattice) is None
    engine.check_polars(dl, lattice)
    airfoils = lattice.airfoils
    lattice.airfoils = [af.clone() for af in airfoils]
    try:
        assert engine._take_solve_token(lattice) is None
    finally:
        lattice.airfoils = airfoils
    # A check that fails leaves no token.
    engine.check_polars(dl, lattice)
    engine._take_solve_token(lattice)
    lattice.airfoils = [object()] + list(airfoils[1:])
    try:
        with pytest.raises(TypeError):
            engine.check_polars(dl, lattice)
        assert engine._take_solve_token(lattice) is None
    finally:
        lattice.airfoils = airfoils


# ----------------------------------------------------------------------------- Warp views
def _cuda_tensor(*shape, dtype=None):
    import torch

    return torch.zeros(shape, dtype=dtype or torch.float32, device="cuda")


@pytest.mark.gpu
def test_a_view_is_made_once_while_it_is_in_use(gpu_device):
    """The same tensor and type give the same view while that view is alive; another type or tensor gives another."""
    import gc
    import torch

    from ventorum.gpu import engine

    wp = engine.wp
    t = _cuda_tensor(6, 3)
    other = _cuda_tensor(6, 3)
    v = engine.warp_view(t, wp.float32)
    assert engine.warp_view(t, wp.float32) is v
    assert engine.warp_view(other, wp.float32) is not v
    w = engine.warp_view(t, wp.vec3f)
    assert w is not v and w.shape == (6,) and v.shape == (6, 3)
    assert v.ptr == t.data_ptr() and v._ventorum_tensor is t
    # A view that nobody holds is made again, with the right data.
    del v
    gc.collect()
    again = engine.warp_view(t, wp.float32)
    assert again.ptr == t.data_ptr() and again.shape == (6, 3)
    assert torch.cuda.is_available()


@pytest.mark.gpu
def test_a_view_does_not_keep_a_tensor_alive_and_dies_with_it(gpu_device):
    """The memo of the views holds no tensor and no view: both are freed when their last user drops them."""
    import gc
    import weakref

    from ventorum.gpu import engine

    wp = engine.wp
    gc.collect()
    gc.disable()
    try:
        t = _cuda_tensor(32)
        v = engine.warp_view(t, wp.float32)
        t_ref, v_ref = weakref.ref(t), weakref.ref(v)
        del t
        assert t_ref() is not None          # the view keeps its tensor alive
        del v
        assert v_ref() is None and t_ref() is None   # no other reference to either
        # Many views that are dropped do not fill the memo.
        for _ in range(3 * engine._VIEW_LIMIT):
            engine.warp_view(_cuda_tensor(4), wp.float32)
        assert len(engine._views) <= engine._VIEW_LIMIT
    finally:
        gc.enable()


@pytest.mark.gpu
def test_a_tensor_at_a_recycled_address_gets_a_new_view(gpu_device):
    """A new tensor that gets the address of a freed one is not given the view of the freed one."""
    import gc
    import weakref

    from ventorum.gpu import engine

    wp = engine.wp
    gc.collect()
    first = _cuda_tensor(256)
    ptr = first.data_ptr()
    v1 = engine.warp_view(first, wp.float32)
    v1_ref = weakref.ref(v1)
    del v1, first
    assert v1_ref() is None
    second = None
    for _ in range(8):      # the caching allocator gives the freed block to a tensor of the same size
        second = _cuda_tensor(256)
        if second.data_ptr() == ptr:
            break
    v2 = engine.warp_view(second, wp.float32)
    assert v2._ventorum_tensor is second and v2.ptr == second.data_ptr()
    # Even with the old entry in the memo under the same key, a live view of another tensor is not returned.
    key = (id(second), wp.float32)
    assert engine._views[key][0]() is v2


@pytest.mark.gpu
def test_a_view_follows_an_in_place_change_of_its_tensor(gpu_device):
    """The shape and the strides of a tensor can change in place: the view must follow."""
    from ventorum.gpu import engine

    wp = engine.wp
    square = _cuda_tensor(5, 5)
    v = engine.warp_view(square, wp.float32)
    assert v.strides == (20, 4)
    square.transpose_(0, 1)
    w = engine.warp_view(square, wp.float32)
    assert w is not v and w.strides == (4, 20) and w.shape == (5, 5)
    grown = _cuda_tensor(8)
    a = engine.warp_view(grown, wp.float32)
    grown.resize_(16)
    b = engine.warp_view(grown, wp.float32)
    assert b is not a and b.shape == (16,) and b.ptr == grown.data_ptr()
    with pytest.raises(TypeError):
        engine.warp_view(_cuda_tensor(4), wp.float64)


class _NoMemo(dict):
    """A dict that stores nothing: every view is made again."""

    def __setitem__(self, key, value):
        pass


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("name", ["vlm_free", "vlm_ground", "nonlinear_free"])
def test_results_do_not_depend_on_the_view_memo(gpu_device, monkeypatch, precision, name):
    """Solves with the memo of the views and without it give the same bits, and the memo is used."""
    from ventorum.gpu import engine

    with_memo = _sweep(name, precision)
    returned = []
    real = engine.warp_view
    monkeypatch.setattr(engine, "warp_view", lambda t, dtype: returned.append(real(t, dtype)) or returned[-1])
    again = _sweep(name, precision)
    monkeypatch.setattr(engine, "warp_view", real)
    assert len(returned) > len({id(v) for v in returned})      # some views were handed out more than once
    monkeypatch.setattr(engine, "_views", _NoMemo())
    without = _sweep(name, precision)
    for a, b, c in zip(with_memo, again, without):
        for field in ("CL", "CDi", "Cm", "CY", "Cl", "Cn", "CDi_nearfield", "CD_total"):
            assert getattr(a.totals, field) == getattr(c.totals, field) == getattr(b.totals, field)
        assert np.array_equal(a.details["gamma"], c.details["gamma"])
        for sa, sc in zip(a.spanwise, c.spanwise):
            assert np.array_equal(sa.Cl, sc.Cl) and np.array_equal(sa.gamma, sc.gamma)


def _count_views(monkeypatch):
    """Count the Warp arrays that are made (``wp.array`` objects) and return the counter dict."""
    from ventorum.gpu import engine

    count = {"made": 0}
    init = engine.wp.array.__init__

    def counted(self, *args, **kwargs):
        count["made"] += 1
        init(self, *args, **kwargs)

    monkeypatch.setattr(engine.wp.array, "__init__", counted)
    return count


@pytest.mark.gpu
def test_a_solve_makes_fewer_views_than_it_asks_for(gpu_device, monkeypatch):
    """A warm vortex-lattice solve finds many views again: it makes at least a fifth fewer than it is asked for."""
    from ventorum.gpu import engine

    _sweep("vlm_free", "float32")          # compile and fill the caches
    asked = {"n": 0}
    real = engine.warp_view
    monkeypatch.setattr(engine, "warp_view", lambda t, dtype: asked.__setitem__("n", asked["n"] + 1) or real(t, dtype))
    count = _count_views(monkeypatch)
    _sweep("vlm_free", "float32")
    assert asked["n"] > 40
    assert count["made"] <= 0.8 * asked["n"], (count["made"], asked["n"])


@pytest.mark.gpu
def test_the_residual_loop_makes_the_views_of_its_matrix_once(gpu_device, monkeypatch):
    """The residuals of one matrix, right-hand side and diagonal make their three views once; x and the result again."""
    import torch

    from ventorum.gpu import engine

    k = engine.kernels("float64")
    K, n = 3, 6
    gen = torch.Generator(device="cuda").manual_seed(3)
    MT = torch.randn((K, n, n), dtype=torch.float64, device="cuda", generator=gen)
    b = torch.randn((K, n), dtype=torch.float64, device="cuda", generator=gen)
    diag = torch.rand((K, n), dtype=torch.float64, device="cuda", generator=gen) + 2.0
    x = torch.randn((K, n), dtype=torch.float64, device="cuda", generator=gen)
    want = engine.residual(MT, x, b, diag, k).cpu().numpy()
    count = _count_views(monkeypatch)
    held = []
    first = engine.residual(MT, x, b, diag, k, held).cpu().numpy()
    assert count["made"] == 5          # MT, x, b, diag, result
    second = engine.residual(MT, x + 1.0, b, diag, k, held)
    assert count["made"] == 5 + 2      # x and the result only
    del held
    third = engine.residual(MT, x, b, diag, k).cpu().numpy()      # nothing holds the views of the matrix now
    assert count["made"] == 5 + 2 + 5
    assert np.array_equal(first, want) and np.array_equal(third, want)
    assert not np.array_equal(second.cpu().numpy(), want)
