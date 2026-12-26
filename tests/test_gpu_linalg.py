"""One thread at a time uses the dense GPU solvers of PyTorch.

Solver instances in threads failed in two ways. On Linux the first dense GPU
solve of a process loads a library, and PyTorch refuses a second first call:
"lazy wrapper should be called at most once" (PyTorch issue 90613). The LU
factorisation of a batch of small systems can also give wrong pivots, without
an error, when two threads call it together. A solve of a large float64 batch
can return before the GPU has read its data, and the next thread writes over
them. ``ventorum.gpu.linalg`` holds one lock for these calls, waits for the GPU
at a large batch, and all modules of the package use it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu

torch = pytest.importorskip("torch")

from ventorum.gpu import linalg  # noqa: E402 - it needs PyTorch

ROOT = Path(__file__).resolve().parents[1]

#: Functions of ``torch.linalg`` that factorise or solve.
DENSE = ("solve", "solve_ex", "lu", "lu_factor", "lu_factor_ex", "lu_solve", "inv", "inv_ex", "det", "slogdet",
         "cholesky", "cholesky_ex", "solve_triangular", "lstsq", "pinv", "qr", "eig", "eigh", "eigvals", "eigvalsh", "svd",
         "svdvals")


def _child(code: str, *arguments: str) -> dict:
    """Run *code* in a new process with this tree and return the JSON data of its last line."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    proc = subprocess.run([sys.executable, "-c", code, *arguments], capture_output=True, text=True, env=env,
                          cwd=str(ROOT), timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ------------------------------------------------------------------ CPU tests
def _systems(k=3, n=6):
    rng = np.random.default_rng(5)
    a = torch.as_tensor(rng.normal(size=(k, n, n)) + 4.0 * np.eye(n))
    return a, torch.as_tensor(rng.normal(size=(k, n, 2)))


def _assert_same(got, expected, name=""):
    """Check two results of a dense solve to round-off: a LAPACK call can give other last bits at another address."""
    torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-11, msg=lambda text: f"{name}: {text}")


def test_the_functions_are_those_of_torch():
    """Each function gives the result of the function of ``torch.linalg`` with its name."""
    a, b = _systems()
    factors, pivots = torch.linalg.lu_factor(a)
    arguments = {"solve": (a, b), "lu_factor": (a,), "lu_factor_ex": (a,), "lu_solve": (factors, pivots, b),
                 "inv_ex": (a,), "det": (a,), "lstsq": (a, b)}
    for name, args in arguments.items():
        got, expected = getattr(linalg, name)(*args), getattr(torch.linalg, name)(*args)
        if isinstance(expected, torch.Tensor):
            got, expected = (got,), (expected,)
        assert len(got) == len(expected)
        for x, y in zip(got, expected):
            _assert_same(x, y, name)
    for upper in (True, False):
        got = linalg.solve_triangular(a, b, upper=upper, unitriangular=not upper)
        _assert_same(got, torch.linalg.solve_triangular(a, b, upper=upper, unitriangular=not upper))


def test_a_singular_system_keeps_its_error():
    a, b = _systems()
    a[1] = 0.0
    with pytest.raises(torch.linalg.LinAlgError, match="singular"):
        linalg.solve(a, b)
    with pytest.raises(RuntimeError, match="is zero"):
        linalg.lu_factor(a)


def test_one_gpu_call_at_a_time_and_no_lock_for_the_cpu(monkeypatch):
    """Eight threads call GPU functions together: the calls do not overlap. A CPU call does not wait for them."""
    inside, most = [], []

    def slow(*args, **kwargs):
        inside.append(1)
        most.append(len(inside))
        time.sleep(0.02)
        inside.pop()
        return args[0], SimpleNamespace(cpu=lambda: SimpleNamespace(any=lambda: False))

    for name in ("solve_ex", "lu_factor", "lu_factor_ex", "lu_solve", "inv_ex", "det", "lstsq", "solve_triangular"):
        monkeypatch.setattr(torch.linalg, name, slow)
    x = SimpleNamespace(is_cuda=True, dtype=torch.float64, shape=torch.Size((3, 6, 6)))
    calls = [lambda: linalg.solve(x, x), lambda: linalg.lu_factor(x), lambda: linalg.lu_factor_ex(x),
             lambda: linalg.lu_solve(x, x, x), lambda: linalg.inv_ex(x), lambda: linalg.det(x),
             lambda: linalg.lstsq(x, x), lambda: linalg.solve_triangular(x, x, upper=True)]
    barrier = threading.Barrier(len(calls))
    threads = [threading.Thread(target=lambda call=call: (barrier.wait(), call())) for call in calls]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most == [1] * len(calls)
    a, b = _systems()
    with linalg._lock:
        assert linalg.solve(a, b).shape == b.shape


def test_no_module_calls_the_dense_functions_of_torch_itself():
    """The package calls them through ``ventorum.gpu.linalg``. The exceptions work on CPU tensors only."""
    allowed = {
        ("panel2d/vii.py", "_TORCH.linalg.solve("): 2,       # _host_solve: arrays of the host
        ("panel3d/solver.py", "torch.linalg.lu_factor("): 1,  # the LU of PyTorch on the CPU
    }
    pattern = re.compile(r"(?<![`.\w])((?:torch|xp|_TORCH|self\.xp|be\.xp)\.linalg\.(?:" + "|".join(DENSE) + r")\("
                         r"|torch\.inverse\(|\w+\.inverse\(\)|from torch import linalg|from torch\.linalg import)")
    found: dict = {}
    for path in sorted((ROOT / "ventorum").rglob("*.py")):
        name = path.relative_to(ROOT / "ventorum").as_posix()
        if name == "gpu/linalg.py":
            continue
        for call in pattern.findall(path.read_text(encoding="utf-8")):
            found[name, call] = found.get((name, call), 0) + 1
    assert found == allowed


# ------------------------------------------------------------------ GPU tests
@pytest.fixture
def cuda(monkeypatch):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float32")
    yield
    gpu.release()


@pytest.mark.gpu
def test_a_singular_gpu_system_keeps_its_error(cuda):
    a, b = (t.cuda() for t in _systems())
    _assert_same(linalg.solve(a, b), torch.linalg.solve(a, b))
    a[1] = 0.0
    with pytest.raises(torch.linalg.LinAlgError, match="singular"):
        linalg.solve(a, b)
    assert not linalg._lock.locked()


@pytest.mark.gpu
@pytest.mark.parametrize("name, systems, unknowns, dtype", [
    ("solve_ex", 9, 520, torch.float64),
    ("lu_solve", 9, 520, torch.float64),
    ("inv_ex", 9, 520, torch.float64),
    ("solve_triangular", 9, 520, torch.float64),
    ("lu_solve", 2, linalg._WAIT_ABOVE + 1, torch.float64),
    ("lu_solve", 2, linalg._WAIT_ABOVE + 1, torch.complex128),
])
def test_the_gpu_has_finished_a_large_batch_when_the_lock_is_free(cuda, name, systems, unknowns, dtype):
    """The GPU has no work left after the call, so another thread cannot write over its data.

    The products before the call keep the GPU busy: without the wait, the
    call returns while they run. PyTorch 2.6.0 gave NaN or wrong solutions in
    threads for the float64 cases. No wrong result of a complex batch is known;
    the wait holds for it too.
    """
    device = torch.device("cuda:0")
    x = torch.rand((2000, 2000), device=device)
    a = torch.rand((systems, unknowns, unknowns), dtype=dtype, device=device)
    a.diagonal(dim1=1, dim2=2).add_(200.0)
    b = torch.rand((systems, unknowns, 1), dtype=dtype, device=device)
    factors, pivots = torch.linalg.lu_factor(a)
    call = {"solve_ex": lambda: linalg._call("solve_ex", a, b)[0], "lu_solve": lambda: linalg.lu_solve(factors, pivots, b),
            "inv_ex": lambda: linalg.inv_ex(a)[0] @ b,
            "solve_triangular": lambda: linalg.solve_triangular(factors, b, upper=True)}[name]
    alone = call()
    if name == "inv_ex":
        call = lambda: linalg.inv_ex(a)[0]  # noqa: E731 - the product with b would run after the wait
    torch.cuda.synchronize()
    for _ in range(8):
        torch.mm(x, x)
    got = call()
    assert torch.cuda.current_stream(device).query()
    if name in ("solve_ex", "lu_solve", "inv_ex"):
        solution = got @ b if name == "inv_ex" else got
        assert torch.allclose(solution, alone, rtol=1e-4 if dtype == torch.float32 else 1e-11, atol=0.0)
        residual = (a @ solution - b).abs().max()
        assert float(residual) < (1e-3 if dtype == torch.float32 else 1e-11)


def _wing(**options):
    sections = [vt.WingSection(0.0, 1.0, shape="0012"), vt.WingSection(1.0, 0.8, shape="0012")]
    return vt.Aircraft(surfaces=[vt.LiftingSurface(name="Wing", semi_span=3.0, n_panels=4, sections=sections, **options)])


def _condition(**options):
    return vt.FlightCondition(V_inf=20.0, alpha=np.radians(3.0), **options)


def _steady(solver, **options):
    settings = vt.SolverSettings(solver_type=solver, n_panels=4, panel_cache=False, **options)
    vt.analyze(_wing(), _condition(), settings=settings)


def _coupling(model, n_chord=3):
    from ventorum.core.datatypes import LinearAirfoil
    from ventorum.viscous.alpha_correction import solve_viscous

    settings = vt.SolverSettings(n_panels=4, n_chord=n_chord)
    solve_viscous(_wing(), _condition(), settings, LinearAirfoil(a0=5.0, Cd0=0.01), model=model)


def _unsteady(function, solver="vlm", **options):
    settings = vt.SolverSettings(solver_type=solver, n_panels=4, n_chord=6, panel_cache=False)
    function(_wing(), _condition(), settings, **options)


def _gradients():
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=2)
    vt.gradients(_wing(), _condition(), settings, outputs=("CL",), wrt=("alpha",))


def _section(viscous):
    from ventorum.airfoil import airfoil
    from ventorum.panel2d.solver import solve_inviscid
    from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

    coords = airfoil("0012").repanel(n_panels=60).coords
    if viscous:
        solve_viscous_batch([ViscousCase(coords, 1.0, 1e6, tol=1e-4)], device="cuda")
    else:
        solve_inviscid(coords, [1.0], backend="torch", device="cuda")


#: One small case of each GPU path that factorises or solves with PyTorch.
PATHS = {
    "vlm": lambda: _steady("vlm"),
    "linear": lambda: _steady("linear"),
    "nonlinear": lambda: _steady("nonlinear"),
    "panel3d": lambda: _steady("panel3d", n_chord=10),
    "viscous vlm": lambda: _coupling("vlm"),
    "viscous llt": lambda: _coupling("llt"),
    "viscous panel3d": lambda: _coupling("panel3d", n_chord=10),
    "dynamic derivatives": lambda: _unsteady(vt.dynamic_derivatives, k=(0.0, 0.1)),
    "vlm march": lambda: _unsteady(vt.time_response, n_steps=2),
    "panel march": lambda: _unsteady(vt.time_response, "panel3d", n_steps=2),
    "gradients": _gradients,
    "2D inviscid": lambda: _section(False),
    "2D viscous batch": lambda: _section(True),
}


@pytest.mark.gpu
@pytest.mark.parametrize("path", PATHS)
def test_each_gpu_path_holds_the_lock_for_its_dense_calls(cuda, monkeypatch, path):
    """No GPU path factorises or solves on the GPU without the lock."""
    calls = []

    def watched(name, real):
        def call(*args, **kwargs):
            if any(isinstance(a, torch.Tensor) and a.is_cuda for a in args):
                calls.append((name, linalg._lock.locked()))
            return real(*args, **kwargs)
        return call

    for name in DENSE:
        if hasattr(torch.linalg, name):
            monkeypatch.setattr(torch.linalg, name, watched(name, getattr(torch.linalg, name)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        PATHS[path]()
    assert calls and all(held for _, held in calls), calls
    assert not linalg._lock.locked()


_INSTANCES = r"""
import json
import threading
import time

import numpy as np
import torch

import ventorum as vt
from ventorum import gpu

# The rule of the PyTorch builds that load their dense GPU library at the first call: the load takes some time,
# and each thread that comes before its end asks for one more load.
lock = threading.Lock()
state = {"loaded": False, "loads": 0}


def lazy(real):
    def call(*args, **kwargs):
        if not state["loaded"] and any(isinstance(a, torch.Tensor) and a.is_cuda for a in args):
            time.sleep(0.5)
            with lock:
                state["loads"] += 1
                state["loaded"] = True
                if state["loads"] > 1:
                    raise RuntimeError("lazy wrapper should be called at most once")
        return real(*args, **kwargs)
    return call


for name in ("solve", "solve_ex", "lu_factor", "lu_factor_ex", "lu_solve", "inv", "inv_ex"):
    setattr(torch.linalg, name, lazy(getattr(torch.linalg, name)))

gpu.set_device("gpu")
angles = np.linspace(-2.0, 10.0, 25)


def instances():
    rows = []
    for i, solver in enumerate(("vlm", "linear", "nonlinear", "linear")):
        wing = vt.LiftingSurface(name="Wing", semi_span=3.0 + i, sections=[
            vt.WingSection(0.0, 1.2), vt.WingSection(1.0, 0.8, twist=np.radians(-1.0))])
        rows.append(vt.Ventorum(solver, geometry=wing, alpha_sweep_deg=angles, solver=solver, n_panels=30))
    return rows


def run(threads):
    rows = vt.run_parallel_instances(instances(), max_concurrent_instances=threads,
                                     instance_backend="thread" if threads > 1 else "serial")
    return rows, [[r.totals.CL for r in inst.sweep_results] for inst in rows if inst.status == "completed"]


def other(lift, alone):
    # Wrong pivots change the lift by about 1 %. The last bits can depend on the GPU libraries.
    return len(lift) != len(alone) or not np.allclose(lift, alone, rtol=1e-5, atol=1e-7)


rows, lift = run(4)
data = {
    "errors": [inst.error for inst in rows if inst.status != "completed"],
    "loads": state["loads"],
    "devices": sorted({r.details["dispatch"]["device"] for inst in rows if inst.status == "completed"
                       for r in inst.sweep_results}),
}
alone = run(1)[1]
data["different"] = sum(other(row, alone) for row in (lift, *(run(4)[1] for _ in range(60))))
print(json.dumps(data))
"""


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_parallel_gpu_instances_in_a_new_process(monkeypatch, precision):
    """Four instances in threads make the first GPU solves of a process together, and give the results of serial runs.

    Without the lock, only one instance passed the first call on a PyTorch
    build with a lazy dense library, and a repeated run gave a wrong lift now
    and then: the sweeps have 25 systems of 30 unknowns.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    monkeypatch.setenv("VENTORUM_GPU_PRECISION", precision)
    assert _child(_INSTANCES) == {"errors": [], "loads": 1, "devices": ["gpu"], "different": 0}


_TOGETHER = r"""
import importlib
import json
import sys
import threading
import time

import torch

module = importlib.import_module(sys.argv[1])
device = torch.device("cuda:0")
shapes = [(25, 30), (100, 20), (40, 32), (25, 24), (5, 200), (1, 300), (3, 90), (64, 17)]


def system(i):
    generator = torch.Generator(device=device).manual_seed(i)
    k, n = shapes[i]
    dtype = torch.float64 if i % 2 == 0 else torch.float32
    a = torch.rand((k, n, n), dtype=dtype, device=device, generator=generator) / n
    a.diagonal(dim1=1, dim2=2).add_(3.0)
    return a, torch.rand((k, n, 1), dtype=dtype, device=device, generator=generator) + 1.0


def results(a, b):
    factors, pivots, _ = module.lu_factor_ex(a.clone())
    return [module.solve(a.clone(), b), pivots, module.lu_solve(factors, pivots, b), module.inv_ex(a.clone())[0]]


# The first dense calls of the process come from all threads together; the references follow after them.
systems = [system(i) for i in range(len(shapes))]
barrier = threading.Barrier(len(shapes))
kept, errors = [[] for _ in shapes], []


def run(i):
    barrier.wait()
    try:
        stop = time.perf_counter() + 5.0
        while time.perf_counter() < stop:
            kept[i].append(torch.cat([r.double().flatten() for r in results(*systems[i])]))
            if len(kept[i]) > 40:
                kept[i] = list(torch.unique(torch.stack(kept[i]), dim=0))
    except Exception as exc:
        errors.append(str(exc).splitlines()[0])


threads = [threading.Thread(target=run, args=(i,)) for i in range(len(shapes))]
for t in threads:
    t.start()
for t in threads:
    t.join()
wrong = []
for i, rows in enumerate(kept):
    alone = torch.cat([r.double().flatten() for r in results(*systems[i])])
    if any(not torch.allclose(row, alone, rtol=1e-4, atol=1e-6) for row in rows):
        wrong.append(shapes[i])
print(json.dumps({"errors": sorted(set(errors)), "wrong": wrong}))
"""


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("module", ["ventorum.gpu.linalg", pytest.param("torch.linalg", marks=pytest.mark.xfail(
    strict=False, reason="PyTorch itself is not safe for threads here"))])
def test_dense_solves_of_eight_threads(module):
    """Eight threads factorise and solve batches together in a new process, and each result is the one of a call alone.

    With the plain functions of PyTorch (2.6.0, Windows) some batches of
    small systems get wrong pivots, and larger solves next to them can be
    wrong too. This case is not a rule for Ventorum: it
    shows whether the installed PyTorch needs the lock.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    assert _child(_TOGETHER, module) == {"errors": [], "wrong": []}
