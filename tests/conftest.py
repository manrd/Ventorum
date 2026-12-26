# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Shared test settings.

The tests compare the solve paths of the CPU to the bit. On a machine with a
GPU, the ``"auto"`` device would send large solves to the GPU pipelines
(:mod:`ventorum.gpu`), whose results differ at round-off (float64) or at the
float32 level. Every test therefore runs with the CPU device, except the
tests marked ``gpu``, which select the device themselves.

The tests also must not depend on their order. A process-wide setting that a
test leaves changed (a forced kernel backend, the device, the precision, a
cache limit) would change the code path of each later test. The fixture
``_keep_process_settings`` puts these settings back after each test, and a test
that leaves one changed fails.
The fixture ``_forget_probe_answers`` removes the answers of the machine
checks that a test with a fake GPU or a fake package left in the process.

The tests also must not depend on the tuner profile of the machine
(:mod:`ventorum.hardware.profile`): the profile selects kernel backends,
thread counts and GPU thresholds. For the full test session,
``VENTORUM_CONFIG_DIR`` points to an empty temporary folder (set in
``pytest_configure``, before the test modules are imported), so every test
sees no profile and uses the built-in defaults. Subprocesses of the tests
get the same setting. A test of the profile behaviour opts in: it sets
``VENTORUM_CONFIG_DIR`` to its own folder with ``monkeypatch`` (the
``config_dir`` fixtures of the tuner and hardware tests), or it uses the
``machine_profile`` fixture to read the real profile of the machine.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

#: Environment variable that sets the folder of the machine profile.
CONFIG_DIR_ENV = "VENTORUM_CONFIG_DIR"

#: Profile folder of the environment before the test session, or None.
_ORIGINAL_CONFIG_DIR = os.environ.get(CONFIG_DIR_ENV)


def pytest_configure(config):
    """Point the machine profile folder to an empty folder before collection.

    The hook runs before the test modules are imported, so no module can
    read the profile of the machine at import time.
    """
    from ventorum.hardware import profile

    folder = tempfile.mkdtemp(prefix="ventorum_no_machine_profile_")
    config._ventorum_no_profile_dir = folder
    os.environ[CONFIG_DIR_ENV] = folder
    profile.reset_profile_cache()


def pytest_unconfigure(config):
    """Restore the profile folder of the environment and remove the empty folder."""
    from ventorum.hardware import profile

    if _ORIGINAL_CONFIG_DIR is None:
        os.environ.pop(CONFIG_DIR_ENV, None)
    else:
        os.environ[CONFIG_DIR_ENV] = _ORIGINAL_CONFIG_DIR
    profile.reset_profile_cache()
    folder = getattr(config, "_ventorum_no_profile_dir", None)
    if folder is not None:
        shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture(scope="session")
def xfoil_probe():
    """Return the one-point check so unit tests can also run it with a fake."""
    from ventorum.aero import xfoil_runner

    def probe():
        try:
            xfoil_runner.run_xfoil("naca 0012", Re=1e6, alpha_start=0.0, alpha_end=0.0, timeout=15.0)
        except FileNotFoundError:
            pytest.skip("XFOIL executable not found")
        except xfoil_runner._XfoilPolarError:
            # A build the runner supports (6.99) or a machine that requires XFOIL must not skip:
            # a missing polar there is a runner regression, not an unsupported build.
            version = xfoil_runner.xfoil_version() or ""
            if os.environ.get("VENTORUM_REQUIRE_XFOIL") == "1" or "6.99" in version:
                raise
            pytest.skip(f"unsupported XFOIL build ({version or 'unknown version'})")

    return probe


@pytest.fixture(scope="session")
def supported_xfoil(xfoil_probe):
    """Check once that the installed XFOIL can write a usable polar."""
    xfoil_probe()


@pytest.fixture
def machine_profile(monkeypatch):
    """Opt in to the real tuner profile of the machine for one test.

    The fixture restores the profile folder that was set before the test
    session (or the default folder of the system) and forgets the cached
    profile before and after the test.
    """
    from ventorum.hardware import profile

    monkeypatch.delenv(CONFIG_DIR_ENV, raising=False)
    original = _ORIGINAL_CONFIG_DIR
    if original is not None:
        monkeypatch.setenv(CONFIG_DIR_ENV, original)
    profile.reset_profile_cache()
    try:
        yield profile.profile_path()
    finally:
        profile.reset_profile_cache()


@pytest.fixture(autouse=True)
def _forget_session_tenuon_parity_records(request):
    """Remove the Tenuon parity record file of the session folder after each test.

    A manual Tenuon selection without an active profile writes
    ``tenuon_parity.json`` into the configuration folder, and the store of
    the records keeps the parsed file in memory. Without this cleanup a
    later test (and its subprocesses) would reuse the record of an earlier
    test, so its result would depend on the test order. The in-process
    record of ``ventorum.utils.tenuon_parity`` stays, as before the parity
    file existed, so the Tenuon tests do not run the check once per test.
    """
    yield
    folder = getattr(request.config, "_ventorum_no_profile_dir", None)
    if folder is not None:
        try:
            (Path(folder) / "tenuon_parity.json").unlink()
        except FileNotFoundError:
            pass
    store = sys.modules.get("ventorum.utils.tenuon_parity_store")
    if store is not None:
        store.reset_cache()


def _windows_user_sid() -> str | None:
    """Return the security identifier of the current Windows user from ``whoami``, or None."""
    try:
        out = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], capture_output=True, text=True,
                             timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    fields = [field.strip().strip('"') for field in out.stdout.strip().split(",")]
    sid = fields[-1] if fields else ""
    return sid if sid.startswith("S-") else None


@pytest.fixture
def deny_file_creation():
    """Return a function that makes a folder refuse new files for this user (a real ACL or mode).

    Windows: an ``icacls`` deny entry of the rights to add a file and to add
    a subfolder (``WD``, ``AD``) for the current user, as in a folder that an
    administrator made read-only. ``os.access`` does not read the ACL, so the
    folder still looks writable to it. POSIX: mode 0o500. The function skips
    the test with the reason when the folder still accepts a new file (for
    example for the root user). At the end of the test the fixture removes
    the deny entry or restores the mode.
    """
    undo = []

    def deny(folder):
        folder = Path(folder)
        if os.name == "nt":
            sid = _windows_user_sid()
            if sid is None:
                pytest.skip("whoami gives no user SID: a write-denied folder cannot be made here")
            who = f"*{sid}"
            res = subprocess.run(["icacls", str(folder), "/deny", f"{who}:(WD,AD)"], capture_output=True,
                                 text=True, timeout=60, check=False)
            if res.returncode != 0:
                pytest.skip(f"icacls cannot set a deny entry: {res.stdout.strip()} {res.stderr.strip()}")
            undo.append(lambda: subprocess.run(["icacls", str(folder), "/remove:d", who], capture_output=True,
                                               text=True, timeout=60, check=False))
        else:
            mode = folder.stat().st_mode & 0o777
            folder.chmod(0o500)
            undo.append(lambda: folder.chmod(mode))
        probe = folder / "write_probe.tmp"
        try:
            fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except PermissionError:
            return folder
        os.close(fd)
        probe.unlink()
        pytest.skip("this user can still create files in the folder (for example the root user)")

    yield deny
    for step in reversed(undo):
        step()


@pytest.fixture(autouse=True)
def _cpu_device_for_cpu_tests(request, _keep_process_settings):
    """Run each test without the ``gpu`` marker on the CPU, and put the device back after it."""
    from ventorum import gpu

    if request.node.get_closest_marker("gpu") is not None:
        yield
        return
    old = gpu.get_device()
    gpu.set_device("cpu")
    try:
        yield
    finally:
        gpu.set_device(old)


#: Process-wide settings of the package: module, variable, start value, and the getter that resolves
#: the setting (or None). Each one has a setter: ``set_kernel_backend`` (CPU and GPU),
#: ``set_vjp_backend``, ``set_device``, ``set_precision``, ``set_cache_limit`` and ``set_enabled``.
#: The start value stands for a module that is not loaded.
_PROCESS_SETTINGS = (
    ("ventorum.aero.vortex", "_kernel_backend", os.environ.get("VENTORUM_KERNEL", "auto").lower(), "get_kernel_backend"),
    ("ventorum.sensitivity.kernels", "_forced", None, None),
    ("ventorum.gpu", "_device", "auto", None),
    ("ventorum.gpu", "_precision", "auto", "get_precision"),
    ("ventorum.gpu", "_kernels", "auto", None),
    ("ventorum.gpu.memory", "_limit", None, "get_cache_limit"),
    ("ventorum.panel2d.kernels_tenuon", "_ENABLED", None, None),
)


def _process_settings() -> list:
    """Return the raw value of each process-wide setting, in the order of ``_PROCESS_SETTINGS``."""
    return [getattr(sys.modules[module], name) if module in sys.modules else start
            for module, name, start, _ in _PROCESS_SETTINGS]


@pytest.fixture(autouse=True)
def _keep_process_settings():
    """Restore the process-wide settings of the package after each test, and fail a test that left one changed.

    A test without the ``gpu`` marker can change the device: ``_cpu_device_for_cpu_tests`` puts it back.

    Three getters resolve the setting: with ``"auto"``, ``vortex.get_kernel_backend()`` gives the backend
    of the platform and ``gpu.get_precision()`` the precision. A test that saves such a result and sets
    it at its end forces that value for each later test. The fixture puts ``"auto"`` back and accepts
    the test. It fails a test that leaves another value.
    """
    before = _process_settings()
    yield
    changed = []
    for (module, name, _, getter), old, new in zip(_PROCESS_SETTINGS, before, _process_settings()):
        if new != old:
            setattr(sys.modules[module], name, old)
            if getter is None or new != getattr(sys.modules[module], getter)():
                changed.append(f"{module}.{name} was {old!r} before the test and {new!r} after it")
    if changed:
        pytest.fail("The test left a process-wide setting changed: " + "; ".join(changed), pytrace=False)


#: Kept answers of machine checks that follow from other checks: module, variable and start value. The
#: package keeps each one for the life of the process, because a machine does not change.
_PROBE_ANSWERS = (
    ("ventorum.gpu.tenuon_support", "_tenuon_status", None),
    ("ventorum.gpu.tenuon_support", "_tenuon_meta", {}),
    ("ventorum.sensitivity.kernels", "_warp_state", None),
)


@pytest.fixture(autouse=True)
def _forget_probe_answers():
    """Put the kept answers of the machine checks back after each test.

    A test that fakes the GPU, NVIDIA Warp or Tenuon can be the first one that asks such a check. The
    answer of the fake machine then stayed in the process: the later tests skipped, or they used a
    kernel set that this machine does not have. A later test asks the check again when it needs it.
    """
    before = [getattr(sys.modules[module], name) if module in sys.modules else start
              for module, name, start in _PROBE_ANSWERS]
    yield
    for (module, name, _), old in zip(_PROBE_ANSWERS, before):
        if module in sys.modules:
            setattr(sys.modules[module], name, old)


@pytest.fixture
def unsafe_float32_kernels(monkeypatch):
    """Open the developer path of the float32 panel kernels for one test.

    The panel kernels refuse float32 (the float32 on-plane band zeroes real
    influences near long panels). Tests of that float32 behaviour run through
    the developer path: the environment variable plus the context manager,
    whose entry warning the fixture checks.
    """
    from ventorum.panel3d.kernels import UNSAFE_FLOAT32_ENV, unsafe_float32_kernels

    monkeypatch.setenv(UNSAFE_FLOAT32_ENV, "1")
    with pytest.warns(RuntimeWarning, match="Unsafe float32 panel kernels"):
        cm = unsafe_float32_kernels("tests of the float32 on-plane band")
        cm.__enter__()
    try:
        yield
    finally:
        cm.__exit__(None, None, None)


@pytest.fixture
def former_sharp_edge(monkeypatch):
    """Reproduce the former discrete equations of a sharp trailing edge in the 2D solvers.

    Tests of the false-branch detector and of the restart paths need a
    false branch. The current equations do not give one on the sections
    of these tests (see tests/test_panel2d_sharp.py). The fixture puts
    back the former two end rows (a zero second difference of gamma at
    each end, no stream-function equation at the edge), the midpoint
    velocities of the wake stations and the convergence test without the
    wake source check. The real Newton solves stay. The fixture isolates
    the free-air factorization cache, so neither formulation can use a
    factor of the other.

    Limits: the former matrix rows are set for a single body and an
    unbatched node array (``matrix[[0, n - 1]]``). Use the fixture only
    for one section in free air.
    """
    from collections import OrderedDict

    import numpy as np

    from ventorum.panel2d import coupling, solver, vii

    assemble = solver.system_matrix

    def former_matrix(nodes, layout, ground=False):
        matrix = assemble(nodes, layout, ground)
        n = layout.n_nodes
        matrix[[0, n - 1]] = 0.0
        matrix[0, :3] = (1.0, -2.0, 1.0)
        matrix[n - 1, n - 3:n] = (1.0, -2.0, 1.0)
        return matrix

    def former_rhs(psi, layout, columns=False):
        rhs = np.zeros((layout.n_nodes + 1, *psi.shape[1:]))
        rhs[1:-2] = psi[1:-1]
        return rhs

    monkeypatch.setattr(coupling, "_free_air", OrderedDict())
    monkeypatch.setattr(solver, "system_matrix", former_matrix)
    monkeypatch.setattr(solver, "full_rhs", former_rhs)
    monkeypatch.setattr(vii.CaseSetup, "_sharp_wake", lambda self: None)
    monkeypatch.setattr(vii, "_sharp_branch_reason", lambda setup, state, ue: None)


@pytest.fixture
def open_slit(monkeypatch):
    """Stop the join of a control at a joint of two surfaces, so that a deflected control opens a slit there.

    The join normally continues on the other surface. A slit stays only at
    a joint of three or more surfaces. The tests of the rules for a slit use
    this fixture with a simple wing in two parts.
    """
    from ventorum.geometry import lattice, lattice_cache

    monkeypatch.setattr(lattice, "_joins_across_joints", lambda surfaces, *args: ([(None, None)] * len(surfaces), {}, [[] for _ in surfaces]))
    lattice_cache.clear()
    yield
    lattice_cache.clear()
