# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Guard: XFOIL can start only through the headless start of the runner.

Ventorum runs XFOIL headless only (no plot window, no console window). The
rules are in :func:`ventorum.aero.xfoil_runner._start_xfoil`, and the tests
of ``tests/test_xfoil_runner.py`` check every run path at run time. This
test reads the source of the package and checks that no other code can
start a process: the only process starts are the headless XFOIL start, the
hardware queries of :mod:`ventorum.hardware.detector`, and the Python process
in which the tuner measures the import of PyTorch. The last two do not start
XFOIL. A new process start through these modules anywhere else fails
this test, also with an import alias, so a later change cannot start XFOIL
in another way by mistake.
"""

from __future__ import annotations

import ast
from pathlib import Path

import ventorum

PACKAGE = Path(ventorum.__file__).resolve().parent

#: Functions of the standard library that start a process.
_SUBPROCESS_CALLS = frozenset({"run", "Popen", "call", "check_call", "check_output", "getoutput",
                               "getstatusoutput"})
_OS_CALLS = frozenset({"system", "popen", "startfile"})
_OS_PREFIXES = ("spawn", "exec", "posix_spawn")
_ASYNCIO_CALLS = frozenset({"create_subprocess_exec", "create_subprocess_shell"})

#: Process starts that are allowed: (module path relative to the package, enclosing function or
#: None for any function of the module).
_ALLOWED = {
    ("aero/xfoil_runner.py", "_start_xfoil"),
    ("hardware/detector.py", None),
    ("hardware/tuner.py", "_torch_import_seconds"),
}


def _process_starts(tree: ast.AST) -> list[tuple[int, str, str | None]]:
    """Return (line, call text, enclosing function) of every process start in *tree*."""
    modules = {"subprocess": "subprocess", "os": "os", "asyncio": "asyncio"}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in modules:
                    modules[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in ("subprocess", "os", "asyncio"):
            for alias in node.names:
                name = alias.name
                if (name in _SUBPROCESS_CALLS or name in _OS_CALLS or name in _ASYNCIO_CALLS
                        or name.startswith(_OS_PREFIXES)):
                    imported.add(alias.asname or name)
    starts = []

    def visit(node, function):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
            if isinstance(child, ast.Call):
                f = child.func
                text = None
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                    owner, attr = f.value.id, f.attr
                    module = modules.get(owner)
                    if module == "subprocess" and attr in _SUBPROCESS_CALLS:
                        text = f"subprocess.{attr}"
                    elif module == "os" and (attr in _OS_CALLS or attr.startswith(_OS_PREFIXES)):
                        text = f"os.{attr}"
                    elif module == "asyncio" and attr in _ASYNCIO_CALLS:
                        text = f"asyncio.{attr}"
                elif isinstance(f, ast.Name) and f.id in imported:
                    text = f.id
                if text is not None:
                    starts.append((child.lineno, text, function))
            visit(child, inner)

    visit(tree, None)
    return starts


def test_only_the_headless_xfoil_start_and_the_hardware_queries_start_processes():
    """Every process start of the package is the headless XFOIL start, a hardware query or the import measurement."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for line, text, function in _process_starts(tree):
            if (rel, function) in _ALLOWED or (rel, None) in _ALLOWED:
                continue
            found.append(f"{rel}:{line} {text} in {function}")
    assert not found, "process starts outside the headless XFOIL start: " + "; ".join(found)


def test_the_xfoil_runner_starts_xfoil_in_one_place():
    """The runner has exactly one process start, inside ``_start_xfoil``."""
    tree = ast.parse((PACKAGE / "aero" / "xfoil_runner.py").read_text(encoding="utf-8"))
    starts = _process_starts(tree)
    assert [(text, function) for _, text, function in starts] == [("subprocess.run", "_start_xfoil")]


def test_the_hardware_queries_do_not_start_xfoil():
    """The hardware detector starts only its system queries, never XFOIL."""
    source = (PACKAGE / "hardware" / "detector.py").read_text(encoding="utf-8").lower()
    assert "xfoil" not in source


def test_the_import_measurement_of_the_tuner_starts_only_this_python(monkeypatch):
    """The tuner has one process start: this Python interpreter with a fixed program that imports PyTorch."""
    import subprocess
    import sys

    from ventorum.hardware import tuner

    tree = ast.parse((PACKAGE / "hardware" / "tuner.py").read_text(encoding="utf-8"))
    assert [(text, function) for _, text, function in _process_starts(tree)] == [
        ("subprocess.run", "_torch_import_seconds")]
    commands = []

    def _run(argv, **kwargs):
        commands.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="1.5\n", stderr="")

    monkeypatch.setattr(tuner.subprocess, "run", _run)
    assert tuner._torch_import_seconds() == 1.5
    assert commands == [[sys.executable, "-c", tuner._TORCH_IMPORT_PROGRAM]]
    assert "xfoil" not in tuner._TORCH_IMPORT_PROGRAM.lower()


def test_the_guard_finds_a_process_start():
    """The source scan finds direct, imported and asyncio process starts (a check of the guard)."""
    sample = ast.parse(
        "import subprocess, os, asyncio\n"
        "from subprocess import Popen as P\n"
        "def f():\n"
        "    subprocess.run(['xfoil'])\n"
        "    P(['xfoil'])\n"
        "    os.system('xfoil')\n"
        "    os.spawnl(0, 'xfoil')\n"
        "async def g():\n"
        "    await asyncio.create_subprocess_exec('xfoil')\n"
    )
    texts = [(text, function) for _, text, function in _process_starts(sample)]
    assert texts == [("subprocess.run", "f"), ("P", "f"), ("os.system", "f"), ("os.spawnl", "f"),
                     ("asyncio.create_subprocess_exec", "g")]


def test_the_guard_finds_calls_through_module_import_aliases():
    """Module import aliases are resolved to the standard-library process modules."""
    sample = ast.parse(
        "import subprocess as sp, os as _os, asyncio as aio\n"
        "def h():\n"
        "    sp.run(['xfoil'])\n"
        "    sp.Popen(['xfoil'])\n"
        "    _os.system('xfoil')\n"
        "    _os.spawnl(0, 'xfoil')\n"
        "async def k():\n"
        "    await aio.create_subprocess_shell('xfoil')\n"
    )
    texts = [(text, function) for _, text, function in _process_starts(sample)]
    assert texts == [("subprocess.run", "h"), ("subprocess.Popen", "h"), ("os.system", "h"),
                     ("os.spawnl", "h"), ("asyncio.create_subprocess_shell", "k")]
