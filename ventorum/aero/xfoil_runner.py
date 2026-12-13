# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Run XFOIL and read its polars as tabulated airfoils.

XFOIL is driven as a black box through its documented interactive commands
(M. Drela and H. Youngren, XFOIL 6.99 user guide): PLOP (plotting options),
the NACA generator, LOAD, PPAR, PANE, GDES with FLAP, OPER with VPAR, PACC,
ASEQ and ALFA. No XFOIL source code is read or used.

XFOIL runs headless on every platform (Windows, Linux, macOS, servers
without a display). The rules are in :func:`xfoil_input` and
:func:`_start_xfoil`, which every XFOIL start uses (runs, both starts of a
two-direction sweep, batches and the version probe):

* The command stream starts with ``PLOP``, ``G`` and a blank line: the
  plotting-options menu, the toggle of the graphics-enable flag and the
  exit of the menu.
* XFOIL runs in its own new temporary folder, so an ``xfoil.def`` file of
  the user (XFOIL reads its defaults from the working folder) cannot change
  the start state.
* ``G`` is a toggle, so the start state is not assumed: XFOIL prints the
  flag in the plotting-options menu, and the last printed value must be
  ``F`` (disabled). Otherwise the run raises a RuntimeError. A build that
  prints no flag line gets one warning per session.
* On Windows the process starts without a console window
  (``CREATE_NO_WINDOW``). On other platforms no creation flag is given and
  no environment variable (for example ``DISPLAY``) is changed.

Menu rules that the command streams follow: in PPAR, a parameter change
needs two blank lines to leave the menu (the first blank line applies the
change and shows the menu again); in VPAR, one blank line after the
parameters returns to OPER (a second blank line would go to the top level
and the next OPER commands would be lost).

Sources: Drela, M., 1989, XFOIL: An analysis and design system for low
Reynolds number airfoils; Drela, M. and Youngren, H., XFOIL 6.99 user guide
(documented commands only).
"""

from __future__ import annotations

import concurrent.futures
import functools
import os
import shutil
import subprocess
import tempfile
import threading
import warnings
from pathlib import Path

import numpy as np

from ventorum.aero.polars import load_xfoil_polar
from ventorum.airfoil.naca import is_naca_designation
from ventorum.core.datatypes import TabulatedAirfoil
from ventorum.core.errors import InputError


#: First command lines of every XFOIL session: open the plotting-options
#: menu (PLOP), toggle the graphics-enable flag (G) and leave the menu
#: (blank line). See :func:`xfoil_input`.
XFOIL_HEADLESS_HEADER: tuple[str, ...] = ("PLOP", "G", "")

#: Text of the plotting-options line that shows the graphics-enable flag.
#: XFOIL prints it as ``G raphics-enable flag:  T`` (or ``F``).
XFOIL_GRAPHICS_FLAG_TEXT = "raphics-enable flag"

#: Process creation flags that start XFOIL without a console window on
#: Windows. Other platforms get 0, and then no flag is passed.
XFOIL_CREATION_FLAGS: int = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))

_GRAPHICS_FLAG_WARNED = False
_GRAPHICS_FLAG_LOCK = threading.Lock()


class _XfoilPolarError(RuntimeError):
    """XFOIL finished but supplied no usable polar for the requested angles."""


def xfoil_input(commands: list[str] | tuple[str, ...]) -> str:
    """Return the standard input text of one headless XFOIL session.

    Headless rule (applied to every XFOIL start by :func:`_start_xfoil`):

    1. Graphics off first: the stream starts with ``PLOP``, ``G`` and a
       blank line (plotting-options menu, toggle of the graphics-enable
       flag, exit of the menu; XFOIL 6.99 user guide).
    2. XFOIL runs in its own new temporary folder, so no ``xfoil.def``
       file of the user changes the start state.
    3. ``G`` is a toggle: the printed flag is checked after the run
       (:func:`check_graphics_disabled`). A flag that is not ``F`` raises
       a RuntimeError.
    4. On Windows the process gets ``CREATE_NO_WINDOW`` (no console
       window); other platforms get no creation flag and no change of the
       environment.

    Parameters
    ----------
    commands : list of str
        XFOIL command lines, without the trailing newline.

    Returns
    -------
    str
        :data:`XFOIL_HEADLESS_HEADER` (graphics off), then *commands*, one
        per line, with a final newline.
    """
    return "\n".join([*XFOIL_HEADLESS_HEADER, *commands]) + "\n"


def check_graphics_disabled(stdout: str) -> bool:
    """Check from the XFOIL output that the graphics are disabled.

    Parameters
    ----------
    stdout : str
        Standard output of one XFOIL session that starts with the
        headless header (:func:`xfoil_input`).

    Returns
    -------
    bool
        True when the last printed graphics-enable flag is ``F``. False
        when the output has no flag line (a build without the
        plotting-options menu); the caller then continues and warns once.

    Raises
    ------
    RuntimeError
        If the last printed flag is not ``F`` (the graphics stay enabled).
    """
    last = None
    for line in stdout.splitlines():
        if XFOIL_GRAPHICS_FLAG_TEXT in line:
            last = line
    if last is None:
        return False
    value = last.split(":", 1)[-1].strip().split()
    flag = value[0].upper() if value else ""
    if flag != "F":
        raise RuntimeError(
            "XFOIL graphics could not be disabled; the plotting-options menu "
            f"shows {last.strip()!r} after the PLOP G toggle. Check the "
            "XFOIL build and its defaults."
        )
    return True


def _warn_no_graphics_flag() -> None:
    """Warn once per session that XFOIL printed no graphics-enable flag."""
    global _GRAPHICS_FLAG_WARNED
    with _GRAPHICS_FLAG_LOCK:
        if _GRAPHICS_FLAG_WARNED:
            return
        _GRAPHICS_FLAG_WARNED = True
    warnings.warn(
        "XFOIL printed no graphics-enable flag after PLOP G: this build may "
        "have no plotting-options menu, so the graphics state is not checked.",
        RuntimeWarning,
        stacklevel=3,
    )


def _start_xfoil(
    executable: str,
    commands: list[str] | tuple[str, ...],
    timeout: float | None,
    check: bool,
) -> subprocess.CompletedProcess:
    """Start one headless XFOIL process and return its completed run.

    The process gets the input of :func:`xfoil_input` (graphics off
    first), runs in its own new temporary folder and, on Windows, starts
    without a console window. After the run the printed graphics flag is
    checked (:func:`check_graphics_disabled`).

    Parameters
    ----------
    executable : str
        Resolved XFOIL executable.
    commands : list of str
        XFOIL command lines. The headless header is added in front. File
        names in the commands must be absolute paths.
    timeout : float or None
        Largest run time [s]. None means no limit.
    check : bool
        Raise :class:`subprocess.CalledProcessError` on a nonzero exit code.

    Returns
    -------
    subprocess.CompletedProcess
        The run, with the standard output and error as text.

    Raises
    ------
    RuntimeError
        If the graphics could not be disabled.
    """
    kwargs: dict = {}
    if XFOIL_CREATION_FLAGS:
        kwargs["creationflags"] = XFOIL_CREATION_FLAGS
    with tempfile.TemporaryDirectory(prefix="ventorum_xfoil_") as workdir:
        # XFOIL can truncate long paths. Give it only short local names,
        # even when the temporary folder itself has a long path.
        local = list(commands)
        folder = Path(workdir)
        if local[0].startswith("load "):
            path = local[0][5:]
            try:
                shutil.copyfile(path, folder / "section.dat")
            except OSError as exc:
                raise InputError(f"Cannot read coordinate file {path}: {exc}") from exc
            local[0] = "load section.dat"
        output = None
        if "pacc" in local:
            index = local.index("pacc") + 1
            output = Path(local[index])
            local[index] = "polar.txt"
        result = subprocess.run(
            [executable],
            input=xfoil_input(local),
            text=True,
            check=check,
            capture_output=True,
            timeout=timeout,
            cwd=workdir,
            **kwargs,
        )
        if output is not None and (folder / "polar.txt").is_file():
            shutil.copyfile(folder / "polar.txt", output)
    if not check_graphics_disabled(result.stdout or ""):
        _warn_no_graphics_flag()
    return result


def resolve_xfoil_executable(executable: str | None = None) -> str:
    """Resolve the XFOIL executable name or path.

    Parameters
    ----------
    executable : str or None
        Explicit executable (library calls only; the agent tools never
        pass one). None uses the environment variable ``VENTORUM_XFOIL``,
        else the ``xfoil`` program that ``shutil.which`` finds on PATH
        (``xfoil.exe`` on Windows, ``xfoil`` on Linux and macOS).

    Returns
    -------
    str
        The executable to run, or ``"xfoil"`` when nothing is found (the
        start then fails with a clear FileNotFoundError). No machine path
        is stored in the code.
    """
    if executable is not None:
        return executable
    env = os.environ.get("VENTORUM_XFOIL")
    if env:
        return env
    return shutil.which("xfoil") or "xfoil"


@functools.lru_cache(maxsize=8)
def _xfoil_version_for_executable(exe: str) -> str:
    """Read and cache the XFOIL version line for a resolved executable."""
    try:
        result = _start_xfoil(exe, ["quit"], timeout=30.0, check=False)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    for line in result.stdout.splitlines():
        if "Version" in line:
            return line.strip()
    return "unknown"


def xfoil_version(executable: str | None = None) -> str:
    """Read the XFOIL version line from its start-up banner.

    Parameters
    ----------
    executable : str or None
        Explicit executable (see :func:`resolve_xfoil_executable`).

    Returns
    -------
    str
        The banner line that holds ``Version`` (for example
        ``"XFOIL Version 6.99"``), or ``"unknown"`` when XFOIL does not run.

    Raises
    ------
    RuntimeError
        If XFOIL starts but its graphics could not be disabled.
    """
    exe = resolve_xfoil_executable(executable)
    return _xfoil_version_for_executable(exe)


xfoil_version.cache_clear = _xfoil_version_for_executable.cache_clear  # type: ignore[attr-defined]
xfoil_version.cache_info = _xfoil_version_for_executable.cache_info  # type: ignore[attr-defined]


def _write_selig_file(path: str | Path, name: str, coordinates: np.ndarray) -> None:
    """Write airfoil coordinates to a Selig-format file for XFOIL LOAD.

    Parameters
    ----------
    path : str or Path
        Output file path.
    name : str
        Airfoil name written on the first line.
    coordinates : np.ndarray
        Points (N, 2) in Selig order: from the trailing edge along the upper
        surface to the leading edge, then along the lower surface back to the
        trailing edge. A closed trailing edge repeats the first point last.
    """
    coords = np.asarray(coordinates, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(
            f"Coordinates must have shape (N, 2), got {coords.shape}."
        )
    if coords.shape[0] < 2:
        raise ValueError("Coordinates must hold at least 2 points.")
    lines = [str(name)]
    lines.extend(f"{float(x):.10f} {float(y):.10f}" for x, y in coords)
    Path(path).write_text("\n".join(lines) + "\n")


#: Answer to the XFOIL FLAP prompt for the hinge y location that makes
#: XFOIL ask for the hinge height as a fraction of the local thickness
#: (XFOIL 6.99 user guide, GDES menu, FLAP command).
XFOIL_FLAP_Y_OVER_T_CODE = "999"


def check_flap(flap: object) -> tuple[float, float, float] | None:
    """Check a plain-flap tuple and return it as floats.

    Every section polar source of Ventorum uses the same flap tuple
    ``(x_hinge, y_hinge, deflection_deg)``.

    Parameters
    ----------
    flap : sequence of 3 numbers or None
        ``x_hinge`` [-]: hinge position as a fraction of the chord, in
        (0, 1). ``y_hinge`` [-]: hinge height as a fraction of the local
        thickness, from the lower surface (0) to the upper surface (1).
        ``deflection_deg`` [deg]: flap deflection, positive trailing edge
        down, magnitude below 90 deg. None means no flap.

    Returns
    -------
    tuple of float or None
        ``(x_hinge, y_hinge, deflection_deg)``, or None.

    Raises
    ------
    ValueError
        If the tuple does not hold 3 finite numbers in range.
    """
    if flap is None:
        return None
    if isinstance(flap, (str, bytes)):
        raise ValueError(
            "flap must be (x_hinge, y_hinge, deflection_deg), got a string."
        )
    try:
        values = [float(v) for v in flap]  # type: ignore[union-attr]
    except (TypeError, ValueError):
        raise ValueError(
            f"flap must be (x_hinge, y_hinge, deflection_deg), got {flap!r}."
        ) from None
    if len(values) != 3:
        raise ValueError(
            "flap must hold 3 numbers (x_hinge, y_hinge, deflection_deg), "
            f"got {len(values)}."
        )
    x_hinge, y_hinge, deflection_deg = values
    if not all(np.isfinite(values)):
        raise ValueError(f"flap values must be finite, got {values}.")
    if not 0.0 < x_hinge < 1.0:
        raise ValueError(f"flap x_hinge must lie in (0, 1), got {x_hinge}.")
    if not 0.0 <= y_hinge <= 1.0:
        raise ValueError(
            "flap y_hinge is a fraction of the local thickness and must lie "
            f"in [0, 1], got {y_hinge}."
        )
    if abs(deflection_deg) >= 90.0:
        raise ValueError(
            f"flap deflection_deg must be below 90 deg in magnitude, got {deflection_deg}."
        )
    return (x_hinge, y_hinge, deflection_deg)


def _is_naca(section: str) -> bool:
    """Distinguish a NACA command from a file name such as naca0012.dat."""
    return section.strip().lower().startswith("naca") and is_naca_designation(section.strip())


def _geometry_commands(
    airfoil: str,
    coord_file: str | None,
    n_panels: int | None,
    flap: tuple[float, float, float] | None,
) -> list[str]:
    """Build the XFOIL command lines that set the geometry and panel it.

    The flap uses the documented FLAP command of the GDES menu. XFOIL asks
    for the hinge x location, then the hinge y location; the answer 999
    makes it ask for the hinge height as a fraction of the local thickness
    (y/t), then for the deflection [deg], positive down.
    """
    if coord_file is not None:
        cmds = [f"load {Path(coord_file).resolve()}"]
    elif _is_naca(airfoil):
        cmds = [airfoil.strip()]
    else:
        cmds = [f"load {Path(airfoil).resolve()}"]
    if n_panels is not None:
        cmds.extend(["ppar", f"n {int(n_panels)}", "", ""])
    if flap is not None:
        x_hinge, y_over_t, deflection_deg = flap
        cmds.extend(
            [
                "gdes",
                "flap",
                f"{float(x_hinge)}",
                XFOIL_FLAP_Y_OVER_T_CODE,
                f"{float(y_over_t)}",
                f"{float(deflection_deg)}",
                "",
                "",
            ]
        )
    cmds.append("pane")
    return cmds


def _oper_commands(
    Re: float,
    mach: float,
    max_iter: int,
    ncrit: float,
    xtr_top: float,
    xtr_bottom: float,
) -> list[str]:
    """Build the XFOIL command lines that set the viscous operating conditions."""
    return [
        "oper",
        "vpar",
        f"n {float(ncrit)}",
        f"xtr {float(xtr_top)} {float(xtr_bottom)}",
        "",
        f"iter {max_iter}",
        f"mach {mach}",
        f"visc {Re}",
    ]


def _execute(commands: list[str], executable: str, timeout: float | None) -> str:
    """Send the command lines to XFOIL and return its output.

    Parameters
    ----------
    commands : list[str]
        XFOIL command lines, without the trailing newline. The headless
        header (graphics off) is added in front.
    executable : str
        Resolved XFOIL executable.
    timeout : float or None
        Largest run time [s]. None means no limit.

    Returns
    -------
    str
        The standard output of XFOIL and any standard error text.
    """
    try:
        result = _start_xfoil(executable, commands, timeout=timeout, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"XFOIL execution failed with exit code {e.returncode}:\n{e.stdout}\n{e.stderr}"
        ) from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"XFOIL did not finish in {timeout} s and was stopped."
        ) from e
    except FileNotFoundError as e:
        raise FileNotFoundError(
            "XFOIL executable not found. Ensure 'xfoil' is in your system PATH."
        ) from e
    output = result.stdout or ""
    if result.stderr:
        output += f"\nXFOIL stderr:\n{result.stderr}"
    return output


def _run_leg(
    geometry: list[str],
    oper: list[str],
    sweep_cmd: str,
    polar_file: Path,
    executable: str,
    timeout: float | None,
) -> tuple[TabulatedAirfoil | None, str]:
    """Run one XFOIL alpha sweep and read its polar file.

    Returns
    -------
    TabulatedAirfoil or None
        The polar, or None when XFOIL wrote no usable point.
    str
        The output of XFOIL, including any standard error text.
    """
    output = _execute(
        geometry + oper + ["pacc", str(polar_file), ""] + sweep_cmd.splitlines() + ["pacc", "", "quit"],
        executable,
        timeout,
    )
    if not polar_file.exists():
        # A missing file is an execution error. A polar table must not
        # treat it as a gap due to a point that did not converge.
        raise _XfoilPolarError(
            "XFOIL did not generate a polar file after PACC. "
            f"This can indicate an unsupported XFOIL build.\nXFOIL Output:\n{output}"
        )
    try:
        polar = load_xfoil_polar(polar_file)
    except ValueError:
        # An unusable generated table is a failed leg. Keep the XFOIL output
        # for the existing failure diagnostic in run_xfoil.
        return None, output
    if len(polar.alpha) == 0:
        return None, output
    return polar, output


def _merge_runs(
    polars: list[TabulatedAirfoil],
    name: str,
    lo_deg: float,
    hi_deg: float,
    requested: np.ndarray | None = None,
) -> TabulatedAirfoil:
    """Merge the polars of the sweep legs, sorted, clipped and deduplicated.

    Parameters
    ----------
    polars : list[TabulatedAirfoil]
        One polar per sweep leg.
    name : str
        Polar name.
    lo_deg, hi_deg : float
        Requested angle range [deg]. Points outside are dropped, so a sweep
        that starts at 0 keeps only the requested range.
    requested : np.ndarray or None
        Sorted requested angles [deg] of a section source.

    Returns
    -------
    TabulatedAirfoil
        The merged polar. Angles shared by two legs (for example alpha = 0)
        are replaced by their mean.
    """
    prepared = [p.tables() for p in polars]
    alphas = np.concatenate(
        [np.asarray(t[0], dtype=float).ravel() for t in prepared]
    )
    cls = np.concatenate(
        [np.asarray(t[1], dtype=float).ravel() for t in prepared]
    )
    cds = np.concatenate(
        [np.asarray(t[2], dtype=float).ravel() for t in prepared]
    )
    cms_list = [t[3] for t in prepared]
    cms = (
        np.concatenate([np.asarray(c, dtype=float).ravel() for c in cms_list])
        if all(c is not None for c in cms_list)
        else None
    )
    if requested is None:
        lo, hi = np.radians(min(lo_deg, hi_deg)), np.radians(max(lo_deg, hi_deg))
        keep = (alphas >= lo - 1e-12) & (alphas <= hi + 1e-12)
    else:
        # XFOIL prints three decimals. Match before clipping the endpoints.
        # Each printed angle can supply at most one distinct request.
        deg = np.degrees(alphas)
        right = np.searchsorted(requested, deg).clip(0, len(requested) - 1)
        left = np.maximum(right - 1, 0)
        nearest = np.where(abs(deg - requested[left]) < abs(deg - requested[right]), left, right)
        target = requested[nearest]
        keep = abs(deg - target) <= 0.0005 + 2 * np.spacing(abs(target))
        alphas = np.radians(target)
    alphas, cls, cds = alphas[keep], cls[keep], cds[keep]
    cms = None if cms is None else cms[keep]
    order = np.argsort(alphas, kind="stable")
    alphas, cls, cds = alphas[order], cls[order], cds[order]
    cms = None if cms is None else cms[order]
    uniq, inverse, counts = np.unique(alphas, return_inverse=True, return_counts=True)
    if uniq.size < alphas.size:
        cls = np.bincount(inverse, weights=cls) / counts
        cds = np.bincount(inverse, weights=cds) / counts
        if cms is not None:
            cms = np.bincount(inverse, weights=cms) / counts
        alphas = uniq
    return TabulatedAirfoil(
        name=name,
        alpha=np.asarray(alphas, dtype=float),
        Cl_data=np.asarray(cls, dtype=float),
        Cd_data=np.asarray(cds, dtype=float),
        Cm_data=None if cms is None else np.asarray(cms, dtype=float),
        Re=polars[0].Re,
    )


def run_xfoil(
    airfoil: str | Path,
    Re: float,
    alpha_start: float = -5.0,
    alpha_end: float = 15.0,
    alpha_step: float = 0.5,
    mach: float = 0.0,
    max_iter: int = 150,
    timeout: float | None = 300.0,
    coordinates: np.ndarray | None = None,
    ncrit: float = 9.0,
    xtr_top: float = 1.0,
    xtr_bottom: float = 1.0,
    n_panels: int | None = None,
    flap: tuple[float, float, float] | None = None,
    executable: str | None = None,
    sweep: str = "linear",
) -> TabulatedAirfoil:
    """Run XFOIL to generate a polar and return it as a TabulatedAirfoil.

    Parameters
    ----------
    airfoil : str or Path
        If the name is a NACA designation with a prefix (for example 'naca 2412'),
        XFOIL's internal NACA generator is used. Otherwise, it is treated as a
        file path to a coordinate file to LOAD. When *coordinates* is given,
        this string only names the polar. It must be one line: a line break
        or another control character is refused, because XFOIL reads its
        commands line by line.
    Re : float
        Reynolds number for the viscous analysis.
    alpha_start : float
        Starting angle of attack [deg].
    alpha_end : float
        Ending angle of attack [deg].
    alpha_step : float
        Angle of attack step size [deg]. The sign follows the sweep direction.
    mach : float
        Mach number.
    max_iter : int
        Maximum viscous iterations per angle of attack.
    timeout : float or None
        Largest run time of each XFOIL run [s] (default 300). XFOIL can stop
        and wait for input when it does not converge; the run is then stopped.
        *None* means no limit.
    coordinates : np.ndarray or None
        Points (N, 2) in Selig order, written to a temporary Selig file and
        loaded instead of *airfoil*. None uses *airfoil*.
    ncrit : float
        Critical amplification factor for transition. Default 9.0.
    xtr_top, xtr_bottom : float
        Forced transition locations (fraction of chord) on the upper and
        lower surface. Default 1.0 (free transition).
    n_panels : int or None
        Panel count set with XFOIL PPAR before paneling. None keeps the
        XFOIL default (160).
    flap : tuple or None
        ``(x_hinge, y_hinge, deflection_deg)``: hinge position as a fraction
        of the chord [-], hinge height as a fraction of the local thickness
        [-] (0 lower surface, 1 upper surface) and deflection [deg],
        positive down. Applied with the documented FLAP command of the
        XFOIL geometry design menu (hinge height given as y/t). See
        :func:`check_flap`.
    executable : str or None
        XFOIL executable (see :func:`resolve_xfoil_executable`).
    sweep : str
        Order of the angle-of-attack runs [deg]. ``"linear"`` (default, the
        behaviour of earlier versions) runs one sweep from *alpha_start*
        to *alpha_end*. ``"from_zero"`` runs from 0 towards each nonzero
        endpoint in a separate process, then merges and sorts the
        results. Two zero endpoints give a single point.
        :class:`ventorum.aero.polar_source.XfoilPolarSource` uses
        ``"from_zero"`` by default and runs its exact grid.

    Returns
    -------
    TabulatedAirfoil
        The parsed aerodynamic polar. Points that did not converge are absent.

    Raises
    ------
    FileNotFoundError
        If the XFOIL executable is not found.
    RuntimeError
        If XFOIL execution fails, takes longer than *timeout*, or fails to
        produce a polar file.
    ValueError
        If *sweep* is not ``"from_zero"`` or ``"linear"``, if *airfoil*
        holds a control character, or if *flap* is not valid.
    """
    return _run_xfoil(airfoil, Re, alpha_start, alpha_end, alpha_step, mach=mach,
                      max_iter=max_iter, timeout=timeout, coordinates=coordinates, ncrit=ncrit,
                      xtr_top=xtr_top, xtr_bottom=xtr_bottom, n_panels=n_panels, flap=flap,
                      executable=executable, sweep=sweep)


def _requested_legs(angles: np.ndarray, sweep: str) -> list[str]:
    """Return ALFA commands for the requested angles [deg] in continuation order."""
    if sweep == "linear":
        groups = [angles]
    else:
        groups = [angles[angles >= 0], angles[angles < 0][::-1]]
    return ["\n".join(f"alfa {float(a)}" for a in group) for group in groups if group.size]


def _run_xfoil(airfoil, Re, alpha_start, alpha_end, alpha_step, *, mach, max_iter, timeout,
               coordinates, ncrit, xtr_top, xtr_bottom, n_panels, flap, executable, sweep,
               requested=None):
    """Run a range or the exact grid of a section source [deg]."""
    if sweep not in ("from_zero", "linear"):
        raise ValueError(
            f"Unknown sweep {sweep!r}; use 'from_zero' or 'linear'."
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in str(airfoil)):
        raise ValueError(
            "The airfoil text must be one line without control characters."
        )
    flap = check_flap(flap)
    airfoil = str(airfoil)
    exe = resolve_xfoil_executable(executable)
    step_mag = abs(float(alpha_step))
    if step_mag == 0.0:
        raise ValueError("alpha_step must not be zero.")
    if _is_naca(airfoil):
        name = airfoil.strip().upper()
    else:
        name = Path(airfoil).stem

    if requested is not None and (0.0 not in requested or not np.allclose(
            np.diff(requested), step_mag, rtol=1e-12, atol=0.0)):
        legs = _requested_legs(requested, sweep)
    elif sweep == "linear":
        step = step_mag if alpha_end >= alpha_start else -step_mag
        legs = [f"aseq {alpha_start} {alpha_end} {step}"]
    else:
        legs = []
        if alpha_end != 0.0:
            legs.append(
                f"aseq 0.0 {alpha_end} {step_mag if alpha_end > 0.0 else -step_mag}"
            )
        if alpha_start != 0.0:
            legs.append(
                f"aseq 0.0 {alpha_start} {step_mag if alpha_start > 0.0 else -step_mag}"
            )
        if not legs:
            legs = [f"aseq 0.0 0.0 {step_mag}"]
        # XFOIL 6.99 can step past an off-grid endpoint. Request the
        # endpoint explicitly with ALFA for a range sweep.
        for index, leg in enumerate(legs):
            end = float(leg.split()[2])
            steps = abs(end) / step_mag
            if not np.isclose(steps, round(steps), rtol=0.0, atol=1e-12):
                legs[index] += f"\nalfa {end}"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        coord_file = None
        if coordinates is not None:
            coord_file = str(tmp_path / "coordinates.dat")
            _write_selig_file(coord_file, airfoil, coordinates)
        geometry = _geometry_commands(airfoil, coord_file, n_panels, flap)
        oper = _oper_commands(Re, mach, max_iter, ncrit, xtr_top, xtr_bottom)
        polars: list[TabulatedAirfoil] = []
        last_output = ""
        for index, leg in enumerate(legs):
            polar_file = tmp_path / f"polar_{index}.txt"
            polar, last_output = _run_leg(
                geometry, oper, leg, polar_file, exe, timeout
            )
            if polar is not None:
                polars.append(polar)
        if not polars:
            raise _XfoilPolarError(
                "XFOIL did not generate a polar file with usable points. "
                "Possible causes include an unsupported XFOIL build or no convergence."
                f"\nXFOIL Output:\n{last_output}"
            )
        merged = _merge_runs(polars, name, alpha_start, alpha_end, requested)
        if len(merged.alpha) == 0:
            raise _XfoilPolarError(
                "XFOIL generated an empty polar file for the requested angles. "
                "Possible causes include an unsupported XFOIL build or no convergence."
                f"\nXFOIL Output:\n{last_output}"
            )
        return merged


def _run_case(case: dict) -> TabulatedAirfoil:
    """Run one batch case (a keyword dictionary for :func:`run_xfoil`)."""
    return run_xfoil(**dict(case))


def run_xfoil_batch(cases: list[dict], workers: int | None = None) -> list:
    """Run several XFOIL cases in parallel XFOIL processes.

    Parameters
    ----------
    cases : list[dict]
        One keyword dictionary for :func:`run_xfoil` per case.
    workers : int or None
        Thread pool size (each thread starts its own XFOIL subprocess).
        None uses the CPU count minus one.

    Returns
    -------
    list
        One entry per case, in input order: the TabulatedAirfoil, or the
        exception object when that case failed. A failed case does not stop
        the batch.
    """
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}.")
    out: list = [None] * len(cases)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_case, case) for case in cases]
        for index, future in enumerate(futures):
            try:
                out[index] = future.result()
            except Exception as exc:
                out[index] = exc
    return out
