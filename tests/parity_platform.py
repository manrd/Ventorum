# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Platform key of the pinned (golden) values of the speed parity tests.

A pinned value is the result of one build on one machine. Bit equality with
it holds only where the same floating-point operations run in the same
order. These parts of the platform change that order:

* The operating system and the CPU family (``platform``, ``machine``): the
  math library and the compiler of the Cython extension differ.
* The vector instruction level of the CPU (``isa``): OpenBLAS, NumPy and
  Numba pick other kernels (for example fused multiply-add) for it.
* The BLAS build of NumPy (``blas``): it does the linear solves.
* The minor versions of Python, NumPy, SciPy and Numba: they change the
  generated code and the library routines.

``platform_key`` returns these facts. A test compares the pinned values bit
for bit when the key equals the key stored with them, and with a documented
tolerance when it does not. The key holds no machine name, no user name and
no hardware serial number.
"""

from __future__ import annotations

import platform
import re
import sys


def _minor(version: str) -> str:
    """Return ``major.minor`` of a version text."""
    m = re.match(r"(\d+)\.(\d+)", version)
    return f"{m.group(1)}.{m.group(2)}" if m else version


def _blas() -> str:
    """Return the name and version of the BLAS build of NumPy, or ``"unknown"``."""
    import numpy as np

    try:
        info = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        return f"{info.get('name', 'unknown')} {info.get('version', 'unknown')}"
    except Exception:  # an unusual NumPy build; the key then never matches a recorded one
        return "unknown"


def _isa() -> str:
    """Return the vector instruction level of the CPU: ``avx512``, ``avx2``, ``neon`` or ``other``."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except Exception:
        return "unknown"
    if features.get("AVX512F"):
        return "avx512"
    if features.get("AVX2"):
        return "avx2"
    if features.get("ASIMD"):
        return "neon"
    return "other"


def platform_key() -> dict[str, str]:
    """Return the facts of this platform that decide whether pinned bits are reproducible.

    Returns
    -------
    dict of str to str
        ``platform``, ``machine``, ``python``, ``numpy``, ``scipy``, ``numba``
        (minor versions), ``blas`` (name and version) and ``isa``.
    """
    import numba
    import numpy as np
    import scipy

    return {
        "platform": sys.platform,
        "machine": platform.machine().lower(),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "numpy": _minor(np.__version__),
        "scipy": _minor(scipy.__version__),
        "numba": _minor(numba.__version__),
        "blas": _blas(),
        "isa": _isa(),
    }


def on_recording_platform(recorded: dict | None) -> bool:
    """Return True when this platform has the key that was recorded with the pinned values."""
    return recorded is not None and dict(recorded) == platform_key()


if __name__ == "__main__":
    import json

    print(json.dumps(platform_key(), indent=1, sort_keys=True))
