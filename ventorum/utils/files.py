# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Write a small text file with one attempt.

The machine profile, the record file of the Tenuon parity checks and the disk
cache of the section polars use this one function. These files only save time,
so each caller turns a refused write into a warning.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path


def write_text_atomic(path: Path, text: str) -> None:
    """Write *text* to *path* through a new temporary file in the same folder and a rename.

    A reader finds the former file or the complete new file. The function
    opens the temporary file once. Its name holds the process, the thread and
    a random part, so no other writer uses it. The ``tempfile`` module does
    not fit here: on Windows it takes a refused write for a name that exists,
    and it tries again, practically without end. The name is short, because
    Windows limits the length of a path.

    Parameters
    ----------
    path : Path
        File to write, in a folder that exists.
    text : str
        Text to write as UTF-8, with the line ends of the platform.

    Raises
    ------
    OSError
        If the system refuses the temporary file, the write or the rename,
        for example ``PermissionError`` in a folder that denies new files.
        The former file stays, and the temporary file is removed when the
        folder permits it. The attribute ``failed_step`` of the error is
        ``"write"``, or ``"replace"`` for the rename.
    """
    temporary = path.parent / f"{os.getpid():x}-{threading.get_ident():x}-{os.urandom(4).hex()}.tmp"
    step = "write"
    created = False
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        created = True
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        step = "replace"
        os.replace(temporary, path)
    except BaseException as error:
        if created:
            try:
                os.unlink(temporary)
            except OSError:
                pass
        if isinstance(error, OSError):
            error.failed_step = step
        raise
