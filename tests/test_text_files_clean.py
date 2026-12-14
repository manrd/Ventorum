# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tracked text files hold no control characters.

A document fix once wrote the LaTeX command for "approximately" through a
Python string, and the backslash and the letter a became the bell
character (0x07). The page then showed a damaged formula. Tab, line feed
and carriage return are the only control characters allowed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: File types that are text.
TEXT_SUFFIXES = {".py", ".pyx", ".md", ".rst", ".toml", ".cfg", ".txt", ".yml", ".yaml", ".json", ".ini", ".cff"}

#: Control characters that a text file may hold: tab, line feed, carriage return.
ALLOWED = {0x09, 0x0A, 0x0D}


def _tracked_text_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available or this is not a git checkout")
    return [ROOT / rel for rel in out.stdout.splitlines() if Path(rel).suffix in TEXT_SUFFIXES]


def test_no_control_characters_in_tracked_text_files():
    """No tracked text file has a control character other than tab and line ends."""
    hits = []
    for path in _tracked_text_files():
        if not path.is_file():
            continue
        data = path.read_bytes()
        for line_no, line in enumerate(data.split(b"\n"), start=1):
            bad = sorted({b for b in line if b < 0x20 and b not in ALLOWED} | ({0x7F} & set(line)))
            if bad:
                hits.append(f"{path.relative_to(ROOT)}:{line_no}: {[hex(b) for b in bad]}")
    assert not hits, "Control characters in tracked text files:\n" + "\n".join(hits)
