"""Runtime setup for a frozen CardioScope application on Windows."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _frozen_root() -> Path | None:
    if not getattr(sys, "frozen", False):
        return None
    return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))


def _configure_native_library_search() -> None:
    root = _frozen_root()
    if root is None:
        return

    candidates = [root, root / "vtkmodules", root / "PySide6", root / "SimpleITK"]
    existing = [path for path in candidates if path.is_dir()]
    if not existing:
        return

    # Python 3.8+ uses AddDllDirectory for extension-module dependencies. PATH
    # is kept in sync for child processes and libraries that still use it.
    for path in existing:
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(path))
            except OSError:
                pass

    path_entries = [str(path) for path in existing]
    current_path = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(path_entries + [current_path])


_configure_native_library_search()
