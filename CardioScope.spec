# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for the CardioScope desktop application.

The spec intentionally discovers Python modules and resource files instead of
listing every current module by hand.  This keeps packaging aligned with the
application as new analysis pages are added.
"""

from __future__ import annotations

import os
from pathlib import Path

from PyInstaller.building.build_main import Analysis, COLLECT, EXE, PYZ
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)


ROOT = Path(SPECPATH).resolve()
APP_NAME = "CardioScope"
BUILD_MODE = os.environ.get("CARDIOSCOPE_BUILD_MODE", "onedir").strip().lower()
ONEFILE = BUILD_MODE == "onefile"


def add_selected_files(relative_root: str, suffixes: set[str], target: str) -> list[tuple[str, str]]:
    """Return PyInstaller data entries for selected files below a directory."""

    source_root = ROOT / relative_root
    if not source_root.is_dir():
        return []
    return [
        (str(path), str(Path(target) / path.relative_to(source_root).parent))
        for path in source_root.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    ]


def safe_collect_data(package: str) -> list[tuple[str, str]]:
    try:
        return collect_data_files(package, include_py_files=False)
    except (ImportError, ModuleNotFoundError):
        return []


def safe_collect_binaries(package: str) -> list[tuple[str, str]]:
    try:
        return collect_dynamic_libs(package)
    except (ImportError, ModuleNotFoundError):
        return []


def unique_entries(entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    result: list[tuple[str, str]] = []
    for source, target in entries:
        item = (str(Path(source)), target.replace("\\", "/"))
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


datas = [
    *add_selected_files("algorithm/data", {".csv", ".md", ".txt"}, "algorithm/data"),
    # The application reads the built-in markdown/JSON knowledge base at run time.
    # Source CAJ files and training corpora are deliberately not runtime assets.
    *add_selected_files("ai/knowledge_base", {".md", ".json"}, "ai/knowledge_base"),
]

if os.environ.get("CARDIOSCOPE_INCLUDE_DEMO_DICOM", "0") == "1":
    datas.extend(
        add_selected_files(
            "data/synthetic_single_heart_dicom",
            {".dcm", ".txt"},
            "data/synthetic_single_heart_dicom",
        )
    )

# These packages ship non-Python resources that are not always discovered by
# the normal import graph, especially when the 3D page is opened on demand.
for package in ("pyvista", "pyvistaqt", "qtpy", "SimpleITK"):
    datas.extend(safe_collect_data(package))
datas = unique_entries(datas)

binaries = [
    *safe_collect_binaries("vtk"),
    *safe_collect_binaries("vtkmodules"),
    *safe_collect_binaries("SimpleITK"),
]
binaries = unique_entries(binaries)

hiddenimports: list[str] = []
for package in ("ai", "algorithm", "core", "ui", "visualization"):
    hiddenimports.extend(collect_submodules(package))

# PyVista imports VTK modules lazily and pyvistaqt resolves its Qt backend via
# qtpy, so these are intentionally collected even though the main window can
# start without opening the 3D page.  ``pyvista`` itself is imported by the
# application and does not need every optional submodule (notably Trame).
hiddenimports.extend(["pyvista", "pyvistaqt", "qtpy"])
for package in ("pyvistaqt", "vtkmodules", "SimpleITK"):
    hiddenimports.extend(collect_submodules(package))
# pyvistaqt uses these QtPy facades.  Collecting every QtPy facade would pull
# in unrelated PySide6 modules such as QtQml, QtWebEngine, and Qt3D.
hiddenimports.extend(
    [
        "qtpy.QtCore",
        "qtpy.QtGui",
        "qtpy.QtWidgets",
        "qtpy.QtOpenGLWidgets",
    ]
)

hiddenimports.extend(
    [
        "PySide6.QtSvg",
        "PySide6.QtXml",
        "matplotlib.backends.backend_agg",
        "matplotlib.backends.backend_qtagg",
    ]
)
hiddenimports = sorted(
    {
        name
        for name in hiddenimports
        if name and ".tests" not in name and not name.endswith(".tests")
    }
)

runtime_hooks = [str(ROOT / "packaging" / "runtime_hook.py")]

analysis = Analysis(
    [str(ROOT / "widget.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=runtime_hooks,
    excludes=[
        "pytest",
        "IPython",
        "notebook",
        "tkinter",
        # Optional local embedding/reranking stack.  The product requirements
        # intentionally use the built-in hash-vector fallback when absent.
        "sentence_transformers",
        "torch",
        "transformers",
        "tensorboard",
        "trame",
        "trame_pyvista",
        "trame_vtk",
    ],
    noarchive=False,
)

pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    analysis.binaries if ONEFILE else [],
    analysis.datas if ONEFILE else [],
    [],
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    exclude_binaries=not ONEFILE,
)

if ONEFILE:
    app = exe
else:
    app = COLLECT(
        exe,
        analysis.binaries,
        analysis.datas,
        strip=False,
        upx=False,
        name=APP_NAME,
    )
