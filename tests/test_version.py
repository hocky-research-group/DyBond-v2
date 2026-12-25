"""The release version is stated once per place that carries it, and all agree.

DyBond-v2 is released as 2.0.0. The Python package (hoomd.dybond.__version__),
the CMake project, and CITATION.cff each state the version; a release that
updates one and not the others would describe itself inconsistently.

Runs without HOOMD-blue: it reads the source files.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "2.0.0"


def _one(pattern, path):
    found = re.findall(pattern, (ROOT / path).read_text(), flags=re.MULTILINE)
    assert len(found) == 1, f"{path}: expected one version statement, found {found}"
    return found[0]


def test_every_version_statement_names_the_release():
    versions = {
        "src/dybond/__init__.py": _one(r'^__version__ = "([^"]+)"$', "src/dybond/__init__.py"),
        "CMakeLists.txt": _one(r"^project\(dybond VERSION (\S+)", "CMakeLists.txt"),
        "CITATION.cff": _one(r"^version: (\S+)$", "CITATION.cff"),
    }
    assert versions == dict.fromkeys(versions, RELEASE)
