# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The package must be usable from a console that cannot encode notation.

Linux and macOS terminals are UTF-8; a Windows console in a legacy code page
(cp1252, cp850) is not, and anything the package hands to the user's stdout -
including the text of its own exceptions, which user code prints - must
survive there. The demos and examples have their own guards, and this module
pins the rule for the rest of the package.
"""

import ast
import pathlib

import pytest

import distmeasures
from distmeasures import get_distance

# Located through the import, not relative to tests/: run against an installed
# wheel, the relative path found nothing and all 99 checks skipped silently.
PACKAGE = pathlib.Path(distmeasures.__file__).resolve().parent

#: The demo owns the ASCII stand-in table, whose keys are the notation itself.
#: Paths are relative to the package and written with "/" on every platform.
ALLOWED_FILES = {"demo/__init__.py"}


def _runtime_strings(path):
    """Every string constant in a file that is not a docstring."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef,
                             ast.FunctionDef, ast.AsyncFunctionDef)):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                docstrings.add(id(node.body[0].value))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in docstrings):
            yield node.lineno, node.value


@pytest.mark.parametrize("path", sorted(PACKAGE.rglob("*.py")),
                         ids=lambda p: str(p.relative_to(PACKAGE)))
def test_runtime_strings_are_ascii(path):
    """No error message, warning or printed text may need a wide console.

    Docstrings are exempt - they carry real notation on purpose, and the demo
    system renders them through its console-safe writer. Everything else can
    reach a print() or a str(exception) in user code, where one unencodable
    character turns the user's error handling into a second error.
    """
    if path.relative_to(PACKAGE).as_posix() in ALLOWED_FILES:
        pytest.skip("owns the notation table")
    offenders = [
        (lineno, text.strip()[:60])
        for lineno, text in _runtime_strings(path)
        if any(ord(c) > 127 for c in text)
    ]
    assert not offenders, offenders


def test_exception_text_prints_on_a_narrow_console():
    """An exception message (here one about the scaling factor l) encodes on any console."""
    with pytest.raises(ValueError) as excinfo:
        get_distance("jaro_winkler", "MARTHA", "MARHTA", p=0.9)
    message = str(excinfo.value)
    message.encode("cp1252")
    message.encode("ascii")
    assert "capped at 4" in message
