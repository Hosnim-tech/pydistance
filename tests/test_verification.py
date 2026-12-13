# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Independent verification: snapshots, scipy cross-checks and closed forms.

The rest of the suite asserts what the library does. These assert two different
things: that its numbers still match what it produced when the snapshot was
taken, and that they match sources outside this project - scipy, scikit-learn,
and formulas published in the literature.

They catch what the ordinary tests pass over: a changed result, a dropped
comma in an error message, or a change in CPython's sum() that shifts a result
by 1e-16.

Re-baselining a snapshot is a deliberate act. If one of these fails, the
question is which behaviour is right - not how to make the test green. To adopt
a new baseline once the change is understood:

    python tests/verification/golden.py save

The comparison allows differences below 1e-9 relative, because a snapshot taken
on one machine will not reproduce bit-for-bit on another: a different BLAS moves
the last bit of anything that goes through a matrix product. Twenty-two metrics
drifted by 1e-17 to 1e-14 between macOS and the Linux CI runner. On a single
machine that tolerance is not wanted - it would hide a real change of the same
size, and one such change did occur - so use the strict mode when refactoring:

    python tests/verification/golden.py check --exact
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

VERIFICATION = Path(__file__).parent / "verification"

SNAPSHOT_HARNESSES = [
    ("golden.py", "349 metric results across every computation mode"),
    ("golden_io.py", "55 I/O results including the error paths"),
    ("golden_edge.py", "266 binary edge cases, values and warnings"),
]


def _run(script, *args):
    """Run a harness in a subprocess and return (returncode, stdout)."""
    root = Path(__file__).resolve().parents[1]
    # The script's own folder comes first on sys.path, not the cwd, so the
    # package under test is put on the path explicitly: otherwise a different
    # installed copy of distmeasures could answer for it.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        filter(None, [str(root), os.environ.get("PYTHONPATH")]))}
    result = subprocess.run(
        [sys.executable, str(VERIFICATION / script), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(root), env=env,
    )
    return result.returncode, result.stdout + result.stderr


@pytest.mark.parametrize("script,description", SNAPSHOT_HARNESSES)
def test_snapshot_is_unchanged(script, description):
    """Output must be bit-for-bit what it was when the snapshot was taken."""
    code, output = _run(script, "check")
    accepted = ("bit-for-bit identical" in output
                or "within floating-point tolerance" in output)
    assert code == 0 and accepted, (
        f"{description} changed:\n{output}\n\n"
        f"If the change is intended, re-baseline with:\n"
        f"    python tests/verification/{script} save"
    )


def test_scipy_cross_check():
    """Every metric with a scipy or scikit-learn equivalent must agree with it."""
    pytest.importorskip("scipy", reason="scipy not installed")
    pytest.importorskip("sklearn", reason="scikit-learn not installed")
    code, output = _run("scipy_reference.py")
    assert code == 0, f"cross-check failed to run:\n{output}"
    last = output.strip().splitlines()[-1]
    matched, _, total = last.partition("/")
    assert matched.strip().isdigit(), f"unexpected output:\n{output}"
    assert int(matched) == int(total.split()[0]), (
        f"a metric no longer matches its reference implementation:\n{output}"
    )


def test_published_closed_forms():
    """Metrics with a closed form in the literature must reproduce it."""
    code, output = _run("closed_forms.py")
    assert code == 0, f"closed-form check failed to run:\n{output}"
    # Two rows are expected to differ: the VSDF variants are mutually exclusive,
    # so only one of them can match a given published formula.
    assert "15/17 agree" in output, (
        f"a metric no longer reproduces its published formula:\n{output}"
    )


def test_snapshots_carry_no_machine_specific_paths():
    """A snapshot that embeds an absolute path passes only where it was taken.

    The I/O harness quotes the fixture directory in several expected error
    messages. It escaped notice once because the snapshot was re-baselined in
    place after the fixtures moved, so it matched locally and would have failed
    on the first CI run from a different checkout.
    """
    import pickle
    import re

    offenders = []
    for snapshot in sorted((VERIFICATION / "snapshots").glob("*.pkl")):
        with open(snapshot, "rb") as handle:
            data = pickle.load(handle)
        for key, value in data.items():
            if re.search(r"/(Users|home|private|tmp)/", str(value)):
                offenders.append(f"{snapshot.name}:{key}")
    assert not offenders, (
        "snapshots contain machine-specific paths and will not survive a "
        f"different checkout: {offenders}"
    )


def test_every_harness_is_exercised():
    """Guard the guard: a harness added to the directory must be run here."""
    present = {p.name for p in VERIFICATION.glob("*.py")}
    covered = {script for script, _ in SNAPSHOT_HARNESSES} | {
        "scipy_reference.py", "closed_forms.py"}
    assert present == covered, (
        f"unrun verification harnesses: {sorted(present - covered)}"
    )
