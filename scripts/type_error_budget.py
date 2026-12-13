"""Hold the line on type errors.

The budget is zero, as measured by the Linux CI runner rather than by a local
checkout: the count depends on the platform as well as the source. For
example, X.shape[1] types as Any under the numpy stubs, and assigning Any to a
parameter declared int | None leaves the None branch standing at every later
use; int() and float() at the assignment narrow it for the checker as they do
for the runtime.

Lower this only against a number CI has printed. The listing below names the
file and line of everything counted, so a run that disagrees says where.

This is a gate rather than a ratchet. The total may not grow past zero, and
the one category that can crash at run time may not appear at all: reading a
loop variable after a loop that may not run. With max_iter=0 such a loop is
skipped and the variable is unbound, yet every line of it is covered by tests,
so 100% line coverage cannot see the problem. Pyright can.

Usage:  python scripts/type_error_budget.py [package]
"""
import collections
import json
import subprocess
import sys

# Ceiling, not a target. Lower it whenever real work brings the count down;
# never raise it to make a change pass.
#
# The count depends on the stubs of every typed dependency, not only on this
# package's source. So the total is only compared when the installed numpy
# matches the version the budget was measured against, and CI pins numpy,
# scipy and scikit-learn to keep the comparison meaningful. numpy is the one
# checked here because it moves the count most.
#
# It is also platform-dependent, so this number is whatever CI reports, never
# a local count.
#
# To get the figure without waiting for CI, build the package and install it
# into an empty virtualenv - that resolves numpy to the pinned version, and the
# script then enforces rather than reports:
#
#     python -m build --outdir /tmp/dist
#     python -m venv /tmp/env && /tmp/env/bin/pip install /tmp/dist/*.whl pyright
#     /tmp/env/bin/python scripts/type_error_budget.py
TOTAL_BUDGET = 0
BUDGET_NUMPY = "2.5.2"

# Categories that mean "this can fail at run time", as opposed to "this
# annotation is imprecise". These are held at zero because they are currently
# at zero, and because the crash above is exactly what they catch.
FORBIDDEN_RULES = {
    "reportPossiblyUnboundVariable",
}


#: Analyse at the declared floor, not at whatever interpreter pyright happens to
#: resolve. Without this the version comes from the PATH, and on a machine that
#: also has an older Python installed every PEP 604 union is reported as an
#: error. The floor rather than the newest, for the reason sonar.python.version
#: lists the range: what type-checks on 3.14 alone is not what the package
#: promises. Keep in step with requires-python.
PYTHON_VERSION = "3.12"


def run_pyright(package: str) -> list[dict]:
    result = subprocess.run(
        [sys.executable, "-m", "pyright",
         "--pythonversion", PYTHON_VERSION, "--outputjson", package],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if not result.stdout.strip():
        print("pyright produced no output:", result.stderr[:500], file=sys.stderr)
        raise SystemExit(2)
    return json.loads(result.stdout).get("generalDiagnostics", [])


def main() -> int:
    package = sys.argv[1] if len(sys.argv) > 1 else "distmeasures"
    diagnostics = run_pyright(package)
    by_rule = collections.Counter(d.get("rule", "(no rule)") for d in diagnostics)
    total = len(diagnostics)

    import numpy

    comparable = numpy.__version__ == BUDGET_NUMPY
    print(f"{total} type errors in {package} (budget {TOTAL_BUDGET}, "
          f"measured on numpy {BUDGET_NUMPY})")
    for rule, count in by_rule.most_common():
        print(f"  {count:>5}  {rule}")

    # Where they are, not just how many. Without this the job reports a number
    # and nothing else, which is no use when the count differs between the
    # runner and the machine you are fixing it on: this budget went to zero on
    # Windows and macOS and came back seven on the Linux runner, and the log
    # gave no way to tell which seven. Printed whenever anything is reported,
    # since that is exactly when someone needs it.
    if diagnostics:
        print()
        for d in sorted(diagnostics, key=lambda d: (d["file"], d["range"]["start"]["line"])):
            line = d["range"]["start"]["line"] + 1
            rule = d.get("rule", "(no rule)")
            print(f"  {d['file']}:{line}  [{rule}]")
            print(f"      {d['message'].splitlines()[0]}")

    failed = False

    for rule in sorted(FORBIDDEN_RULES):
        offenders = [d for d in diagnostics if d.get("rule") == rule]
        if offenders:
            failed = True
            print(f"\n{rule} must stay at zero - it is how a real crash surfaced:")
            for d in offenders:
                line = d["range"]["start"]["line"] + 1
                print(f"  {d['file']}:{line}  {d['message'].splitlines()[0]}")

    if not comparable:
        print(
            f"\nnumpy here is {numpy.__version__}, not the {BUDGET_NUMPY} this "
            "budget was measured on, so the total is reported rather than "
            "enforced - a different stub version moves it on its own. The rule "
            "checks above still apply, since they do not depend on the stubs."
        )
    elif total > TOTAL_BUDGET:
        failed = True
        print(
            f"\ntype errors rose from {TOTAL_BUDGET} to {total}. "
            "Fix the new ones rather than raising the budget."
        )
    elif total < TOTAL_BUDGET:
        print(
            f"\ndown {TOTAL_BUDGET - total} from the budget - "
            f"lower TOTAL_BUDGET to {total} to keep the ratchet tight."
        )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
