"""Check portable unsigned subtraction in the locked num-bigint source."""

import argparse
import os
from pathlib import Path
from runpy import run_path
import subprocess
from tempfile import TemporaryDirectory


VERIFY = Path(__file__).resolve().parent
SHARED = run_path(str(VERIFY / "check-bigint-add.py"))
PLAN = VERIFY.parents[1] / "docs/assets/verification/BigintSub.plan"
SBB = "fn sbb(borrow: u8, lhs: BigDigit,"
SUB2 = "pub(super) fn sub2("


def check_plan(*sources):
    if SHARED["fingerprints"](*sources) != PLAN.read_text():
        raise ValueError("review the Lean subtraction model for the changed source")


def owned_source(root, subtraction):
    macros = (root / "macros.rs").read_text()
    invocation = "forward_val_val_binop!(impl Sub for BigUint, sub);\n"
    if subtraction.count(invocation) != 1:
        raise ValueError("review the owned BigUint subtraction forwarding route")
    function = SHARED["function"]
    return (
        function(macros, "macro_rules! forward_val_val_binop {"),
        invocation,
        function(subtraction, "impl Sub<&BigUint> for BigUint {"),
        function(subtraction, "impl SubAssign<&BigUint> for BigUint {"),
    )


def rejects_mutant(build, binary, extracted, env, sources, expected):
    try:
        check_plan(*sources)
    except ValueError:
        pass
    else:
        raise AssertionError(f"mutation passed the source certificate: {expected}")
    extracted.write_text("".join(sources))
    compiled = subprocess.run(build, env=env, capture_output=True, text=True)
    if compiled.returncode != 0:
        raise AssertionError(f"mutation failed to compile: {compiled.stderr}")
    result = subprocess.run([binary], capture_output=True, text=True)
    if result.returncode == 0 or expected not in result.stderr:
        raise AssertionError(f"mutation failed at the wrong boundary: {result.stderr}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kani", action="store_true", help="check both portable borrow widths")
    args = parser.parse_args()
    root = SHARED["production_root"]()
    source = (root / "biguint/subtraction.rs").read_text()
    sbb = SHARED["function"](source, SBB)
    sub2 = SHARED["function"](source, SUB2)
    owned = owned_source(root, source)
    check_plan(sbb, sub2, *owned)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        extracted = work / "portable.rs"
        sources = (sbb, sub2) if args.kani else (sbb, sub2, *owned)
        extracted.write_text("".join(sources))
        env = {**os.environ, "NUM_BIGINT_PORTABLE_SUB_SOURCE": str(extracted)}
        runner = VERIFY / "bigint-sub.rs"
        if args.kani:
            subprocess.run(
                ["kani", str(runner), "--harness", "limb32::limb_matches_widened_difference",
                 "--harness", "limb64::limb_matches_widened_difference",
                 "--output-format", "terse"], cwd=work, env=env, check=True,
            )
            return
        binary = work / "bigint-sub-check"
        build = ["rustc", "--edition=2021", "-O", str(runner), "-o", str(binary)]
        subprocess.run(build, env=env, check=True)
        result = subprocess.run([binary], capture_output=True, text=True)
        if result.returncode != 0:
            raise AssertionError(f"portable subtraction failed: {result.stderr}")
        print(result.stdout, end="")

        original = "borrow = sbb(borrow, *a, 0, a);"
        assert sub2.count(original) == 1
        mutant = sub2.replace(original, "borrow = sbb(if *a == 0 { 0 } else { borrow }, *a, 0, a);")
        rejects_mutant(build, binary, extracted, env, (sbb, mutant, *owned), "borrow stops at size 2")
        print("num-bigint zero-limb borrow mutant rejected by source certificate and size-2 replay")

        original = "        self.data.normalize();\n"
        assert owned[-1].count(original) == 1
        mutant = owned[-1].replace(original, "")
        rejects_mutant(build, binary, extracted, env, (sbb, sub2, *owned[:-1], mutant),
                       "owned subtraction leaves a redundant high zero")
        print("num-bigint missing normalization mutant rejected by source certificate and owned replay")


if __name__ == "__main__":
    main()
