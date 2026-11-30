"""Verify num-bigint 0.5.1's owned power-of-two scalar shift route."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from runpy import run_path
import subprocess
from tempfile import TemporaryDirectory


VERIFY = Path(__file__).resolve().parent
SHARED = run_path(str(VERIFY / "check-bigint-add.py"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kani", action="store_true")
    args = parser.parse_args()
    root = SHARED["production_root"]()
    function = SHARED["function"]
    multiplication = (root / "biguint/multiplication.rs").read_text()
    shift_source = (root / "biguint/shift.rs").read_text()

    scalar = function(multiplication, "fn scalar_mul(a: &mut BigUint, b: BigDigit) {")
    shl = function(shift_source,
        "pub(super) fn biguint_shl<T: PrimInt>(n: Cow<'_, BigUint>, shift: T) -> BigUint {")
    shl2 = function(shift_source,
        "fn biguint_shl2(n: Cow<'_, BigUint>, digits: usize, shift: u8) -> BigUint {")
    locked = {
        "scalar_mul": (scalar, "23d43c5ac454cc7631b11ee7e953c93188f9cd57146ea6ba62f2680c06f49d69"),
        "biguint_shl": (shl, "00a0efa8436ba19cbe970996cdea74bc7c76c4ac815d7af4822fb4b43825c715"),
        "biguint_shl2": (shl2, "5984bf1c9f85111961b2d2867b5f5c880cd4b8e7bfcae0b7d59b10856d91083e"),
        # This additionally locks ShlAssign's mem::replace owned route and
        # the u32 implementation instantiated by scalar_mul's trailing_zeros.
        "shift module": (shift_source, "d8b96431e5d463237908ba7c519397698601b2ad55ddbb7f7320dafddeb88567"),
    }
    for name, (source, expected) in locked.items():
        actual = sha256(source.encode()).hexdigest()
        if actual != expected:
            raise SystemExit(f"Review changed {name}: {actual}")

    scalar_fragments = ("0 => a.set_zero()", "1 => {}", "if b.is_power_of_two()",
                        "*a <<= b.trailing_zeros()")
    loop_fragments = ("let carry_shift = big_digit::BITS - shift;",
                      "for elem in data[digits..].iter_mut()",
                      "let new_carry = *elem >> carry_shift;",
                      "*elem = (*elem << shift) | carry;", "carry = new_carry;",
                      "if carry != 0", "data.push(carry);")
    if any(scalar.count(item) != 1 for item in scalar_fragments):
        raise SystemExit("scalar_mul zero/one/power-of-two dispatch changed")
    if any(shl2.count(item) != 1 for item in loop_fragments):
        raise SystemExit("biguint_shl2 carry loop changed")

    with TemporaryDirectory() as directory:
        directory = Path(directory)
        # The wrapper uses the exact expressions locked above. The only
        # adaptation is replacing the in-place `*elem` by a value parameter.
        step = directory / "production_step.rs"
        step.write_text("""
fn shift_digit(elem: BigDigit, carry: BigDigit, shift: u32) -> (BigDigit, BigDigit) {
    let carry_shift = BigDigit::BITS - shift;
    let new_carry = elem >> carry_shift;
    let elem = (elem << shift) | carry;
    (elem, new_carry)
}
""")
        runner = VERIFY / "bigint-shift.rs"
        isolated = directory / runner.name
        isolated.write_bytes(runner.read_bytes())
        env = {**os.environ, "NUM_BIGINT_SHIFT_STEP": str(step)}
        if args.kani:
            env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " --edition=2021").strip()
            subprocess.run(["kani", str(isolated),
                "--harness", "limb32::production_shift_digit_contract",
                "--harness", "limb64::production_shift_digit_contract",
                "--harness", "limb32::production_power_of_two_route",
                "--harness", "limb64::production_power_of_two_route",
                "--output-format", "terse"], cwd=directory, env=env, check=True)
        else:
            binary = directory / "check"
            subprocess.run(["rustc", "--edition=2021", "-O", str(isolated), "-o", str(binary)],
                           env=env, check=True)
            subprocess.run([binary], check=True)
    print("verified locked num-bigint power-of-two owned shift route")


if __name__ == "__main__":
    main()
