"""Verify num-bigint 0.5.1's portable scalar mul-with-carry primitive."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from runpy import run_path
import subprocess
from tempfile import TemporaryDirectory


VERIFY = Path(__file__).resolve().parent
SHARED = run_path(str(VERIFY / "check-bigint-add.py"))
SIGNATURE = "fn mul_with_carry(a: BigDigit, b: BigDigit, acc: &mut DoubleBigDigit) -> BigDigit {"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kani", action="store_true")
    args = parser.parse_args()
    root = SHARED["production_root"]()
    function = SHARED["function"]
    multiplication = (root / "biguint/multiplication.rs").read_text()
    body = function(multiplication, SIGNATURE)
    # Fail closed if the reviewed implementation changes.
    expected = "86a1c39341f8caed7aaf1061411f32d84101964ca511d82d82374335a91aaca3"
    actual = sha256(body.encode()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Review changed mul_with_carry body: {actual}")

    scalar = function(multiplication, "fn scalar_mul(a: &mut BigUint, b: BigDigit) {")
    scalar_expected = "23d43c5ac454cc7631b11ee7e953c93188f9cd57146ea6ba62f2680c06f49d69"
    scalar_actual = sha256(scalar.encode()).hexdigest()
    if scalar_actual != scalar_expected:
        raise SystemExit(f"Review changed scalar_mul loop: {scalar_actual}")
    required = ["0 => a.set_zero()", "1 => {}", "if b.is_power_of_two()", "mul_with_carry(*a, b, &mut carry)"]
    if any(scalar.count(fragment) != 1 for fragment in required):
        raise SystemExit("Review when scalar_mul routes through mul_with_carry")

    with TemporaryDirectory() as directory:
        directory = Path(directory)
        extracted = directory / "production.rs"
        extracted.write_text(body)
        runner = VERIFY / "bigint-mul.rs"
        isolated = directory / runner.name
        isolated.write_bytes(runner.read_bytes())
        env = {**os.environ, "NUM_BIGINT_MUL_SOURCE": str(extracted)}
        if args.kani:
            env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " --edition=2021").strip()
            subprocess.run(["kani", str(isolated),
                            "--harness", "limb32::production_mul_with_carry_contract",
                            "--harness", "limb64::production_mul_with_carry_contract",
                            "--output-format", "terse"], cwd=directory, env=env, check=True)
        else:
            binary = directory / "check"
            subprocess.run(["rustc", "--edition=2021", "-O", str(isolated), "-o", str(binary)],
                           env=env, check=True)
            subprocess.run([binary], check=True)
    print("verified locked num-bigint scalar mul_with_carry source and route")


if __name__ == "__main__":
    main()
