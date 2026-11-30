"""Bind and verify the locked num-bigint BigInt/u32 word-division route."""

import argparse
from hashlib import sha256
import json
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
    unsigned = (root / "biguint/division.rs").read_text()
    signed = (root / "bigint/division.rs").read_text()
    blocks = {
        "div_half": function(unsigned, "fn div_half(rem: BigDigit, digit: BigDigit, divisor: BigDigit)"),
        "div_rem_digit": function(unsigned, "pub(super) fn div_rem_digit(mut a: BigUint, b: BigDigit)"),
        "biguint_u32": function(unsigned, "impl Div<u32> for BigUint {"),
        "bigint_u32": function(signed, "impl Div<u32> for BigInt {"),
    }
    actual = {name: sha256(body.encode()).hexdigest() for name, body in blocks.items()}
    expected = {
        "div_half": "9334fff95ff1cea2a809fe583841f32374d80c792429cb1c98a75d63bedb9b74",
        "div_rem_digit": "b6cf50f81d2c2bd632f8c8958e6c324befad2df99aa3afc0445a8d874886c3d5",
        "biguint_u32": "9726da2b58e83857411035d762d4a3f34aa41abe452a2c70fe1f3e1ef5d77971",
        "bigint_u32": "b7b9e6f23638077f031234aac605962fef90de66ba7708814b9c60937878328b",
    }
    if actual != expected:
        raise SystemExit(f"Review changed single-word division route: {actual}")
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--features", "klong-core/bigint"],
        cwd=VERIFY.parents[1] / "native", text=True))
    integer = next(p for p in metadata["packages"] if p["name"] == "num-integer")
    if (integer["version"], integer["source"]) != (
        "0.1.47", "registry+https://github.com/rust-lang/crates.io-index"):
        raise SystemExit(f"Review changed num-integer dependency: {integer['id']}")
    integer_source = (Path(integer["manifest_path"]).parent / "src/lib.rs").read_text()
    primitive_div_rem = """fn div_rem(&self, other: &Self) -> (Self, Self) {
                (*self / *other, *self % *other)
            }"""
    if integer_source.count(primitive_div_rem) != 2:
        raise SystemExit("Review num-integer primitive div_rem implementation")
    required = {"a.data.iter_mut().rev()": 2, "div_half(rem, *d, b)": 1,
                "div_wide(rem, *d, b)": 1, "a.data.normalize()": 1}
    if any(blocks["div_rem_digit"].count(fragment) != count
           for fragment, count in required.items()):
        raise SystemExit("Review high-to-low word division control")
    with TemporaryDirectory() as directory:
        directory = Path(directory)
        extracted = directory / "div-half.rs"
        extracted.write_text(blocks["div_half"].replace("crate::big_digit", "self::big_digit"))
        runner = VERIFY / "bigint-word-div.rs"
        isolated = directory / runner.name
        isolated.write_bytes(runner.read_bytes())
        env = {**os.environ, "NUM_BIGINT_DIV_HALF_SOURCE": str(extracted)}
        if args.kani:
            env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " --edition=2021").strip()
            subprocess.run(["kani", str(isolated),
                            "--harness", "limb32::production_div_half_contract",
                            "--harness", "limb64::production_div_half_contract",
                            "--output-format", "terse"], cwd=directory, env=env, check=True)
        else:
            binary = directory / "check"
            subprocess.run(["rustc", "--edition=2021", "-O", str(isolated), "-o", str(binary)],
                           env=env, check=True)
            subprocess.run([binary], check=True)
    print("verified locked BigInt/u32 single-word division route")


if __name__ == "__main__":
    main()
