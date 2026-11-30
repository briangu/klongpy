"""Verify num-bigint 0.5.1's portable scalar mul-with-carry primitive."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import tomllib


VERIFY = Path(__file__).resolve().parent
NATIVE = VERIFY.parents[1] / "native"
VERSION = "0.5.1"
SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
CHECKSUM = "93e7820bc0a80a0238e650327316f929ba18d5be054b647490a3a6a339f3e7c0"
SIGNATURE = "fn mul_with_carry(a: BigDigit, b: BigDigit, acc: &mut DoubleBigDigit) -> BigDigit {"


def function(source, signature):
    parts = source.split(signature)
    if len(parts) != 2 or "\n}" not in parts[1]:
        raise ValueError(f"could not find exactly one definition of {signature}")
    return signature + parts[1].split("\n}", 1)[0] + "\n}\n"


def production_root():
    lock = tomllib.loads((NATIVE / "Cargo.lock").read_text())
    revisions = [(p["version"], p.get("source"), p.get("checksum"))
                 for p in lock["package"] if p["name"] == "num-bigint"]
    if revisions != [(VERSION, SOURCE, CHECKSUM)]:
        raise SystemExit(f"Review scalar multiplication for resolved revisions: {revisions}")
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--features", "klong-core/bigint"],
        cwd=NATIVE, text=True))
    packages = {p["id"]: p for p in metadata["packages"]}
    core = next(n for n in metadata["resolve"]["nodes"] if packages[n["id"]]["name"] == "klong-core")
    dependency = next(packages[d["pkg"]] for d in core["deps"] if d["name"] == "num_bigint")
    if (dependency["version"], dependency["source"]) != (VERSION, SOURCE):
        raise SystemExit(f"Unexpected bigint dependency: {dependency['id']}")
    return Path(dependency["manifest_path"]).parent / "src"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kani", action="store_true")
    args = parser.parse_args()
    root = production_root()
    multiplication = (root / "biguint/multiplication.rs").read_text()
    body = function(multiplication, SIGNATURE)
    # Fail closed if the reviewed implementation changes.
    expected = "86a1c39341f8caed7aaf1061411f32d84101964ca511d82d82374335a91aaca3"
    actual = sha256(body.encode()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Review changed mul_with_carry body: {actual}")

    scalar = function(multiplication, "fn scalar_mul(a: &mut BigUint, b: BigDigit) {")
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
