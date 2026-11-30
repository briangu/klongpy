"""Verify num-bigint's portable grade-school multiply-accumulate limb."""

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
    addition = (root / "biguint/addition.rs").read_text()
    adc = function(addition, SHARED["ADC"])
    add2 = function(addition, SHARED["ADD2"])
    # Bind the high-suffix carry insertion to the same reviewed portable adc
    # and __add2 bodies interpreted by BigintAdd.addLimbs.
    SHARED["check_plan"](adc, add2)
    source = (root / "biguint/multiplication.rs").read_text()
    limb = function(source, "pub(super) fn mac_with_carry(")
    mac_digit = function(source, "fn mac_digit(acc: &mut [BigDigit], b: &[BigDigit], c: BigDigit) {")
    expected = {
        "limb": "81436db67dee6210fcda2b5d4c1eac0c95d1f07576f5a15e11d0ce575167bbe7",
        "mac_digit": "024b1d35fefa96c8a6f36ef202fb295867c058205335d553df3d24dba690a621",
    }
    actual = {"limb": sha256(limb.encode()).hexdigest(),
              "mac_digit": sha256(mac_digit.encode()).hexdigest()}
    if actual != expected:
        raise SystemExit(f"Review changed grade-school multiplication source: {actual}")
    mac3 = function(source, "fn mac3(mut acc: &mut [BigDigit], mut b: &[BigDigit], mut c: &[BigDigit]) {")
    mul3 = function(source, "fn mul3(x: &[BigDigit], y: &[BigDigit]) -> BigUint {")
    wrapper_expected = {
        "mac3": "6f6a1d77ff534ead78055fdaa6fb5352f912742bfaf62a9fe76824d93c022c9e",
        "mul3": "aa2cc2ad7c4e3f236ed960dd6b91ecfc7bf70cdb08167c22401f1f155d740de7",
    }
    wrapper_actual = {"mac3": sha256(mac3.encode()).hexdigest(),
                      "mul3": sha256(mul3.encode()).hexdigest()}
    if wrapper_actual != wrapper_expected:
        raise SystemExit(f"Review changed mac3 preprocessing or mul3 wrapper: {wrapper_actual}")
    signed_source = (root / "bigint/multiplication.rs").read_text()
    signed_macro = function(signed_source, "macro_rules! impl_mul {")
    unsigned_macro = function(source, "macro_rules! impl_mul {")
    signed_expected = {
        "signed_owned": "7a3a49176b200a21848726fa33af85983b7c4711208b11f6a3990b88841b2357",
        "unsigned_owned": "81336d6e4a22651057170891669304458e1e4f3acfe56820e98abeb611d3858e",
    }
    signed_actual = {"signed_owned": sha256(signed_macro.encode()).hexdigest(),
                     "unsigned_owned": sha256(unsigned_macro.encode()).hexdigest()}
    if signed_actual != signed_expected:
        raise SystemExit(f"Review changed owned signed/unsigned multiplication dispatch: {signed_actual}")
    route = """    if x.len() <= 32 {
        // Long multiplication:
        for (i, xi) in x.iter().enumerate() {
            mac_digit(&mut acc[i..], y, *xi);
        }
    } else if x.len() * 2 <= y.len() {"""
    if source.count(route) != 1:
        raise SystemExit("Review mac3 grade-school dispatch and outer loop")
    required = ["acc.split_at_mut(b.len())", "a_lo.iter_mut().zip(b)",
                "mac_with_carry(*a, b, c, &mut carry)", "__add2(a_hi, &[carry_lo])"]
    if any(mac_digit.count(fragment) != 1 for fragment in required):
        raise SystemExit("Review mac_digit inner-loop route and final carry handling")

    with TemporaryDirectory() as directory:
        directory = Path(directory)
        extracted = directory / "production.rs"
        extracted.write_text(limb)
        runner = VERIFY / "bigint-mac.rs"
        isolated = directory / runner.name
        isolated.write_bytes(runner.read_bytes())
        env = {**os.environ, "NUM_BIGINT_MAC_SOURCE": str(extracted)}
        if args.kani:
            env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " --edition=2021").strip()
            subprocess.run(["kani", str(isolated),
                            "--harness", "limb32::production_mac_with_carry_contract",
                            "--harness", "limb64::production_mac_with_carry_contract",
                            "--output-format", "terse"], cwd=directory, env=env, check=True)
        else:
            binary = directory / "check"
            subprocess.run(["rustc", "--edition=2021", "-O", str(isolated), "-o", str(binary)],
                           env=env, check=True)
            subprocess.run([binary], check=True)
    print("verified locked num-bigint grade-school mac limb, __add2 suffix, and short-input route")


if __name__ == "__main__":
    main()
