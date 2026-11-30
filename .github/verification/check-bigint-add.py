"""Check portable magnitude addition and signed owned addition from num-bigint."""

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
PLAN = NATIVE.parent / "docs/assets/verification/BigintAdd.plan"
SIGNED_PLAN = PLAN.with_name("BigintSignedAdd.plan")
WRAPPER_PLAN = PLAN.with_name("BigintOwnedAdd.plan")
ADC = "fn adc(carry: u8, lhs: BigDigit,"
ADD2 = "pub(super) fn __add2("


def production_root():
    lock = tomllib.loads((NATIVE / "Cargo.lock").read_text())
    revisions = [(p["version"], p.get("source"), p.get("checksum"))
                 for p in lock["package"] if p["name"] == "num-bigint"]
    if revisions != [(VERSION, SOURCE, CHECKSUM)]:
        raise SystemExit(f"Review portable magnitude addition for the resolved revisions: {revisions}")

    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--features", "klong-core/bigint"],
        cwd=NATIVE, text=True
    ))
    packages = {p["id"]: p for p in metadata["packages"]}
    core = next(node for node in metadata["resolve"]["nodes"] if packages[node["id"]]["name"] == "klong-core")
    dependency = next(packages[dep["pkg"]] for dep in core["deps"] if dep["name"] == "num_bigint")
    if (dependency["version"], dependency["source"]) != (VERSION, SOURCE):
        raise SystemExit(f"Unexpected magnitude dependency for klong-core: {dependency['id']}")
    return Path(dependency["manifest_path"]).parent / "src"


def production_source():
    return (production_root() / "biguint/addition.rs").read_text()


def function(source, signature, close="\n}"):
    parts = source.split(signature)
    if len(parts) != 2 or close not in parts[1]:
        raise ValueError(f"could not find exactly one complete definition of {signature}")
    return signature + parts[1].split(close, 1)[0] + close + "\n"


def fingerprints(*sources):
    return "".join(f"{sha256(source.encode()).hexdigest()}\n" for source in sources)


def check_plan(adc, add2):
    # These two exact source fingerprints certify the control shape interpreted
    # by Lean: two overflowing adds and OR; low zip, high carry until zero.
    if fingerprints(adc, add2) != PLAN.read_text():
        raise ValueError("review the Lean addition model for the changed portable source")


def signed_source(root):
    exact = (NATIVE / "klong-rt/src/exact.rs").read_text()
    core = (NATIVE / "klong-core/src/big.rs").read_text()
    route = """    fn wide(self, a: &Value, b: &Value) -> Result<Value> {
        let type_error = || Error::typ("exact arithmetic requires two scalar integers");
        let a = big::int_of(a).ok_or_else(type_error)?;
        let b = big::int_of(b).ok_or_else(type_error)?;
        let result = match self {
            Self::Add => a + b,"""
    if exact.count(route) != 1 or core.count("pub fn int_of(v: &Value) -> Option<BigInt> {") != 1:
        raise ValueError("review which BigInt addition implementation exact wide uses")

    add = (root / "bigint/addition.rs").read_text()
    bigint = (root / "bigint.rs").read_text()
    return (
        function(add, "macro_rules! bigint_add {"),
        function(add, "impl Add<BigInt> for BigInt {"),
        function(bigint, "    pub fn from_biguint(", "\n    }"),
        function(bigint, "    pub const ZERO: Self = BigInt {", "\n    };"),
    )


def check_signed_plan(*sources):
    if fingerprints(*sources) != SIGNED_PLAN.read_text():
        raise ValueError("review the Lean signed addition model for the changed owned source")


def write_signed(path, sources):
    macro, owned, constructor, zero = sources
    path.write_text(macro + owned + "impl BigInt {\n" + constructor + zero + "}\n")


def magnitude_wrapper_source(root):
    macros = (root / "macros.rs").read_text()
    addition = (root / "biguint/addition.rs").read_text()
    integers = (root / "biguint.rs").read_text()
    digits = (root / "big_digit.rs").read_text()
    route = "forward_all_binop_to_val_ref_commutative!(impl Add for BigUint, add);"
    if addition.count(route) != 1:
        raise ValueError("review how owned BigUint addition is forwarded")
    expansion = function(macros, "macro_rules! forward_all_binop_to_val_ref_commutative {")
    owned = function(macros, "macro_rules! forward_val_val_binop_commutative {")
    # Select only the owned + owned arm of the aggregate forwarding macro.
    forwarded = "forward_val_val_binop_commutative!(impl Add for BigUint, add);\n"
    storage = "".join(function(digits, name, "\n    }") for name in (
        "pub(crate) fn from_slice(", "pub(crate) fn len(&self)", "pub(crate) fn capacity(&self)",
        "pub(crate) fn push(", "pub(crate) fn extend_from_slice(",
    ))
    capacity = function(integers, "    fn capacity(&self) -> usize {", "\n    }")
    rust = (
        "impl BigDigits {\n" + storage + "}\n"
        + function(digits, "impl core::ops::Deref for BigDigits {")
        + function(digits, "impl core::ops::DerefMut for BigDigits {")
        + function(integers, "pub struct BigUint {")
        + "impl BigUint {\n" + capacity + "}\n"
        + owned + forwarded
        + function(addition, "impl Add<&BigUint> for BigUint {")
        + function(addition, "impl AddAssign<&BigUint> for BigUint {")
    )
    return route + "\n" + expansion, rust


def check_wrapper_plan(route, rust):
    if fingerprints(route, rust) != WRAPPER_PLAN.read_text():
        raise ValueError("review the Lean magnitude model for the changed owned wrapper")


def magnitude_normalization_source(root):
    digits = (root / "big_digit.rs").read_text()
    storage = function(digits, "pub(crate) enum BigDigits {")
    zero = next(line.strip() for line in digits.splitlines() if "const ZERO: Self = BigDigits::" in line)
    normal = function(digits, "pub(crate) fn is_normal(&self)", close="\n    }")
    normalize = function(digits, "pub(crate) fn normalize(&mut self)", close="\n    }")
    delegate = function((root / "biguint.rs").read_text(), "    fn normalize(&mut self) {", close="\n    }")
    if fingerprints(storage, zero, normal, normalize, delegate) != PLAN.with_name("BigintNormalize.plan").read_text():
        raise ValueError("review inline and heap normalization against the magnitude model")
    return storage + "impl BigDigits {\n" + zero + "\n" + normal + normalize + "}\n"


def magnitude_order_source(root):
    integers = (root / "biguint.rs").read_text()
    digits = (root / "big_digit.rs").read_text()
    ordering = function(integers, "impl Ord for BigUint {")
    compare = function(integers, "fn cmp_slice(")
    normal = function(digits, "pub(crate) fn is_normal(&self)", close="\n    }")
    if fingerprints(ordering, compare, normal) != PLAN.with_name("BigintOrder.plan").read_text():
        raise ValueError("review BigUint normalization and comparison against the Lean order model")
    return compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kani", action="store_true", help="verify the extracted Rust paths symbolically")
    args = parser.parse_args()
    root = production_root()
    source = (root / "biguint/addition.rs").read_text()
    adc = function(source, ADC)
    add2 = function(source, ADD2)
    check_plan(adc, add2)
    signed_add = signed_source(root)
    check_signed_plan(*signed_add)
    wrapper_route, wrapper_rust = magnitude_wrapper_source(root)
    check_wrapper_plan(wrapper_route, wrapper_rust)
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extracted = tmp / "portable.rs"
        extracted.write_text(adc + add2)
        signed = tmp / "signed.rs"
        write_signed(signed, signed_add)
        wrapper = tmp / "owned-wrapper.rs"
        wrapper.write_text(wrapper_rust)
        env = {**os.environ, "NUM_BIGINT_PORTABLE_ADD_SOURCE": str(extracted),
               "NUM_BIGINT_SIGNED_ADD_SOURCE": str(signed),
               "NUM_BIGINT_OWNED_ADD_SOURCE": str(wrapper)}
        compare = tmp / "compare.rs"
        compare.write_text(magnitude_order_source(root))
        env["NUM_BIGINT_MAGNITUDE_ORDER_SOURCE"] = str(compare)
        normalization = tmp / "normalize.rs"
        normalization.write_text(magnitude_normalization_source(root))
        env["NUM_BIGINT_NORMALIZE_SOURCE"] = str(normalization)
        runner = VERIFY / "bigint-add.rs"
        if args.kani:
            env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " --edition=2021").strip()
            # Standalone Kani writes artifacts beside its Rust input.
            isolated_runner = tmp / runner.name
            isolated_runner.write_bytes(runner.read_bytes())
            subprocess.run(["kani", str(isolated_runner), "--harness", "limb32::limb_matches_widened_sum",
                            "--harness", "limb64::limb_matches_widened_sum",
                            "--harness", "signed::owned_add_matches_signed_oracle",
                            "--harness", "limb32::two_limb_order_matches_integer",
                            "--harness", "limb64::two_limb_order_matches_integer",
                            "--harness", "limb32::normalization_preserves_retained_digits",
                            "--harness", "limb64::normalization_preserves_retained_digits",
                            "--output-format", "terse"], cwd=tmp, env=env, check=True)
            return
        binary = tmp / "bigint-add-check"
        build = ["rustc", "--edition=2021", "-O", str(runner), "-o", str(binary)]
        subprocess.run(build, env=env, check=True)
        subprocess.run([binary], check=True)

        original = "for a in a_hi {\n            carry = adc(carry, *a, 0, a);"
        assert add2.count(original) == 1
        mutant = add2.replace(original, """let mut first = true;
        for a in a_hi {
            carry = adc(if first { carry } else { 0 }, *a, 0, a);
            first = false;""")
        try:
            check_plan(adc, mutant)
        except ValueError:
            pass
        else:
            raise AssertionError("carry-chain mutant passed the source certificate")
        extracted.write_text(adc + mutant)
        subprocess.run(build, env=env, check=True)
        result = subprocess.run([binary], capture_output=True, text=True)
        if result.returncode == 0 or "carry stops at size 2" not in result.stderr:
            raise AssertionError(f"carry-chain mutant did not fail at the expected boundary: {result.stderr}")
        print("num-bigint carry-chain mutant rejected by source certificate and size-2 replay")

        extracted.write_text(adc + add2)
        push = "self.data.push(carry);"
        assert wrapper_rust.count(push) == 1
        dropped_carry = wrapper_rust.replace(push, "")
        try:
            check_wrapper_plan(wrapper_route, dropped_carry)
        except ValueError:
            pass
        else:
            raise AssertionError("dropped final carry passed the source certificate")
        wrapper.write_text(dropped_carry)
        subprocess.run(build, env=env, check=True)
        result = subprocess.run([binary], capture_output=True, text=True)
        if result.returncode == 0 or "final carry limb" not in result.stderr:
            raise AssertionError(f"dropped-carry wrapper did not fail as expected: {result.stderr}")
        print("num-bigint dropped final carry rejected by source certificate and wrapper replay")

        # Keep subtraction order but give the remaining magnitude the losing
        # operand's sign. The direct signed check must report that wrong sign.
        wrapper.write_text(wrapper_rust)
        macro, *owned = signed_add
        greater = "Greater => BigInt::from_biguint($a.sign, $a_data - $b_data),"
        assert macro.count(greater) == 1
        wrong_sign = macro.replace(greater, greater.replace("$a.sign", "$b.sign"))
        try:
            check_signed_plan(wrong_sign, *owned)
        except ValueError:
            pass
        else:
            raise AssertionError("wrong-sign mutant passed the source certificate")
        write_signed(signed, (wrong_sign, *owned))
        subprocess.run(build, env=env, check=True)
        result = subprocess.run([binary], capture_output=True, text=True)
        if result.returncode == 0 or "wrong signed result sign" not in result.stderr:
            raise AssertionError(f"wrong-sign mutant did not fail at the expected boundary: {result.stderr}")
        print("num-bigint wrong-sign mutant rejected by source certificate and signed replay")


if __name__ == "__main__":
    main()
