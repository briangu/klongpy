"""Check the portable CRC implementation resolved for klong-host."""

import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import tomllib


VERIFY = Path(__file__).resolve().parent
NATIVE = VERIFY.parents[1] / "native"
VERSION = "1.5.5"
SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
CHECKSUM = "2b929dd2a135771f40afabd1073f85eed59c800b7c61901e5c254270497dad64"
PLAN = NATIVE.parent / "docs/assets/verification/JournalCrc.plan"
COORDINATES = ("BLOCK_FACTOR", "UNROLL_COUNT", "UNROLL_ADVANCE",
               "RESIDUAL_GUARD", "RESIDUAL_ADVANCE")
FAST16 = """
pub(crate) fn update_fast_16(prev: u32, mut buf: &[u8]) -> u32 {
    const UNROLL: usize = UNROLL_COUNT;
    const BYTES_AT_ONCE: usize = BLOCK_FACTOR * UNROLL;
    let mut crc = !prev;
    while buf.len() >= BYTES_AT_ONCE {
        for _ in 0..UNROLL {
            crc = fold_16(crc, buf);
            buf = &buf[UNROLL_ADVANCE..];
        }
    }
    while buf.len() >= RESIDUAL_GUARD {
        crc = fold_16(crc, buf);
        buf = &buf[RESIDUAL_ADVANCE..];
    }
    update_short(!crc, buf)
}
"""


def rust_tokens(source):
    return re.findall(r"::|>=|\.\.|->|[A-Za-z_][A-Za-z_0-9]*|[0-9]+|\S",
                      re.sub(r"//[^\n]*", "", source))


def fast16_tokens(source):
    tokens = rust_tokens(source)
    definitions = [i for i in range(5, len(tokens))
                   if tokens[i - 1:i + 1] == ["fn", "update_fast_16"]]
    if len(definitions) != 1:
        raise ValueError("expected one portable update_fast_16 definition")
    start = definitions[0] - 5
    opened = tokens.index("{", definitions[0])
    depth = 1
    for end in range(opened + 1, len(tokens)):
        depth += (tokens[end] == "{") - (tokens[end] == "}")
        if depth == 0:
            return tokens[start:end + 1]
    raise ValueError("unterminated portable update_fast_16 definition")


def control_coordinates(source):
    """Extract the coordinates of the reviewed control shape, rejecting extra statements."""
    written = fast16_tokens(source)
    template = rust_tokens(FAST16)
    if len(written) != len(template):
        raise ValueError("portable update_fast_16 changed statement shape")
    values = {}
    for expected, actual in zip(template, written):
        if expected in COORDINATES and re.fullmatch(r"[0-9]+", actual):
            values[expected] = actual
        elif expected != actual:
            raise ValueError(f"portable update_fast_16 expected {expected!r}, got {actual!r}")
    return " ".join(values[key] for key in COORDINATES) + "\n"


def check_control(source):
    try:
        actual = control_coordinates(source)
    except (KeyError, ValueError) as error:
        raise SystemExit(f"Review the Lean CRC control model: {error}") from error
    if actual != PLAN.read_text():
        raise SystemExit(f"Review the Lean CRC control coordinates: {actual.strip()}")


def portable_source():
    lock = tomllib.loads((NATIVE / "Cargo.lock").read_text())
    revisions = [(p["version"], p.get("source"), p.get("checksum"))
                 for p in lock["package"] if p["name"] == "crc32fast"]
    if revisions != [(VERSION, SOURCE, CHECKSUM)]:
        raise SystemExit(f"Review portable CRC verification for the resolved revisions: {revisions}")

    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version", "1"], cwd=NATIVE, text=True
    ))
    packages = {p["id"]: p for p in metadata["packages"]}
    host = next(p for p in packages.values() if p["name"] == "klong-host")
    node = next(node for node in metadata["resolve"]["nodes"] if node["id"] == host["id"])
    dependency = next(packages[dep["pkg"]] for dep in node["deps"] if dep["name"] == "crc32fast")
    if (dependency["version"], dependency["source"]) != (VERSION, SOURCE):
        raise SystemExit(f"Unexpected CRC dependency for klong-host: {dependency['id']}")
    return Path(dependency["manifest_path"]).parent / "src"


def main():
    source = portable_source()
    check_control((source / "baseline.rs").read_text())
    with TemporaryDirectory() as tmp:
        runner = Path(tmp) / "crc32fast-check"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", str(VERIFY / "crc32fast.rs"), "-o", str(runner)],
            env={**os.environ, "CRC32FAST_SOURCE": str(source)},
            check=True,
        )
        subprocess.run([runner], check=True)
    print(f"crc32fast update_fast_16 control coordinates: {PLAN.read_text().strip()}")


if __name__ == "__main__":
    main()
