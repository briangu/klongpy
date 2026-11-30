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


def function_tokens(source, name, public=False):
    tokens = rust_tokens(source)
    definitions = [i for i in range(1, len(tokens))
                   if tokens[i - 1:i + 1] == ["fn", name]]
    if len(definitions) != 1:
        raise ValueError(f"expected one portable {name} definition")
    start = definitions[0] - (5 if public else 1)
    opened = tokens.index("{", definitions[0])
    depth = 1
    for end in range(opened + 1, len(tokens)):
        depth += (tokens[end] == "{") - (tokens[end] == "}")
        if depth == 0:
            return tokens[start:end + 1]
    raise ValueError(f"unterminated portable {name} definition")


def control_coordinates(source):
    """Extract the coordinates of the reviewed control shape, rejecting extra statements."""
    written = function_tokens(source, "update_fast_16", public=True)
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


def check_local_maps(source):
    # Every accepted block is a fixed XOR of table lookups on input bytes
    # or bytes of the input XOR the seed. No data-dependent control flow.
    for width in (4, 8, 16):
        terms = []
        for row in range(width):
            byte = width - 1 - row
            if byte >= 4:
                offset = hex(byte) if width == 16 else str(byte)
                index = f"block[{offset}]"
            elif byte == 3:
                index = "(w0 >> 24)"
            elif byte == 0:
                index = "(w0 & 0xFF)"
            else:
                index = f"((w0 >> {8 * byte}) & 0xFF)"
            terms.append(f"CRC32_TABLE[{hex(row)}][{index} as usize]")
        name = f"fold_{width}"
        body = (f"fn {name}(crc: u32, block: &[u8]) -> u32 {{"
                "let w0 = u32::from_le_bytes([block[0], block[1], block[2], block[3]]) ^ crc;"
                + " ^ ".join(terms) + "}")
        if function_tokens(source, name) != rust_tokens(body):
            raise ValueError(f"review portable {name} and its linear-map proof")

    # The remaining branches depend only on length. The two complements
    # cancel on internal edges when working with the raw CRC state.
    tails = {
        "update_short": """
            pub(crate) fn update_short(prev: u32, buf: &[u8]) -> u32 {
                if buf.len() < 4 { update_slow(prev, buf) }
                else { update_4_to_15(prev, buf) }
            }""",
        "update_4_to_15": """
            fn update_4_to_15(prev: u32, mut buf: &[u8]) -> u32 {
                let mut crc = !prev;
                if buf.len() >= 8 { crc = fold_8(crc, buf); buf = &buf[8..]; }
                if buf.len() >= 4 { crc = fold_4(crc, buf); buf = &buf[4..]; }
                update_slow(!crc, buf)
            }""",
        "update_slow": """
            pub(crate) fn update_slow(prev: u32, buf: &[u8]) -> u32 {
                let mut crc = !prev;
                for &byte in buf.iter() {
                    crc = CRC32_TABLE[0][((crc as u8) ^ byte) as usize] ^ (crc >> 8);
                }
                !crc
            }""",
    }
    for name, body in tails.items():
        actual = function_tokens(source, name, public=body.strip().startswith("pub"))
        if actual != rust_tokens(body):
            raise ValueError(f"review the portable {name} remainder proof")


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
    baseline = (source / "baseline.rs").read_text()
    check_control(baseline)
    check_local_maps(baseline)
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
