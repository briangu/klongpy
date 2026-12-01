#!/usr/bin/env python3
"""Build browser playground WebAssembly assets into docs/assets/playground/."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent.parent
WASM_CRATE = ROOT / "native" / "klong-wasm"
PLAYGROUND_ASSETS = ROOT / "docs" / "assets" / "playground"
STATIC_ASSETS = PLAYGROUND_ASSETS / "static"
EXAMPLES = [
    ROOT / "examples" / "embedded" / "mavg.kg",
    ROOT / "examples" / "embedded" / "fir.kg",
    ROOT / "examples" / "embedded" / "pid.kg",
]


def _cargo_env():
    env = os.environ.copy()
    if sys.platform == "darwin":
        sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
        if not env.get("SDKROOT") and os.path.isdir(sdk):
            env["SDKROOT"] = sdk
        clt_bin = "/Library/Developer/CommandLineTools/usr/bin"
        if os.path.isdir(clt_bin) and clt_bin not in env.get("PATH", ""):
            env["PATH"] = f"{clt_bin}:{env.get('PATH', '')}"
    return env


def _run(cmd, env):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, env=env, cwd=ROOT)


def _ensure_kg(env):
    env_kg = env.get("KLONG_NATIVE")
    if env_kg and os.path.isfile(env_kg):
        return Path(env_kg)
    kg_bin = ROOT / "native" / "target" / "release" / "kg"
    if not kg_bin.is_file():
        _run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "--manifest-path",
                ROOT / "native" / "Cargo.toml",
                "-p",
                "klong-cli",
            ],
            env,
        )
    return kg_bin


def build_wasm_evaluator(env):
    PLAYGROUND_ASSETS.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "cargo",
            "+stable",
            "build",
            "--locked",
            "--offline",
            "--manifest-path",
            WASM_CRATE / "Cargo.toml",
            "--release",
            "--target",
            "wasm32-unknown-unknown",
        ],
        env,
    )
    built = WASM_CRATE / "target" / "wasm32-unknown-unknown" / "release" / "klong_wasm.wasm"
    if not built.is_file():
        raise FileNotFoundError(f"expected built WASM at {built}")
    dest = PLAYGROUND_ASSETS / "klong_wasm.wasm"
    shutil.copy2(built, dest)
    print(f"copied {built} -> {dest} ({dest.stat().st_size} bytes)")


def build_static_examples(kg_bin, env, emit_only=False):
    STATIC_ASSETS.mkdir(parents=True, exist_ok=True)
    for example in EXAMPLES:
        cmd = [kg_bin, "compile", "wasm", "-o", STATIC_ASSETS]
        if emit_only:
            cmd.append("--emit-only")
        cmd.append(example)
        _run(cmd, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--emit-only",
        action="store_true",
        help="only emit freestanding C99 + .mjs for static examples without invoking clang/wasm-ld",
    )
    args = parser.parse_args()
    env = _cargo_env()
    build_wasm_evaluator(env)
    kg_bin = _ensure_kg(env)
    build_static_examples(kg_bin, env, emit_only=args.emit_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
