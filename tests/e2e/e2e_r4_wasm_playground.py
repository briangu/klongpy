"""Opaque-box E2E tests for R4: `kg compile wasm` (F13) and `klongpy.org` browser WASM playground (F14)."""
import json
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

import pytest


class _AssetLinkExtractor(HTMLParser):
    """Collect href/src attribute values from HTML documents."""

    def __init__(self) -> None:
        super().__init__()
        self.refs: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name in ("href", "src") and value is not None:
                self.refs.append((name, value))


def _run_node_module(node_bin: str, script: str, *, cwd: Path, timeout: float = 30.0) -> str:
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"node exited with {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc.stdout


def _kg_eval_json(run_kg, source_text: str, expr: str, *, cwd: Path | None = None):
    script = f'{source_text}\n.p("KGJSON:",.json({expr}));0\n'
    proc = run_kg(script, cwd=cwd, check=True)
    for line in proc.stdout.splitlines():
        if line.startswith("KGJSON:"):
            return json.loads(line[len("KGJSON:"):])
    raise AssertionError(f"missing KGJSON marker in kg stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")


def _resolve_site_ref(site_dir: Path, html_path: Path, raw_ref: str) -> Path | None:
    if not raw_ref or raw_ref.startswith("#"):
        return None
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", raw_ref):
        return None
    if raw_ref.startswith("//"):
        return None
    clean = unquote(raw_ref.split("#", 1)[0].split("?", 1)[0])
    if not clean:
        return None
    if clean.startswith("/"):
        candidate = (site_dir / clean.lstrip("/")).resolve()
    else:
        candidate = (html_path.parent / clean).resolve()
    return candidate


# ===========================================================================
# F13: `kg compile wasm` CLI & Node WASM execution
# ===========================================================================


@pytest.mark.tier1
def test_f13_t1_emit_only_generates_c_h_rt_and_mjs_without_wasm(run_kg, tmp_path: Path):
    src = tmp_path / "inc_pair.kg"
    src.write_text(
        'inc::{x+1}\n'
        'add2::{x+y}\n'
        '.entry("inc"; "int -> int")\n'
        '.entry("add2"; "int int -> int")\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "emit_out"
    proc = run_kg(["compile", "wasm", "--emit-only", "-o", str(out_dir), str(src)], check=True)

    assert "inc_pair.c" in proc.stdout
    for fname in ("inc_pair.c", "inc_pair.h", "klong_rt.h", "inc_pair.mjs"):
        fpath = out_dir / fname
        assert fpath.is_file(), f"missing emitted file: {fpath}"
        assert fpath.stat().st_size > 0, f"empty emitted file: {fpath}"

    assert not (out_dir / "inc_pair.wasm").exists(), "--emit-only must not produce .wasm"

    mjs_text = (out_dir / "inc_pair.mjs").read_text(encoding="utf-8")
    for symbol in ("export const META", "export async function loadWasm", "export function createInstance", "export async function instantiate"):
        assert symbol in mjs_text, f"expected {symbol!r} in generated .mjs"
    assert "KG_WASM_EXPORTS" in (out_dir / "inc_pair.c").read_text(encoding="utf-8")


@pytest.mark.tier1
@pytest.mark.toolchain
def test_f13_t1_compile_wasm_produces_valid_wasm_and_mjs(
    repo_root: Path, node_bin: str, run_kg, tmp_path: Path
):
    wasm_paths: list[Path] = []
    for name in ("mavg", "fir"):
        src = repo_root / "examples" / "embedded" / f"{name}.kg"
        out_dir = tmp_path / f"wasm_{name}"
        proc = run_kg(["compile", "wasm", "-o", str(out_dir), str(src)])
        assert proc.returncode == 0, (
            f"kg compile wasm failed (exit {proc.returncode}) for {src}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        wasm_path = out_dir / f"{name}.wasm"
        mjs_path = out_dir / f"{name}.mjs"
        assert wasm_path.is_file(), f"missing {wasm_path}"
        assert mjs_path.is_file(), f"missing {mjs_path}"
        assert wasm_path.read_bytes()[:4] == b"\x00asm", f"{wasm_path} lacks WASM magic header"
        wasm_paths.append(wasm_path)

    script = f"""
import assert from "node:assert/strict";
import {{ readFile }} from "node:fs/promises";

for (const wasmPath of {json.dumps([str(p.resolve()) for p in wasm_paths])}) {{
  const bytes = new Uint8Array(await readFile(wasmPath));
  assert.equal(WebAssembly.validate(bytes), true, `WebAssembly.validate failed for ${{wasmPath}}`);
  const mod = await WebAssembly.compile(bytes);
  assert.ok(mod instanceof WebAssembly.Module, `WebAssembly.compile failed for ${{wasmPath}}`);
}}
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier1
@pytest.mark.toolchain
def test_f13_t1_node_executes_arithmetic_loops_arrays_and_bitwidth_flags_matching_kg(
    repo_root: Path, node_bin: str, run_kg, tmp_path: Path
):
    # 1) Arithmetic + while-loop + array module (default 32-bit int/float)
    ops_src = (
        'sumTo(n)::{({0<x@0} {[i s];[i s]::x;[;(i-1);(s+i)]}:~[;n;0])@1}\n'
        'vecScale::{(x*2)+1}\n'
        'fmix::{(x*1.5)+0.25}\n'
        '.entry("sumTo"; "int -> int")\n'
        '.entry("vecScale"; "int[4] -> int[4]")\n'
        '.entry("fmix"; "float -> float")\n'
    )
    ops_file = tmp_path / "ops32.kg"
    ops_file.write_text(ops_src, encoding="utf-8")
    ops_dir = tmp_path / "ops32_out"
    run_kg(["compile", "wasm", "-o", str(ops_dir), str(ops_file)], check=True)

    # 2) --int64 --float64 module testing values outside 32-bit range and 64-bit double precision
    wide_src = (
        'bigAdd::{x+y}\n'
        'vAdd::{x+y}\n'
        'hiPrec::{x+y}\n'
        '.entry("bigAdd"; "int int -> int")\n'
        '.entry("vAdd"; "int[3] int[3] -> int[3]")\n'
        '.entry("hiPrec"; "float float -> float")\n'
    )
    wide_file = tmp_path / "wide64.kg"
    wide_file.write_text(wide_src, encoding="utf-8")
    wide_dir = tmp_path / "wide64_out"
    run_kg(["compile", "wasm", "--int64", "--float64", "-o", str(wide_dir), str(wide_file)], check=True)

    wide_h = (wide_dir / "wide64.h").read_text(encoding="utf-8")
    assert "#define KG_INT64 1" in wide_h
    assert "#define KG_FLOAT64 1" in wide_h

    # Reference outputs from native `kg`
    expected_sum = _kg_eval_json(run_kg, ops_src, "sumTo(10)")
    expected_vec = _kg_eval_json(run_kg, ops_src, "vecScale([3 5 7 9])")
    expected_fmix = _kg_eval_json(run_kg, ops_src, "fmix(2.5)")
    expected_big = _kg_eval_json(run_kg, wide_src, "bigAdd(1099511627776; 2199023255552)")
    expected_vadd = _kg_eval_json(run_kg, wide_src, "vAdd([100000000000 200000000000 300000000000]; [1 2 3])")
    expected_hiprec = _kg_eval_json(run_kg, wide_src, "hiPrec(1.0; 1e-12)")

    # Reference fir.kg output from native `kg`
    fir_src = (repo_root / "examples" / "embedded" / "fir.kg").read_text(encoding="utf-8")
    fir_dir = tmp_path / "fir_out"
    run_kg(["compile", "wasm", "-o", str(fir_dir), str(repo_root / "examples" / "embedded" / "fir.kg")], check=True)
    expected_fir_ramp = _kg_eval_json(run_kg, fir_src, "run(0.5*!256)")

    script = f"""
import assert from "node:assert/strict";
import {{ META as opsMeta, instantiate as initOps }} from {json.dumps((ops_dir / "ops32.mjs").resolve().as_uri())};
import {{ META as wideMeta, instantiate as initWide }} from {json.dumps((wide_dir / "wide64.mjs").resolve().as_uri())};
import {{ instantiate as initFir }} from {json.dumps((fir_dir / "fir.mjs").resolve().as_uri())};

assert.equal(opsMeta.intBits, 32);
assert.equal(opsMeta.floatBits, 32);
const ops = await initOps({json.dumps(str((ops_dir / "ops32.wasm").resolve()))});
assert.equal(ops.sumTo(10), {json.dumps(expected_sum)});
assert.deepEqual(Array.from(ops.vecScale([3, 5, 7, 9])), {json.dumps(expected_vec)});
assert.ok(Math.abs(ops.fmix(2.5) - {json.dumps(expected_fmix)}) < 1e-6);

assert.equal(wideMeta.intBits, 64);
assert.equal(wideMeta.floatBits, 64);
const wide = await initWide({json.dumps(str((wide_dir / "wide64.wasm").resolve()))});
assert.equal(wide.bigAdd(1099511627776n, 2199023255552n), BigInt({json.dumps(str(expected_big))}));
const wVec = wide.vAdd([100000000000n, 200000000000n, 300000000000n], [1n, 2n, 3n]);
assert.ok(wVec instanceof BigInt64Array);
assert.deepEqual(Array.from(wVec).map(String), {json.dumps([str(v) for v in expected_vadd])});
assert.equal(wide.hiPrec(1.0, 1e-12), {json.dumps(expected_hiprec)});

const fir = await initFir({json.dumps(str((fir_dir / "fir.wasm").resolve()))});
const firOut = fir.run(Float32Array.from({{ length: 256 }}, (_, i) => i * 0.5));
const nativeFir = {json.dumps(expected_fir_ramp)};
assert.equal(firOut.length, nativeFir.length);
for (let i = 0; i < nativeFir.length; i++) {{
  assert.ok(Math.abs(firOut[i] - nativeFir[i]) < 1e-4, `fir mismatch at ${{i}}: ${{firOut[i]}} vs ${{nativeFir[i]}}`);
}}
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier1
def test_f13_t1_help_documents_compile_wasm_and_all_flags(run_kg):
    kg_help = run_kg(["--help"], check=True)
    assert "kg compile wasm" in kg_help.stdout

    wasm_help = run_kg(["compile", "wasm", "--help"], check=True)
    out = wasm_help.stdout
    assert "kg compile wasm" in out
    for flag in ("-o", "--output", "--int64", "--float64", "--prefix", "--emit-only"):
        assert flag in out, f"missing flag {flag!r} in `kg compile wasm --help`"


@pytest.mark.tier1
@pytest.mark.toolchain
def test_f13_t1_multifile_prefix_and_kgpy_delegation(
    kg_bin: Path, node_bin: str, run_kg, run_kgpy, tmp_path: Path
):
    a_src = tmp_path / "alpha.kg"
    b_src = tmp_path / "beta.kg"
    a_src.write_text('dbl::{x*2}\n.entry("dbl"; "int -> int")\n', encoding="utf-8")
    b_src.write_text('sq::{x*x}\n.entry("sq"; "int -> int")\n', encoding="utf-8")

    # Multi-file compilation
    multi_dir = tmp_path / "multi_out"
    run_kg(["compile", "wasm", "-o", str(multi_dir), str(a_src), str(b_src)], check=True)
    for stem in ("alpha", "beta"):
        for ext in ("c", "h", "mjs", "wasm"):
            assert (multi_dir / f"{stem}.{ext}").is_file(), f"missing {stem}.{ext}"

    # --prefix naming
    pfx_dir = tmp_path / "pfx_out"
    run_kg(["compile", "wasm", "--prefix", "custom_mod", "-o", str(pfx_dir), str(a_src)], check=True)
    for ext in ("c", "h", "mjs", "wasm"):
        assert (pfx_dir / f"custom_mod.{ext}").is_file()

    # kgpy compile wasm delegation
    kgpy_dir = tmp_path / "kgpy_out"
    kgpy_proc = run_kgpy(
        ["compile", "wasm", "-o", str(kgpy_dir), str(b_src)],
        env={"KLONG_NATIVE": str(kg_bin)},
        check=True,
    )
    assert (kgpy_dir / "beta.wasm").is_file(), kgpy_proc.stdout + kgpy_proc.stderr
    assert (kgpy_dir / "beta.mjs").is_file()

    script = f"""
import assert from "node:assert/strict";
import {{ instantiate as initAlpha }} from {json.dumps((multi_dir / "alpha.mjs").resolve().as_uri())};
import {{ instantiate as initBeta }} from {json.dumps((multi_dir / "beta.mjs").resolve().as_uri())};
import {{ META as pfxMeta, instantiate as initPfx }} from {json.dumps((pfx_dir / "custom_mod.mjs").resolve().as_uri())};
import {{ instantiate as initKgpyBeta }} from {json.dumps((kgpy_dir / "beta.mjs").resolve().as_uri())};

const a = await initAlpha({json.dumps(str((multi_dir / "alpha.wasm").resolve()))});
const b = await initBeta({json.dumps(str((multi_dir / "beta.wasm").resolve()))});
assert.equal(a.dbl(21), 42);
assert.equal(b.sq(9), 81);

assert.equal(pfxMeta.prefix, "custom_mod");
const p = await initPfx({json.dumps(str((pfx_dir / "custom_mod.wasm").resolve()))});
assert.equal(typeof p.exports.custom_mod_wasm_dbl, "function");
assert.equal(p.dbl(15), 30);

const kb = await initKgpyBeta({json.dumps(str((kgpy_dir / "beta.wasm").resolve()))});
assert.equal(kb.sq(12), 144);
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier1
@pytest.mark.toolchain
def test_f13_t1_wasm_param_setter_and_stateful_init_reset_match_kg(
    repo_root: Path, node_bin: str, run_kg, tmp_path: Path
):
    gain_src = (
        '.param("gain"; "float"; 2.0)\n'
        'acc::0.0\n'
        'step::{acc::acc+(x*gain); acc}\n'
        '.entry("step"; "float -> float")\n'
    )
    gain_file = tmp_path / "gain_acc.kg"
    gain_file.write_text(gain_src, encoding="utf-8")
    gain_dir = tmp_path / "gain_out"
    run_kg(["compile", "wasm", "-o", str(gain_dir), str(gain_file)], check=True)

    mavg_src = (repo_root / "examples" / "embedded" / "mavg.kg").read_text(encoding="utf-8")
    mavg_dir = tmp_path / "mavg_out"
    run_kg(["compile", "wasm", "-o", str(mavg_dir), str(repo_root / "examples" / "embedded" / "mavg.kg")], check=True)
    native_mavg = _kg_eval_json(run_kg, mavg_src, "step'[4.0 8.0 12.0 16.0 20.0]")

    script = f"""
import assert from "node:assert/strict";
import {{ loadWasm, instantiate as initGain }} from {json.dumps((gain_dir / "gain_acc.mjs").resolve().as_uri())};
import {{ instantiate as initMavg }} from {json.dumps((mavg_dir / "mavg.mjs").resolve().as_uri())};

// Low-level loadWasm export contract
const raw = await loadWasm({json.dumps(str((gain_dir / "gain_acc.wasm").resolve()))});
raw.gain_acc_wasm_init();
assert.equal(raw.gain_acc_wasm_step(3.0), 6.0);

// High-level instantiate with .param setter and init() reset
const g = await initGain({json.dumps(str((gain_dir / "gain_acc.wasm").resolve()))});
assert.equal(g.step(3.0), 6.0);
g.set_gain(5.0);
assert.equal(g.step(2.0), 16.0);
g.init();
assert.equal(g.step(3.0), 6.0);

const mavg = await initMavg({json.dumps(str((mavg_dir / "mavg.wasm").resolve()))});
const seq = [4.0, 8.0, 12.0, 16.0, 20.0].map((v) => mavg.step(v));
assert.deepEqual(seq, {json.dumps(native_mavg)});
mavg.init();
assert.equal(mavg.step(4.0), 1.0);
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier2
@pytest.mark.toolchain
def test_f13_t2_freestanding_math_pow_compiles_nostdlib_and_executes(node_bin: str, run_kg, tmp_path: Path):
    src = (
        'fpow::{x^y}\n'
        '.entry("fpow"; "float float -> float")\n'
    )
    kg_file = tmp_path / "pow_mod.kg"
    kg_file.write_text(src, encoding="utf-8")

    out32 = tmp_path / "pow32"
    out64 = tmp_path / "pow64"
    run_kg(["compile", "wasm", "-o", str(out32), str(kg_file)], check=True)
    run_kg(["compile", "wasm", "--float64", "-o", str(out64), str(kg_file)], check=True)

    h32 = (out32 / "pow_mod.h").read_text(encoding="utf-8")
    c32 = (out32 / "pow_mod.c").read_text(encoding="utf-8")
    assert "#define KG_NEED_MATH 1" in h32
    assert "kg_pow" in c32

    cases = [(2.5, 3.0), (4.0, 0.5), (9.0, -0.5), (1.0, 7.25)]
    native_vals = [_kg_eval_json(run_kg, src, f"fpow({x};{y})") for x, y in cases]

    script = f"""
import assert from "node:assert/strict";
import {{ instantiate as init32 }} from {json.dumps((out32 / "pow_mod.mjs").resolve().as_uri())};
import {{ instantiate as init64 }} from {json.dumps((out64 / "pow_mod.mjs").resolve().as_uri())};

const m32 = await init32({json.dumps(str((out32 / "pow_mod.wasm").resolve()))});
const m64 = await init64({json.dumps(str((out64 / "pow_mod.wasm").resolve()))});
const cases = {json.dumps(cases)};
const expected = {json.dumps(native_vals)};
for (let i = 0; i < cases.length; i++) {{
  const [x, y] = cases[i];
  const r32 = m32.fpow(x, y);
  const r64 = m64.fpow(x, y);
  assert.ok(Math.abs(r32 - expected[i]) < 1e-5, `f32 pow(${{x}}, ${{y}})=${{r32}} vs ${{expected[i]}}`);
  assert.ok(Math.abs(r64 - expected[i]) < 1e-12, `f64 pow(${{x}}, ${{y}})=${{r64}} vs ${{expected[i]}}`);
}}
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier2
@pytest.mark.toolchain
def test_f13_t2_extern_imports_bind_and_missing_imports_fail_instantiation(
    repo_root: Path, node_bin: str, run_kg, tmp_path: Path
):
    pid_src = repo_root / "examples" / "embedded" / "pid.kg"
    pid_dir = tmp_path / "pid_out"
    run_kg(["compile", "wasm", "-o", str(pid_dir), str(pid_src)], check=True)

    pid_h = (pid_dir / "pid.h").read_text(encoding="utf-8")
    assert 'KG_IMPORT("env", "read_adc")' in pid_h
    assert 'KG_IMPORT("env", "write_pwm")' in pid_h

    # Verify against native kg with board module stub in a self-contained script
    pid_body = pid_src.read_text(encoding="utf-8")
    native_stub = 'board:::{;"adc";{0.3};"pwm";{0}}\n'
    # Run native pid logic by replacing `.l("board")` with mock board module dict
    native_program = pid_body.replace('.l("board")', native_stub)
    native_pid = _kg_eval_json(run_kg, native_program, "step'[0.31 0.31 0.5]")

    script = f"""
import assert from "node:assert/strict";
import {{ META, instantiate }} from {json.dumps((pid_dir / "pid.mjs").resolve().as_uri())};

assert.deepEqual(META.externs, ["read_adc", "write_pwm"]);

// Missing imports must fail instantiation cleanly
await assert.rejects(
  () => instantiate({json.dumps(str((pid_dir / "pid.wasm").resolve()))}),
  (err) => err instanceof WebAssembly.LinkError || err instanceof TypeError
);
await assert.rejects(
  () => instantiate({json.dumps(str((pid_dir / "pid.wasm").resolve()))}, {{ env: {{ read_adc: () => 0.3 }} }}),
  (err) => err instanceof WebAssembly.LinkError || err instanceof TypeError
);

// Bound host JS env imports execute accurately
const calls = [];
const pid = await instantiate({json.dumps(str((pid_dir / "pid.wasm").resolve()))}, {{
  env: {{
    read_adc: (ch) => {{ assert.equal(ch, 0); return 0.3; }},
    write_pwm: (ch, duty) => {{ calls.push([ch, duty]); return 0; }},
  }},
}});
const actual = [0.31, 0.31, 0.5].map((sp) => pid.step(sp));
const expected = {json.dumps(native_pid)};
for (let i = 0; i < expected.length; i++) {{
  assert.ok(Math.abs(actual[i] - expected[i]) < 1e-5, `pid[${{i}}]=${{actual[i]}} vs ${{expected[i]}}`);
  assert.equal(calls[i][0], 0);
  assert.ok(Math.abs(calls[i][1] - expected[i]) < 1e-5);
}}
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier2
def test_f13_t2_static_profile_violations_rejected_with_no_artifacts(run_kg, tmp_path: Path):
    # Case 1: heterogeneous / string-containing list in static function
    bad_str = tmp_path / "bad_str.kg"
    bad_str.write_text('f::{[1 "a"]}\n.entry("f"; "-> int[2]")\n', encoding="utf-8")
    out_str = tmp_path / "out_bad_str"
    proc_str = run_kg(["compile", "wasm", "-o", str(out_str), str(bad_str)])
    assert proc_str.returncode == 1
    assert "static error:" in proc_str.stderr
    assert not (out_str / "bad_str.wasm").exists()
    assert not (out_str / "bad_str.mjs").exists()
    assert not (out_str / "bad_str.c").exists()

    # Case 2: dynamic/unbounded construct (`.table` not allowed in static profile)
    bad_dyn = tmp_path / "bad_dyn.kg"
    bad_dyn.write_text('f::{.table(:{["x" [1 2]]})}\n.entry("f"; "int -> int")\n', encoding="utf-8")
    out_dyn = tmp_path / "out_bad_dyn"
    proc_dyn = run_kg(["compile", "wasm", "-o", str(out_dyn), str(bad_dyn)])
    assert proc_dyn.returncode == 1
    assert "static error:" in proc_dyn.stderr
    assert not (out_dyn / "bad_dyn.wasm").exists()
    assert not (out_dyn / "bad_dyn.mjs").exists()


@pytest.mark.tier2
def test_f13_t2_cli_errors_missing_file_empty_args_and_invalid_klong_wasm_cc(run_kg, tmp_path: Path):
    # Empty args -> exit 2
    empty_proc = run_kg(["compile", "wasm"])
    assert empty_proc.returncode == 2
    assert "FILE" in empty_proc.stderr

    # Missing input file -> exit 2
    missing_path = tmp_path / "does_not_exist.kg"
    miss_proc = run_kg(["compile", "wasm", "-o", str(tmp_path / "m_out"), str(missing_path)])
    assert miss_proc.returncode == 2
    assert "cannot read" in miss_proc.stderr

    # Valid program for prefix & KLONG_WASM_CC tests
    valid = tmp_path / "valid.kg"
    valid.write_text('id::{x}\n.entry("id"; "int -> int")\n', encoding="utf-8")
    valid2 = tmp_path / "valid2.kg"
    valid2.write_text('id2::{x+1}\n.entry("id2"; "int -> int")\n', encoding="utf-8")

    # --prefix with multiple files -> exit 2
    multi_pfx = run_kg(["compile", "wasm", "--prefix", "dup", "-o", str(tmp_path / "mp_out"), str(valid), str(valid2)])
    assert multi_pfx.returncode == 2
    assert "--prefix" in multi_pfx.stderr

    # Reserved/invalid --prefix -> exit 1
    bad_pfx = run_kg(["compile", "wasm", "--emit-only", "--prefix", "kg_reserved", "-o", str(tmp_path / "bp_out"), str(valid)])
    assert bad_pfx.returncode == 1
    assert "kg_reserved" in bad_pfx.stderr

    # Non-wasm32 KLONG_WASM_CC -> exit 1 naming KLONG_WASM_CC
    non_wasm_cc = run_kg(
        ["compile", "wasm", "-o", str(tmp_path / "cc_nonwasm"), str(valid)],
        env={"KLONG_WASM_CC": "/usr/bin/true"},
    )
    assert non_wasm_cc.returncode == 1
    assert "KLONG_WASM_CC" in non_wasm_cc.stderr
    assert "wasm32" in non_wasm_cc.stderr
    assert not (tmp_path / "cc_nonwasm" / "valid.wasm").exists()

    # Missing/non-existent KLONG_WASM_CC -> exit 1 naming KLONG_WASM_CC
    missing_cc = tmp_path / "nonexistent_clang"
    miss_cc = run_kg(
        ["compile", "wasm", "-o", str(tmp_path / "cc_missing"), str(valid)],
        env={"KLONG_WASM_CC": str(missing_cc)},
    )
    assert miss_cc.returncode == 1
    assert "KLONG_WASM_CC" in miss_cc.stderr
    assert "wasm32" in miss_cc.stderr
    assert not (tmp_path / "cc_missing" / "valid.wasm").exists()


@pytest.mark.tier2
@pytest.mark.toolchain
def test_f13_t2_wasm_traps_div0_oob_negative_index_and_ieee_float_div0(node_bin: str, run_kg, tmp_path: Path):
    src = (
        'buf::[10 20 30 40]\n'
        'get::{buf@x}\n'
        'idiv::{x:%y}\n'
        'fdiv::{x%y}\n'
        'vsum::{+/x}\n'
        '.entry("get"; "int -> int")\n'
        '.entry("idiv"; "int int -> int")\n'
        '.entry("fdiv"; "float float -> float")\n'
        '.entry("vsum"; "int[4] -> int")\n'
    )
    kg_file = tmp_path / "traps.kg"
    kg_file.write_text(src, encoding="utf-8")
    out_dir = tmp_path / "traps_out"
    run_kg(["compile", "wasm", "-o", str(out_dir), str(kg_file)], check=True)

    neg_val = _kg_eval_json(run_kg, src, "get(-1)")

    script = f"""
import assert from "node:assert/strict";
import {{ instantiate }} from {json.dumps((out_dir / "traps.mjs").resolve().as_uri())};

const m = await instantiate({json.dumps(str((out_dir / "traps.wasm").resolve()))});

// Valid negative indexing matches kg
assert.equal(m.get(-1), {json.dumps(neg_val)});
assert.equal(m.get(0), 10);

// Out-of-bounds traps cleanly (KG_TRAP_BOUNDS -> unreachable -> WebAssembly.RuntimeError)
assert.throws(() => m.get(4), WebAssembly.RuntimeError);
assert.throws(() => m.get(99), WebAssembly.RuntimeError);
assert.throws(() => m.get(-5), WebAssembly.RuntimeError);

// Integer div-by-zero traps cleanly (KG_TRAP_DIV0 -> WebAssembly.RuntimeError)
assert.equal(m.idiv(20, 4), 5);
assert.throws(() => m.idiv(10, 0), WebAssembly.RuntimeError);

// Float IEEE div-by-zero returns Infinity (does not trap)
assert.equal(m.fdiv(1.0, 0.0), Infinity);

// Wrapper validates arity and array length cleanly
assert.throws(() => m.idiv(10), /expected 2 arguments/);
assert.throws(() => m.vsum([1, 2]), /expected length 4/);
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier2
@pytest.mark.toolchain
def test_f13_t2_repeated_array_calls_reset_linear_memory_without_leak(
    repo_root: Path, node_bin: str, run_kg, tmp_path: Path
):
    out_dir = tmp_path / "fir_mem"
    run_kg(
        ["compile", "wasm", "-o", str(out_dir), str(repo_root / "examples" / "embedded" / "fir.kg")],
        check=True,
    )

    script = f"""
import assert from "node:assert/strict";
import {{ instantiate }} from {json.dumps((out_dir / "fir.mjs").resolve().as_uri())};

const fir = await instantiate({json.dumps(str((out_dir / "fir.wasm").resolve()))});
const ones = new Float32Array(256).fill(1.0);
const warm = fir.run(ones);
assert.equal(warm.length, 241);
const bytesAfterWarm = fir.memory.buffer.byteLength;

for (let i = 0; i < 500; i++) {{
  const out = fir.run(ones);
  assert.equal(out.length, 241);
  if (i === 499) {{
    assert.ok(Math.abs(out[0] - 1.0) < 1e-5);
    assert.ok(Math.abs(out[240] - 1.0) < 1e-5);
  }}
}}
const bytesAfterLoop = fir.memory.buffer.byteLength;
assert.equal(
  bytesAfterLoop,
  bytesAfterWarm,
  `linear memory grew from ${{bytesAfterWarm}} to ${{bytesAfterLoop}} across 500 array calls`
);
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


# ===========================================================================
# F14: Interactive `klongpy.org` Browser WASM Playground
# ===========================================================================


@pytest.mark.tier1
def test_f14_t1_mkdocs_build_strict_succeeds_and_builds_playground(mkdocs_build_strict, tmp_path: Path):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, (
        f"mkdocs build --strict failed (exit {proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert (site_dir / "playground" / "index.html").is_file()


@pytest.mark.tier1
def test_f14_t1_built_site_playground_assets_zero_404_and_zero_external_cdn(
    repo_root: Path, mkdocs_build_strict, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    pg_html_path = site_dir / "playground" / "index.html"
    assert pg_html_path.is_file()

    pg_assets = site_dir / "assets" / "playground"
    required_assets = [
        pg_assets / "klong_wasm.wasm",
        pg_assets / "playground_core.mjs",
        pg_assets / "playground.js",
        pg_assets / "playground.css",
        pg_assets / "static" / "klong_rt.h",
    ]
    for stem in ("mavg", "fir", "pid"):
        for ext in ("c", "h", "mjs", "wasm"):
            required_assets.append(pg_assets / "static" / f"{stem}.{ext}")

    for asset in required_assets:
        assert asset.is_file(), f"missing built playground asset: {asset}"
        assert asset.stat().st_size > 0, f"empty built playground asset: {asset}"

    # Verify every relative href/src in built playground HTML resolves to a real file in site/
    html_text = pg_html_path.read_text(encoding="utf-8")
    parser = _AssetLinkExtractor()
    parser.feed(html_text)
    relative_checked = 0
    for attr, ref in parser.refs:
        target = _resolve_site_ref(site_dir, pg_html_path, ref)
        if target is None:
            continue
        relative_checked += 1
        exists = target.is_file() or (target.is_dir() and (target / "index.html").is_file())
        assert exists, f"broken relative {attr}={ref!r} in playground/index.html -> {target}"
    assert relative_checked > 0

    # Zero external CDN URLs in playground sources and built assets
    for path in (
        repo_root / "docs" / "playground.md",
        pg_assets / "playground.js",
        pg_assets / "playground_core.mjs",
        pg_assets / "playground.css",
    ):
        content = path.read_text(encoding="utf-8")
        assert not re.search(r"https?://", content), f"unexpected external URL in {path}"


@pytest.mark.tier1
def test_f14_t1_playground_html_js_ui_controls_and_presets(
    mkdocs_build_strict, node_bin: str, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    html_text = (site_dir / "playground" / "index.html").read_text(encoding="utf-8")
    assert 'id="klong-playground"' in html_text
    assert re.search(r'<script[^>]*src="[^"]*assets/playground/playground\.js"[^>]*type="module"', html_text)
    assert re.search(r'<link[^>]*href="[^"]*assets/playground/playground\.css"', html_text)

    pg_js = (site_dir / "assets" / "playground" / "playground.js").read_text(encoding="utf-8")
    for ui_marker in (
        'getElementById("klong-playground")',
        "textarea",
        "Example preset",
        "Run (Ctrl/Cmd+Enter)",
        "Reset Session",
        "Static Profile (kg compile wasm)",
        'role: "log"',
    ):
        assert ui_marker in pg_js, f"missing UI marker {ui_marker!r} in playground.js"

    core_uri = (site_dir / "assets" / "playground" / "playground_core.mjs").resolve().as_uri()
    script = f"""
import assert from "node:assert/strict";
import {{ PRESETS, STATIC_DEMOS }} from {json.dumps(core_uri)};

assert.ok(Array.isArray(PRESETS) && PRESETS.length >= 5);
for (const p of PRESETS) {{
  assert.ok(p.id && p.label && p.code && p.description);
}}
assert.deepEqual(Object.keys(STATIC_DEMOS).sort(), ["fir", "mavg", "pid"]);
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier1
def test_f14_t1_playground_js_dom_controller_and_events(
    mkdocs_build_strict, node_bin: str, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    pg_js_uri = (site_dir / "assets" / "playground" / "playground.js").resolve().as_uri()

    dom_script = f"""
import assert from "node:assert/strict";

class MiniClassList {{
  constructor(owner) {{
    this.owner = owner;
  }}
  _tokens() {{
    return this.owner._className.split(/\\s+/).filter(Boolean);
  }}
  add(...names) {{
    const set = new Set(this._tokens());
    for (const n of names) {{
      if (n) set.add(n);
    }}
    this.owner._className = Array.from(set).join(" ");
  }}
  remove(...names) {{
    const drop = new Set(names);
    this.owner._className = this._tokens().filter((t) => !drop.has(t)).join(" ");
  }}
  contains(name) {{
    return this._tokens().includes(name);
  }}
}}

class MiniNode {{
  constructor(tag) {{
    this.tagName = String(tag).toLowerCase();
    this._className = "";
    this.classList = new MiniClassList(this);
    this.attributes = {{}};
    this.children = [];
    this.listeners = new Map();
    this.textContent = "";
    this.value = "";
    this.disabled = false;
    this.scrollTop = 0;
    this.scrollHeight = 120;
  }}
  get className() {{
    return this._className;
  }}
  set className(val) {{
    this._className = String(val ?? "");
  }}
  set innerHTML(val) {{
    if (val === "") this.children = [];
  }}
  get innerHTML() {{
    return "";
  }}
  setAttribute(k, v) {{
    this.attributes[k] = String(v);
    if (k === "value") this.value = String(v);
    if (k === "disabled") this.disabled = Boolean(v);
  }}
  appendChild(child) {{
    this.children.push(child);
    if (this.tagName === "select" && child.tagName === "option" && this.value === "") {{
      this.value = child.value;
    }}
    return child;
  }}
  addEventListener(type, fn) {{
    const list = this.listeners.get(type) || [];
    list.push(fn);
    this.listeners.set(type, list);
  }}
  async dispatch(type, extra = {{}}) {{
    const ev = {{ type, target: this, preventDefault() {{}}, ...extra }};
    for (const fn of this.listeners.get(type) || []) {{
      await fn(ev);
    }}
  }}
}}

function findAll(node, pred, acc = []) {{
  if (pred(node)) acc.push(node);
  for (const c of node.children || []) {{
    findAll(c, pred, acc);
  }}
  return acc;
}}

function findOne(node, pred, label) {{
  const hits = findAll(node, pred);
  assert.equal(hits.length, 1, `expected 1 node for ${{label}}, found ${{hits.length}}`);
  return hits[0];
}}

const root = new MiniNode("div");
root.attributes.id = "klong-playground";

globalThis.document = {{
  getElementById(id) {{
    return id === "klong-playground" ? root : null;
  }},
  createElement(tag) {{
    return new MiniNode(tag);
  }},
  createTextNode(text) {{
    const n = new MiniNode("#text");
    n.textContent = String(text);
    return n;
  }},
}};

async function pollUntil(pred, desc, maxSteps = 240) {{
  for (let i = 0; i < maxSteps; i++) {{
    if (pred()) return;
    await new Promise((r) => setTimeout(r, 25));
  }}
  assert.fail(`timed out waiting for: ${{desc}}`);
}}

await import({json.dumps(pg_js_uri)});

const statusPill = findOne(root, (n) => n.classList.contains("kg-pg-status"), "statusPill");
const memBadge = findOne(root, (n) => n.classList.contains("kg-pg-mem"), "memBadge");
const tabReplBtn = findOne(root, (n) => n.tagName === "button" && n.textContent.includes("Interactive Klong"), "tabReplBtn");
const tabStaticBtn = findOne(root, (n) => n.tagName === "button" && n.textContent.includes("Static Profile"), "tabStaticBtn");
const presetSelect = findOne(root, (n) => n.attributes["aria-label"] === "Example preset", "presetSelect");
const editor = findOne(root, (n) => n.attributes["aria-label"] === "Klong source code", "editor");
const runBtn = findOne(root, (n) => n.tagName === "button" && n.textContent.startsWith("Run ("), "runBtn");
const resetBtn = findOne(root, (n) => n.tagName === "button" && n.textContent === "Reset Session", "resetBtn");
const clearBtn = findOne(root, (n) => n.tagName === "button" && n.textContent === "Clear Console", "clearBtn");
const consoleEl = findOne(root, (n) => n.classList.contains("kg-pg-console"), "consoleEl");
const panels = findAll(root, (n) => n.classList.contains("kg-pg-panel"));
assert.equal(panels.length, 2);
const [replPanel, staticPanel] = panels;
const staticSelect = findOne(root, (n) => n.attributes["aria-label"] === "Static module example", "staticSelect");
const runStaticBtn = findOne(root, (n) => n.tagName === "button" && n.textContent === "Run Compiled .wasm", "runStaticBtn");
const staticOutput = findOne(root, (n) => n.classList.contains("kg-pg-static-out"), "staticOutput");
const staticCodes = findAll(root, (n) => n.classList.contains("kg-pg-code"));
assert.equal(staticCodes.length, 2);
const [staticCodeC, staticCodeH] = staticCodes;

// 1) Wait for WASM startup and auto-eval of initial `basics` preset
await pollUntil(() => runBtn.disabled === false, "WASM Ready");
assert.equal(statusPill.textContent, "WASM Ready (offline)");
assert.equal(resetBtn.disabled, false);
assert.equal(consoleEl.children.length, 1);
assert.ok(
  consoleEl.children[0].children.some((c) => c.textContent === "[[1 2 3 4 5] 15 [1 4 9 16 25]]"),
  "startup auto-eval did not render basics result"
);
assert.match(memBadge.textContent, /^Heap:\\s+\\d/);

// 2) Preset change to fibonacci + Cmd+Enter evaluates 6765
presetSelect.value = "fibonacci";
await presetSelect.dispatch("change");
assert.ok(editor.value.includes("fib(20)"));
await editor.dispatch("keydown", {{ metaKey: true, key: "Enter" }});
assert.equal(consoleEl.children.length, 2);
assert.ok(
  consoleEl.children[1].children.some((c) => c.textContent === "6765"),
  "fibonacci Cmd+Enter did not evaluate to 6765"
);

// 3) Run button renders error diagnostic cleanly on invalid expression
editor.value = '1+"a"';
await runBtn.dispatch("click");
assert.equal(consoleEl.children.length, 3);
assert.ok(consoleEl.children[2].classList.contains("kg-pg-entry--err"));
assert.ok(
  consoleEl.children[2].children.some((c) => /type error/.test(c.textContent)),
  "invalid expression did not render type error"
);

// 4) Reset Session and Clear Console buttons
await resetBtn.dispatch("click");
assert.equal(consoleEl.children.length, 4);
assert.ok(consoleEl.children[3].children.some((c) => c.textContent.includes("Session reset")));
await clearBtn.dispatch("click");
assert.equal(consoleEl.children.length, 0);

// 5) Tab toggle + Static Profile .c/.h loading + real static .wasm execution (mavg & pid)
await tabStaticBtn.dispatch("click");
assert.equal(replPanel.classList.contains("kg-pg-hidden"), true);
assert.equal(staticPanel.classList.contains("kg-pg-hidden"), false);

await pollUntil(
  () => !staticCodeC.textContent.startsWith("Loading ") && !staticCodeH.textContent.startsWith("Loading "),
  "mavg static C/H load"
);
assert.ok(staticCodeC.textContent.includes("KG_WASM_EXPORTS"));
assert.ok(staticCodeH.textContent.includes("mavg_step"));

await runStaticBtn.dispatch("click");
assert.ok(staticOutput.textContent.includes("Outputs: [1, 3, 6, 10, 14]"), staticOutput.textContent);

staticSelect.value = "pid";
await staticSelect.dispatch("change");
await pollUntil(() => staticCodeH.textContent.includes("pid_step"), "pid static header load");
await runStaticBtn.dispatch("click");
assert.ok(staticOutput.textContent.includes("PWM calls:"), staticOutput.textContent);
assert.ok(staticOutput.textContent.includes("Outputs:"), staticOutput.textContent);

await tabReplBtn.dispatch("click");
assert.equal(replPanel.classList.contains("kg-pg-hidden"), false);
assert.equal(staticPanel.classList.contains("kg-pg-hidden"), true);

console.log("DOM_OK");
"""
    stdout = _run_node_module(node_bin, dom_script, cwd=tmp_path)
    assert stdout.strip() == "DOM_OK"

    # 6) Safe no-op when #klong-playground is absent from document
    noop_script = f"""
import assert from "node:assert/strict";

let createElementCalls = 0;
globalThis.document = {{
  getElementById() {{
    return null;
  }},
  createElement() {{
    createElementCalls += 1;
    throw new Error("should not create elements when #klong-playground is missing");
  }},
}};

await import({json.dumps(pg_js_uri)});
assert.equal(createElementCalls, 0);
console.log("NOOP_OK");
"""
    noop_stdout = _run_node_module(node_bin, noop_script, cwd=tmp_path)
    assert noop_stdout.strip() == "NOOP_OK"


@pytest.mark.tier1
def test_f14_t1_node_executes_site_playground_wasm_expressions_and_all_presets(
    mkdocs_build_strict, node_bin: str, run_kg, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    core_uri = (site_dir / "assets" / "playground" / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((site_dir / "assets" / "playground" / "klong_wasm.wasm").resolve())

    quant_checks = [
        ("mavg", ".mavg(2; [1 2 3])"),
        ("msum_and_overflow", "[;(.msum(2; [1 2 3]));(.msum(2; [9223372036854775807 1]))]"),
        ("mstd", ".mstd(2; [2 4 6])"),
        ("tget_index", 'kt::.table(:{["k" [1 2]] ["v" [10 20]]}); .index(kt;["k"]); .tget(kt;2)'),
        (
            "wj",
            'wl::.table(:{["sym" ["A" "A"]] ["ts" [10 30]]}); '
            'wr::.table(:{["sym" ["A" "A" "A"]] ["ts" [5 15 35]] ["p" [10 20 30]]}); '
            '(.wj(wl; wr; ["sym" "ts"]; [-6 6]; [;["s" :sum "p"]]))@"s"',
        ),
        ("nowns_cmp", ".nowns()>1700000000000000000"),
        ("exactround", "[;(.exactround(2675; 10; :even));(.exactround(-2675; 10; :even))]"),
        (
            "foldNotional",
            "step(total;row)::{.exactadd(total;.exactmul(row@0;row@1))}; "
            "foldNotional(rows)::{0 step/rows}; "
            "[;(foldNotional([[100 3] [250 4] [-50 2]]));"
            "(foldNotional([[9223372036854775807 2] [9223372036854775807 -2] [7 3]]))]",
        ),
    ]

    script = f"""
import assert from "node:assert/strict";
import {{ PRESETS, createKlongSession }} from {json.dumps(core_uri)};

const session = await createKlongSession({json.dumps(wasm_path)});

// Arithmetic
let r = session.eval("1+2*3");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "7");

// Vector operations & function definitions
r = session.eval("a::1+!5; a*a");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[1 4 9 16 25]");

r = session.eval("f::{{(x*2)+1}}; f(10)");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "21");

// .p stdout capture
r = session.eval('.p("playground-ok"); 42');
assert.equal(r.ok, true, r.error);
assert.equal(r.stdout, "playground-ok\\n");
assert.equal(r.result, "42");

// Stdlib .l("nstat")
r = session.eval('.l("nstat"); nstat.mu([10 20 30 40])');
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "25.0");

// .table + .aj
r = session.eval(
  't::.table(:{{["sym" ["AAPL" "AAPL"]] ["ts" [100 120]]}});' +
  'q::.table(:{{["sym" ["AAPL"]] ["ts" [110]] ["bid" [155]]}});' +
  '(.aj(t; q; ["sym" "ts"]))@"bid"'
);
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[:undefined 155]");

// .exactdot & .exactsum
r = session.eval("[;.exactdot([100 200]; [3 4]);.exactsum([10 20 30])]");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[1100 60]");

// .nowns() raw nanosecond clock value
r = session.eval(".nowns()");
assert.equal(r.ok, true, r.error);
assert.ok(BigInt(r.result) > 1700000000000000000n, `unexpected .nowns()=${{r.result}}`);

// M2/M4 quant & verification primitives for parity comparison with native kg
const quantChecks = {json.dumps(quant_checks)};
const quantResults = [];
for (const [id, code] of quantChecks) {{
  session.reset();
  const qr = session.eval(code);
  quantResults.push({{ id, code, ok: qr.ok, result: qr.result, error: qr.error }});
}}
console.log("QUANT_JSON:" + JSON.stringify(quantResults));

// Evaluate every preset cleanly and emit results for semantic oracle verification
const presetResults = [];
for (const preset of PRESETS) {{
  session.reset();
  const pr = session.eval(preset.code);
  presetResults.push({{
    id: preset.id,
    code: preset.code,
    ok: pr.ok,
    result: pr.result,
    error: pr.error,
  }});
}}
console.log("PRESETS_JSON:" + JSON.stringify(presetResults));
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    quant_line = next(
        (line[len("QUANT_JSON:"):] for line in stdout.splitlines() if line.startswith("QUANT_JSON:")),
        None,
    )
    assert quant_line is not None, f"missing QUANT_JSON output:\n{stdout}"
    for entry in json.loads(quant_line):
        assert entry["ok"], f"WASM quant check {entry['id']} failed: {entry['error']}"
        kg_proc = run_kg(entry["code"])
        assert kg_proc.returncode == 0, f"native kg quant check {entry['id']} failed: {kg_proc.stderr}"
        assert entry["result"] == kg_proc.stdout.strip(), (
            f"quant check {entry['id']} WASM result {entry['result']!r} != native kg {kg_proc.stdout.strip()!r}"
        )
    kg_nowns = int(run_kg(".nowns()", check=True).stdout.strip())
    assert kg_nowns > 1_700_000_000_000_000_000

    preset_line = next(
        (line[len("PRESETS_JSON:"):] for line in stdout.splitlines() if line.startswith("PRESETS_JSON:")),
        None,
    )
    assert preset_line is not None, f"missing PRESETS_JSON output:\n{stdout}"
    preset_results = {entry["id"]: entry for entry in json.loads(preset_line)}

    expected_ids = {"basics", "fibonacci", "nstat", "tables_aj", "exact_quant", "mavg", "math_mem"}
    assert expected_ids.issubset(preset_results.keys()), (
        f"missing expected presets: {sorted(expected_ids - set(preset_results.keys()))}"
    )

    failures: list[str] = []
    for pid, pr in preset_results.items():
        if not pr["ok"]:
            failures.append(f"preset {pid} failed in WASM: {pr['error']}")
            continue
        result = pr["result"]
        code = pr["code"]

        if pid in ("basics", "fibonacci", "tables_aj", "mavg"):
            kg_proc = run_kg(code)
            if kg_proc.returncode != 0:
                failures.append(f"preset {pid} failed in native kg: {kg_proc.stderr.strip()}")
                continue
            kg_out = kg_proc.stdout.strip()
            if result != kg_out:
                failures.append(f"preset {pid} WASM result {result!r} != native kg {kg_out!r}")
        elif pid == "nstat":
            expected_nstat = "[14.014285714285716 1.397375222176763 14.0]"
            if result.startswith("[:nstat") or ":" in result:
                failures.append(
                    f"preset nstat returned unevaluated symbol tokens {result!r} instead of {expected_nstat!r}"
                )
            elif result != expected_nstat:
                failures.append(f"preset nstat WASM result {result!r} != expected {expected_nstat!r}")
            kg_proc = run_kg(code)
            if kg_proc.returncode != 0:
                failures.append(f"preset nstat failed in native kg: {kg_proc.stderr.strip()}")
            elif result != kg_proc.stdout.strip():
                failures.append(
                    f"preset nstat WASM result {result!r} != native kg {kg_proc.stdout.strip()!r}"
                )
        elif pid == "exact_quant":
            expected_exact = "[30024750 268 -268]"
            if result.startswith("[:.exactdot") or ":" in result:
                failures.append(
                    f"preset exact_quant returned unevaluated symbol tokens {result!r} instead of {expected_exact!r}"
                )
            elif result != expected_exact:
                failures.append(f"preset exact_quant WASM result {result!r} != expected {expected_exact!r}")
            kg_proc = run_kg(code)
            if kg_proc.returncode != 0:
                failures.append(f"preset exact_quant failed in native kg: {kg_proc.stderr.strip()}")
            elif result != kg_proc.stdout.strip():
                failures.append(
                    f"preset exact_quant WASM result {result!r} != native kg {kg_proc.stdout.strip()!r}"
                )
        elif pid == "math_mem":
            match = re.fullmatch(r"\[([^\s\]]+) \[(\d+) (\d+) (\d+)\]\]", result)
            if not match:
                failures.append(f"preset math_mem unexpected format: {result!r}")
                continue
            sin_str, used_s, peak_s, limit_s = match.groups()
            kg_sin = run_kg('.l("math"); sin(0.5)', check=True).stdout.strip()
            if sin_str != kg_sin:
                failures.append(f"preset math_mem sin(0.5)={sin_str!r} != native kg {kg_sin!r}")
            used, peak, limit = int(used_s), int(peak_s), int(limit_s)
            if not (used > 0 and peak >= used and limit == 67108864):
                failures.append(
                    f"preset math_mem invalid .mem() stats: used={used}, peak={peak}, limit={limit}"
                )
        else:
            kg_proc = run_kg(code)
            if kg_proc.returncode != 0:
                failures.append(f"preset {pid} failed in native kg: {kg_proc.stderr.strip()}")
            elif result != kg_proc.stdout.strip() or result.startswith("[:"):
                failures.append(f"preset {pid} WASM result {result!r} != native kg {kg_proc.stdout.strip()!r}")

    assert not failures, "Preset semantic oracle failures:\n- " + "\n- ".join(failures)


@pytest.mark.tier1
@pytest.mark.toolchain
def test_f14_t1_site_static_demos_execute_and_match_fresh_kg_compile_wasm(
    repo_root: Path, node_bin: str, run_kg, mkdocs_build_strict, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    # Compile examples/embedded/{mavg,fir,pid}.kg fresh with `kg compile wasm`
    fresh_dir = tmp_path / "fresh_static"
    for name in ("mavg", "fir", "pid"):
        src = repo_root / "examples" / "embedded" / f"{name}.kg"
        run_kg(["compile", "wasm", "-o", str(fresh_dir), str(src)], check=True)

    core_uri = (site_dir / "assets" / "playground" / "playground_core.mjs").resolve().as_uri()
    site_static_uri = (site_dir / "assets" / "playground" / "static").resolve().as_uri() + "/"
    fresh_static_uri = fresh_dir.resolve().as_uri() + "/"

    script = f"""
import assert from "node:assert/strict";
import {{ STATIC_DEMOS, runStaticDemo }} from {json.dumps(core_uri)};

for (const key of Object.keys(STATIC_DEMOS)) {{
  const siteOut = await runStaticDemo(key, {json.dumps(site_static_uri)});
  const freshOut = await runStaticDemo(key, {json.dumps(fresh_static_uri)});
  assert.ok(siteOut.cSource.length > 0 && siteOut.hSource.length > 0);
  assert.deepEqual(siteOut.meta, freshOut.meta);

  if (key === "mavg") {{
    assert.deepEqual(siteOut.outputs, [1, 3, 6, 10, 14]);
    assert.deepEqual(siteOut.outputs, freshOut.outputs);
  }} else if (key === "fir") {{
    assert.equal(siteOut.onesLen, 241);
    assert.ok(Math.abs(siteOut.onesFirst - 1.0) < 1e-5);
    assert.ok(Math.abs(siteOut.rampFirst - 3.75) < 1e-4);
    assert.ok(Math.abs(siteOut.rampLast - 123.75) < 1e-4);
    assert.equal(siteOut.onesLen, freshOut.onesLen);
    assert.ok(Math.abs(siteOut.rampFirst - freshOut.rampFirst) < 1e-6);
    assert.ok(Math.abs(siteOut.rampLast - freshOut.rampLast) < 1e-6);
  }} else if (key === "pid") {{
    assert.equal(siteOut.pwmWrites.length, 3);
    for (let i = 0; i < 3; i++) {{
      assert.ok(Math.abs(siteOut.outputs[i] - freshOut.outputs[i]) < 1e-6);
      assert.deepEqual(siteOut.pwmWrites[i], freshOut.pwmWrites[i]);
    }}
  }}
}}
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier1
def test_f14_t1_playground_memfs_setfile_and_session_reset(
    mkdocs_build_strict, node_bin: str, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    core_uri = (site_dir / "assets" / "playground" / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((site_dir / "assets" / "playground" / "klong_wasm.wasm").resolve())

    script = f"""
import assert from "node:assert/strict";
import {{ createKlongSession }} from {json.dumps(core_uri)};

const session = await createKlongSession({json.dumps(wasm_path)});
assert.equal(session.setFile("note.txt", "alpha\\nbeta"), true);
let r = session.eval('ch::.ic("note.txt"); .fc(ch); line::.rl(); .cc(ch); line');
assert.equal(r.ok, true, r.error);
assert.equal(r.result, '"alpha"');

assert.equal(session.eval("customVar::4242; customFn::{{x+1}}").ok, true);
assert.equal(session.eval("customVar").result, "4242");
assert.equal(session.eval("customFn(41)").result, "42");

session.reset();

// User variables and functions are cleared
const varAfter = session.eval("customVar");
assert.equal(varAfter.ok, true);
assert.equal(varAfter.result, ":customVar");

const fnAfter = session.eval("customFn(41)");
assert.equal(fnAfter.ok, false);
assert.match(fnAfter.error, /name error/);

// MemFs file is cleared by reset()
const fileAfter = session.eval('.ic("note.txt")');
assert.equal(fileAfter.ok, false);
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier2
def test_f14_t2_playground_syntax_and_runtime_errors_recover_without_poisoning(
    mkdocs_build_strict, node_bin: str, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    core_uri = (site_dir / "assets" / "playground" / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((site_dir / "assets" / "playground" / "klong_wasm.wasm").resolve())

    script = f"""
import assert from "node:assert/strict";
import {{ createKlongSession }} from {json.dumps(core_uri)};

const session = await createKlongSession({json.dumps(wasm_path)});
assert.equal(session.eval("keep::99").ok, true);

// Invalid syntax cases
for (const badSyntax of ["1/0", "(1+2"]) {{
  const r = session.eval(badSyntax);
  assert.equal(r.ok, false);
  assert.equal(r.exitCode, 1);
  assert.match(r.error, /syntax error/);
}}

// Type error
let r = session.eval('1+"a"');
assert.equal(r.ok, false);
assert.equal(r.exitCode, 1);
assert.match(r.error, /type error/);

// Undefined function
r = session.eval("unknownFn(1)");
assert.equal(r.ok, false);
assert.equal(r.exitCode, 1);
assert.match(r.error, /name error/);

// In Klong, 1%0 evaluates cleanly to :undefined
r = session.eval("1%0");
assert.equal(r.ok, true, r.error);
assert.equal(r.exitCode, 0);
assert.equal(r.result, ":undefined");

// Session state remains intact after errors
r = session.eval("keep+1");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "100");
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier2
def test_f14_t2_playground_empty_and_whitespace_inputs(
    mkdocs_build_strict, node_bin: str, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    core_uri = (site_dir / "assets" / "playground" / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((site_dir / "assets" / "playground" / "klong_wasm.wasm").resolve())

    script = f"""
import assert from "node:assert/strict";
import {{ createKlongSession }} from {json.dumps(core_uri)};

const session = await createKlongSession({json.dumps(wasm_path)});
for (const blank of ["", "   ", "\\n\\t  \\n"]) {{
  const r = session.eval(blank);
  assert.equal(r.ok, true);
  assert.equal(r.exitCode, 0);
  assert.equal(r.stdout, "");
  assert.equal(r.result, "");
  assert.equal(r.error, "");
}}

const after = session.eval("2+3");
assert.equal(after.ok, true);
assert.equal(after.result, "5");
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier2
def test_f14_t2_playground_formatting_edge_cases(
    mkdocs_build_strict, node_bin: str, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    core_uri = (site_dir / "assets" / "playground" / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((site_dir / "assets" / "playground" / "klong_wasm.wasm").resolve())

    script = f"""
import assert from "node:assert/strict";
import {{ createKlongSession }} from {json.dumps(core_uri)};

const session = await createKlongSession({json.dumps(wasm_path)});

let r = session.eval('""');
assert.equal(r.ok, true, r.error);
assert.equal(r.result, '""');

r = session.eval('"hi"');
assert.equal(r.ok, true, r.error);
assert.equal(r.result, '"hi"');

r = session.eval("1%2");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "0.5");

r = session.eval("[]");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[]");

r = session.eval('[1 [2 "abc"] :sym]');
assert.equal(r.ok, true, r.error);
assert.equal(r.result, '[1 [2 "abc"] :sym]');

r = session.eval(".exactsum([1000000000000 2000000000000])");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "3000000000000");

r = session.eval('.p("line1"); .p("line2"); 99');
assert.equal(r.ok, true, r.error);
assert.equal(r.stdout, "line1\\nline2\\n");
assert.equal(r.result, "99");
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier2
def test_f14_t2_mkdocs_strict_links_and_broken_playground_anchor_rejected(
    repo_root: Path, mkdocs_build_strict, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    # All pages referencing the playground resolve cleanly in built site/
    pg_index = (site_dir / "playground" / "index.html").resolve()
    for rel_html in ("index.html", "roadmap/index.html", "embedded/index.html"):
        html_path = site_dir / rel_html
        assert html_path.is_file(), f"missing {html_path}"
        parser = _AssetLinkExtractor()
        parser.feed(html_path.read_text(encoding="utf-8"))
        matched_playground = False
        for _, ref in parser.refs:
            target = _resolve_site_ref(site_dir, html_path, ref)
            if target is None:
                continue
            target_index = target / "index.html" if target.is_dir() else target
            if target_index.resolve() == pg_index:
                matched_playground = True
                assert target_index.is_file()
        assert matched_playground, f"{rel_html} did not link cleanly to playground/index.html"

    # Inject a broken anchor targeting an EXISTING page in docs/playground.md
    # so `validation.links.anchors: warn` is verified independently of missing-page resolution.
    work_dir = tmp_path / "broken_site_src"
    work_dir.mkdir()
    shutil.copy2(repo_root / "mkdocs.yml", work_dir / "mkdocs.yml")
    shutil.copytree(repo_root / "docs", work_dir / "docs")

    pg_md = work_dir / "docs" / "playground.md"
    original_pg_md = pg_md.read_text(encoding="utf-8")
    pg_md.write_text(
        original_pg_md + "\nSee [broken anchor](index.md#nonexistent-playground-anchor).\n",
        encoding="utf-8",
    )

    bad_anchor_proc = mkdocs_build_strict(tmp_path / "broken_anchor_out", cwd=work_dir)
    assert bad_anchor_proc.returncode != 0, (
        "expected mkdocs build --strict to fail on broken anchor to existing page index.md"
    )
    anchor_combined = bad_anchor_proc.stdout + bad_anchor_proc.stderr
    assert "index.md#nonexistent-playground-anchor" in anchor_combined

    # Also verify a broken missing-page link is rejected
    pg_md.write_text(
        original_pg_md + "\nSee [broken target](nonexistent-playground-page.md#missing).\n",
        encoding="utf-8",
    )

    bad_proc = mkdocs_build_strict(tmp_path / "broken_site_out", cwd=work_dir)
    assert bad_proc.returncode != 0, "expected mkdocs build --strict to fail on broken link in docs/playground.md"
    combined = bad_proc.stdout + bad_proc.stderr
    assert "nonexistent-playground-page.md" in combined


@pytest.mark.tier2
def test_f14_t2_playground_recursion_depth_and_heap_limit_recovery(
    mkdocs_build_strict, node_bin: str, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    core_uri = (site_dir / "assets" / "playground" / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((site_dir / "assets" / "playground" / "klong_wasm.wasm").resolve())

    script = f"""
import assert from "node:assert/strict";
import {{ createKlongSession }} from {json.dumps(core_uri)};

// Recursion depth limit recovers cleanly
const session = await createKlongSession({json.dumps(wasm_path)});
let r = session.eval("f::{{:[x;f(x-1);0]}}; f(600)");
assert.equal(r.ok, false);
assert.equal(r.exitCode, 1);
assert.match(r.error, /range error/);
r = session.eval("1+2");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "3");

// Tight heap limit OOMs cleanly and recovers on small expressions
const small = await createKlongSession({json.dumps(wasm_path)}, {{ heapLimit: 128 * 1024 }});
r = small.eval("!50000");
assert.equal(r.ok, false);
assert.equal(r.exitCode, 1);
assert.match(r.error, /memory error/);
r = small.eval("1+2");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "3");
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"


@pytest.mark.tier2
def test_f14_t2_playground_invalid_utf8_and_repeated_reset_no_heap_growth(
    mkdocs_build_strict, node_bin: str, tmp_path: Path
):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, proc.stderr

    core_uri = (site_dir / "assets" / "playground" / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((site_dir / "assets" / "playground" / "klong_wasm.wasm").resolve())

    script = f"""
import assert from "node:assert/strict";
import {{ createKlongSession }} from {json.dumps(core_uri)};

const session = await createKlongSession({json.dumps(wasm_path)});
const ex = session.exports;

// Invalid UTF-8 bytes passed to kg_eval return exitCode 2 without trapping
const badBytes = new Uint8Array([0xff, 0xfe]);
const ptr = ex.kg_alloc(badBytes.length);
assert.ok(ptr !== 0);
let code;
try {{
  new Uint8Array(ex.memory.buffer, ptr, badBytes.length).set(badBytes);
  code = ex.kg_eval(ptr, badBytes.length);
}} finally {{
  ex.kg_free(ptr, badBytes.length);
}}
assert.equal(code, 2);

const recovered = session.eval("2+3");
assert.equal(recovered.ok, true, recovered.error);
assert.equal(recovered.result, "5");

// Repeated eval + reset cycles must not leak heap memory
session.reset();
const baseline = session.memoryStats().memUsed;
for (let i = 0; i < 10; i++) {{
  const res = session.eval("v::!2000; +/v");
  assert.equal(res.ok, true, res.error);
  assert.equal(res.result, "1999000");
  session.reset();
}}
const finalUsed = session.memoryStats().memUsed;
assert.equal(
  finalUsed,
  baseline,
  `heap used grew after 10 reset cycles: baseline=${{baseline}} final=${{finalUsed}}`
);
console.log("OK");
"""
    stdout = _run_node_module(node_bin, script, cwd=tmp_path)
    assert stdout.strip() == "OK"
