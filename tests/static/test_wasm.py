"""
End-to-end tests for WebAssembly compilation (`kg compile wasm`), `kgpy compile wasm`,
and the offline browser playground (`klong_wasm.wasm` + `playground_core.mjs` + `mkdocs`).
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parent.parent.parent
KG_BIN = Path(os.environ.get("KLONG_NATIVE") or (ROOT / "native" / "target" / "release" / "kg"))
EXAMPLES = ROOT / "examples" / "embedded"
PLAYGROUND_DIR = ROOT / "docs" / "assets" / "playground"
STATIC_DIR = PLAYGROUND_DIR / "static"


def _require_kg():
    if not KG_BIN.is_file():
        pytest.skip(f"native kg binary not built at {KG_BIN}")


def _find_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    return node


def _probe_wasm_cc():
    candidates = []
    if os.environ.get("KLONG_WASM_CC"):
        candidates.append(os.environ["KLONG_WASM_CC"])
    candidates.extend([
        "clang",
        "/opt/homebrew/opt/llvm/bin/clang",
        "/usr/local/opt/llvm/bin/clang",
        "clang-21",
        "clang-20",
        "clang-19",
        "clang-18",
        "clang-17",
    ])
    for cand in candidates:
        path = shutil.which(cand) if os.sep not in cand else cand
        if not path or not os.path.isfile(path):
            continue
        res = subprocess.run([path, "--print-targets"], capture_output=True, text=True)
        if res.returncode == 0 and any("wasm32" in line.split() for line in res.stdout.splitlines()):
            return path
    return None


def _run_node_module(script, cwd=None):
    node = _find_node()
    res = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        cwd=str(cwd or ROOT),
        timeout=30.0,
    )
    assert res.returncode == 0, f"node failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return res.stdout


# ---------------------------------------------------------------------------
# 1. `kg compile wasm --emit-only` and CLI help / delegation
# ---------------------------------------------------------------------------


def test_kg_help_mentions_compile_wasm():
    _require_kg()
    res = subprocess.run([str(KG_BIN), "--help"], capture_output=True, text=True, timeout=10.0)
    assert res.returncode in (0, 2)
    assert "kg compile wasm" in res.stdout + res.stderr


def test_kg_compile_wasm_emit_only_all_variants(tmp_path):
    _require_kg()
    # Scalar
    scalar = tmp_path / "add_one.kg"
    scalar.write_text('addOne(a)::{a+1}\n.entry("addOne"; "int -> int")\n')
    out_scalar = tmp_path / "out_scalar"
    res = subprocess.run(
        [str(KG_BIN), "compile", "wasm", "--emit-only", "-o", str(out_scalar), str(scalar)],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert res.returncode == 0, res.stderr
    for name in ("add_one.c", "add_one.h", "klong_rt.h", "add_one.mjs"):
        assert (out_scalar / name).is_file()
    assert not (out_scalar / "add_one.wasm").exists()
    assert "KG_WASM_EXPORTS" in (out_scalar / "add_one.c").read_text()
    assert "loadWasm" in (out_scalar / "add_one.mjs").read_text()
    assert "instantiate" in (out_scalar / "add_one.mjs").read_text()

    # Float power (^) -> KG_NEED_MATH + freestanding kg_pow
    fpow = tmp_path / "fpow.kg"
    fpow.write_text('p::{x^y}\n.entry("p"; "float float -> float")\n')
    out_fpow = tmp_path / "out_fpow"
    res = subprocess.run(
        [str(KG_BIN), "compile", "wasm", "--emit-only", "-o", str(out_fpow), str(fpow)],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert res.returncode == 0, res.stderr
    assert "KG_NEED_MATH" in (out_fpow / "fpow.h").read_text()
    assert "kg_pow" in (out_fpow / "fpow.c").read_text()

    # Reference programs: mavg, fir, pid
    for name in ("mavg", "fir", "pid"):
        out_dir = tmp_path / f"out_{name}"
        res = subprocess.run(
            [str(KG_BIN), "compile", "wasm", "--emit-only", "-o", str(out_dir), str(EXAMPLES / f"{name}.kg")],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert res.returncode == 0, res.stderr
        assert (out_dir / f"{name}.c").is_file()
        assert (out_dir / f"{name}.h").is_file()
        assert (out_dir / f"{name}.mjs").is_file()
        if name == "pid":
            pid_h = (out_dir / "pid.h").read_text()
            assert 'KG_IMPORT("env", "read_adc")' in pid_h
            assert 'KG_IMPORT("env", "write_pwm")' in pid_h


def test_kgpy_compile_wasm_emit_only(tmp_path):
    _require_kg()
    out_dir = tmp_path / "kgpy_out"
    env = os.environ.copy()
    env["KLONG_NATIVE"] = str(KG_BIN)
    res = subprocess.run(
        [sys.executable, "-W", "ignore", "-m", "klongpy.cli", "compile", "wasm", "--emit-only", "-o", str(out_dir), str(EXAMPLES / "mavg.kg")],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=env,
        timeout=15.0,
    )
    assert res.returncode == 0, res.stderr
    assert (out_dir / "mavg.c").is_file()
    assert (out_dir / "mavg.mjs").is_file()


# ---------------------------------------------------------------------------
# 2. Full `kg compile wasm` -> `.wasm` + `.mjs` -> Node.js execution
# ---------------------------------------------------------------------------


def test_kg_compile_wasm_end_to_end_in_node(tmp_path):
    _require_kg()
    _find_node()
    if _probe_wasm_cc() is None:
        pytest.skip("no clang with wasm32 target available on host")

    # 1) Compile mavg, fir, pid
    for name in ("mavg", "fir", "pid"):
        out_dir = tmp_path / name
        res = subprocess.run(
            [str(KG_BIN), "compile", "wasm", "-o", str(out_dir), str(EXAMPLES / f"{name}.kg")],
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        assert res.returncode == 0, f"{name} compile wasm failed:\n{res.stderr}"
        assert (out_dir / f"{name}.wasm").is_file()
        assert (out_dir / f"{name}.mjs").is_file()

    # 2) Compile float power + int/float trap + int64/float64 test module
    math_src = tmp_path / "math_trap.kg"
    math_src.write_text(
        'buf::[10 20 30 40]\n'
        'fpow::{x^y}\n'
        'get::{buf@x}\n'
        'idiv::{x:%y}\n'
        '.entry("fpow"; "float float -> float")\n'
        '.entry("get"; "int -> int")\n'
        '.entry("idiv"; "int int -> int")\n'
    )
    math_dir = tmp_path / "math_trap"
    res = subprocess.run(
        [str(KG_BIN), "compile", "wasm", "-o", str(math_dir), str(math_src)],
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    assert res.returncode == 0, res.stderr

    # 3) Compile 64-bit module
    wide_src = tmp_path / "wide.kg"
    wide_src.write_text('vadd::{x+y}\n.entry("vadd"; "int[3] int[3] -> int[3]")\n')
    wide_dir = tmp_path / "wide"
    res = subprocess.run(
        [str(KG_BIN), "compile", "wasm", "--int64", "--float64", "-o", str(wide_dir), str(wide_src)],
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    assert res.returncode == 0, res.stderr

    script = f"""
import assert from "node:assert/strict";
import {{ loadWasm, instantiate as instantiateMavg }} from {json.dumps((tmp_path / "mavg" / "mavg.mjs").resolve().as_uri())};
import {{ instantiate as instantiateFir }} from {json.dumps((tmp_path / "fir" / "fir.mjs").resolve().as_uri())};
import {{ instantiate as instantiatePid }} from {json.dumps((tmp_path / "pid" / "pid.mjs").resolve().as_uri())};
import {{ instantiate as instantiateMath }} from {json.dumps((math_dir / "math_trap.mjs").resolve().as_uri())};
import {{ instantiate as instantiateWide }} from {json.dumps((wide_dir / "wide.mjs").resolve().as_uri())};

// Backward-compatible loadWasm
const rawExports = await loadWasm({json.dumps(str(tmp_path / "mavg" / "mavg.wasm"))});
assert.equal(typeof rawExports.mavg_wasm_step, "function");

// mavg: stateful moving average + reset via init()
const mavg = await instantiateMavg({json.dumps(str(tmp_path / "mavg" / "mavg.wasm"))});
const mavgOut = [4, 8, 12, 16, 20].map((v) => mavg.step(v));
assert.deepEqual(mavgOut, [1, 3, 6, 10, 14]);
mavg.init();
assert.equal(mavg.step(4), 1);

// fir: 256 -> 241 Float32Array
const fir = await instantiateFir({json.dumps(str(tmp_path / "fir" / "fir.wasm"))});
const onesOut = fir.run(new Float32Array(256).fill(1.0));
assert.equal(onesOut.length, 241);
for (let i = 0; i < onesOut.length; i++) {{
  assert.ok(Math.abs(onesOut[i] - 1.0) < 1e-5, `onesOut[${{i}}]=${{onesOut[i]}}`);
}}
const ramp = Float32Array.from({{ length: 256 }}, (_, i) => i * 0.5);
const rampOut = fir.run(ramp);
assert.ok(Math.abs(rampOut[0] - 3.75) < 1e-4, `rampOut[0]=${{rampOut[0]}}`);
assert.ok(Math.abs(rampOut[240] - 123.75) < 1e-4, `rampOut[240]=${{rampOut[240]}}`);

// pid: env extern imports
const pwmCalls = [];
const pid = await instantiatePid({json.dumps(str(tmp_path / "pid" / "pid.wasm"))}, {{
  env: {{
    read_adc: (ch) => {{ assert.equal(ch, 0); return 0.3; }},
    write_pwm: (ch, duty) => {{ pwmCalls.push([ch, duty]); return 0; }},
  }},
}});
const pidOut = [0.31, 0.31, 0.5].map((sp) => pid.step(sp));
const expectedPid = [0.12005, 0.0201, 1.0];
for (let i = 0; i < 3; i++) {{
  assert.ok(Math.abs(pidOut[i] - expectedPid[i]) < 1e-5, `pidOut[${{i}}]=${{pidOut[i]}}`);
  assert.equal(pwmCalls[i][0], 0);
  assert.ok(Math.abs(pwmCalls[i][1] - expectedPid[i]) < 1e-5);
}}

// Freestanding kg_pow + kg_trap -> WebAssembly.RuntimeError
const mt = await instantiateMath({json.dumps(str(math_dir / "math_trap.wasm"))});
assert.ok(Math.abs(mt.fpow(2.5, 3.0) - 15.625) < 1e-5);
assert.ok(Math.abs(mt.fpow(4.0, 0.5) - 2.0) < 1e-5);
assert.equal(mt.get(1), 20);
assert.throws(() => mt.get(99), WebAssembly.RuntimeError);
assert.throws(() => mt.idiv(10, 0), WebAssembly.RuntimeError);

// 64-bit int arrays (BigInt64Array)
const wide = await instantiateWide({json.dumps(str(wide_dir / "wide.wasm"))});
const wOut = wide.vadd([10n, 20n, 30n], [1n, 2n, 3n]);
assert.deepEqual(Array.from(wOut), [11n, 22n, 33n]);

console.log("OK");
"""
    stdout = _run_node_module(script)
    assert stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 3. Browser Playground WASM + JS Core in Node.js (unconditional)
# ---------------------------------------------------------------------------


def test_playground_assets_exist_and_no_external_cdn():
    assert (PLAYGROUND_DIR / "klong_wasm.wasm").is_file()
    assert (PLAYGROUND_DIR / "playground_core.mjs").is_file()
    assert (PLAYGROUND_DIR / "playground.js").is_file()
    assert (PLAYGROUND_DIR / "playground.css").is_file()
    for name in ("mavg", "fir", "pid"):
        for ext in ("wasm", "mjs", "c", "h"):
            assert (STATIC_DIR / f"{name}.{ext}").is_file(), f"missing static/{name}.{ext}"

    for rel in ("playground.js", "playground_core.mjs", "playground.css"):
        text = (PLAYGROUND_DIR / rel).read_text()
        assert not re.search(r"https?://", text), f"unexpected external URL in {rel}"
    md_text = (ROOT / "docs" / "playground.md").read_text()
    assert not re.search(r"https?://", md_text), "unexpected external URL in docs/playground.md"


def test_playground_core_and_klong_wasm_in_node():
    _find_node()
    core_uri = (PLAYGROUND_DIR / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((PLAYGROUND_DIR / "klong_wasm.wasm").resolve())
    static_uri = STATIC_DIR.resolve().as_uri() + "/"

    script = f"""
import assert from "node:assert/strict";
import {{
  PRESETS,
  STATIC_DEMOS,
  createKlongSession,
  runStaticDemo,
}} from {json.dumps(core_uri)};

const session = await createKlongSession({json.dumps(wasm_path)});

// Persistent REPL session across evaluations
let r = session.eval("a::1+!5");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[1 2 3 4 5]");

r = session.eval("scale::{{x*a}}; scale(2)");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[2 4 6 8 10]");

// Stdlib loading (nstat)
r = session.eval('.l("nstat"); nstat.mu([1 2 3 4])');
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "2.5");

// Stdout capture (.p)
r = session.eval('.p("hello-wasm"); 42');
assert.equal(r.ok, true, r.error);
assert.equal(r.stdout, "hello-wasm\\n");
assert.equal(r.result, "42");

// Columnar tables & .aj
r = session.eval(
  'trades::.table(:{{["sym" ["AAPL" "MSFT" "AAPL"]] ["ts" [100 105 120]] ["qty" [10 20 30]]}});' +
  'quotes::.table(:{{["sym" ["AAPL" "MSFT"]] ["ts" [110 100]] ["bid" [150 300]]}});' +
  'j::.aj(trades; quotes; ["sym" "ts"]);' +
  'j@"bid"'
);
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[:undefined 300 150]");

// .mem() & .now()
r = session.eval("[;(#.mem());(.now()>1700000000)]");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[3 1]");
assert.ok(r.memUsed > 0);

// Rolling aggregations (.mavg, .msum, .mstd)
r = session.eval("[;(.mavg(2;[1 2 3]));(.msum(2;[1 2 3]));(.msum(2;[9223372036854775807 1]));(.mstd(2;[2 4 6]))]");
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[[1.0 1.5 2.5] [1 3 5] [9223372036854775807 9223372036854775808] [0.0 1.0 1.0]]");

// Keyed table lookup (.index + .tget) & window join (.wj)
r = session.eval(
  'kt::.table(:{{["k" [1 2]] ["v" [10 20]]}}); .index(kt;["k"]);' +
  'wl::.table(:{{["sym" ["A" "A"]] ["ts" [10 30]]}});' +
  'wr::.table(:{{["sym" ["A" "A" "A"]] ["ts" [5 15 35]] ["p" [10 20 30]]}});' +
  'wj::.wj(wl; wr; ["sym" "ts"]; [-6 6]; [;["s" :sum "p"]]);' +
  '[;(.tget(kt;2));(wj@"s")]'
);
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[[2 20] [30 30]]");

// .nowns(), exact arithmetic (.exactround, .exactsum, .exactdot), and .ver()
r = session.eval(".nowns()");
assert.equal(r.ok, true, r.error);
assert.ok(BigInt(r.result) > 1700000000000000000n, `unexpected .nowns()=${{r.result}}`);

r = session.eval(
  '[;(.exactround(2675;10;:even));(.exactround(-2675;10;:even));' +
  '(.exactsum([9223372036854775807 1]));(.exactdot([100025 99980];[250 -100]));' +
  '(.ver()@"features");(.ver()@"platform")]'
);
assert.equal(r.ok, true, r.error);
assert.equal(r.result, '[268 -268 9223372036854775808 15008250 ["files" "lib" "bigint" "tables"] "wasm"]');

// Syntax/runtime error formatting with line/caret
r = session.eval('1+"a"');
assert.equal(r.ok, false);
assert.equal(r.exitCode, 1);
assert.match(r.error, /type error/);
assert.match(r.error, /\\^+/);

// Every UI preset evaluates cleanly and produces valid evaluated output
for (const preset of PRESETS) {{
  session.reset();
  const pr = session.eval(preset.code);
  assert.equal(pr.ok, true, `preset ${{preset.id}} failed: ${{pr.error}}`);
  assert.ok(pr.result.length > 0, `preset ${{preset.id}} returned empty result`);
  assert.ok(!pr.result.includes('"("'), `preset ${{preset.id}} returned unevaluated call tokens: ${{pr.result}}`);
  assert.ok(!pr.result.includes(":nstat.mu"), `preset ${{preset.id}} returned unevaluated nstat symbol: ${{pr.result}}`);
  assert.ok(!pr.result.includes(":nstat.md"), `preset ${{preset.id}} returned unevaluated nstat.md symbol: ${{pr.result}}`);
  assert.ok(!pr.result.includes(":.exactdot"), `preset ${{preset.id}} returned unevaluated .exactdot symbol: ${{pr.result}}`);
  assert.ok(!/^\\[[:a-zA-Z.]/.test(pr.result), `preset ${{preset.id}} starts with unevaluated symbol list: ${{pr.result}}`);

  switch (preset.id) {{
    case "basics":
      assert.equal(pr.result, "[[1 2 3 4 5] 15 [1 4 9 16 25]]");
      break;
    case "fibonacci":
      assert.equal(pr.result, "6765");
      break;
    case "nstat": {{
      const m = pr.result.match(/^\\[([0-9eE.+\\-]+)\\s+([0-9eE.+\\-]+)\\s+([0-9eE.+\\-]+)\\]$/);
      assert.ok(m, `nstat preset unexpected format: ${{pr.result}}`);
      const nums = [Number(m[1]), Number(m[2]), Number(m[3])];
      const expected = [14.014285714285716, 1.397375222176763, 14.0];
      for (let i = 0; i < 3; i++) {{
        assert.ok(Number.isFinite(nums[i]), `nstat[${{i}}] not finite`);
        assert.ok(Math.abs(nums[i] - expected[i]) < 1e-12, `nstat[${{i}}]=${{nums[i]}} expected ${{expected[i]}}`);
      }}
      break;
    }}
    case "tables_aj":
      assert.equal(pr.result, '[5 ["AAPL" "MSFT" "AAPL" "AAPL" "GOOG"] [:undefined 300 152 152 :undefined]]');
      break;
    case "exact_quant":
      assert.equal(pr.result, "[30024750 268 -268]");
      break;
    case "mavg":
      assert.equal(pr.result, "[1.0 3.0 6.0 10.0 14.0]");
      break;
    case "math_mem": {{
      const m = pr.result.match(/^\\[(\\d+\\.\\d+) \\[(\\d+) (\\d+) (\\d+)\\]\\]$/);
      assert.ok(m, `math_mem preset unexpected format: ${{pr.result}}`);
      const sinVal = Number(m[1]);
      const memUsed = Number(m[2]);
      const memPeak = Number(m[3]);
      const memLimit = Number(m[4]);
      assert.ok(Math.abs(sinVal - 0.47942708333333334) < 1e-12, `sin(0.5)=${{sinVal}}`);
      assert.ok(memUsed > 0, `memUsed=${{memUsed}}`);
      assert.ok(memPeak >= memUsed, `memPeak=${{memPeak}} < memUsed=${{memUsed}}`);
      assert.equal(memLimit, 67108864);
      break;
    }}
    default:
      assert.fail(`unhandled preset id: ${{preset.id}}`);
  }}
}}

// VFS setFile happy path + reset isolation
session.reset();
assert.equal(session.setFile("/tmp/wasm_test.kg", "v::21; v*2"), true);
const vfsRes = session.eval('.l("/tmp/wasm_test.kg")');
assert.equal(vfsRes.ok, true, vfsRes.error);
assert.equal(vfsRes.result, "42");
session.reset();
assert.equal(session.eval('.l("/tmp/wasm_test.kg")').ok, false);

// Reset clears previous definitions and frees memory
session.eval("customVar::4242; customFn::{{x+1}}");
assert.equal(session.eval("customVar").result, "4242");
assert.equal(session.eval("customFn(41)").result, "42");
session.reset();
const afterReset = session.eval("customVar");
assert.equal(afterReset.ok, true);
assert.equal(afterReset.result, ":customVar");
const fnAfterReset = session.eval("customFn(41)");
assert.equal(fnAfterReset.ok, false);
assert.match(fnAfterReset.error, /name error: undefined function: customFn/);

// All precompiled static WASM demos execute cleanly
for (const key of Object.keys(STATIC_DEMOS)) {{
  const out = await runStaticDemo(key, {json.dumps(static_uri)});
  if (key === "mavg") {{
    assert.deepEqual(out.outputs, [1, 3, 6, 10, 14]);
  }} else if (key === "fir") {{
    assert.equal(out.onesLen, 241);
    assert.ok(Math.abs(out.onesFirst - 1.0) < 1e-5);
    assert.ok(Math.abs(out.rampFirst - 3.75) < 1e-4);
    assert.ok(Math.abs(out.rampLast - 123.75) < 1e-4);
  }} else if (key === "pid") {{
    assert.ok(Math.abs(out.outputs[0] - 0.12005) < 1e-5);
    assert.ok(Math.abs(out.outputs[1] - 0.0201) < 1e-5);
    assert.ok(Math.abs(out.outputs[2] - 1.0) < 1e-5);
    assert.equal(out.pwmWrites.length, 3);
  }}
}}

console.log("PLAYGROUND_OK");
"""
    stdout = _run_node_module(script)
    assert stdout.strip() == "PLAYGROUND_OK"


def test_playground_presets_match_native_kg():
    _require_kg()
    _find_node()
    core_uri = (PLAYGROUND_DIR / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((PLAYGROUND_DIR / "klong_wasm.wasm").resolve())

    script = f"""
import assert from "node:assert/strict";
import {{ PRESETS, createKlongSession }} from {json.dumps(core_uri)};

const session = await createKlongSession({json.dumps(wasm_path)});
const out = [];
for (const preset of PRESETS) {{
  session.reset();
  const pr = session.eval(preset.code);
  assert.equal(pr.ok, true, `preset ${{preset.id}} failed: ${{pr.error}}`);
  out.push({{ id: preset.id, code: preset.code, result: pr.result }});
}}
console.log(JSON.stringify(out));
"""
    results = json.loads(_run_node_module(script))
    assert len(results) >= 7
    for entry in results:
        pid = entry["id"]
        wasm_out = entry["result"]
        assert '"("' not in wasm_out, f"{pid} contains unevaluated call tokens: {wasm_out}"
        assert ":nstat.mu" not in wasm_out, f"{pid} contains unevaluated symbol: {wasm_out}"
        assert ":.exactdot" not in wasm_out, f"{pid} contains unevaluated symbol: {wasm_out}"
        assert not re.match(r"^\[[:a-zA-Z.]", wasm_out), f"{pid} starts with unevaluated symbol list: {wasm_out}"

        res = subprocess.run(
            [str(KG_BIN), "-e", entry["code"]],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            timeout=15.0,
        )
        assert res.returncode == 0, f"native kg failed for {pid}: {res.stderr}"
        native_out = res.stdout.strip()
        if pid == "math_mem":
            wasm_m = re.match(r"^\[(\d+\.\d+) \[(\d+) (\d+) (\d+)\]\]$", wasm_out)
            native_m = re.match(r"^\[(\d+\.\d+) \[(\d+) (\d+) (\d+)\]\]$", native_out)
            assert wasm_m is not None, f"unexpected WASM math_mem output: {wasm_out}"
            assert native_m is not None, f"unexpected native math_mem output: {native_out}"
            assert abs(float(wasm_m.group(1)) - float(native_m.group(1))) < 1e-12
            used, peak, limit = int(wasm_m.group(2)), int(wasm_m.group(3)), int(wasm_m.group(4))
            assert used > 0 and peak >= used and limit == 67108864
        else:
            assert wasm_out == native_out, f"preset {pid} mismatch: wasm={wasm_out!r} vs kg={native_out!r}"


def test_playground_set_file_oom_guard_in_node():
    _find_node()
    core_uri = (PLAYGROUND_DIR / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((PLAYGROUND_DIR / "klong_wasm.wasm").resolve())

    script = f"""
import assert from "node:assert/strict";
import {{ createKlongSession }} from {json.dumps(core_uri)};

// Use a tight heapLimit where linear memory > 130000 bytes so unguarded dPtr === 0
// would silently overwrite WASM linear memory at offset 0 instead of throwing RangeError.
const session = await createKlongSession({json.dumps(wasm_path)}, {{ heapLimit: 128 * 1024 }});
assert.equal(session.setFile("/tmp/ok.kg", "x::7; x*6"), true);
assert.equal(session.eval('.l("/tmp/ok.kg")').result, "42");
assert.equal(session.setFile("/tmp/empty.txt", ""), true);

const baselineMem = session.memoryStats().memUsed;

// dPtr === 0 OOM (both < linear memory size and > linear memory size, plus large pPtr that must be freed)
assert.throws(
  () => session.setFile("/tmp/oom_small_linear.bin", new Uint8Array(130000).fill(0x41)),
  /kg_alloc returned null/
);
assert.throws(
  () => session.setFile("p".repeat(4000), new Uint8Array(512 * 1024).fill(0x42)),
  /kg_alloc returned null/
);

// pPtr === 0 OOM
assert.throws(
  () => session.setFile("p".repeat(512 * 1024), "abc"),
  /kg_alloc returned null/
);

// Exact zero-byte leak check immediately after OOMs (both 4000-byte pPtr and small pPtr freed in finally)
assert.equal(
  session.memoryStats().memUsed,
  baselineMem,
  `memory leaked after OOM: before=${{baselineMem}}, after=${{session.memoryStats().memUsed}}`
);

// Verify no WASM memory corruption and no empty file written on OOM
assert.equal(session.eval("1+2").result, "3");
assert.equal(session.eval('.l("/tmp/ok.kg")').result, "42");
assert.equal(session.eval('.l("/tmp/oom_small_linear.bin")').ok, false);

console.log("SET_FILE_OOM_OK");
"""
    stdout = _run_node_module(script)
    assert stdout.strip() == "SET_FILE_OOM_OK"


def test_playground_eval_oom_recovery_and_invalid_utf8_in_node():
    _find_node()
    core_uri = (PLAYGROUND_DIR / "playground_core.mjs").resolve().as_uri()
    wasm_path = str((PLAYGROUND_DIR / "klong_wasm.wasm").resolve())

    script = f"""
import assert from "node:assert/strict";
import {{ createKlongSession }} from {json.dumps(core_uri)};

const session = await createKlongSession({json.dumps(wasm_path)}, {{ heapLimit: 96 * 1024 }});

// Establish session state before OOM
const setup = session.eval("x::42");
assert.equal(setup.ok, true, setup.error);
assert.equal(setup.result, "42");

// Tight heapLimit forces OOM during eval() without trapping WASM
const oom = session.eval("!100000");
assert.equal(oom.ok, false);
assert.equal(oom.exitCode, 1);
assert.match(oom.error, /memory error/);

// Session remains healthy and preserves pre-OOM definitions
const afterOom = session.eval("x+8");
assert.equal(afterOom.ok, true, afterOom.error);
assert.equal(afterOom.result, "50");

// reset() restores clean state and preserves configured heapLimit
const stats = session.reset();
assert.equal(stats.memLimit, 96 * 1024);
const cleared = session.eval("x");
assert.equal(cleared.ok, true, cleared.error);
assert.equal(cleared.result, ":x");
const healthy = session.eval("1+1");
assert.equal(healthy.ok, true, healthy.error);
assert.equal(healthy.result, "2");

// Direct kg_eval invalid UTF-8 input returns exit code 2
const ex = session.exports;
const decoder = new TextDecoder("utf-8");
const badBytes = new Uint8Array([0xff, 0xfe, 0xfd]);
const ptr = ex.kg_alloc(badBytes.length);
assert.notEqual(ptr, 0);
let code;
try {{
  new Uint8Array(ex.memory.buffer, ptr, badBytes.length).set(badBytes);
  code = ex.kg_eval(ptr, badBytes.length);
}} finally {{
  ex.kg_free(ptr, badBytes.length);
}}
assert.equal(code, 2);
assert.equal(ex.kg_stdout_len(), 0);
const msg = decoder.decode(new Uint8Array(ex.memory.buffer, ex.kg_result_ptr(), ex.kg_result_len()));
assert.equal(msg, "invalid UTF-8 input");

// Null pointer with non-zero length also returns exit code 2
assert.equal(ex.kg_eval(0, 3), 2);

// Session continues evaluating normally after invalid UTF-8 error
const postUtf8 = session.eval("2+3");
assert.equal(postUtf8.ok, true, postUtf8.error);
assert.equal(postUtf8.result, "5");

console.log("EVAL_OOM_AND_UTF8_OK");
"""
    stdout = _run_node_module(script)
    assert stdout.strip() == "EVAL_OOM_AND_UTF8_OK"


def test_playground_js_syntax_and_static_race_guard_in_node():
    node = _find_node()
    check_targets = [
        PLAYGROUND_DIR / "playground_core.mjs",
        PLAYGROUND_DIR / "playground.js",
        STATIC_DIR / "mavg.mjs",
        STATIC_DIR / "fir.mjs",
        STATIC_DIR / "pid.mjs",
    ]
    res = subprocess.run(
        [node, "--check", *[str(p) for p in check_targets]],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        timeout=15.0,
    )
    assert res.returncode == 0, f"node --check failed:\n{res.stdout}\n{res.stderr}"

    pg_uri = (PLAYGROUND_DIR / "playground.js").resolve().as_uri()
    script = f"""
import assert from "node:assert/strict";

function makeClassList() {{
  const set = new Set();
  return {{
    add: (...c) => c.forEach((x) => set.add(x)),
    remove: (...c) => c.forEach((x) => set.delete(x)),
    contains: (c) => set.has(c),
  }};
}}

function makeElement(tag) {{
  const listeners = new Map();
  const attrs = new Map();
  const children = [];
  return {{
    tagName: tag.toUpperCase(),
    children,
    className: "",
    classList: makeClassList(),
    textContent: "",
    value: "",
    disabled: false,
    scrollTop: 0,
    scrollHeight: 0,
    _innerHTML: "",
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(v) {{ this._innerHTML = v; if (v === "") children.length = 0; }},
    setAttribute(k, v) {{ attrs.set(k, String(v)); }},
    getAttribute(k) {{ return attrs.get(k); }},
    appendChild(child) {{ children.push(child); return child; }},
    addEventListener(type, fn) {{
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    }},
    dispatchEvent(type, ev = {{}}) {{
      for (const fn of listeners.get(type) || []) {{
        fn({{ target: this, preventDefault() {{}}, ...ev }});
      }}
    }},
  }};
}}

function findAll(node, pred, acc = []) {{
  if (pred(node)) acc.push(node);
  for (const c of node.children || []) {{
    if (typeof c === "object" && c !== null) findAll(c, pred, acc);
  }}
  return acc;
}}

assert.equal(typeof globalThis.document, "undefined");
const {{ mountPlayground }} = await import({json.dumps(pg_uri)});

globalThis.document = {{
  createElement: (tag) => makeElement(tag),
  createTextNode: (text) => ({{ nodeType: 3, textContent: String(text) }}),
  getElementById: () => null,
}};

function deferred() {{
  let resolve, reject;
  const promise = new Promise((res, rej) => {{ resolve = res; reject = rej; }});
  return {{ promise, resolve, reject }};
}}

const assetQueue = new Map();
const staticRunQueue = new Map();
const root = makeElement("div");

const mountPromise = mountPlayground(root, {{
  readTextAsset: (url) => {{
    const name = String(url).split("/").pop();
    const d = deferred();
    if (!assetQueue.has(name)) assetQueue.set(name, []);
    assetQueue.get(name).push(d);
    return d.promise;
  }},
  runStaticDemo: (name) => {{
    const d = deferred();
    if (!staticRunQueue.has(name)) staticRunQueue.set(name, []);
    staticRunQueue.get(name).push(d);
    return d.promise;
  }},
  createKlongSession: async () => ({{
    eval: () => ({{ ok: true, exitCode: 0, stdout: "", result: "ok", error: "", memUsed: 100, memPeak: 100, memLimit: 1024 }}),
    reset: () => ({{ memUsed: 100, memPeak: 100, memLimit: 1024 }}),
    memoryStats: () => ({{ memUsed: 100, memPeak: 100, memLimit: 1024 }}),
  }}),
}});

const selects = findAll(root, (n) => n.tagName === "SELECT");
const staticSelect = selects.find((s) => s.getAttribute("aria-label") === "Static module example");
assert.ok(staticSelect, "missing staticSelect");
const codeBlocks = findAll(root, (n) => n.className === "kg-pg-code");
assert.equal(codeBlocks.length, 2);
const [staticCodeC, staticCodeH] = codeBlocks;
const staticOutput = findAll(root, (n) => n.className === "kg-pg-static-out")[0];
assert.ok(staticOutput, "missing staticOutput");
const runStaticBtn = findAll(root, (n) => n.tagName === "BUTTON" && n.textContent === "Run Compiled .wasm")[0];
assert.ok(runStaticBtn, "missing runStaticBtn");

// 1. Slow earlier selection ("fir") resolving AFTER fast newer selection ("mavg") must NOT overwrite DOM
staticSelect.value = "fir";
staticSelect.dispatchEvent("change");
staticSelect.value = "mavg";
staticSelect.dispatchEvent("change");

assetQueue.get("mavg.c").shift().resolve("MAVG_C");
assetQueue.get("mavg.h").shift().resolve("MAVG_H");
await new Promise((r) => setTimeout(r, 0));
assert.equal(staticCodeC.textContent, "MAVG_C");
assert.equal(staticCodeH.textContent, "MAVG_H");

assetQueue.get("fir.c").shift().resolve("FIR_C_STALE");
assetQueue.get("fir.h").shift().resolve("FIR_H_STALE");
await new Promise((r) => setTimeout(r, 0));
assert.equal(staticCodeC.textContent, "MAVG_C");
assert.equal(staticCodeH.textContent, "MAVG_H");

// 2. Slow earlier selection ("pid") rejecting AFTER fast newer selection ("mavg") must NOT overwrite DOM with error
staticSelect.value = "pid";
staticSelect.dispatchEvent("change");
staticSelect.value = "mavg";
staticSelect.dispatchEvent("change");

assetQueue.get("mavg.c").shift().resolve("MAVG_C_2");
assetQueue.get("mavg.h").shift().resolve("MAVG_H_2");
await new Promise((r) => setTimeout(r, 0));
assert.equal(staticCodeC.textContent, "MAVG_C_2");
assert.equal(staticCodeH.textContent, "MAVG_H_2");

assetQueue.get("pid.c").shift().reject(new Error("network failure"));
assetQueue.get("pid.h").shift().reject(new Error("network failure"));
await new Promise((r) => setTimeout(r, 0));
assert.equal(staticCodeC.textContent, "MAVG_C_2");
assert.equal(staticCodeH.textContent, "MAVG_H_2");

// 3. Stale runStaticBtn completion & rejection after staticSelect changes must NOT overwrite staticOutput
staticSelect.value = "fir";
staticSelect.dispatchEvent("change");
runStaticBtn.dispatchEvent("click");
staticSelect.value = "mavg";
staticSelect.dispatchEvent("change");
const resetMsg = staticOutput.textContent;
staticRunQueue.get("fir").shift().resolve({{
  name: "fir",
  onesLen: 241,
  onesFirst: 1.0,
  onesLast: 1.0,
  rampFirst: 3.75,
  rampLast: 123.75,
}});
await new Promise((r) => setTimeout(r, 0));
assert.equal(staticOutput.textContent, resetMsg);

staticSelect.value = "pid";
staticSelect.dispatchEvent("change");
runStaticBtn.dispatchEvent("click");
staticSelect.value = "mavg";
staticSelect.dispatchEvent("change");
const resetMsg2 = staticOutput.textContent;
staticRunQueue.get("pid").shift().reject(new Error("wasm trap"));
await new Promise((r) => setTimeout(r, 0));
assert.equal(staticOutput.textContent, resetMsg2);

await mountPromise;
console.log("RACE_GUARD_OK");
"""
    stdout = _run_node_module(script)
    assert stdout.strip() == "RACE_GUARD_OK"


# ---------------------------------------------------------------------------
# 4. MkDocs strict site build check
# ---------------------------------------------------------------------------


def test_mkdocs_strict_build_contains_playground(tmp_path):
    pytest.importorskip("mkdocs")
    site_dir = tmp_path / "site"
    res = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "-d", str(site_dir)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        timeout=60.0,
    )
    assert res.returncode == 0, f"mkdocs build --strict failed:\n{res.stdout}\n{res.stderr}"
    assert (site_dir / "playground" / "index.html").is_file()
    html = (site_dir / "playground" / "index.html").read_text()
    assert 'id="klong-playground"' in html
    assert "playground.js" in html
    assert "playground.css" in html
    assert (site_dir / "assets" / "playground" / "klong_wasm.wasm").is_file()
    assert (site_dir / "assets" / "playground" / "playground_core.mjs").is_file()
    assert (site_dir / "assets" / "playground" / "playground.js").is_file()
    assert (site_dir / "assets" / "playground" / "playground.css").is_file()
    for name in ("mavg", "fir", "pid"):
        for ext in ("wasm", "mjs", "c", "h"):
            assert (site_dir / "assets" / "playground" / "static" / f"{name}.{ext}").is_file()
