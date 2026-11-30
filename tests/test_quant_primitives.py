"""
Tests for quantitative / financial runtime primitives and hardening:
- O(1) hash-indexed keyed table upserts and OOM mutation rollback
- Exact rational rounding (.exactround) and vectorized exact reductions (.exactsum, .exactdot)
- Nanosecond epoch timestamps (.now_ns)
- As-of join (.aj) on portable tables
- WebAssembly C99 + JS loader emission (kg compile wasm --emit-only)
"""
from pathlib import Path
import subprocess
import time

import pytest

from klongpy import KlongInterpreter
from klongpy.errors import KlongRangeError, KlongShapeError, KlongTypeError


ROOT = Path(__file__).resolve().parent.parent
KG_BIN = ROOT / "native" / "target" / "release" / "kg"


def _require_kg():
    if not KG_BIN.exists():
        pytest.skip(f"native kg binary not built at {KG_BIN}")


def _run_kg(expr, *extra_args, timeout=15.0):
    _require_kg()
    return subprocess.run(
        [str(KG_BIN), *extra_args, "-e", expr],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Exact rounding (.exactround), .exactsum, and .exactdot
# ---------------------------------------------------------------------------


def test_exactround_all_modes_on_ties_and_signs():
    k = KlongInterpreter()
    # Banker's rounding (:even) — exact decimal ties without binary64 drift
    assert k(".exactround(2675; 10; :even)") == 268
    assert k(".exactround(2665; 10; :even)") == 266
    assert k(".exactround(-2675; 10; :even)") == -268
    assert k(".exactround(-2665; 10; :even)") == -266
    assert k(".exactround(5; 2; :even)") == 2
    assert k(".exactround(7; 2; :even)") == 4
    assert k(".exactround(-5; 2; :even)") == -2
    assert k(".exactround(-7; 2; :even)") == -4
    # Half-up (away from zero) and half-down (toward zero)
    assert k(".exactround(5; 2; :halfup)") == 3
    assert k(".exactround(-5; 2; :halfup)") == -3
    assert k(".exactround(5; 2; :halfdown)") == 2
    assert k(".exactround(-5; 2; :halfdown)") == -2
    # Floor, ceil, trunc
    assert k(".exactround(-5; 2; :floor)") == -3
    assert k(".exactround(5; 2; :floor)") == 2
    assert k(".exactround(-5; 2; :ceil)") == -2
    assert k(".exactround(5; 2; :ceil)") == 3
    assert k(".exactround(-5; 2; :trunc)") == -2
    assert k(".exactround(5; 2; :trunc)") == 2
    # Negative denominator normalization and BigInt operands
    assert k(".exactround(5; -2; :floor)") == -3
    assert k(".exactround((2^100)+1; 2; :halfup)") == (2**99) + 1
    assert k(".exactround((2^100)+1; 2; :even)") == 2**99


def test_exactround_error_cases():
    k = KlongInterpreter()
    with pytest.raises(KlongRangeError):
        k(".exactround(5; 0; :even)")
    with pytest.raises(KlongRangeError):
        k(".exactround(5; 2; :bogus)")
    with pytest.raises(KlongTypeError):
        k(".exactround(5.0; 2; :even)")


def test_exactsum_and_exactdot():
    k = KlongInterpreter()
    assert k(".exactsum([])") == 0
    assert k(".exactsum([10 20 -5])") == 25
    # Overflow past i64 promotes cleanly and cancels back to Int
    assert k(".exactsum([9223372036854775807 9223372036854775807 -9223372036854775807])") == 9223372036854775807
    assert k(".exactdot([]; [])") == 0
    assert k(".exactdot([100 200 -50]; [3 2 4])") == 500
    assert k(".exactdot([9223372036854775807 9223372036854775807 7]; [2 -2 3])") == 21
    with pytest.raises(KlongShapeError):
        k(".exactdot([1 2]; [1])")
    with pytest.raises(KlongTypeError):
        k(".exactsum([1.0 2.0])")
    with pytest.raises(KlongTypeError):
        k(".exactdot([1 2]; [1.0 2.0])")


# ---------------------------------------------------------------------------
# Nanosecond timestamps (.now_ns)
# ---------------------------------------------------------------------------


def test_nowns_returns_exact_integer_nanoseconds():
    k = KlongInterpreter()
    t1 = k(".nowns()")
    t2 = k(".nowns()")
    assert isinstance(t1, int)
    assert isinstance(t2, int)
    assert t1 > 1_700_000_000_000_000_000
    assert t2 >= t1


# ---------------------------------------------------------------------------
# O(1) hash-indexed keyed tables & OOM rollback
# ---------------------------------------------------------------------------


def test_hash_indexed_keyed_table_fast_upserts():
    t0 = time.monotonic()
    res = _run_kg(
        'n::5000;'
        't::.table(:{;"k";!n;"v";!n});'
        '.index(t; ["k"]);'
        '{.insert(t; [;x;x*10])}\'!n;'
        '.insert(t; [5000 999]);'
        '[;(#t);((t@"v")@0);((t@"v")@4999);((t@"v")@5000)]',
        timeout=10.0,
    )
    elapsed = time.monotonic() - t0
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "[5001 0 49990 999]"
    assert elapsed < 3.0, f"5000 keyed upserts took {elapsed:.2f}s (expected O(1) hash index)"


def test_table_insert_oom_preserves_existing_rows():
    res = _run_kg(
        't::.table(:{["k" [1 2]] ["v" [10 20]]});'
        '.index(t; ["k"]);'
        'r::.try({.insert(t; {,[;x;x]}\'!200000)}; []);'
        '[;(r@0);((r@1)@"kind");(#t);(t@"v")]',
        "--heap-limit",
        "1M",
        timeout=5.0,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == '[0 "memory" 2 [10 20]]'


# ---------------------------------------------------------------------------
# As-of join (.aj)
# ---------------------------------------------------------------------------


def test_asof_join_trades_and_quotes():
    res = _run_kg(
        'trades::.table(:{["sym" ["AAPL" "MSFT" "AAPL" "AAPL" "GOOG"]] ["ts" [100 105 120 150 200]] ["qty" [10 20 30 40 50]]});'
        'quotes::.table(:{["sym" ["AAPL" "AAPL" "AAPL" "MSFT"]] ["ts" [110 120 120 100]] ["bid" [150 151 152 300]]});'
        'j::.aj(trades; quotes; ["sym" "ts"]);'
        '[;(#j);(j@"sym");(j@"ts");(j@"qty");(j@"bid")]'
    )
    assert res.returncode == 0, res.stderr
    # AAPL@100 -> :undefined (no quote <= 100)
    # MSFT@105 -> 300 (quote@100)
    # AAPL@120 -> 152 (tie at 120 picks last quote)
    # AAPL@150 -> 152 (latest quote <= 150)
    # GOOG@200 -> :undefined (unseen symbol)
    assert res.stdout.strip() == '[5 ["AAPL" "MSFT" "AAPL" "AAPL" "GOOG"] [100 105 120 150 200] [10 20 30 40 50] [:undefined 300 152 152 :undefined]]'


def test_asof_join_unsorted_quotes_and_time_only_key():
    res = _run_kg(
        'l::.table(:{["ts" [5 15 25]] ["id" [1 2 3]]});'
        'r::.table(:{["ts" [20 10]] ["px" [200 100]]});'
        'j::.aj(l; r; ["ts"]);'
        '[;(j@"id");(j@"px")]'
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "[[1 2 3] [:undefined 100 200]]"


# ---------------------------------------------------------------------------
# WebAssembly static compiler target (kg compile wasm --emit-only)
# ---------------------------------------------------------------------------


def test_compile_wasm_emit_only(tmp_path):
    _require_kg()
    src = tmp_path / "add_one.kg"
    src.write_text('addOne(a)::{a+1}\n.entry("addOne"; "int -> int")\n')
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    res = subprocess.run(
        [str(KG_BIN), "compile", "wasm", "--emit-only", "-o", str(out_dir), str(src)],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert res.returncode == 0, res.stderr
    assert (out_dir / "add_one.c").exists()
    assert (out_dir / "add_one.h").exists()
    assert (out_dir / "klong_rt.h").exists()
    assert (out_dir / "add_one.mjs").exists()
    assert "loadWasm" in (out_dir / "add_one.mjs").read_text()
