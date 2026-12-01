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

import numpy as np
import pytest

from klongpy import KlongInterpreter
from klongpy.errors import KlongRangeError, KlongShapeError, KlongTypeError
from klongpy.types import KGUndefined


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


def test_asof_join_edge_cases_inf_nan_override_self_join_mixed_keys():
    k = KlongInterpreter()
    # +/-inf timestamps, ties, non-key override + extra right column append
    res = k(
        'pinf::1e308*10.0; ninf::-(1e308*10.0);'
        'l::.table(:{;"sym";[:A :A :A];"ts";[;ninf;10.0;pinf];"px";[1 2 3];"keep";[9 9 9]});'
        'r::.table(:{;"sym";[:A :A :A];"ts";[;ninf;10.0;10.0];"px";[100 200 201];"extra";[7 8 9]});'
        'j::.aj(l; r; ["sym" "ts"]);'
        '[;(j@"px");(j@"keep");(j@"extra")]'
    )
    assert list(res[0]) == [100, 201, 201]
    assert list(res[1]) == [9, 9, 9]
    assert list(res[2]) == [7, 9, 9]

    # Unsorted left + unsorted right + mixed Int/Flt keys (1 == 1.0)
    res2 = k(
        'l::.table(:{["k" [2 1 1]] ["ts" [30 20 5]] ["id" [10 20 30]]});'
        'r::.table(:{["k" [1.0 1.0 2.0]] ["ts" [15.0 10.0 25.0]] ["v" [150 100 250]]});'
        'j::.aj(l; r; ["k" "ts"]);'
        '[;(j@"id");(j@"v")]'
    )
    assert list(res2[0]) == [10, 20, 30]
    assert res2[1][0] == 250
    assert res2[1][1] == 150
    assert isinstance(res2[1][2], KGUndefined)

    # Self-join + composite key + rank>1 payload
    res3 = _run_kg(
        't::.table(:{["k1" [1 1]] ["k2" ["x" "y"]] ["ts" [10 20]] ["vec" [[1 2] [3 4]]]});'
        's::.aj(t; t; ["k1" "k2" "ts"]);'
        's@"vec"'
    )
    assert res3.returncode == 0, res3.stderr
    assert res3.stdout.strip() == "[[1 2] [3 4]]"

    # NaN timestamp rejected even when other table is empty
    with pytest.raises(KlongRangeError):
        k(
            'nan::0.0*1e308*10.0;'
            'e::.table(:{["ts" []] ["v" []]});'
            'b::.table(:{;"ts";[;nan];"v";[1]});'
            '.aj(e; b; "ts")'
        )
    with pytest.raises(KlongRangeError):
        k(
            'nan::0.0*1e308*10.0;'
            'e::.table(:{["ts" []] ["v" []]});'
            'b::.table(:{;"ts";[;nan];"v";[1]});'
            '.aj(b; e; "ts")'
        )

    # OOM under --heap-limit cleanly returns memory error
    oom = _run_kg(
        'l::.table(:{;"sym";!30000;"ts";!30000});'
        'r::.table(:{;"sym";!30000;"ts";!30000;"v";!30000});'
        'res::.try({.aj(l; r; ["sym" "ts"])}; []);'
        '[;(res@0);:[res@0;#(res@1);((res@1)@"kind")]]',
        "--heap-limit",
        "2M",
        timeout=5.0,
    )
    assert oom.returncode == 0, oom.stderr
    assert oom.stdout.strip() in ('[0 "memory"]', '[1 30000]')


# ---------------------------------------------------------------------------
# O(1) keyed table row lookup (.tget)
# ---------------------------------------------------------------------------


def test_tget_lazy_index_composite_keys_and_errors():
    res = _run_kg(
        'q::.table(:{["sym" [:AAPL :MSFT]] ["seq" [10 20]] ["px" [150 300]]});'
        '.index(q; ["sym"]);'
        'a::.tget(q; :AAPL);'
        'b::.tget(q; [:MSFT]);'
        'm::.tget(q; :GOOG);'
        '.insert(q; [:AAPL 11 155]);'
        'a2::.tget(q; :AAPL);'
        '[;a;b;m;a2;(q@"px");(q?"seq")]'
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "[[:AAPL 10 150] [:MSFT 20 300] :undefined [:AAPL 11 155] [155 300] [11 20]]"

    # Composite key + rank-2 batch matrix upsert + O(1) lookup scaling
    t0 = time.monotonic()
    res2 = _run_kg(
        'n::5000;'
        't::.table(:{;"sym";!n;"seq";!n;"px";100+!n});'
        '.index(t; ["sym"]);'
        'rows::{.tget(t; x)}\'!n;'
        '[;(#rows);(rows@0);(rows@4999);(.tget(t; 999999))]',
        timeout=10.0,
    )
    elapsed = time.monotonic() - t0
    assert res2.returncode == 0, res2.stderr
    assert res2.stdout.strip() == "[5000 [0 0 100] [4999 4999 5099] :undefined]"
    assert elapsed < 3.0, f"5000 .tget lookups took {elapsed:.2f}s"

    # Composite key & error paths in KlongInterpreter
    k = KlongInterpreter()
    assert list(k(
        'c::.table(:{["a" [1 1 2]] ["b" ["x" "y" "x"]] ["v" [10 20 30]]});'
        '.index(c; ["a" "b"]);'
        '.tget(c; [1 "y"])'
    )) == [1, "y", 20]
    with pytest.raises(KlongTypeError):
        k('u::.table(:{["a" [1]]}); .tget(u; 1)')
    with pytest.raises(KlongShapeError):
        k('u::.table(:{["a" [1]]}); .index(u; ["a"]); .tget(u; [1 2])')
    with pytest.raises(KlongRangeError):
        k('u::.table(:{["a" [1]]}); .index(u; ["a"]); .tget(u; 0.0*1e308*10.0)')


# ---------------------------------------------------------------------------
# Window join (.wj)
# ---------------------------------------------------------------------------


def test_wj_relative_explicit_builtin_and_custom_aggs():
    res = _run_kg(
        'tr::.table(:{["sym" [:A :A :B :C]] ["ts" [10 25 10 10]] ["qty" [1 2 3 4]]});'
        'qt::.table(:{["sym" [:A :A :A :B]] ["ts" [5 10 20 15]] ["bid" [100 102 104 200]]});'
        'w::.wj(tr; qt; ["sym" "ts"]; [-5 5]; '
        '[;["cnt" :count "bid"] ["s" :sum "bid"] ["avgb" :avg "bid"] ["meanb" :mean "bid"] '
        '["minb" :min "bid"] ["maxb" :max "bid"] ["fb" :first "bid"] ["lb" :last "bid"] ["stdb" :std "bid"]]);'
        '[;(w@"cnt");(w@"s");(w@"avgb");(w@"meanb");(w@"minb");(w@"maxb");(w@"fb");(w@"lb");(w@"stdb")]'
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == (
        "[[2 1 1 0] [202 104 200 :undefined] [101.0 104.0 200.0 :undefined] "
        "[101.0 104.0 200.0 :undefined] [100 104 200 :undefined] [102 104 200 :undefined] "
        "[100 104 200 :undefined] [102 104 200 :undefined] [1.0 0.0 0.0 :undefined]]"
    )

    # Explicit per-row windows (list & 2xN matrix), unsorted right/left, dict aggs, custom lambda, overrides
    res2 = _run_kg(
        'tr::.table(:{["ts" [30 10 20]] ["bid" [1 2 3]]});'
        'qt::.table(:{["ts" [25 5 15 10]] ["bid" [40 10 30 20]]});'
        'w::.wj(tr; qt; "ts"; [[20 5 15] [30 10 10]]; :{;"bid";:sum;"cnt";[:count "bid"];"dbl";[;{+/x*2};"bid"]});'
        '[;(w@"bid");(w@"cnt");(w@"dbl")]'
    )
    assert res2.returncode == 0, res2.stderr
    # ts=30 win [20,30]->[40], ts=10 win [5,10]->[10,20], ts=20 win [15,10] (lo>hi empty)
    assert res2.stdout.strip() == "[[40 30 :undefined] [1 2 0] [80 60 []]]"

    # 2xN matrix windows + parity with pandas/NumPy in Python
    k = KlongInterpreter()
    # Duplicate out_col "px" should raise Shape error!
    with pytest.raises(KlongShapeError):
        k(
            'tr::.table(:{["ts" [10 20 30]]});'
            'qt::.table(:{["ts" [5 10 15 20 25 35]] ["px" [1.0 2.0 3.0 4.0 5.0 6.0]]});'
            '.wj(tr; qt; "ts"; [[5 15 25] [15 25 35]]; [;["px" :std] [:avg "px"]])'
        )
    out2 = k(
        'tr::.table(:{["ts" [10 20 30]]});'
        'qt::.table(:{["ts" [5 10 15 20 25 35]] ["px" [1.0 2.0 3.0 4.0 5.0 6.0]]});'
        'w::.wj(tr; qt; "ts"; [[5 15 25] [15 25 35]]; [;["sd" :std "px"] ["mu" :avg "px"]]);'
        '[;(w@"sd");(w@"mu")]'
    )
    assert np.allclose(list(out2[0]), [np.std([1, 2, 3]), np.std([3, 4, 5]), np.std([5, 6])])
    assert np.allclose(list(out2[1]), [2.0, 4.0, 5.5])


# ---------------------------------------------------------------------------
# Rolling aggregations (.mavg, .msum, .mstd)
# ---------------------------------------------------------------------------


def test_rolling_primitives_accuracy_edge_cases_and_numpy_parity():
    k = KlongInterpreter()

    # Exact partial-prefix values & NumPy parity
    xs = [2.0, 4.0, 5.0, 1.0, 9.0, 3.0, 7.0]
    for n in [1, 2, 3, 4, 10]:
        got_sum = list(k(f".msum({n}; {xs!r})".replace(",", "")))
        got_avg = list(k(f".mavg({n}; {xs!r})".replace(",", "")))
        got_std = list(k(f".mstd({n}; {xs!r})".replace(",", "")))
        for i in range(len(xs)):
            win = xs[max(0, i - n + 1) : i + 1]
            assert np.isclose(got_sum[i], sum(win)), (n, i)
            assert np.isclose(got_avg[i], np.mean(win)), (n, i)
            assert np.isclose(got_std[i], np.std(win, ddof=0)), (n, i)

    # Cancellation stress & shifted variance (would fail naive sliding algorithms)
    res_stress = _run_kg(
        '[;(.msum(2; [1e16 1.0 2.0]));(.msum(3; [1.0 1e16 2.0 -1e16]));(.mstd(2; 1000000000.0+[1.0 2.0 3.0]))]'
    )
    assert res_stress.returncode == 0, res_stress.stderr
    assert res_stress.stdout.strip() == "[[1e+16 1e+16 3.0] [1.0 1e+16 1.0000000000000004e+16 2.0] [0.0 0.5 0.5]]"

    # Strict NaN/Inf isolation & :undefined skipping & rank-2 leading axis
    res_edge = _run_kg(
        'nan::0.0*1e308*10.0; inf::1e308*10.0;'
        '[;(.mavg(2; [;1.0;nan;2.0;4.0]));'
        '(.msum(3; [;1.0;inf;2.0;3.0;4.0]));'
        '(.mstd(2; [;1.0;inf;2.0;4.0]));'
        '(.msum(2; [;1;:undefined;3;:undefined;:undefined;5]));'
        '(.mavg(2; [;:undefined;2;4]));'
        '(.msum(2; [[1 10] [2 20] [3 30]]));'
        '(.msum(2; []))]'
    )
    assert res_edge.returncode == 0, res_edge.stderr
    assert res_edge.stdout.strip() == (
        "[[1.0 nan nan 3.0] "
        "[1.0 inf inf inf 9.0] "
        "[0.0 nan nan 1.0] "
        "[1 1 3 3 :undefined 5] "
        "[:undefined 2.0 3.0] "
        "[[1 10] [3 30] [5 50]] "
        "[]]"
    )

    # Error cases
    with pytest.raises(KlongRangeError):
        k(".mavg(0; [1 2 3])")
    with pytest.raises(KlongRangeError):
        k(".msum(-2; [1 2 3])")
    with pytest.raises(KlongTypeError):
        k(".mstd(1.5; [1 2 3])")
    with pytest.raises(KlongTypeError):
        k(".mavg(2; 42)")
    with pytest.raises(KlongTypeError):
        k('.msum(2; ["a" "b"])')


def test_quant_adversarial_edge_cases():
    k = KlongInterpreter()
    # float64-specific 1e308 overflow checks (torch backend uses float32, max ~3.4e38)
    k_f64 = KlongInterpreter(backend="numpy")

    # 1. .mstd and .wj :std on large-spread finite floats ([1e308, -1e308]) -> NaN, never 0.0
    mstd_kg = _run_kg('[;(.mstd(2; [1e308 -1e308 1.0]));(.mstd(2; [1e308 1e308 -1e308]))]')
    assert mstd_kg.returncode == 0, mstd_kg.stderr
    assert mstd_kg.stdout.strip() == "[[0.0 nan nan] [0.0 0.0 nan]]"

    mstd_py = list(k_f64(".mstd(2; [1e308 -1e308 1.0])"))
    assert mstd_py[0] == 0.0
    assert np.isnan(mstd_py[1])
    assert np.isnan(mstd_py[2])

    wj_std = k_f64(
        'l::.table(:{["ts" [1]]});'
        'r::.table(:{["ts" [1 1]] ["v" [1e308 -1e308]]});'
        '.wj(l; r; "ts"; [0 0]; [;[:std "v"]])@"v"'
    )
    assert len(wj_std) == 1 and np.isnan(wj_std[0])

    # 2. Int vs Flt precision near 2^63 in .aj and .wj
    p63_kg = _run_kg(
        'l::.table(:{["ts" [9223372036854775807 9223372036854775797]]});'
        'r::.table(:{["ts" [9223372036854775808.0]] ["v" [99]]});'
        'l2::.table(:{["ts" [9223372036854775808.0]]});'
        'r2::.table(:{["ts" [9223372036854775807]] ["v" [77]]});'
        '[;(.aj(l; r; "ts")@"v");(.wj(l; r; "ts"; [0 0]; [;[:count "v"]])@"v");'
        '(.aj(l2; r2; "ts")@"v");(.wj(l2; r2; "ts"; [0 0]; [;[:count "v"]])@"v");'
        '(.wj(l2; r2; "ts"; [-2048 0]; [;[:count "v"]])@"v")]'
    )
    assert p63_kg.returncode == 0, p63_kg.stderr
    assert p63_kg.stdout.strip() == "[[:undefined :undefined] [0 0] [77] [0] [1]]"

    p63_py = k(
        'l::.table(:{["ts" [9223372036854775807]]});'
        'r::.table(:{["ts" [9223372036854775808.0]] ["v" [99]]});'
        '[;(.aj(l; r; "ts")@"v");(.wj(l; r; "ts"; [0 0]; [;[:count "v"]])@"v")]'
    )
    assert isinstance(p63_py[0][0], KGUndefined)
    assert list(p63_py[1]) == [0]

    # 3. -0.0 vs +0.0 timestamp equality and tie-breaking in .aj and .wj
    z_kg = _run_kg(
        'la::.table(:{;"ts";[-0.0]});'
        'ra::.table(:{;"ts";[0.0];"v";[42]});'
        'lt::.table(:{;"k";[:A :A];"ts";[0.0 -0.0]});'
        'rt::.table(:{;"k";[:A :A];"ts";[0.0 -0.0];"v";[10 20]});'
        '[;(.aj(la; ra; "ts")@"v");(.aj(lt; rt; ["k" "ts"])@"v");'
        '(.wj(la; ra; "ts"; [-0.0 -0.0]; [;[:count "v"]])@"v")]'
    )
    assert z_kg.returncode == 0, z_kg.stderr
    assert z_kg.stdout.strip() == "[[42] [20 20] [1]]"

    # 4. .msum integer overflow promotes to BigInt
    msum_kg = _run_kg(
        '[;(.msum(2; [9223372036854775807 1]));'
        '(.msum(5; [9223372036854775807 1]));'
        '(.msum(2; [[9223372036854775807 10] [1 20]]))]'
    )
    assert msum_kg.returncode == 0, msum_kg.stderr
    assert msum_kg.stdout.strip() == (
        "[[9223372036854775807 9223372036854775808] "
        "[9223372036854775807 9223372036854775808] "
        "[[9223372036854775807 10] [9223372036854775808 30]]]"
    )
    assert list(k(".msum(2; [9223372036854775807 1])")) == [9223372036854775807, 9223372036854775808]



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
