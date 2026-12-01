"""Opaque-box E2E tests for R2 quant primitives: .aj, .wj, .mavg, .msum, .mstd."""
import json
import math
import subprocess

import numpy as np
import pytest

from klongpy.core import KLONG_UNDEFINED
from klongpy.errors import (
    KlongArityError,
    KlongRangeError,
    KlongShapeError,
    KlongTypeError,
)


# ---------------------------------------------------------------------------
# Helpers & exact Python reference oracles
# ---------------------------------------------------------------------------


def _normalize_klong_val(val):
    """Convert KlongInterpreter outputs (NumPy scalars/arrays, KLONG_UNDEFINED) to Python types."""
    if val is KLONG_UNDEFINED:
        return None
    if isinstance(val, np.ndarray):
        return [_normalize_klong_val(item) for item in val.tolist()]
    if isinstance(val, np.generic):
        return _normalize_klong_val(val.item())
    if isinstance(val, list):
        return [_normalize_klong_val(item) for item in val]
    if isinstance(val, dict):
        return {k: _normalize_klong_val(v) for k, v in val.items()}
    return val


def _py_asof_join(left_rows, right_rows, eq_keys, time_col, left_cols=None, right_cols=None):
    """Exact Python reference oracle for backward as-of join with tie-last stability."""
    groups = {}
    for idx, row in enumerate(right_rows):
        key = tuple(row[k] for k in eq_keys)
        groups.setdefault(key, []).append((row[time_col], idx, row))
    for grp in groups.values():
        grp.sort(key=lambda item: (item[0], item[1]))

    if left_cols is None:
        left_cols = list(left_rows[0].keys()) if left_rows else []
    if right_cols is None:
        right_cols = list(right_rows[0].keys()) if right_rows else []
    shared_non_key = [c for c in left_cols if c not in eq_keys and c != time_col and c in right_cols]
    extra_right = [c for c in right_cols if c not in eq_keys and c != time_col and c not in left_cols]

    out = []
    for lrow in left_rows:
        key = tuple(lrow[k] for k in eq_keys)
        ltime = lrow[time_col]
        grp = groups.get(key, [])
        best = None
        for rtime, _idx, rrow in grp:
            if rtime <= ltime:
                best = rrow
            else:
                break
        merged = dict(lrow)
        for col in shared_non_key:
            merged[col] = best[col] if best is not None else None
        for col in extra_right:
            merged[col] = best[col] if best is not None else None
        out.append(merged)
    return out


def _py_window_join(left_rows, right_rows, eq_keys, time_col, windows, aggs):
    """Exact Python reference oracle for inclusive [begin, end] window join."""
    begins, ends = windows
    groups = {}
    for idx, row in enumerate(right_rows):
        key = tuple(row[k] for k in eq_keys)
        groups.setdefault(key, []).append((row[time_col], idx, row))
    for grp in groups.values():
        grp.sort(key=lambda item: (item[0], item[1]))

    out = []
    for i, lrow in enumerate(left_rows):
        key = tuple(lrow[k] for k in eq_keys)
        w0 = begins[i]
        w1 = ends[i]
        matched = [r for t, _idx, r in groups.get(key, []) if w0 <= t <= w1]
        merged = dict(lrow)
        for out_col, in_col, op_name in aggs:
            if op_name == "count":
                merged[out_col] = len(matched)
                continue
            if not matched:
                merged[out_col] = None
                continue
            vals = [r[in_col] for r in matched]
            if op_name == "min":
                merged[out_col] = min(vals)
            elif op_name == "max":
                merged[out_col] = max(vals)
            elif op_name == "sum":
                merged[out_col] = sum(vals)
            elif op_name in ("avg", "mean"):
                merged[out_col] = sum(vals) / len(vals)
            elif op_name == "first":
                merged[out_col] = vals[0]
            elif op_name == "last":
                merged[out_col] = vals[-1]
            elif op_name == "std":
                mean = sum(vals) / len(vals)
                merged[out_col] = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
            else:
                raise ValueError(f"unknown op_name: {op_name}")
        out.append(merged)
    return out


def _py_mavg(w, xs):
    out = []
    for i in range(len(xs)):
        win = xs[max(0, i - w + 1) : i + 1]
        out.append(sum(win) / len(win))
    return out


def _py_msum(w, xs):
    out = []
    for i in range(len(xs)):
        win = xs[max(0, i - w + 1) : i + 1]
        out.append(sum(win))
    return out


def _py_mstd(w, xs):
    out = []
    for i in range(len(xs)):
        win = xs[max(0, i - w + 1) : i + 1]
        mean = sum(win) / len(win)
        var = sum((v - mean) ** 2 for v in win) / len(win)
        out.append(math.sqrt(var))
    return out


def _klong_literal(val):
    if val is None:
        return ":undefined"
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    if isinstance(val, str):
        escaped = val.replace('"', '""')
        return f'"{escaped}"'
    if isinstance(val, (list, tuple)):
        if not val:
            return "[]"
        inner = ";".join(_klong_literal(item) for item in val)
        return f"[;{inner}]"
    raise TypeError(f"unsupported literal: {val!r}")


def _klong_table_expr(name, cols):
    if not cols:
        raise ValueError("table needs at least one column")
    pairs = []
    for col_name, col_vals in cols.items():
        pairs.append(f'"{col_name}";{_klong_literal(col_vals)}')
    return f"{name}::.table(:{{;{';'.join(pairs)}}})"


def _run_kg_json(run_kg, setup, expr):
    program = f"{setup};.p(.json({expr}))" if setup else f".p(.json({expr}))"
    proc = run_kg(program, check=True)
    return json.loads(proc.stdout.splitlines()[0])


def _run_py(klong_interp, setup, expr):
    k = klong_interp(strict=2)
    program = f"{setup};{expr}" if setup else expr
    return _normalize_klong_val(k(program))


# ---------------------------------------------------------------------------
# F4: .aj (Backward As-Of Join) — Tier 1 (Happy Path & Benchmark)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_aj_tier1_multikey_cli_and_python_parity(run_kg, klong_interp):
    left_cols = {
        "sym": ["AAPL", "MSFT", "AAPL", "AAPL", "GOOG", "MSFT"],
        "ts": [100, 105, 120, 150, 200, 90],
        "qty": [10, 20, 30, 40, 50, 60],
    }
    right_cols = {
        "sym": ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT"],
        "ts": [110, 120, 140, 100, 200],
        "bid": [150, 151, 155, 300, 310],
    }
    left_rows = [
        {"sym": left_cols["sym"][i], "ts": left_cols["ts"][i], "qty": left_cols["qty"][i]}
        for i in range(len(left_cols["sym"]))
    ]
    right_rows = [
        {"sym": right_cols["sym"][i], "ts": right_cols["ts"][i], "bid": right_cols["bid"][i]}
        for i in range(len(right_cols["sym"]))
    ]
    expected = _py_asof_join(left_rows, right_rows, ["sym"], "ts")

    setup = (
        f'{_klong_table_expr("l", left_cols)};'
        f'{_klong_table_expr("r", right_cols)};'
        'j::.aj(l;r;["sym" "ts"])'
    )
    expr = '[;(#j);(.schema(j));(j@"sym");(j@"ts");(j@"qty");(j@"bid")]'

    cli_out = _run_kg_json(run_kg, setup, expr)
    py_out = _run_py(klong_interp, setup, expr)

    assert cli_out == py_out
    assert cli_out[0] == len(left_rows)
    assert cli_out[1] == ["sym", "ts", "qty", "bid"]
    assert cli_out[2] == [r["sym"] for r in expected]
    assert cli_out[3] == [r["ts"] for r in expected]
    assert cli_out[4] == [r["qty"] for r in expected]
    assert cli_out[5] == [r["bid"] for r in expected]


@pytest.mark.tier1
def test_aj_tier1_single_string_time_key(run_kg, klong_interp):
    setup = (
        'l::.table(:{;"ts";[5 10 15 20 25];"id";[1 2 3 4 5]});'
        'r::.table(:{;"ts";[10 20];"px";[100 200]});'
        'j::.aj(l;r;"ts")'
    )
    expr = '[;(j@"id");(j@"px")]'
    cli_out = _run_kg_json(run_kg, setup, expr)
    py_out = _run_py(klong_interp, setup, expr)

    assert cli_out == [[1, 2, 3, 4, 5], [None, 100, 100, 200, 200]]
    assert py_out == cli_out


@pytest.mark.tier1
def test_aj_tier1_right_column_override_and_extra_columns(run_kg, klong_interp):
    setup = (
        'l::.table(:{;"sym";["A" "A" "B"];"ts";[10 20 10];"px";[1 2 3];"qty";[11 22 33]});'
        'r::.table(:{;"sym";["A" "A"];"ts";[5 15];"px";[101 102];"bid";[99 98];"ask";[105 106]});'
        'j::.aj(l;r;["sym" "ts"])'
    )
    expr = '[;(.schema(j));(j@"px");(j@"qty");(j@"bid");(j@"ask")]'
    cli_out = _run_kg_json(run_kg, setup, expr)
    py_out = _run_py(klong_interp, setup, expr)

    assert cli_out == [
        ["sym", "ts", "px", "qty", "bid", "ask"],
        [101, 102, None],
        [11, 22, 33],
        [99, 98, None],
        [105, 106, None],
    ]
    assert py_out == cli_out


@pytest.mark.tier1
def test_aj_tier1_tie_last_stability_on_duplicate_timestamps(run_kg, klong_interp):
    setup = (
        'l::.table(:{;"sym";["AAPL" "AAPL" "AAPL"];"ts";[100 120 150];"seq";[1 2 3]});'
        'r::.table(:{;"sym";["AAPL" "AAPL" "AAPL" "AAPL"];"ts";[120 120 120 200];"bid";[150 151 152 999];"src";[1 2 3 4]});'
        'j::.aj(l;r;["sym" "ts"])'
    )
    expr = '[;(j@"bid");(j@"src")]'
    cli_out = _run_kg_json(run_kg, setup, expr)
    py_out = _run_py(klong_interp, setup, expr)

    assert cli_out == [[None, 152, 152], [None, 3, 3]]
    assert py_out == cli_out


@pytest.mark.tier1
@pytest.mark.benchmark
def test_aj_tier1_bench_quant_throughput_and_parity(repo_root, kg_bin, python_bin, tmp_path):
    out_json = tmp_path / "bench_quant.json"
    script = repo_root / "native" / "scripts" / "bench_quant.py"
    proc = subprocess.run(
        [python_bin, str(script), "--kg", str(kg_bin), "--json", str(out_json)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"bench_quant.py failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    report = json.loads(out_json.read_text(encoding="utf-8"))
    by_size = {(c["trades"], c["quotes"], c["syms"]): c for c in report["asof_join"]}
    assert (10000, 100000, 100) in by_size
    assert (50000, 500000, 500) in by_size

    big = by_size[(50000, 500000, 500)]
    assert int(big["bid_sum"]) == 512475000
    assert big["kg_ms"] <= 3.2, f".aj 50k x 500k took {big['kg_ms']} ms (target <= 3.2 ms)"
    assert big["kg_trades_s"] >= 15_000_000, (
        f".aj throughput {big['kg_trades_s']} trades/s (target >= 15,000,000 trades/s)"
    )


# ---------------------------------------------------------------------------
# F4: .aj (Backward As-Of Join) — Tier 2 (Boundary, Corner & Negative)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_aj_tier2_self_join_identity(run_kg, klong_interp):
    setup = (
        't::.table(:{;"sym";["A" "B" "A" "B"];"ts";[10 15 20 30];"px";[101 201 102 202]});'
        'j::.aj(t;t;["sym" "ts"])'
    )
    expr = '[;(#j);(.schema(j));(j@"sym");(j@"ts");(j@"px")]'
    cli_out = _run_kg_json(run_kg, setup, expr)
    py_out = _run_py(klong_interp, setup, expr)

    assert cli_out == [4, ["sym", "ts", "px"], ["A", "B", "A", "B"], [10, 15, 20, 30], [101, 201, 102, 202]]
    assert py_out == cli_out


@pytest.mark.tier2
def test_aj_tier2_empty_left_and_empty_right_tables(run_kg, klong_interp):
    setup_empty_left = (
        'l::.table(:{;"sym";[];"ts";[];"qty";[]});'
        'r::.table(:{;"sym";["A"];"ts";[10];"bid";[99]});'
        'j::.aj(l;r;["sym" "ts"])'
    )
    expr_empty_left = '[;(#j);(.schema(j))]'

    left_rows = [
        {"sym": "A", "ts": 10, "qty": 5, "bid": 1},
        {"sym": "B", "ts": 20, "qty": 6, "bid": 2},
    ]
    expected_empty_left = _py_asof_join(
        [],
        [{"sym": "A", "ts": 10, "bid": 99}],
        ["sym"],
        "ts",
        left_cols=["sym", "ts", "qty"],
        right_cols=["sym", "ts", "bid"],
    )
    expected_empty_right = _py_asof_join(
        left_rows,
        [],
        ["sym"],
        "ts",
        left_cols=["sym", "ts", "qty", "bid"],
        right_cols=["sym", "ts", "bid", "ask"],
    )
    assert expected_empty_left == []

    setup_empty_right = (
        'l::.table(:{;"sym";["A" "B"];"ts";[10 20];"qty";[5 6];"bid";[1 2]});'
        'r::.table(:{;"sym";[];"ts";[];"bid";[];"ask";[]});'
        'j::.aj(l;r;["sym" "ts"])'
    )
    expr_empty_right = '[;(#j);(.schema(j));(j@"qty");(j@"bid");(j@"ask")]'

    assert _run_kg_json(run_kg, setup_empty_left, expr_empty_left) == [0, ["sym", "ts", "qty", "bid"]]
    assert _run_py(klong_interp, setup_empty_left, expr_empty_left) == [0, ["sym", "ts", "qty", "bid"]]

    cli_right = _run_kg_json(run_kg, setup_empty_right, expr_empty_right)
    py_right = _run_py(klong_interp, setup_empty_right, expr_empty_right)
    assert cli_right == [
        len(expected_empty_right),
        ["sym", "ts", "qty", "bid", "ask"],
        [r["qty"] for r in expected_empty_right],
        [r["bid"] for r in expected_empty_right],
        [r["ask"] for r in expected_empty_right],
    ]
    assert py_right == cli_right


@pytest.mark.tier2
def test_aj_tier2_unsorted_right_timestamps(run_kg, klong_interp):
    left_cols = {"sym": ["A", "A", "A", "B", "B"], "ts": [5, 15, 25, 10, 35], "id": [1, 2, 3, 4, 5]}
    right_cols = {
        "sym": ["B", "A", "A", "B", "A"],
        "ts": [30, 20, 10, 10, 20],
        "bid": [300, 200, 100, 150, 250],
    }
    left_rows = [{"sym": left_cols["sym"][i], "ts": left_cols["ts"][i], "id": left_cols["id"][i]} for i in range(5)]
    right_rows = [{"sym": right_cols["sym"][i], "ts": right_cols["ts"][i], "bid": right_cols["bid"][i]} for i in range(5)]
    expected = _py_asof_join(left_rows, right_rows, ["sym"], "ts")

    setup = (
        f'{_klong_table_expr("l", left_cols)};'
        f'{_klong_table_expr("r", right_cols)};'
        'j::.aj(l;r;["sym" "ts"])'
    )
    expr = '[;(j@"id");(j@"bid")]'
    cli_out = _run_kg_json(run_kg, setup, expr)
    py_out = _run_py(klong_interp, setup, expr)

    assert cli_out == [[1, 2, 3, 4, 5], [r["bid"] for r in expected]]
    assert py_out == cli_out


@pytest.mark.tier2
def test_aj_tier2_nan_timestamp_rejected(run_kg, klong_interp):
    k = klong_interp(strict=2)
    for expr in (
        'nan::0.0*(1e308*10); l::.table(:{;"ts";[1.0];"v";[1]}); r::.table(:{;"ts";[;nan];"b";[2]}); .aj(l;r;"ts")',
        'nan::0.0*(1e308*10); l::.table(:{;"ts";[;nan];"v";[1]}); r::.table(:{;"ts";[1.0];"b";[2]}); .aj(l;r;"ts")',
    ):
        proc = run_kg(expr)
        assert proc.returncode == 1
        assert "range error" in proc.stderr.lower()
        with pytest.raises(KlongRangeError):
            k(expr)


@pytest.mark.tier2
def test_aj_tier2_invalid_arity_types_missing_and_duplicate_keys(run_kg, klong_interp):
    k = klong_interp(strict=2)
    setup = (
        'l::.table(:{;"sym";["A"];"ts";[10];"qty";[1]});'
        'r::.table(:{;"sym";["A"];"ts";[10];"bid";[2]});'
    )
    k(setup + "1")

    cases = [
        ('.aj()', KlongArityError, "arity error"),
        ('.aj(l)', KlongArityError, "arity error"),
        ('.aj(l;r)', KlongArityError, "arity error"),
        ('.aj(1;r;"ts")', KlongTypeError, "type error"),
        ('.aj(l;1;"ts")', KlongTypeError, "type error"),
        ('.aj(l;r;:ts)', KlongTypeError, "type error"),
        ('.aj(l;r;["sym" :ts])', KlongTypeError, "type error"),
        ('.aj(l;r;[])', KlongRangeError, "range error"),
        ('.aj(l;r;["missing" "ts"])', KlongRangeError, "range error"),
        ('.aj(l;r;["sym" "missing_ts"])', KlongRangeError, "range error"),
        ('.aj(l;r;["sym" "sym" "ts"])', KlongShapeError, "shape error"),
    ]
    for call_expr, exc_cls, err_prefix in cases:
        with pytest.raises(exc_cls):
            k(call_expr)
        proc = run_kg(setup + call_expr)
        assert proc.returncode == 1
        assert err_prefix in proc.stderr.lower(), f"{call_expr}: stderr was {proc.stderr!r}"


# ---------------------------------------------------------------------------
# F5: .wj (Window Join) — Tier 1 (Happy Path)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_wj_tier1_single_and_multikey_single_agg(run_kg, klong_interp):
    single_setup = (
        'l::.table(:{;"ts";[10 30];"id";[1 2]});'
        'r::.table(:{;"ts";[5 10 15 25 30 40];"bid";[100 110 120 200 210 220]});'
        'w::[;(l@"ts")-5;(l@"ts")+5];'
        'j::.wj(l;r;"ts";w;[;["sum_bid" :sum "bid"]])'
    )
    single_expr = '[;(.schema(j));(j@"id");(j@"sum_bid")]'

    multi_setup = (
        'l::.table(:{;"sym";["A" "B"];"ts";[20 20];"id";[1 2]});'
        'r::.table(:{;"sym";["A" "A" "B" "B"];"ts";[15 25 18 50];"bid";[10 20 30 40]});'
        'w::[;(l@"ts")-5;(l@"ts")+5];'
        'j::.wj(l;r;["sym" "ts"];w;[;["sum_bid" :sum "bid"]])'
    )
    multi_expr = '[;(j@"id");(j@"sum_bid")]'

    assert _run_py(klong_interp, single_setup, single_expr) == [["ts", "id", "sum_bid"], [1, 2], [330, 410]]
    assert _run_kg_json(run_kg, single_setup, single_expr) == [["ts", "id", "sum_bid"], [1, 2], [330, 410]]
    assert _run_py(klong_interp, multi_setup, multi_expr) == [[1, 2], [30, 30]]
    assert _run_kg_json(run_kg, multi_setup, multi_expr) == [[1, 2], [30, 30]]


@pytest.mark.tier1
def test_wj_tier1_multiple_aggregations(run_kg, klong_interp):
    setup = (
        'l::.table(:{;"sym";["A" "A"];"ts";[10 30]});'
        'r::.table(:{;"sym";["A" "A" "A" "A"];"ts";[8 10 12 30];"bid";[10 20 30 40]});'
        'w::[;(l@"ts")-2;(l@"ts")+2];'
        'aggs::[;["min_bid" :min "bid"];["max_bid" :max "bid"];["sum_bid" :sum "bid"];'
        '["avg_bid" :avg "bid"];["mean_bid" :mean "bid"];["cnt_bid" :count "bid"];'
        '["first_bid" :first "bid"];["last_bid" :last "bid"];["std_bid" :std "bid"]];'
        'j::.wj(l;r;["sym" "ts"];w;aggs)'
    )
    expr = (
        '[;(.schema(j));(j@"min_bid");(j@"max_bid");(j@"sum_bid");(j@"avg_bid");'
        '(j@"mean_bid");(j@"cnt_bid");(j@"first_bid");(j@"last_bid");(j@"std_bid")]'
    )
    py_out = _run_py(klong_interp, setup, expr)
    cli_out = _run_kg_json(run_kg, setup, expr)

    expected_schema = [
        "sym", "ts", "min_bid", "max_bid", "sum_bid", "avg_bid",
        "mean_bid", "cnt_bid", "first_bid", "last_bid", "std_bid",
    ]
    for out in (py_out, cli_out):
        assert out[0] == expected_schema
        assert out[1] == [10, 40]
        assert out[2] == [30, 40]
        assert out[3] == [60, 40]
        np.testing.assert_allclose(out[4], [20.0, 40.0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out[5], [20.0, 40.0], rtol=1e-12, atol=1e-12)
        assert out[6] == [3, 1]
        assert out[7] == [10, 40]
        assert out[8] == [30, 40]
        np.testing.assert_allclose(out[9], [math.sqrt(200.0 / 3.0), 0.0], rtol=1e-12, atol=1e-12)


@pytest.mark.tier1
def test_wj_tier1_inclusive_window_boundaries(run_kg, klong_interp):
    explicit_setup = (
        'l::.table(:{;"sym";["A"];"ts";[100]});'
        'r::.table(:{;"sym";["A" "A" "A" "A" "A"];"ts";[89 90 100 110 111];"bid";[1 2 4 8 16]});'
        'w::[;(l@"ts")-10;(l@"ts")+10];'
        'j::.wj(l;r;["sym" "ts"];w;[;["sum_bid" :sum "bid"];["cnt_bid" :count "bid"]])'
    )
    rel_setup = (
        'l::.table(:{;"sym";["A"];"ts";[100]});'
        'r::.table(:{;"sym";["A" "A" "A" "A" "A"];"ts";[89 90 100 110 111];"bid";[1 2 4 8 16]});'
        'j::.wj(l;r;["sym" "ts"];[-10 10];[;["sum_bid" :sum "bid"];["cnt_bid" :count "bid"]])'
    )
    expr = '[;(j@"sum_bid");(j@"cnt_bid")]'
    for setup in (explicit_setup, rel_setup):
        assert _run_py(klong_interp, setup, expr) == [[14], [3]]
        assert _run_kg_json(run_kg, setup, expr) == [[14], [3]]


@pytest.mark.tier1
def test_wj_tier1_cli_and_python_parity(run_kg, klong_interp):
    setup = (
        'l::.table(:{;"sym";["X" "Y" "X"];"ts";[100 100 200];"qty";[1 2 3]});'
        'r::.table(:{;"sym";["X" "X" "Y" "Y" "X"];"ts";[95 105 99 101 195];"px";[10 20 30 40 50]});'
        'w::[;[90 98 190];[110 102 205]];'
        'j::.wj(l;r;["sym" "ts"];w;[;["min_px" :min "px"];["max_px" :max "px"];[;"dbl_px";{+/x*2};"px"]])'
    )
    expr = '[;(.schema(j));(j@"qty");(j@"min_px");(j@"max_px");(j@"dbl_px")]'
    py_out = _run_py(klong_interp, setup, expr)
    cli_out = _run_kg_json(run_kg, setup, expr)
    assert py_out == cli_out
    assert cli_out == [
        ["sym", "ts", "qty", "min_px", "max_px", "dbl_px"],
        [1, 2, 3],
        [10, 30, 50],
        [20, 40, 50],
        [60, 140, 100],
    ]

    dict_setup = (
        'l::.table(:{;"sym";["X" "Y"];"ts";[100 100]});'
        'r::.table(:{;"sym";["X" "X" "Y"];"ts";[95 105 99];"px";[10 20 30]});'
        'j::.wj(l;r;["sym" "ts"];[-10 10];:{;"px";:last;"cnt";[:count "px"]})'
    )
    dict_expr = '[;(.schema(j));(j@"px");(j@"cnt")]'
    assert _run_py(klong_interp, dict_setup, dict_expr) == [["sym", "ts", "px", "cnt"], [20, 30], [2, 1]]
    assert _run_kg_json(run_kg, dict_setup, dict_expr) == [["sym", "ts", "px", "cnt"], [20, 30], [2, 1]]


@pytest.mark.tier1
def test_wj_tier1_multisymbol_dataset_vs_python_oracle(run_kg, klong_interp):
    syms = ["AAPL", "MSFT", "GOOG"]
    left_rows = [{"sym": syms[i % 3], "ts": 1000 + i * 25, "trade_id": i} for i in range(18)]
    right_rows = [
        {"sym": syms[i % 3], "ts": 980 + i * 10, "bid": 100 + (i * 7) % 50}
        for i in range(60)
    ]
    begins = [row["ts"] - 20 for row in left_rows]
    ends = [row["ts"] + 15 for row in left_rows]
    aggs = [
        ("min_bid", "bid", "min"),
        ("max_bid", "bid", "max"),
        ("sum_bid", "bid", "sum"),
        ("avg_bid", "bid", "avg"),
        ("cnt_bid", "bid", "count"),
        ("std_bid", "bid", "std"),
    ]
    expected = _py_window_join(left_rows, right_rows, ["sym"], "ts", (begins, ends), aggs)

    left_cols = {k: [r[k] for r in left_rows] for k in ("sym", "ts", "trade_id")}
    right_cols = {k: [r[k] for r in right_rows] for k in ("sym", "ts", "bid")}
    setup = (
        f'{_klong_table_expr("l", left_cols)};'
        f'{_klong_table_expr("r", right_cols)};'
        f'w::[;{_klong_literal(begins)};{_klong_literal(ends)}];'
        'aggs::[;["min_bid" :min "bid"];["max_bid" :max "bid"];["sum_bid" :sum "bid"];'
        '["avg_bid" :avg "bid"];["cnt_bid" :count "bid"];["std_bid" :std "bid"]];'
        'j::.wj(l;r;["sym" "ts"];w;aggs)'
    )
    expr = '[;(j@"trade_id");(j@"min_bid");(j@"max_bid");(j@"sum_bid");(j@"cnt_bid");(j@"avg_bid");(j@"std_bid")]'
    py_out = _run_py(klong_interp, setup, expr)
    cli_out = _run_kg_json(run_kg, setup, expr)
    for out in (py_out, cli_out):
        assert out[0] == [r["trade_id"] for r in expected]
        assert out[1] == [r["min_bid"] for r in expected]
        assert out[2] == [r["max_bid"] for r in expected]
        assert out[3] == [r["sum_bid"] for r in expected]
        assert out[4] == [r["cnt_bid"] for r in expected]
        np.testing.assert_allclose(out[5], [r["avg_bid"] for r in expected], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out[6], [r["std_bid"] for r in expected], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# F5: .wj (Window Join) — Tier 2 (Boundary, Corner & Negative)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_wj_tier2_empty_window_yields_undefined(run_kg, klong_interp):
    setup = (
        'l::.table(:{;"sym";["A" "B" "C"];"ts";[100 100 100]});'
        'r::.table(:{;"sym";["A" "A"];"ts";[50 200];"bid";[10 20]});'
        'w::[;[90 90 90];[110 110 110]];'
        'aggs::[;["sum_bid" :sum "bid"];["avg_bid" :avg "bid"];["min_bid" :min "bid"];'
        '["last_bid" :last "bid"];["std_bid" :std "bid"];["cnt_bid" :count "bid"];[;"fn_bid";{+/x};"bid"]];'
        'j::.wj(l;r;["sym" "ts"];w;aggs)'
    )
    expr = '[;(j@"sum_bid");(j@"avg_bid");(j@"min_bid");(j@"last_bid");(j@"std_bid");(j@"cnt_bid");(j@"fn_bid")]'
    expected = [
        [None, None, None],
        [None, None, None],
        [None, None, None],
        [None, None, None],
        [None, None, None],
        [0, 0, 0],
        [[], [], []],
    ]
    assert _run_py(klong_interp, setup, expr) == expected
    assert _run_kg_json(run_kg, setup, expr) == expected


@pytest.mark.tier2
def test_wj_tier2_empty_left_and_empty_right_tables(run_kg, klong_interp):
    setup_empty_left = (
        'l::.table(:{;"sym";[];"ts";[];"qty";[]});'
        'r::.table(:{;"sym";["A"];"ts";[10];"bid";[99]});'
        'w::[;[];[]];'
        'j::.wj(l;r;["sym" "ts"];w;[;["sum_bid" :sum "bid"];["cnt_bid" :count "bid"]])'
    )
    expr_empty_left = '[;(#j);(.schema(j))]'

    setup_empty_right = (
        'l::.table(:{;"sym";["A" "B"];"ts";[10 20];"qty";[1 2]});'
        'r::.table(:{;"sym";[];"ts";[];"bid";[]});'
        'w::[;[5 15];[15 25]];'
        'j::.wj(l;r;["sym" "ts"];w;[;["sum_bid" :sum "bid"];["cnt_bid" :count "bid"]])'
    )
    expr_empty_right = '[;(#j);(.schema(j));(j@"sum_bid");(j@"cnt_bid")]'

    expected_empty_right = _py_window_join(
        [{"sym": "A", "ts": 10, "qty": 1}, {"sym": "B", "ts": 20, "qty": 2}],
        [],
        ["sym"],
        "ts",
        ([5, 15], [15, 25]),
        [("sum_bid", "bid", "sum"), ("cnt_bid", "bid", "count")],
    )

    assert _run_py(klong_interp, setup_empty_left, expr_empty_left) == [0, ["sym", "ts", "qty", "sum_bid", "cnt_bid"]]
    assert _run_kg_json(run_kg, setup_empty_left, expr_empty_left) == [0, ["sym", "ts", "qty", "sum_bid", "cnt_bid"]]
    expected_right_out = [
        len(expected_empty_right),
        ["sym", "ts", "qty", "sum_bid", "cnt_bid"],
        [r["sum_bid"] for r in expected_empty_right],
        [r["cnt_bid"] for r in expected_empty_right],
    ]
    assert _run_py(klong_interp, setup_empty_right, expr_empty_right) == expected_right_out
    assert _run_kg_json(run_kg, setup_empty_right, expr_empty_right) == expected_right_out


@pytest.mark.tier2
def test_wj_tier2_unsorted_right_timestamps(run_kg, klong_interp):
    setup = (
        'l::.table(:{;"sym";["A" "A"];"ts";[20 50]});'
        'r::.table(:{;"sym";["A" "A" "A" "A"];"ts";[55 15 45 25];"bid";[400 100 300 200]});'
        'w::[;[10 40];[30 60]];'
        'j::.wj(l;r;["sym" "ts"];w;[;["sum_bid" :sum "bid"];["max_bid" :max "bid"];["first_bid" :first "bid"];["last_bid" :last "bid"]])'
    )
    expr = '[;(j@"sum_bid");(j@"max_bid");(j@"first_bid");(j@"last_bid")]'
    assert _run_py(klong_interp, setup, expr) == [[300, 700], [200, 400], [100, 300], [200, 400]]
    assert _run_kg_json(run_kg, setup, expr) == [[300, 700], [200, 400], [100, 300], [200, 400]]


@pytest.mark.tier2
def test_wj_tier2_reversed_and_length_mismatched_windows(run_kg, klong_interp):
    k = klong_interp(strict=2)
    setup = (
        'l::.table(:{;"sym";["A" "A"];"ts";[10 20]});'
        'r::.table(:{;"sym";["A"];"ts";[15];"bid";[100]});'
    )
    k(setup + "1")

    # Documented .wj contract treats lo > hi (reversed bounds) as an empty window:
    # :undefined for built-in value aggs and 0 for :count.
    rev_explicit_setup = setup + 'j::.wj(l;r;["sym" "ts"];[;[20 15];[10 25]];[;["sum_bid" :sum "bid"];["cnt_bid" :count "bid"]])'
    rev_expr = '[;(j@"sum_bid");(j@"cnt_bid")]'
    expected_rev = _py_window_join(
        [{"sym": "A", "ts": 10}, {"sym": "A", "ts": 20}],
        [{"sym": "A", "ts": 15, "bid": 100}],
        ["sym"],
        "ts",
        ([20, 15], [10, 25]),
        [("sum_bid", "bid", "sum"), ("cnt_bid", "bid", "count")],
    )
    expected_rev_out = [
        [r["sum_bid"] for r in expected_rev],
        [r["cnt_bid"] for r in expected_rev],
    ]
    assert _run_py(klong_interp, rev_explicit_setup, rev_expr) == expected_rev_out
    assert _run_kg_json(run_kg, rev_explicit_setup, rev_expr) == expected_rev_out

    rev_rel_setup = setup + 'j::.wj(l;r;["sym" "ts"];[5 -5];[;["sum_bid" :sum "bid"];["cnt_bid" :count "bid"]])'
    assert _run_py(klong_interp, rev_rel_setup, rev_expr) == [[None, None], [0, 0]]
    assert _run_kg_json(run_kg, rev_rel_setup, rev_expr) == [[None, None], [0, 0]]

    for bad_expr, exc_cls, err_words in (
        ('.wj(l;r;["sym" "ts"];[;[5];[15 25]];[;["sum_bid" :sum "bid"]])', KlongShapeError, ("shape error",)),
        ('.wj(l;r;["sym" "ts"];[1 2 3];[;["sum_bid" :sum "bid"]])', KlongShapeError, ("shape error",)),
        ('.wj(l;r;["sym" "ts"];42;[;["sum_bid" :sum "bid"]])', KlongTypeError, ("type error",)),
    ):
        with pytest.raises(exc_cls):
            k(bad_expr)
        proc = run_kg(setup + bad_expr)
        assert proc.returncode == 1
        stderr_l = proc.stderr.lower()
        assert any(w in stderr_l for w in err_words), f"{bad_expr}: stderr was {proc.stderr!r}"


@pytest.mark.tier2
def test_wj_tier2_nan_timestamp_unknown_col_non_table_bad_arity(run_kg, klong_interp):
    k = klong_interp(strict=2)
    setup = (
        'nan::0.0*(1e308*10);'
        'l::.table(:{;"sym";["A"];"ts";[10.0];"qty";[1]});'
        'r::.table(:{;"sym";["A"];"ts";[10.0];"bid";[2]});'
        'w::[;[5.0];[15.0]];'
        'aggs::[;["sum_bid" :sum "bid"]];'
    )
    k(setup + "1")

    cases = [
        ('.wj()', KlongArityError, "arity error"),
        ('.wj(l;r;["sym" "ts"];w)', KlongArityError, "arity error"),
        ('.wj(1;r;["sym" "ts"];w;aggs)', KlongTypeError, "type error"),
        ('.wj(l;1;["sym" "ts"];w;aggs)', KlongTypeError, "type error"),
        ('.wj(l;r;["missing" "ts"];w;aggs)', KlongRangeError, "range error"),
        ('.wj(l;r;["sym" "ts"];w;[;["s" :sum "missing_col"]])', KlongRangeError, "range error"),
        ('.wj(l;r;["sym" "ts"];w;[;["s" :bogus "bid"]])', KlongRangeError, "range error"),
        ('.wj(l;r;["sym" "ts"];w;[;["s" :sum "bid"];["s" :max "bid"]])', KlongShapeError, "shape error"),
        ('.wj(l;r;["sym" "ts"];w;[;["sym" :count "bid"]])', KlongShapeError, "shape error"),
        ('.wj(l;r;["sym" "ts"];[;nan;1.0];aggs)', KlongRangeError, "range error"),
        (
            'rn::.table(:{;"sym";["A"];"ts";[;nan];"bid";[2]});'
            '.wj(l;rn;["sym" "ts"];w;aggs)',
            KlongRangeError,
            "range error",
        ),
    ]
    for call_expr, exc_cls, err_prefix in cases:
        with pytest.raises(exc_cls):
            k(call_expr)
        proc = run_kg(setup + call_expr)
        assert proc.returncode == 1
        assert err_prefix in proc.stderr.lower(), f"{call_expr}: stderr was {proc.stderr!r}"


# ---------------------------------------------------------------------------
# F6: .mavg, .msum, .mstd — Tier 1 (Happy Path)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_mavg_tier1_ints_and_flts_partial_prefix(run_kg, klong_interp):
    k = klong_interp(strict=2)
    ints = [1, 2, 3, 10, 20, 30]
    flts = [1.5, 2.5, 4.0, 8.0, 10.0]

    got_int = k(f".mavg(3; {_klong_literal(ints)})")
    got_flt = k(f".mavg(3; {_klong_literal(flts)})")
    cli_int = _run_kg_json(run_kg, "", f".mavg(3; {_klong_literal(ints)})")
    cli_flt = _run_kg_json(run_kg, "", f".mavg(3; {_klong_literal(flts)})")

    assert np.issubdtype(np.asarray(got_int).dtype, np.floating)
    assert np.issubdtype(np.asarray(got_flt).dtype, np.floating)
    assert all(isinstance(v, float) for v in cli_int)
    assert all(isinstance(v, float) for v in cli_flt)
    np.testing.assert_allclose(got_int, _py_mavg(3, ints), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_flt, _py_mavg(3, flts), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cli_int, _py_mavg(3, ints), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cli_flt, _py_mavg(3, flts), rtol=1e-12, atol=1e-12)


@pytest.mark.tier1
def test_msum_tier1_ints_and_flts_partial_prefix_and_type_preservation(run_kg, klong_interp):
    k = klong_interp(strict=2)
    ints = [2, -5, 10, 3, 7, -1]
    flts = [1.25, 2.5, -0.75, 4.0, 3.5]

    got_int = np.asarray(k(f".msum(3; {_klong_literal(ints)})"))
    got_flt = np.asarray(k(f".msum(3; {_klong_literal(flts)})"))
    cli_int = _run_kg_json(run_kg, "", f".msum(3; {_klong_literal(ints)})")
    cli_flt = _run_kg_json(run_kg, "", f".msum(3; {_klong_literal(flts)})")

    assert np.issubdtype(got_int.dtype, np.integer)
    assert np.issubdtype(got_flt.dtype, np.floating)
    assert all(isinstance(v, int) and not isinstance(v, bool) for v in cli_int)
    assert all(isinstance(v, float) for v in cli_flt)
    assert got_int.tolist() == cli_int == _py_msum(3, ints)
    np.testing.assert_allclose(got_flt, _py_msum(3, flts), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cli_flt, _py_msum(3, flts), rtol=1e-12, atol=1e-12)


@pytest.mark.tier1
def test_mstd_tier1_ints_and_flts_population_std_partial_prefix(run_kg, klong_interp):
    k = klong_interp(strict=2)
    ints = [10, 12, 14, 18, 20, 24]
    flts = [1.0, 3.0, 5.0, 2.0, 6.0]

    got_int = k(f".mstd(3; {_klong_literal(ints)})")
    got_flt = k(f".mstd(3; {_klong_literal(flts)})")
    cli_int = _run_kg_json(run_kg, "", f".mstd(3; {_klong_literal(ints)})")
    cli_flt = _run_kg_json(run_kg, "", f".mstd(3; {_klong_literal(flts)})")

    assert np.issubdtype(np.asarray(got_int).dtype, np.floating)
    assert np.issubdtype(np.asarray(got_flt).dtype, np.floating)
    assert all(isinstance(v, float) for v in cli_int)
    assert all(isinstance(v, float) for v in cli_flt)
    np.testing.assert_allclose(got_int, _py_mstd(3, ints), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_flt, _py_mstd(3, flts), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cli_int, _py_mstd(3, ints), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cli_flt, _py_mstd(3, flts), rtol=1e-12, atol=1e-12)


@pytest.mark.tier1
def test_rolling_tier1_cli_and_python_parity(run_kg, klong_interp):
    xs = [3, 6, 9, 12, 15, 3, 0]
    lit = _klong_literal(xs)
    expr = f"[;(.mavg(4;{lit}));(.msum(4;{lit}));(.mstd(4;{lit}))]"

    cli_out = _run_kg_json(run_kg, "", expr)
    py_out = _run_py(klong_interp, "", expr)

    assert cli_out[1] == py_out[1] == _py_msum(4, xs)
    np.testing.assert_allclose(cli_out[0], _py_mavg(4, xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(py_out[0], _py_mavg(4, xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cli_out[2], _py_mstd(4, xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(py_out[2], _py_mstd(4, xs), rtol=1e-12, atol=1e-12)


@pytest.mark.tier1
@pytest.mark.parametrize("w", [2, 3, 5, 10])
def test_rolling_tier1_varying_windows_vs_python_oracle(run_kg, klong_interp, w):
    xs = [((i * 17 + 5) % 41) - 15 for i in range(30)]
    lit = _klong_literal(xs)
    expr = f"[;(.mavg({w};{lit}));(.msum({w};{lit}));(.mstd({w};{lit}))]"

    cli_out = _run_kg_json(run_kg, "", expr)
    py_out = _run_py(klong_interp, "", expr)

    assert cli_out[1] == py_out[1] == _py_msum(w, xs)
    np.testing.assert_allclose(cli_out[0], _py_mavg(w, xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(py_out[0], _py_mavg(w, xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cli_out[2], _py_mstd(w, xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(py_out[2], _py_mstd(w, xs), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# F6: .mavg, .msum, .mstd — Tier 2 (Boundary, Corner & Negative)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_rolling_tier2_window_one_identity_and_zero_std(run_kg, klong_interp):
    xs = [4, -7, 0, 12]
    lit = _klong_literal(xs)
    expr = f"[;(.mavg(1;{lit}));(.msum(1;{lit}));(.mstd(1;{lit}))]"

    cli_out = _run_kg_json(run_kg, "", expr)
    py_out = _run_py(klong_interp, "", expr)

    assert cli_out[0] == py_out[0] == [float(v) for v in xs]
    assert cli_out[1] == py_out[1] == xs
    assert cli_out[2] == py_out[2] == [0.0, 0.0, 0.0, 0.0]


@pytest.mark.tier2
def test_rolling_tier2_window_exceeds_length_full_prefix(run_kg, klong_interp):
    xs = [2, 4, 6, 8]
    lit = _klong_literal(xs)
    expr = f"[;(.mavg(100;{lit}));(.msum(100;{lit}));(.mstd(100;{lit}))]"

    cli_out = _run_kg_json(run_kg, "", expr)
    py_out = _run_py(klong_interp, "", expr)

    assert cli_out[1] == py_out[1] == _py_msum(100, xs)
    np.testing.assert_allclose(cli_out[0], _py_mavg(100, xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(py_out[0], _py_mavg(100, xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cli_out[2], _py_mstd(100, xs), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(py_out[2], _py_mstd(100, xs), rtol=1e-12, atol=1e-12)


@pytest.mark.tier2
def test_rolling_tier2_empty_input_returns_empty(run_kg, klong_interp):
    expr = "[;(.mavg(3;[]));(.msum(3;[]));(.mstd(3;[]))]"
    assert _run_kg_json(run_kg, "", expr) == [[], [], []]
    assert _run_py(klong_interp, "", expr) == [[], [], []]


@pytest.mark.tier2
def test_rolling_tier2_singleton_input(run_kg, klong_interp):
    expr = "[;(.mavg(1;[42]));(.msum(1;[42]));(.mstd(1;[42]));(.mavg(5;[42]));(.msum(5;[42]));(.mstd(5;[42]))]"
    expected = [[42.0], [42], [0.0], [42.0], [42], [0.0]]
    assert _run_kg_json(run_kg, "", expr) == expected
    assert _run_py(klong_interp, "", expr) == expected


@pytest.mark.tier2
def test_rolling_tier2_rank2_matrix_leading_axis(run_kg, klong_interp):
    # Documented contract: .mavg, .msum, .mstd operate along the leading axis for higher-rank arrays.
    expr = '[;(.mavg(2; [2 3]:^!6));(.msum(2; [2 3]:^!6));(.mstd(2; [2 3]:^!6))]'
    cli_out = _run_kg_json(run_kg, "", expr)
    py_out = _run_py(klong_interp, "", expr)

    expected_avg = [[0.0, 1.0, 2.0], [1.5, 2.5, 3.5]]
    expected_sum = [[0, 1, 2], [3, 5, 7]]
    expected_std = [[0.0, 0.0, 0.0], [1.5, 1.5, 1.5]]

    assert cli_out[1] == py_out[1] == expected_sum
    np.testing.assert_allclose(cli_out[0], expected_avg, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(py_out[0], expected_avg, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cli_out[2], expected_std, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(py_out[2], expected_std, rtol=1e-12, atol=1e-12)


@pytest.mark.tier2
def test_rolling_tier2_invalid_window_non_numeric_and_rank_errors(run_kg, klong_interp):
    k = klong_interp(strict=2)
    for fn in (".mavg", ".msum", ".mstd"):
        for bad_w in ("0", "-1", "-100"):
            expr = f"{fn}({bad_w}; [1 2 3])"
            with pytest.raises(KlongRangeError):
                k(expr)
            proc = run_kg(expr)
            assert proc.returncode == 1
            assert "range error" in proc.stderr.lower(), f"{expr}: stderr was {proc.stderr!r}"

        for expr, exc_cls, err_words in (
            (f'{fn}(2.5; [1 2 3])', KlongTypeError, ("type error",)),
            (f'{fn}(2; ["a" "b"])', KlongTypeError, ("type error",)),
            (f'{fn}(2; 42)', (KlongTypeError, KlongShapeError), ("type error", "shape error")),
            (f'{fn}(2; [;[1 2];[3]])', KlongTypeError, ("type error",)),
            (f'{fn}(2)', KlongArityError, ("arity error",)),
        ):
            with pytest.raises(exc_cls):
                k(expr)
            proc = run_kg(expr)
            assert proc.returncode == 1
            stderr_l = proc.stderr.lower()
            assert any(w in stderr_l for w in err_words), f"{expr}: stderr was {proc.stderr!r}"
