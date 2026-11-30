#!/usr/bin/env python3
"""Benchmark quant & financial primitives in native kg vs pandas, DuckDB, and Python.

Runs native/scripts/bench_quant.kg (warm-up + median of 7) and compares matched
resident workloads in pandas (merge_asof), DuckDB (ASOF JOIN), and pure Python
exact arithmetic, verifying identical results before reporting.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KG = ROOT / "native" / "target" / "release" / "kg"
KG_SCRIPT = ROOT / "native" / "scripts" / "bench_quant.kg"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def host_cpu() -> str:
    try:
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        return platform.processor() or platform.machine()


def run_kg(kg_bin: Path) -> dict:
    env = os.environ.copy()
    env["KLONG_NUM_THREADS"] = "1"
    out = subprocess.check_output(
        [str(kg_bin), str(KG_SCRIPT)], text=True, env=env
    )
    return json.loads(out)


def bench_asof_baselines(cases: list[dict], samples: int) -> list[dict]:
    results = []
    con = duckdb.connect(":memory:")
    con.execute("SET threads=1")

    for case in cases:
        n_trades = case["trades"]
        n_quotes = case["quotes"]
        n_syms = case["syms"]
        expected_bid_sum = int(case["bid_sum"])

        t_sym = np.arange(n_trades, dtype=np.int64) % n_syms
        t_ts = 1000 + 10 * np.arange(n_trades, dtype=np.int64)
        t_qty = np.full(n_trades, 100, dtype=np.int64)
        q_sym = np.arange(n_quotes, dtype=np.int64) % n_syms
        q_ts = 500 + np.arange(n_quotes, dtype=np.int64)
        q_bid = 10000 + (np.arange(n_quotes, dtype=np.int64) % 500)

        trades_df = pd.DataFrame({"sym": t_sym, "ts": t_ts, "qty": t_qty})
        quotes_df = pd.DataFrame({"sym": q_sym, "ts": q_ts, "bid": q_bid})

        # pandas merge_asof (inputs are already sorted by ts, matching kg .aj)
        merged = pd.merge_asof(trades_df, quotes_df, on="ts", by="sym", direction="backward")
        pd_bid_sum = int(merged["bid"].sum())
        assert pd_bid_sum == expected_bid_sum, (
            f"pandas bid_sum {pd_bid_sum} != kg {expected_bid_sum}"
        )

        pd_times = []
        for _ in range(samples):
            t0 = time.perf_counter()
            pd.merge_asof(trades_df, quotes_df, on="ts", by="sym", direction="backward")
            pd_times.append(time.perf_counter() - t0)
        pd_med = statistics.median(pd_times)

        # DuckDB ASOF JOIN on resident Arrow/DuckDB tables
        con.execute("DROP TABLE IF EXISTS trades")
        con.execute("DROP TABLE IF EXISTS quotes")
        con.register("trades_df", trades_df)
        con.register("quotes_df", quotes_df)
        con.execute("CREATE TABLE trades AS SELECT * FROM trades_df")
        con.execute("CREATE TABLE quotes AS SELECT * FROM quotes_df")

        sql = (
            "SELECT t.sym, t.ts, t.qty, q.bid "
            "FROM trades t ASOF LEFT JOIN quotes q "
            "ON t.sym = q.sym AND t.ts >= q.ts"
        )
        duck_out = con.execute(sql).fetchnumpy()
        duck_bid_sum = int(duck_out["bid"].sum())
        assert duck_bid_sum == expected_bid_sum, (
            f"duckdb bid_sum {duck_bid_sum} != kg {expected_bid_sum}"
        )

        duck_times = []
        for _ in range(samples):
            t0 = time.perf_counter()
            con.execute(sql).fetchnumpy()
            duck_times.append(time.perf_counter() - t0)
        duck_med = statistics.median(duck_times)

        kg_ms = case["aj_ms"]
        pd_ms = round(pd_med * 1000.0, 3)
        duck_ms = round(duck_med * 1000.0, 3)

        results.append(
            {
                "trades": n_trades,
                "quotes": n_quotes,
                "syms": n_syms,
                "kg_ms": kg_ms,
                "kg_trades_s": case["trades_s"],
                "pandas_ms": pd_ms,
                "pandas_trades_s": int(n_trades / pd_med),
                "pandas_over_kg": round(pd_ms / kg_ms, 2) if kg_ms > 0 else 0.0,
                "duckdb_ms": duck_ms,
                "duckdb_trades_s": int(n_trades / duck_med),
                "duckdb_over_kg": round(duck_ms / kg_ms, 2) if kg_ms > 0 else 0.0,
                "bid_sum": str(expected_bid_sum),
            }
        )

    con.close()
    return results


def bench_exactdot_python(cases: list[dict], samples: int) -> list[dict]:
    results = []
    for case in cases:
        n = case["n"]
        expected = int(case["result"])
        px = [10_000_000_000 + i for i in range(n)]
        qty = [1000 + ((7 * i) % 1000) for i in range(n)]

        got = sum(a * b for a, b in zip(px, qty))
        assert got == expected, f"python exact dot {got} != kg {expected}"

        py_times = []
        for _ in range(samples):
            t0 = time.perf_counter()
            sum(a * b for a, b in zip(px, qty))
            py_times.append(time.perf_counter() - t0)
        py_med = statistics.median(py_times)
        py_ms = round(py_med * 1000.0, 3)
        kg_ms = case["exactdot_ms"]

        results.append(
            {
                "n": n,
                "kg_ms": kg_ms,
                "kg_elems_s": case["exactdot_elems_s"],
                "kg_scalar_fold_ms": case["scalar_fold_ms"],
                "python_exact_ms": py_ms,
                "python_over_kg": round(py_ms / kg_ms, 1) if kg_ms > 0 else 0.0,
                "result": str(expected),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kg", type=Path, default=DEFAULT_KG)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    kg_data = run_kg(args.kg)
    samples = int(kg_data["samples"])

    asof_cmp = bench_asof_baselines(kg_data["asof_join"], samples)
    exactdot_cmp = bench_exactdot_python(kg_data["exact_dot"], samples)

    report = {
        "host": {
            "cpu": host_cpu(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "duckdb": duckdb.__version__,
            "threads": 1,
            "samples": samples,
            "kg_sha256": sha256_file(args.kg),
            "script_sha256": sha256_file(KG_SCRIPT),
        },
        "keyed_upserts": kg_data["keyed_upserts"],
        "exact_dot": exactdot_cmp,
        "exact_sum": kg_data["exact_sum"],
        "asof_join": asof_cmp,
        "micro": kg_data["micro"],
    }

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
