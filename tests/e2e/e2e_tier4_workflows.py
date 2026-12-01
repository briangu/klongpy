"""Tier 4 real-world end-to-end application workflow tests (Workflows 1-7)."""
import asyncio
import contextlib
from decimal import Decimal, ROUND_HALF_EVEN
import io
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zlib

import duckdb
import numpy as np
import pandas as pd
import pytest
import websockets

from klongpy.core import KGSym, KLONG_UNDEFINED
from klongpy.ipc import HandshakeAccepted, KdbError, Message, Session
from klongpy.repl import cleanup_repl, create_repl


# ---------------------------------------------------------------------------
# Self-contained opaque-box helpers (no tests.v2 imports, no embedded imports)
# ---------------------------------------------------------------------------


class _RecordingLogHandler(logging.Handler):
    """Capture formatted log messages and record any formatting exceptions."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.messages: list[str] = []
        self.errors: list[Exception] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(record.getMessage())
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            self.errors.append(exc)

    def handleError(self, record: logging.LogRecord) -> None:
        self.errors.append(RuntimeError(f"logging handleError for {record!r}"))


@contextlib.contextmanager
def _capture_root_logs():
    root = logging.getLogger()
    old_level = root.level
    handler = _RecordingLogHandler()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        yield handler
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)


def _cargo_env() -> dict[str, str]:
    env = os.environ.copy()
    clt_bin = "/Library/Developer/CommandLineTools/usr/bin"
    clt_cc = f"{clt_bin}/cc"
    clt_sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    if Path(clt_cc).is_file():
        env["CC"] = clt_cc
    if Path(clt_bin).is_dir():
        env["PATH"] = f"{clt_bin}{os.pathsep}{env.get('PATH', '')}"
    if Path(clt_sdk).is_dir() and not env.get("SDKROOT"):
        env["SDKROOT"] = clt_sdk
    return env


def _wait_tcp_listening(port: int, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    last_exc = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except PermissionError:
            raise
        except OSError as exc:
            last_exc = exc
            time.sleep(0.025)
    raise AssertionError(f"TCP listener on 127.0.0.1:{port} not ready after {timeout}s ({last_exc})")


def _wait_until(predicate, *, timeout: float = 5.0, desc: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {desc} after {timeout}s")


def _bounded_call(fn, timeout: float = 12.0):
    out_q: queue.Queue = queue.Queue(maxsize=1)

    def _run():
        try:
            out_q.put((True, fn()))
        except BaseException as exc:  # noqa: BLE001 - propagated to caller
            out_q.put((False, exc))

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    try:
        ok, payload = out_q.get(timeout=timeout)
    except queue.Empty:
        raise AssertionError(f"operation exceeded {timeout}s timeout") from None
    if not ok:
        raise payload
    return payload


def _http_request(method: str, port: int, path: str, *, data: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers=headers or {},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, resp.headers.get("Content-Type"), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type"), err.read().decode("utf-8")


class _IpcClient:
    """Minimal self-contained kdb+ IPC client using public klongpy.ipc.Session."""

    def __init__(self, sock: socket.socket, timeout: float = 10.0):
        self.sock = sock
        self.timeout = timeout
        self.session = Session.client("", "")
        sock.sendall(self.session.hello())
        event = self._receive()
        assert isinstance(event, HandshakeAccepted), f"IPC handshake failed: {event}"

    def _receive(self):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            self.sock.settimeout(max(0.05, deadline - time.monotonic()))
            packet = self.sock.recv(65536)
            assert packet, "IPC peer closed connection before responding"
            events = self.session.feed(packet)
            if events:
                assert len(events) == 1, f"unexpected multi-event packet: {events}"
                return events[0]
        raise TimeoutError("IPC response deadline expired")

    def request(self, value, *, call: bool = False):
        packet, pending = self.session.send_sync(value, call=call)
        self.sock.sendall(packet)
        event = self._receive()
        assert isinstance(event, Message) and event.pending is pending, event
        assert not event.error, event.error
        if isinstance(event.value, KdbError):
            op = value[0] if call else value
            raise AssertionError(f"IPC remote error for {op!r}: {event.value.text}")
        return event.value

    def call(self, name: str, *args):
        return self.request([KGSym(name), *args], call=True)


@contextlib.contextmanager
def _ipc_connect(port: int, timeout: float = 10.0):
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        yield _IpcClient(sock, timeout=timeout)
    finally:
        with contextlib.suppress(Exception):
            sock.close()


@contextlib.contextmanager
def _kg_ipc_server(kg_bin: Path, script_path: Path, port: int, cwd: Path, *extra_args: str, log_name: str = "srv.log"):
    log_path = cwd / log_name
    with log_path.open("ab") as log_file:
        proc = subprocess.Popen(
            [str(kg_bin), str(script_path), f"127.0.0.1:{port}", *extra_args],
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 10.0
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with _ipc_connect(port, timeout=3.0) as client:
                        assert client.request("1+1") == 2
                    break
                except PermissionError:
                    raise
                except OSError:
                    time.sleep(0.025)
            else:
                log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
                pytest.fail(f"kg server {script_path.name} failed to listen on 127.0.0.1:{port}:\n{log_text}")
            yield proc
        finally:
            if proc.stdin is not None:
                with contextlib.suppress(Exception):
                    proc.stdin.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def _encode_kgt2_frame(day: int, first: int, ts_col: list[int], sym_col: list[int], px_col: list[int], qty_col: list[int]) -> bytes:
    rows = len(ts_col)
    payload = struct.pack(f"<{4 * rows}q", *ts_col, *sym_col, *px_col, *qty_col)
    meta = struct.pack("<4sqqiI", b"KGT2", day, first, rows, zlib.crc32(payload))
    return meta + struct.pack("<I", zlib.crc32(meta)) + payload


def _distinct_ports(free_tcp_port, count: int) -> list[int]:
    ports: list[int] = []
    while len(ports) < count:
        p = free_tcp_port()
        if p not in ports:
            ports.append(p)
    return ports


# ---------------------------------------------------------------------------
# Tier 4 Real-World End-to-End Application Workflows (7 workflows)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
def test_t4_w1_quant_alpha_and_execution_backtest_pipeline(run_kg, tmp_path: Path):
    """Workflow 1 (F4, F5, F6, F11, F12): Parquet + DuckDB SQL -> .aj + .wj + rolling signals + exact notional."""
    rng = np.random.default_rng(20261201)
    syms = ["AAPL", "MSFT", "GOOG"]
    n_trades = 2600
    trade_syms = [syms[i % 3] for i in range(n_trades)]
    # Leave early trades (ts < 1050) without prior quotes to exercise :undefined handling
    trade_ts = [1000 + i * 2 for i in range(n_trades)]
    trade_px_ticks = [10000 + int(rng.integers(-50, 51)) + (i % 7) for i in range(n_trades)]
    trade_qty = [10 + int(rng.integers(1, 25)) for _ in range(n_trades)]

    n_quotes = 5200
    quote_syms = [syms[i % 3] for i in range(n_quotes)]
    quote_ts = [1050 + i for i in range(n_quotes)]
    quote_bid = [9990 + int(rng.integers(0, 30)) for _ in range(n_quotes)]

    trades_df = pd.DataFrame({
        "sym": trade_syms,
        "ts": trade_ts,
        "px_ticks": trade_px_ticks,
        "qty": trade_qty,
    })
    quotes_df = pd.DataFrame({
        "sym": quote_syms,
        "ts": quote_ts,
        "bid": quote_bid,
    })

    trades_pq = tmp_path / "trades.parquet"
    quotes_pq = tmp_path / "quotes.parquet"
    ref_db = tmp_path / "ref.duckdb"
    with duckdb.connect(str(ref_db)) as con:
        con.execute("COPY trades_df TO ? (FORMAT PARQUET)", [str(trades_pq)])
        con.execute("COPY quotes_df TO ? (FORMAT PARQUET)", [str(quotes_pq)])
        con.execute(
            "CREATE TABLE marks AS "
            "SELECT i, "
            "CASE WHEN i IN (2047, 2048) THEN NULL ELSE (9007199254740993 + i)::DECIMAL(18,0) END AS exact_id, "
            "((10000 + i % 100)::DECIMAL(12,2) / 100.0) AS fee_rate "
            "FROM range(2600) t(i)"
        )

    # Independent Python/pandas reference oracle
    merged_aj = pd.merge_asof(
        trades_df.sort_values("ts"),
        quotes_df.sort_values("ts"),
        on="ts",
        by="sym",
        direction="backward",
        allow_exact_matches=True,
    )
    # Restore original trade order (trade_ts is strictly increasing so order already matches)
    expected_aj_bid = [None if pd.isna(v) else int(v) for v in merged_aj["bid"].tolist()]

    # Independent window join sum for first 30 rows over [ts-20, ts]
    quotes_by_sym = {s: quotes_df[quotes_df["sym"] == s] for s in syms}
    expected_wj_bid_head = []
    for i in range(30):
        s = trade_syms[i]
        t = trade_ts[i]
        q_sub = quotes_by_sym[s]
        win_vals = q_sub[(q_sub["ts"] >= t - 20) & (q_sub["ts"] <= t)]["bid"]
        expected_wj_bid_head.append(int(win_vals.sum()) if len(win_vals) else None)

    aapl_vals = [float(trade_px_ticks[i]) for i in range(n_trades) if trade_syms[i] == "AAPL"]
    aapl_px = pd.Series(aapl_vals)
    expected_mavg = aapl_px.rolling(5, min_periods=1).mean().to_numpy()
    expected_msum = aapl_px.rolling(5, min_periods=1).sum().to_numpy()
    # Use two-pass per-window std (pandas rolling std uses sliding sum-of-squares and loses ~1e-11 precision at 1e4 scale)
    expected_mstd = np.array([float(np.std(aapl_vals[max(0, i - 4) : i + 1], ddof=0)) for i in range(len(aapl_vals))])
    expected_notional = sum(p * q for p, q in zip(trade_px_ticks, trade_qty))
    expected_rounded = int((Decimal(expected_notional) / Decimal(100)).to_integral_value(rounding=ROUND_HALF_EVEN))

    script_path = tmp_path / "backtest.kg"
    script_path.write_text(
        'trades::.table("trades.parquet")\n'
        'alias::trades\n'
        'quotes::.table("quotes.parquet")\n'
        'insErr::.try({.insert(alias;["AAPL" 9999 100 1])};[])\n'
        'db::.db("ref.duckdb")\n'
        'marksNulls::db("SELECT exact_id FROM marks WHERE i IN (2047, 2048, 2049) ORDER BY i")\n'
        'feeSample::db("SELECT fee_rate FROM marks WHERE i=10")\n'
        'ajOut::.aj(alias; quotes; ["sym" "ts"])\n'
        'w::[;(alias@"ts")-20;(alias@"ts")]\n'
        'wjOut::.wj(alias; quotes; ["sym" "ts"]; w; [;["sum_bid" :sum "bid"]])\n'
        'aaplIdx::*(=(alias@"sym"))\n'
        'aaplPx::0.0+(alias@"px_ticks")@aaplIdx\n'
        'ma::.mavg(5; aaplPx)\n'
        'ms::.msum(5; aaplPx)\n'
        'sd::.mstd(5; aaplPx)\n'
        'notional::.exactdot(alias@"px_ticks"; alias@"qty")\n'
        'rounded::.exactround(notional; 100; :even)\n'
        '.p(.json([;(insErr@0);(#alias);marksNulls;feeSample;(ajOut@"bid");30#(wjOut@"sum_bid");ma;ms;sd;$notional;$rounded]))\n',
        encoding="utf-8",
    )

    proc = run_kg([str(script_path)], cwd=tmp_path)
    assert proc.returncode == 0, f"Backtest pipeline failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    (
        ins_ok,
        alias_len,
        marks_nulls,
        fee_sample,
        aj_bid,
        wj_bid_head,
        ma,
        ms,
        sd,
        notional_str,
        rounded_str,
    ) = json.loads(proc.stdout.splitlines()[0])

    assert ins_ok == 0
    assert alias_len == n_trades
    assert marks_nulls[0] is None and marks_nulls[1] is None and marks_nulls[2] == 9007199254740993 + 2049
    assert math.isclose(fee_sample, 100.10, rel_tol=1e-12)
    assert aj_bid == expected_aj_bid
    assert wj_bid_head == expected_wj_bid_head
    np.testing.assert_allclose(ma, expected_mavg, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ms, expected_msum, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sd, expected_mstd, rtol=1e-12, atol=1e-12)
    assert int(notional_str) == expected_notional
    assert int(rounded_str) == expected_rounded


@pytest.mark.tier4
@pytest.mark.network
def test_t4_w2_live_tickerplant_intraday_to_hdb_lifecycle(kg_bin: Path, repo_root: Path, free_tcp_port, tmp_path: Path):
    """Workflow 2 (F7, F9, F11): live tickerplant >4096 ticks -> latest(sym) -> failed publish rollback -> seal -> HDB."""
    tp_dir = repo_root / "examples" / "stocks" / "tickerplant"
    shutil.copy2(tp_dir / "journal.kg", tmp_path / "journal.kg")
    (tmp_path / "transfer").mkdir()
    hdb_port, head_port = _distinct_ports(free_tcp_port, 2)
    hdb_addr = f"127.0.0.1:{hdb_port}"

    with _kg_ipc_server(kg_bin, tp_dir / "hdb.kg", hdb_port, tmp_path, log_name="hdb.log"):
        with _kg_ipc_server(kg_bin, tp_dir / "head.kg", head_port, tmp_path, hdb_addr, log_name="head.log"):
            with _ipc_connect(head_port) as head_cli:
                # 1) Burst >4096 rows where sparse symbol 99 is at seq=0 (outside legacy 2048 ring)
                ts1 = list(reversed(range(4097)))
                sym1 = [99] + [7] * 4096
                px1 = [100 + i for i in range(4097)]
                qty1 = [1] * 4097
                assert head_cli.call("publish", 0, ts1, sym1, px1, qty1) == 4097

                # 2) Second intraday batch updating sym 42 & 7
                assert head_cli.call("publish", 4097, [5000, 5001], [42, 7], [777, 888], [3, 5]) == 4099

                # 3) O(1) quote lookups across sparse/recent/missing symbols
                assert head_cli.call("latest", 99).tolist() == [0, 100]
                assert head_cli.call("latest", 7).tolist() == [4098, 888]
                assert head_cli.call("latest", 42).tolist() == [4097, 777]
                assert len(head_cli.call("latest", 404)) == 0

                stats_before = head_cli.request("liveStats()").tolist()

                # 4) Failed publishes (type error & sequence gap) must roll back cleanly
                assert head_cli.request('*.try({publish(4099;,6000;,99;,200;,:bad)};[])') == 0
                assert head_cli.request('*.try({publish(4105;,6000;,99;,200;,1)};[])') == 0
                assert head_cli.request("nextSeq") == 4099
                assert head_cli.request("liveStats()").tolist() == stats_before
                assert head_cli.call("latest", 99).tolist() == [0, 100]

                # 5) End-of-day rollover seals Parquet transfer into HDB and resets live head
                assert head_cli.call("roll", 0) == 4099
                assert head_cli.request("[;dayNo;dayFirst;nextSeq;closing]").tolist() == [1, 4099, 4099, 0]
                assert head_cli.request("liveStats()").tolist() == [0, 0, 0, 0]
                assert len(head_cli.call("latest", 99)) == 0

        # 6) Verify sealed HDB via IPC and independent DuckDB read-only connection
        with _ipc_connect(hdb_port) as hdb_cli:
            assert hdb_cli.call("historyStats", 0).tolist() == stats_before
            assert hdb_cli.call("historyQuote", 0, 99).tolist() == [0, 100]
            assert hdb_cli.call("historyQuote", 0, 7).tolist() == [4098, 888]
            first_rows = hdb_cli.call("historyFrom", 0, 0, 3).tolist()
            assert first_rows == [
                [0, 4096, 99, 100, 1],
                [1, 4095, 7, 101, 1],
                [2, 4094, 7, 102, 1],
            ]

    with duckdb.connect(str(tmp_path / "history.duckdb"), read_only=True) as con:
        assert con.execute("SELECT n, first_seq, last_seq FROM closed_days WHERE dayno=0").fetchone() == (4099, 0, 4098)
        assert con.execute("SELECT count(*) FROM trades WHERE dayno=0").fetchone()[0] == 4099
        assert con.execute("SELECT seq, px FROM closing_quotes WHERE dayno=0 AND sym=99").fetchone() == (0, 100)


@pytest.mark.tier4
@pytest.mark.network
def test_t4_w3_crash_and_malformed_closing_wal_recovery_lifecycle(
    kg_bin: Path, repo_root: Path, free_tcp_port, run_kg, tmp_path: Path
):
    """Workflow 3 (F7, F9): open-day torn tail truncation vs closing-day torn/short WAL rejection & seal recovery."""
    tp_dir = repo_root / "examples" / "stocks" / "tickerplant"
    shutil.copy2(tp_dir / "journal.kg", tmp_path / "journal.kg")
    (tmp_path / "transfer").mkdir()
    hdb_port, head_port = _distinct_ports(free_tcp_port, 2)
    hdb_addr = f"127.0.0.1:{hdb_port}"

    # Part A: Open-day torn tail truncation & recovery
    with _kg_ipc_server(kg_bin, tp_dir / "hdb.kg", hdb_port, tmp_path, log_name="hdb.log"):
        with _kg_ipc_server(kg_bin, tp_dir / "head.kg", head_port, tmp_path, hdb_addr, log_name="head1.log"):
            with _ipc_connect(head_port) as cli:
                assert cli.call("publish", 0, [10], [1], [100], [2]) == 1
                assert cli.call("roll", 0) == 1
                assert cli.call("publish", 1, [11, 12], [99, 2], [201, 202], [3, 4]) == 3
                assert cli.call("publish", 3, [13], [2], [205], [5]) == 4

    day1_wal = tmp_path / "log" / "day-1.wal"
    committed_day1 = day1_wal.read_bytes()
    torn_tail = _encode_kgt2_frame(1, 4, [14], [2], [210], [1])
    day1_wal.write_bytes(committed_day1 + torn_tail[:28])

    scan_proc = run_kg(
        [
            "--strict",
            "2",
            "-e",
            f'.l("{(tp_dir / "journal.kg").as_posix()}");'
            f'.p(.json(journal.scan([;"{day1_wal.as_posix()}";1;1])))',
        ],
        cwd=tmp_path,
        check=True,
    )
    scan_report = json.loads(scan_proc.stdout.splitlines()[0])
    assert scan_report["status"] == "torn"
    assert scan_report["nextSeq"] == 4
    assert scan_report["validBytes"] == len(committed_day1)

    with _kg_ipc_server(kg_bin, tp_dir / "head.kg", head_port, tmp_path, hdb_addr, log_name="head2.log"):
        assert day1_wal.read_bytes() == committed_day1
        with _ipc_connect(head_port) as cli:
            assert cli.request("[;dayNo;dayFirst;nextSeq;closing]").tolist() == [1, 1, 4, 0]
            assert cli.call("latest", 99).tolist() == [1, 201]
            assert cli.call("publish", 4, [14], [2], [210], [1]) == 5
            # Part B: Start close while HDB is offline -> closing=1 persisted in session.sqlite3
            with pytest.raises(AssertionError):
                cli.call("roll", 1)
            assert cli.request("closing") == 1

    intact_closing_wal = day1_wal.read_bytes()

    # 1) 1-byte torn closing WAL -> must refuse startup with "incomplete closing journal"
    day1_wal.write_bytes(intact_closing_wal[:-1])
    res_torn = subprocess.run(
        [str(kg_bin), str(tp_dir / "head.kg"), f"127.0.0.1:{head_port}", hdb_addr],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res_torn.returncode != 0
    assert "incomplete closing journal" in res_torn.stderr
    assert day1_wal.read_bytes() == intact_closing_wal[:-1]

    # 2) Complete trailing frame removed (64B) -> must refuse startup with "journal does not reach the closing watermark"
    day1_wal.write_bytes(intact_closing_wal[:-64])
    res_short = subprocess.run(
        [str(kg_bin), str(tp_dir / "head.kg"), f"127.0.0.1:{head_port}", hdb_addr],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res_short.returncode != 0
    assert "journal does not reach the closing watermark" in res_short.stderr
    assert day1_wal.read_bytes() == intact_closing_wal[:-64]

    # 3) Restore intact WAL, restart HDB + head, complete idempotent seal
    day1_wal.write_bytes(intact_closing_wal)
    with _kg_ipc_server(kg_bin, tp_dir / "hdb.kg", hdb_port, tmp_path, log_name="hdb2.log"):
        with _kg_ipc_server(kg_bin, tp_dir / "head.kg", head_port, tmp_path, hdb_addr, log_name="head3.log"):
            with _ipc_connect(head_port) as cli:
                assert cli.call("roll", 1) == 5
                assert cli.request("dayNo") == 2
        with _ipc_connect(hdb_port) as hdb_cli:
            assert hdb_cli.call("historyFrom", 1, 1, 10).tolist() == [
                [1, 11, 99, 201, 3],
                [2, 12, 2, 202, 4],
                [3, 13, 2, 205, 5],
                [4, 14, 2, 210, 1],
            ]


@pytest.mark.tier4
def test_t4_w4_hardened_analytics_under_memory_pressure_and_file_mutation(run_kg, tmp_path: Path):
    """Workflow 4 (F10, F11, F12): --heap-limit/--fail-every recovery + 4100-row SQL NULL/DECIMAL + stale Parquet."""
    db_path = tmp_path / "chunked.duckdb"
    pq_path = tmp_path / "versioned.parquet"
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            "CREATE TABLE ticks AS "
            "SELECT i, "
            "CASE WHEN i IN (2047, 2048, 4096) THEN NULL ELSE 9007199254740993::DECIMAL(18,0) END AS big_id, "
            "(1000 + (i % 500))::DECIMAL(8,2) / 100.0 AS spread "
            "FROM range(4100) t(i)"
        )
        con.execute("COPY (SELECT 101 AS held, 777 AS cold) TO ? (FORMAT PARQUET)", [str(pq_path)])

    script = (
        't::.table("versioned.parquet");'
        'alias::t;'
        'heldBefore::alias@"held";'
        'oom::.try({!1000000};[]);'
        'd::.db("chunked.duckdb");'
        'bigVec::d("SELECT big_id FROM ticks ORDER BY i");'
        'sprSample::d("SELECT spread FROM ticks WHERE i=2050");'
        '.df("versioned.parquet");'
        'd("COPY (SELECT 999 AS held, 888 AS cold) TO \'versioned.parquet\' (FORMAT PARQUET)");'
        'heldCached::alias@"held";'
        'coldStale::.try({alias@"cold"};[]);'
        'reopenedCold::(.table("versioned.parquet"))@"cold";'
        '.p(.json([;heldBefore;(oom@0);((oom@1)@"kind");(#bigVec);'
        '(bigVec@2047);(bigVec@2048);(bigVec@4096);(bigVec@2049);sprSample;'
        'heldCached;(coldStale@0);((coldStale@1)@"message");reopenedCold]))'
    )
    proc_heap = run_kg(["--heap-limit", "512K", "-e", script], cwd=tmp_path)
    assert proc_heap.returncode == 0, (
        f"Hardened session under --heap-limit failed:\nstdout:\n{proc_heap.stdout}\nstderr:\n{proc_heap.stderr}"
    )
    (
        held_before,
        oom_ok,
        oom_kind,
        big_len,
        null_2047,
        null_2048,
        null_4096,
        val_2049,
        spr_sample,
        held_cached,
        stale_ok,
        stale_msg,
        reopened_cold,
    ) = json.loads(proc_heap.stdout.splitlines()[0])

    assert held_before == [101]
    assert (oom_ok, oom_kind) == (0, "memory")
    assert big_len == 4100
    assert null_2047 is None and null_2048 is None and null_4096 is None
    assert val_2049 == 9007199254740993
    assert math.isclose(spr_sample, 10.50, rel_tol=1e-12)
    assert held_cached == [101]
    assert stale_ok == 0
    assert "Parquet file changed" in stale_msg
    assert reopened_cold == [888]

    saw_try_caught = False
    for n in range(1, 13):
        proc_fail = run_kg(
            [
                "--fail-every",
                str(n),
                "-e",
                'r::.try({!50000};[]); [;r@0;:[0=r@0;(r@1)@"kind";"ok"];+/!10]',
            ]
        )
        stderr_lower = proc_fail.stderr.lower()
        assert "panicked" not in stderr_lower and "internal" not in stderr_lower, (
            n,
            proc_fail.stderr,
        )
        assert proc_fail.returncode in (0, 1), (n, proc_fail.returncode, proc_fail.stderr)
        if proc_fail.returncode == 1:
            assert "memory error" in proc_fail.stderr, (n, proc_fail.stderr)
        else:
            out = proc_fail.stdout.splitlines()[0].strip()
            assert out in ('[0 "memory" 45]', '[1 "ok" 45]'), (n, out, proc_fail.stderr)
            if out == '[0 "memory" 45]':
                saw_try_caught = True
    assert saw_try_caught, (
        'expected --fail-every sweep 1..12 to trigger inside .try and recover [0 "memory" 45]'
    )

    with duckdb.connect(str(db_path)) as con:
        con.execute(
            "COPY (SELECT 'AAPL' AS sym, 10::BIGINT AS ts UNION ALL SELECT 'AAPL', 20::BIGINT) "
            "TO ? (FORMAT PARQUET)",
            [str(tmp_path / "tr_rel.parquet")],
        )
        con.execute(
            "COPY (SELECT 'AAPL' AS sym, 15::BIGINT AS ts, 99.0::DOUBLE AS bid) "
            "TO ? (FORMAT PARQUET)",
            [str(tmp_path / "qt_rel.parquet")],
        )
    for n in range(1, 21):
        proc_pq = run_kg(
            [
                "--fail-every",
                str(n),
                "-e",
                'a::.table("tr_rel.parquet"); q::.table("qt_rel.parquet"); j::.aj(a;q;["sym" "ts"]); .p(.json(j@"bid"))',
            ],
            cwd=tmp_path,
        )
        pq_stderr = proc_pq.stderr.lower()
        assert "panicked" not in pq_stderr and "internal" not in pq_stderr, (n, proc_pq.stderr)
        assert proc_pq.returncode in (0, 1), (n, proc_pq.returncode, proc_pq.stderr)
        if proc_pq.returncode == 1:
            assert "memory error" in proc_pq.stderr, (n, proc_pq.stderr)
        else:
            assert json.loads(proc_pq.stdout.splitlines()[0]) == [None, 99.0], (n, proc_pq.stdout)

    with duckdb.connect(str(db_path)) as con:
        con.execute(
            "COPY (SELECT CASE WHEN i % 2 = 0 THEN 'AAPL' ELSE 'MSFT' END AS sym, "
            "i::BIGINT AS ts, (100.0 + (i % 50))::DOUBLE AS px, "
            "CAST((1000 + i) / 100.0 AS DECIMAL(10, 2)) AS dec_col "
            "FROM range(3500) t(i)) TO ? (FORMAT PARQUET, ROW_GROUP_SIZE 1000)",
            [str(tmp_path / "tr_multi.parquet")],
        )
    for flag in ("--fail-every", "--fail-after"):
        for n in range(1, 31):
            proc_db_pq = run_kg(
                [
                    flag,
                    str(n),
                    "-e",
                    'a::.table("tr_multi.parquet"); d::.db(:{;"a";a}); r::d("SELECT count(*), min(px) FROM a"); .p(.json(r))',
                ],
                cwd=tmp_path,
            )
            db_pq_stderr = proc_db_pq.stderr.lower()
            assert "panicked" not in db_pq_stderr and "internal" not in db_pq_stderr, (
                flag,
                n,
                proc_db_pq.stderr,
            )
            assert proc_db_pq.returncode in (0, 1), (flag, n, proc_db_pq.returncode, proc_db_pq.stderr)
            if proc_db_pq.returncode == 1:
                assert "memory error" in proc_db_pq.stderr, (flag, n, proc_db_pq.stderr)
            else:
                assert json.loads(proc_db_pq.stdout.splitlines()[0]) == [3500, 100.0], (
                    flag,
                    n,
                    proc_db_pq.stdout,
                )


@pytest.mark.tier4
@pytest.mark.toolchain
def test_t4_w5_formal_verification_and_ci_release_gate_workflow(
    repo_root: Path, python_bin: str, kg_bin: Path, run_kg, tmp_path: Path
):
    """Workflow 5 (F1, F2, F8, F9): correctness inventory, SyntaxWarning gate, SlotFold/Recovery, and Lean gate."""
    # 1) F1: correctness inventory & gen_system_functions
    proc_inv = subprocess.run(
        [
            python_bin,
            "-W",
            "error::SyntaxWarning",
            "-m",
            "pytest",
            str(repo_root / "tests" / "test_correctness_inventory.py"),
            str(repo_root / "tests" / "test_gen_system_functions.py"),
            "-q",
        ],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc_inv.returncode == 0, f"F1 CI checks failed:\n{proc_inv.stdout}\n{proc_inv.stderr}"

    # 2) F2: zero SyntaxWarning across klongpy/, tests/, tests/e2e/
    py_targets = sorted(
        {
            p.resolve()
            for pat in ("klongpy/**/*.py", "tests/*.py", "tests/e2e/*.py")
            for p in repo_root.glob(pat)
        }
    )
    compile_script = (
        "import pathlib, py_compile, sys\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "for idx, raw in enumerate(sys.argv[2:]):\n"
        "    py_compile.compile(raw, cfile=str(out / f'{idx}.pyc'), doraise=True)\n"
    )
    pyc_dir = tmp_path / "pyc"
    pyc_dir.mkdir()
    proc_pyc = subprocess.run(
        [python_bin, "-W", "error::SyntaxWarning", "-B", "-c", compile_script, str(pyc_dir), *[str(p) for p in py_targets]],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc_pyc.returncode == 0, f"py_compile SyntaxWarning check failed:\n{proc_pyc.stderr}"

    # 3) F8: SlotFold notional program & Rust AST/eval certificate tests
    notional_prog = repo_root / "tests" / "v2" / "programs" / "exact_notional.kg"
    proc_notional = run_kg(
        ["--strict", "2", "-e", f'.l("{notional_prog.as_posix()}");.p(foldNotional([[9223372036854775807 2] [9223372036854775807 -2] [7 3]]))'],
        check=True,
    )
    assert proc_notional.stdout.splitlines()[0].strip() == "21"

    for pkg, test_name in (("klong-core", "exact_notional_ast"), ("klong-rt", "exact_notional_eval")):
        cmd = ["cargo", "test", "--locked", "--manifest-path", str(repo_root / "native" / "Cargo.toml"), "-p", pkg]
        if pkg == "klong-rt":
            cmd.append("--no-default-features")
        cmd.extend(["--test", test_name])
        cargo_proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=_cargo_env(),
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert cargo_proc.returncode == 0, f"{test_name} failed:\n{cargo_proc.stdout}\n{cargo_proc.stderr}"

    # 4) F9: Recovery.lean / SlotFold.lean indexed & native WAL / HDB seal checks pass
    coverage_text = (repo_root / "docs" / "correctness-coverage.md").read_text(encoding="utf-8")
    for lean_mod in ("SlotFold.lean", "Recovery.lean"):
        assert (repo_root / "docs" / "assets" / "verification" / lean_mod).is_file()
        assert lean_mod in coverage_text

    wal_work = tmp_path / "wal_gate"
    wal_work.mkdir()
    tp_dir = repo_root / "examples" / "stocks" / "tickerplant"
    progs_dir = repo_root / "tests" / "v2" / "programs"
    subprocess.run(
        [str(kg_bin), str(progs_dir / "tickerplant_native_wal.kg"), str(tp_dir / "journal.kg")],
        cwd=str(wal_work),
        check=True,
        timeout=20,
    )
    # Copy hdb.kg at the relative path expected by tickerplant_seal.kg, or run from a mirror
    mirror_root = tmp_path / "seal_mirror"
    (mirror_root / "examples" / "stocks" / "tickerplant").mkdir(parents=True)
    shutil.copy2(tp_dir / "hdb.kg", mirror_root / "examples" / "stocks" / "tickerplant" / "hdb.kg")
    (mirror_root / "tests" / "v2" / "programs").mkdir(parents=True)
    shutil.copy2(progs_dir / "tickerplant_seal.kg", mirror_root / "tests" / "v2" / "programs" / "tickerplant_seal.kg")
    run_seal_dir = mirror_root / "tests" / "v2" / "run"
    run_seal_dir.mkdir(parents=True)
    subprocess.run(
        [str(kg_bin), "--strict", "2", str(mirror_root / "tests" / "v2" / "programs" / "tickerplant_seal.kg")],
        cwd=str(run_seal_dir),
        check=True,
        timeout=20,
    )

    # 5) Honest Lean 4 toolchain verification gate (fail loudly if lean is missing)
    lean_bin = shutil.which("lean")
    if not lean_bin:
        pytest.fail("Lean 4 toolchain ('lean') not found on PATH; cannot run .github/verification/check-lean.sh")
    lean_proc = subprocess.run(
        ["bash", str(repo_root / ".github" / "verification" / "check-lean.sh")],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=300,
    )
    assert lean_proc.returncode == 0, f"check-lean.sh failed:\n{lean_proc.stdout}\n{lean_proc.stderr}"


@pytest.mark.tier4
@pytest.mark.toolchain
def test_t4_w6_wasm_compile_mkdocs_strict_and_browser_playground_workflow(
    kg_bin: Path, kgpy_cmd: list[str], node_bin: str, mkdocs_build_strict, repo_root: Path, run_kg, tmp_path: Path
):
    """Workflow 6 (F2, F13, F14): kg compile wasm + mkdocs build --strict + Node playground_core session."""
    # 1) Strict MkDocs site build & offline playground asset check
    site_dir = tmp_path / "site"
    docs_proc = mkdocs_build_strict(site_dir)
    assert docs_proc.returncode == 0, f"mkdocs build --strict failed:\n{docs_proc.stdout}\n{docs_proc.stderr}"

    pg_html = site_dir / "playground" / "index.html"
    assert pg_html.is_file()
    html_text = pg_html.read_text(encoding="utf-8")
    assert 'id="klong-playground"' in html_text
    assert "playground.js" in html_text and "playground.css" in html_text

    site_pg = site_dir / "assets" / "playground"
    for asset in ("klong_wasm.wasm", "playground_core.mjs", "playground.js", "playground.css"):
        assert (site_pg / asset).is_file(), f"Missing built playground asset: {asset}"
        if asset.endswith((".js", ".mjs", ".css")):
            assert not re.search(r"https?://", (site_pg / asset).read_text(encoding="utf-8"))
    for static_name in ("mavg", "fir", "pid"):
        for ext in ("wasm", "mjs", "c", "h"):
            assert (site_pg / "static" / f"{static_name}.{ext}").is_file()

    # 2) Compile custom kernel + examples/embedded/{mavg,fir,pid}.kg via kg compile wasm & check kgpy emit parity
    custom_src = tmp_path / "scale_bias.kg"
    custom_src.write_text('sb::{3*x+2}\n.entry("sb"; "int -> int")\n', encoding="utf-8")
    custom_out = tmp_path / "wasm_custom"
    res_custom = subprocess.run(
        [str(kg_bin), "compile", "wasm", "-o", str(custom_out), str(custom_src)],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert res_custom.returncode == 0, f"kg compile wasm custom failed:\n{res_custom.stderr}"
    assert (custom_out / "scale_bias.wasm").is_file() and (custom_out / "scale_bias.mjs").is_file()

    emit_out = tmp_path / "kgpy_emit"
    res_kgpy_emit = subprocess.run(
        [*kgpy_cmd, "compile", "wasm", "--emit-only", "-o", str(emit_out), str(custom_src)],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert res_kgpy_emit.returncode == 0, f"kgpy compile wasm --emit-only failed:\n{res_kgpy_emit.stderr}"
    assert (emit_out / "scale_bias.c").read_text(encoding="utf-8") == (custom_out / "scale_bias.c").read_text(encoding="utf-8")

    kg_sb = int(run_kg(f'.l("{custom_src.as_posix()}"); sb(7)', check=True).stdout.strip())

    # 3) Run interactive playground session, presets, static demos, MemFs setFile, and compiled kernel in Node
    node_script = f"""
import assert from "node:assert/strict";
import {{ PRESETS, STATIC_DEMOS, createKlongSession, runStaticDemo }} from {json.dumps((site_pg / "playground_core.mjs").resolve().as_uri())};
import {{ instantiate as instantiateCustom }} from {json.dumps((custom_out / "scale_bias.mjs").resolve().as_uri())};

const customMod = await instantiateCustom({json.dumps(str(custom_out / "scale_bias.wasm"))});
assert.equal(customMod.sb(7), {kg_sb});

const session = await createKlongSession({json.dumps(str(site_pg / "klong_wasm.wasm"))});
assert.equal(session.setFile("/lib/helper.kg", "dbl::{{x*2}}"), true);
let r = session.eval('.l("/lib/helper.kg"); dbl(21)');
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "42");

// Error recovery preserves session usability
r = session.eval('1+"bad"');
assert.equal(r.ok, false);
assert.match(r.error, /type error/);
r = session.eval('.exactdot([100 200]; [3 -1])');
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "100");

for (const preset of PRESETS) {{
  session.reset();
  const pr = session.eval(preset.code);
  assert.equal(pr.ok, true, `preset ${{preset.id}} failed: ${{pr.error}}`);
}}

for (const key of Object.keys(STATIC_DEMOS)) {{
  const out = await runStaticDemo(key, {json.dumps((site_pg / "static").resolve().as_uri() + "/")});
  assert.ok(out.cSource.length > 0 && out.hSource.length > 0);
}}
console.log("WASM_WORKFLOW_OK");
"""
    node_proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", node_script],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert node_proc.returncode == 0, f"Node WASM workflow failed:\n{node_proc.stdout}\n{node_proc.stderr}"
    assert node_proc.stdout.strip() == "WASM_WORKFLOW_OK"


@pytest.mark.tier4
@pytest.mark.network
def test_t4_w7_multi_host_kg_kgpy_networked_serving_and_undefined_workflow(
    kg_bin: Path, free_tcp_port, tmp_path: Path
):
    """Workflow 7 (F3, F4, F6): native kg .srv + kgpy .web/.cli/.ws serving .aj/.mavg & :undefined cleanly."""
    ipc_port, http_port, ws_port = _distinct_ports(free_tcp_port, 3)

    kg_srv_script = tmp_path / "analytics_srv.kg"
    kg_srv_script.write_text(
        'trades::.table(:{["sym" ["AAPL" "AAPL" "AAPL"]] ["ts" [10 20 30]] ["px" [100.0 102.0 106.0]]})\n'
        'quotes::.table(:{["sym" ["AAPL" "AAPL"]] ["ts" [15 25]] ["bid" [99.0 103.0]]})\n'
        'enrich(dummy)::{[j ma]; j::.aj(trades; quotes; ["sym" "ts"]); ma::.mavg(2; j@"px"); [;(j@"bid");ma]}\n'
        'echo(v)::{v}\n'
        '.srv(.a@0)\n',
        encoding="utf-8",
    )

    kgpy, loops = create_repl()
    ioloop = loops[0]
    ws_server_msgs: list = []

    async def _ws_handler(ws):
        async for raw in ws:
            payload = json.loads(raw)
            ws_server_msgs.append(payload)
            await ws.send(json.dumps({"echo": payload}))

    async def _start_ws():
        return await websockets.serve(_ws_handler, "127.0.0.1", ws_port)

    async def _stop_ws(srv):
        srv.close()
        await srv.wait_closed()

    ws_server = asyncio.run_coroutine_threadsafe(_start_ws(), ioloop).result(timeout=5.0)
    web_handle = None
    ws_handle = None

    with _kg_ipc_server(kg_bin, kg_srv_script, ipc_port, tmp_path, log_name="analytics_srv.log"):
        try:
            with _capture_root_logs() as logs:
                kgpy('.py("klongpy.web")')
                kgpy('.py("klongpy.ws")')
                for hook in (".srv.o", ".srv.c", ".srv.e"):
                    assert kgpy[hook] is KLONG_UNDEFINED

                _bounded_call(lambda: kgpy(f'c::.cli("127.0.0.1:{ipc_port}")'))

                # Verify :undefined round-trip from native kg -> kgpy without np.inf
                undef_arr = _bounded_call(lambda: kgpy("c(:echo,,[;:undefined;42])"))
                assert undef_arr[0] is KLONG_UNDEFINED and undef_arr[1] == 42
                assert not any(isinstance(v, float) and math.isinf(v) for v in undef_arr)

                kgpy(
                    'quoteHandler(q)::{[res]; res::c(:enrich,,0); '
                    ':{;"type";"application/json";"body";.json(res)}};'
                    'postEcho::{[res]; res::c(:echo,,[;(x?"sym");:undefined]); '
                    ':{;"type";"application/json";"body";.json(res)}};'
                    'badHandler(q)::{:{;"status";99}};'
                    'getRoutes:::{;"/quote";quoteHandler;"/bad";badHandler};'
                    'postRoutes:::{;"/signal";postEcho}'
                )
                web_handle = kgpy(f'wh::.web("127.0.0.1:{http_port}";getRoutes;postRoutes)')
                _wait_tcp_listening(http_port)

                st_get, ctype_get, body_get = _http_request("GET", http_port, "/quote")
                assert st_get == 200
                assert "application/json" in (ctype_get or "")
                bids, ma = json.loads(body_get)
                assert bids == [None, 99.0, 103.0]
                np.testing.assert_allclose(ma, [100.0, 101.0, 104.0], rtol=1e-12, atol=1e-12)

                st_post, _, body_post = _http_request("POST", http_port, "/signal", data=b"sym=AAPL")
                assert st_post == 200
                assert json.loads(body_post) == ["AAPL", None]

                stderr_buf = io.StringIO()
                with contextlib.redirect_stderr(stderr_buf):
                    st_bad, _, body_bad = _http_request("GET", http_port, "/bad")
                    assert st_bad == 500
                    assert body_bad == "handler failed"
                assert "web GET /bad: handler failed:" in stderr_buf.getvalue()

                kgpy("wsInbox::[]; .ws.m::{wsInbox::wsInbox,,y;0}")
                ws_handle = kgpy(f'w::.ws("ws://127.0.0.1:{ws_port}")')
                kgpy('w([;"AAPL";(c(:enrich,,0)@1)])')
                _wait_until(
                    lambda: len(ws_server_msgs) == 1 and len(kgpy("wsInbox")) == 1,
                    timeout=5.0,
                    desc="WS delivery of kg analytics",
                )
                assert ws_server_msgs[0][0] == "AAPL"
                np.testing.assert_allclose(ws_server_msgs[0][1], [100.0, 101.0, 104.0], rtol=1e-12, atol=1e-12)

                kgpy('w([;"AAPL";(c(:enrich,,0)@0)])')
                _wait_until(
                    lambda: len(ws_server_msgs) == 2 and len(kgpy("wsInbox")) == 2,
                    timeout=5.0,
                    desc="WS delivery of kg analytics with :undefined",
                )
                assert ws_server_msgs[1] == ["AAPL", [None, 99.0, 103.0]]

                kgpy('w(:{;"sym";"AAPL";"bids";(c(:enrich,,0)@0);"u";:undefined})')
                _wait_until(
                    lambda: len(ws_server_msgs) == 3 and len(kgpy("wsInbox")) == 3,
                    timeout=5.0,
                    desc="WS delivery of Klong dict with :undefined",
                )
                assert ws_server_msgs[2] == {"sym": "AAPL", "bids": [None, 99.0, 103.0], "u": None}

                assert kgpy(".wsc(w)") == 1
                ws_handle = None
                assert kgpy(".webc(wh)") == 1
                web_handle = None
                assert _bounded_call(lambda: kgpy(".clic(c)")) == 1
            assert logs.errors == [], f"Logging errors during multi-host workflow: {logs.errors}"
        finally:
            if ws_handle is not None and ws_handle.is_open():
                with contextlib.suppress(Exception):
                    ws_handle.close()
            if web_handle is not None and getattr(web_handle, "runner", None) is not None:
                with contextlib.suppress(Exception):
                    web_handle.close()
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(_stop_ws(ws_server), ioloop).result(timeout=5.0)
            with contextlib.suppress(Exception):
                kgpy[".system"]["closeEvent"].trigger()
            cleanup_repl(loops)
