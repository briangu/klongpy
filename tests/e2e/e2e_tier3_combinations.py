"""Tier 3 pairwise cross-feature combinatorial E2E tests (F1-F14)."""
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


def _section(text: str, title: str) -> str:
    return text.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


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


def _klong_literal(val) -> str:
    if val is None:
        return ":undefined"
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, str):
        escaped = val.replace('"', '""')
        return f'"{escaped}"'
    if isinstance(val, (list, tuple)):
        if not val:
            return "[]"
        inner = ";".join(_klong_literal(item) for item in val)
        return f"[;{inner}]"
    raise TypeError(f"unsupported Klong literal: {val!r}")


# ---------------------------------------------------------------------------
# Tier 3 Pairwise Cross-Feature Combinations (16 tests across F1-F14)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
def test_t3_01_aj_and_wj_shared_trades_quotes(run_kg, klong_interp):
    """F4 x F5: .aj and .wj over identical multi-symbol trades and quotes tables."""
    expr = (
        'trades::.table(:{["sym" ["AAPL" "MSFT" "AAPL" "AAPL" "GOOG"]] '
        '["ts" [100 105 120 150 200]] ["qty" [10 20 30 40 50]]});'
        'quotes::.table(:{["sym" ["AAPL" "AAPL" "AAPL" "MSFT"]] '
        '["ts" [110 120 120 100]] ["bid" [150 151 152 300]]});'
        'ajRes::.aj(trades; quotes; ["sym" "ts"]);'
        'wZero::[;(trades@"ts");(trades@"ts")];'
        'wjZero::.wj(trades; quotes; ["sym" "ts"]; wZero; [;["last_bid" :last "bid"] ["cnt" :count "bid"]]);'
        'wWin::[;(trades@"ts")-15;(trades@"ts")];'
        'wjSum::.wj(trades; quotes; ["sym" "ts"]; wWin; [;["sum_bid" :sum "bid"] [;"custom_sum";{+/x};"bid"]]);'
        '.p(.json([;(ajRes@"bid");(wjZero@"last_bid");(wjZero@"cnt");(wjSum@"sum_bid");(wjSum@"custom_sum")]))'
    )
    proc = run_kg(expr)
    assert proc.returncode == 0, f"kg .aj/.wj failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    aj_bid, wj_zero_bid, wj_zero_cnt, wj_sum_bid, wj_custom_sum = json.loads(proc.stdout.splitlines()[0])
    assert aj_bid == [None, 300, 152, 152, None]
    assert wj_zero_bid == [None, None, 152, None, None]
    assert wj_zero_cnt == [0, 0, 2, 0, 0]
    # AAPL@100 -> []; MSFT@105 -> [300]; AAPL@120 -> [150 151 152]; AAPL@150 -> []; GOOG@200 -> []
    assert wj_sum_bid == [None, 300, 150 + 151 + 152, None, None]
    assert wj_custom_sum == [[], 300, 150 + 151 + 152, [], []]

    k = klong_interp()
    assert k(
        'trades::.table(:{["sym" ["AAPL" "MSFT" "AAPL"]] ["ts" [100 105 120]] ["qty" [10 20 30]]});'
        'quotes::.table(:{["sym" ["AAPL" "AAPL" "MSFT"]] ["ts" [110 120 100]] ["bid" [150 152 300]]});'
        'j::.aj(trades; quotes; ["sym" "ts"]); j@"bid"'
    )[1] == 300


@pytest.mark.tier3
def test_t3_02_aj_and_rolling_mavg_msum_mstd_pipeline(run_kg):
    """F4 x F6: .aj matched trade/quote stream fed into .mavg/.msum/.mstd rolling signals."""
    expr = (
        'trades::.table(:{["sym" ["AAPL" "MSFT" "AAPL" "AAPL" "MSFT" "AAPL"]] '
        '["ts" [105 110 120 130 140 150]] '
        '["px" [100.0 200.0 102.0 106.0 204.0 104.0]]});'
        'quotes::.table(:{["sym" ["AAPL" "AAPL" "AAPL" "MSFT" "MSFT"]] '
        '["ts" [100 115 145 100 135]] '
        '["bid" [99.0 101.0 103.0 199.0 203.0]]});'
        'j::.aj(trades; quotes; ["sym" "ts"]);'
        'aaplIdx::*(=(j@"sym"));'
        'spread::((j@"px")@aaplIdx) - ((j@"bid")@aaplIdx);'
        'ma::.mavg(3; spread);'
        'ms::.msum(3; spread);'
        'sd::.mstd(3; spread);'
        '.p(.json([;spread;ma;ms;sd]))'
    )
    proc = run_kg(expr)
    assert proc.returncode == 0, f"kg .aj+.mavg/.msum/.mstd failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    spread, ma, ms, sd = json.loads(proc.stdout.splitlines()[0])
    # AAPL spreads at ts=[105,120,130,150] vs bids=[99,101,101,103] -> [1.0, 1.0, 5.0, 1.0]
    expected_spread = pd.Series([1.0, 1.0, 5.0, 1.0])
    np.testing.assert_allclose(spread, expected_spread.to_numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ma, expected_spread.rolling(3, min_periods=1).mean().to_numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ms, expected_spread.rolling(3, min_periods=1).sum().to_numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sd, expected_spread.rolling(3, min_periods=1).std(ddof=0).to_numpy(), rtol=1e-12, atol=1e-12)


@pytest.mark.tier3
def test_t3_03_wj_and_exactdot_exactsum_notional(run_kg):
    """F5 x F1: .wj windowed aggregations combined with .exactdot and .exactsum."""
    expr = (
        'trades::.table(:{["sym" ["IBM" "IBM" "AMD"]] ["ts" [100 120 110]] ["px" [9007199254740993 10500 8000]]});'
        'fills::.table(:{["sym" ["IBM" "IBM" "IBM" "AMD" "AMD"]] '
        '["ts" [95 100 115 105 110]] ["qty" [2 3 5 10 20]]});'
        'w::[;(trades@"ts")-10;(trades@"ts")];'
        'joined::.wj(trades; fills; ["sym" "ts"]; w; [;["sum_qty" :sum "qty"]]);'
        'wqty::joined@"sum_qty";'
        'notional::.exactdot(trades@"px"; wqty);'
        'totQty::.exactsum(wqty);'
        '.p(.json([;wqty;$notional;totQty]))'
    )
    proc = run_kg(expr)
    assert proc.returncode == 0, f"kg .wj+.exactdot failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    wqty, notional_str, tot_qty = json.loads(proc.stdout.splitlines()[0])
    expected_wqty = [5, 5, 30]
    expected_notional = 9007199254740993 * 5 + 10500 * 5 + 8000 * 30
    assert wqty == expected_wqty
    assert int(notional_str) == expected_notional
    assert tot_qty == sum(expected_wqty)


@pytest.mark.tier3
def test_t3_04_aj_and_exactround_tick_quantization(run_kg, klong_interp):
    """F4 x F1: .aj matched spreads quantized with banker's .exactround(:even)."""
    expr = (
        'trades::.table(:{["sym" ["AAPL" "AAPL" "AAPL" "MSFT"]] '
        '["ts" [10 20 30 40]] ["px" [10025 10035 9985 20015]]});'
        'quotes::.table(:{["sym" ["AAPL" "AAPL"]] '
        '["ts" [15 25]] ["bid" [10000 10050]]});'
        'j::.aj(trades; quotes; ["sym" "ts"]);'
        'bids::j@"bid";pxs::j@"px";'
        'roundSpread::{:[~:_y;.exactround(x-y;10;:even);:undefined]};'
        'res::{roundSpread(pxs@x;bids@x)}\'!#j;'
        '.p(.json([;bids;res]))'
    )
    proc = run_kg(expr)
    assert proc.returncode == 0, proc.stderr
    bids, res = json.loads(proc.stdout.splitlines()[0])
    assert bids == [None, 10000, 10050, None]

    # Exact half-to-even verification: (10035-10000)/10 = 3.5 -> 4; (9985-10050)/10 = -6.5 -> -6
    def py_even(num: int, den: int) -> int:
        return int((Decimal(num) / Decimal(den)).to_integral_value(rounding=ROUND_HALF_EVEN))

    assert res == [None, py_even(35, 10), py_even(-65, 10), None]

    k = klong_interp()
    assert k(".exactround(35;10;:even)") == 4
    assert k(".exactround(-65;10;:even)") == -6


@pytest.mark.tier3
@pytest.mark.network
def test_t3_05_tickerplant_head_keyed_latest_and_wal_replay(kg_bin: Path, repo_root: Path, free_tcp_port, tmp_path: Path):
    """F7 x F9: head.kg >4096-row sparse latest(sym) + torn WAL tail replay recovery."""
    tp_dir = repo_root / "examples" / "stocks" / "tickerplant"
    shutil.copy2(tp_dir / "journal.kg", tmp_path / "journal.kg")
    (tmp_path / "transfer").mkdir()
    head_port = free_tcp_port()

    with _kg_ipc_server(kg_bin, tp_dir / "head.kg", head_port, tmp_path, "127.0.0.1:1"):
        with _ipc_connect(head_port) as client:
            ts = list(reversed(range(4097)))
            syms = [99] + [7] * 4096
            pxs = [100 + i for i in range(4097)]
            qtys = [1] * 4097
            assert client.call("publish", 0, ts, syms, pxs, qtys) == 4097
            assert client.call("publish", 4097, [5000], [42], [555], [3]) == 4098
            assert client.call("latest", 99).tolist() == [0, 100]
            assert client.call("latest", 7).tolist() == [4096, 4196]
            assert client.call("latest", 42).tolist() == [4097, 555]
            assert len(client.call("latest", 404)) == 0

    wal_path = tmp_path / "log" / "day-0.wal"
    committed = wal_path.read_bytes()
    torn_frame = _encode_kgt2_frame(0, 4098, [6000], [99], [999], [1])
    wal_path.write_bytes(committed + torn_frame[:28])

    with _kg_ipc_server(kg_bin, tp_dir / "head.kg", head_port, tmp_path, "127.0.0.1:1"):
        assert wal_path.read_bytes() == committed
        with _ipc_connect(head_port) as client:
            assert client.request("nextSeq") == 4098
            assert client.call("latest", 99).tolist() == [0, 100]
            assert client.call("latest", 7).tolist() == [4096, 4196]
            assert client.call("latest", 42).tolist() == [4097, 555]


@pytest.mark.tier3
@pytest.mark.network
def test_t3_06_tickerplant_head_hdb_seal_and_duckdb_decimal(
    kg_bin: Path, repo_root: Path, free_tcp_port, run_kg, tmp_path: Path
):
    """F7 x F11: tickerplant head + hdb seal + DuckDB DECIMAL & NULL readback."""
    tp_dir = repo_root / "examples" / "stocks" / "tickerplant"
    shutil.copy2(tp_dir / "journal.kg", tmp_path / "journal.kg")
    (tmp_path / "transfer").mkdir()
    hdb_port, head_port = _distinct_ports(free_tcp_port, 2)
    hdb_addr = f"127.0.0.1:{hdb_port}"

    large_px = 9_007_199_254_740_993
    with _kg_ipc_server(kg_bin, tp_dir / "hdb.kg", hdb_port, tmp_path, log_name="hdb.log"):
        with _kg_ipc_server(kg_bin, tp_dir / "head.kg", head_port, tmp_path, hdb_addr, log_name="head.log"):
            with _ipc_connect(head_port) as head_cli:
                assert head_cli.call("publish", 0, [100, 101], [10, 20], [large_px, 2500], [3, 4]) == 2
                assert head_cli.call("latest", 10).tolist() == [0, large_px]
                assert head_cli.call("latest", 20).tolist() == [1, 2500]
                assert head_cli.call("roll", 0) == 2
                assert head_cli.request("[;dayNo;dayFirst;nextSeq]").tolist() == [1, 2, 2]
                assert len(head_cli.call("latest", 10)) == 0
                assert head_cli.request("liveStats()").tolist() == [0, 0, 0, 0]

        with _ipc_connect(hdb_port) as hdb_cli:
            assert hdb_cli.call("historyQuote", 0, 10).tolist() == [0, large_px]
            assert hdb_cli.call("historyQuote", 0, 20).tolist() == [1, 2500]
            assert hdb_cli.call("historyStats", 0).tolist() == [2, 1, large_px + 2500, 7]

    with duckdb.connect(str(tmp_path / "history.duckdb"), read_only=True) as con:
        rows = con.execute("SELECT seq, sym, px, qty FROM trades WHERE dayno=0 ORDER BY seq").fetchall()
        assert rows == [(0, 10, large_px, 3), (1, 20, 2500, 4)]

    sql_check = run_kg(
        'db::.db("history.duckdb");'
        'dec0::db("SELECT CAST(px AS DECIMAL(19,0)) FROM trades WHERE seq=0");'
        'dec2::db("SELECT CASE WHEN seq=0 THEN NULL ELSE CAST(px AS DECIMAL(10,2))/100.0 END FROM trades ORDER BY seq");'
        '.p(.json([;$dec0;dec2]))',
        cwd=tmp_path,
        check=True,
    )
    dec0_str, dec2 = json.loads(sql_check.stdout.splitlines()[0])
    assert int(dec0_str) == large_px
    assert dec2[0] is None
    assert math.isclose(dec2[1], 25.0, rel_tol=1e-12)


@pytest.mark.tier3
def test_t3_07_parquet_alias_and_aj_wj_join(run_kg, tmp_path: Path):
    """F12 x F4/F5: read-only Parquet alias joined via .aj and .wj."""
    trades_pq = tmp_path / "trades.parquet"
    quotes_pq = tmp_path / "quotes.parquet"
    with duckdb.connect() as con:
        con.execute(
            "COPY (SELECT * FROM (VALUES ('AAPL',100,10),('MSFT',105,20),('AAPL',120,30),('GOOG',200,40)) "
            "t(sym,ts,qty)) TO ? (FORMAT PARQUET)",
            [str(trades_pq)],
        )
        con.execute(
            "COPY (SELECT * FROM (VALUES ('AAPL',110,150),('AAPL',120,152),('MSFT',100,300)) "
            "q(sym,ts,bid)) TO ? (FORMAT PARQUET)",
            [str(quotes_pq)],
        )

    expr = (
        't::.table("trades.parquet");'
        'alias::t;'
        'q::.table("quotes.parquet");'
        'insErr::.try({.insert(alias;["AAPL" 130 5])};[]);'
        'ajOut::.aj(alias; q; ["sym" "ts"]);'
        'w::[;(alias@"ts")-15;(alias@"ts")];'
        'wjOut::.wj(alias; q; ["sym" "ts"]; w; [;["sum_bid" :sum "bid"]]);'
        '.p(.json([;(insErr@0);(#alias);(alias@"qty");(ajOut@"bid");(wjOut@"sum_bid")]))'
    )
    proc = run_kg(expr, cwd=tmp_path)
    assert proc.returncode == 0, f"kg parquet+.aj/.wj failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    ins_ok, alias_len, alias_qty, aj_bid, wj_bid = json.loads(proc.stdout.splitlines()[0])
    assert ins_ok == 0
    assert alias_len == 4
    assert alias_qty == [10, 20, 30, 40]
    assert aj_bid == [None, 300, 152, None]
    assert wj_bid == [None, 300, 150 + 152, None]


@pytest.mark.tier3
def test_t3_08_duckdb_sql_null_decimal_to_aj_mavg_exactsum(run_kg):
    """F11 x F4/F6/F1: DuckDB NULL & DECIMAL across >2048 chunks -> .exactsum, .aj, .mavg."""
    expr = (
        'd::.db(:{});'
        'exactVec::d("SELECT CASE WHEN i=2047 OR i=2048 THEN NULL ELSE 9007199254740993::DECIMAL(18,0) END '
        'FROM range(2052) t(i) ORDER BY i");'
        'cleanExact::exactVec@&{~:_x}\'exactVec;'
        'totalExact::.exactsum(cleanExact);'
        'decs::d("SELECT (100 + i)::DECIMAL(10,2) / 10.0 AS px FROM range(5) t(i) ORDER BY i");'
        'tr::.table(:{;"sym";["AAPL" "AAPL" "AAPL" "AAPL" "AAPL"];"ts";[10 20 30 40 50];"px";decs});'
        'qt::.table(:{;"sym";["AAPL" "AAPL"];"ts";[15 35];"bid";[9.5 10.2]});'
        'j::.aj(tr; qt; ["sym" "ts"]);'
        'ma::.mavg(3; j@"px");'
        '.p(.json([;(exactVec@2047);(exactVec@2048);$totalExact;(j@"bid");ma]))'
    )
    proc = run_kg(expr)
    assert proc.returncode == 0, f"kg SQL+.aj/.mavg/.exactsum failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    null_2047, null_2048, total_exact_str, j_bid, ma = json.loads(proc.stdout.splitlines()[0])
    assert null_2047 is None and null_2048 is None
    assert int(total_exact_str) == 2050 * 9007199254740993
    assert j_bid == [None, 9.5, 9.5, 10.2, 10.2]
    expected_ma = pd.Series([10.0, 10.1, 10.2, 10.3, 10.4]).rolling(3, min_periods=1).mean().to_numpy()
    np.testing.assert_allclose(ma, expected_ma, rtol=1e-12, atol=1e-12)


@pytest.mark.tier3
def test_t3_09_heap_limit_fail_every_try_recovery_with_aj_wj_table(run_kg):
    """F10 x F4/F5: --heap-limit & --fail-every .try recovery followed by .aj/.wj/table ops."""
    heap_expr = (
        'trades::.table(:{["sym" ["AAPL" "AAPL"]] ["ts" [10 30]] ["qty" [5 10]]});'
        'quotes::.table(:{["sym" ["AAPL" "AAPL"]] ["ts" [5 25]] ["bid" [100 102]]});'
        'oom::.try({!1000000};[]);'
        'kt::.table(:{["k" [1 2]] ["v" [10 20]]});.index(kt;["k"]);'
        'insOom::.try({.insert(kt;{,[;x;x]}\'!200000)};[]);'
        'j::.aj(trades; quotes; ["sym" "ts"]);'
        'w::[;(trades@"ts")-10;(trades@"ts")];'
        'wjOut::.wj(trades; quotes; ["sym" "ts"]; w; [;["sum_bid" :sum "bid"]]);'
        '.p(.json([;(oom@0);((oom@1)@"kind");(insOom@0);((insOom@1)@"kind");(#kt);(j@"bid");(wjOut@"sum_bid")]))'
    )
    proc_heap = run_kg(["--heap-limit", "512K", "-e", heap_expr])
    assert proc_heap.returncode == 0, (
        f"kg --heap-limit recovery failed:\nstdout:\n{proc_heap.stdout}\nstderr:\n{proc_heap.stderr}"
    )
    oom_ok, oom_kind, ins_ok, ins_kind, kt_len, aj_bid, wj_bid = json.loads(proc_heap.stdout.splitlines()[0])
    assert (oom_ok, oom_kind) == (0, "memory")
    assert (ins_ok, ins_kind) == (0, "memory")
    assert kt_len == 2
    assert aj_bid == [100, 102]
    assert wj_bid == [100, 102]

    # Sweep small N so pre-.try parse/setup OOMs are verified clean ("memory error", no panic)
    # and N = P + 1 injects inside .try({!50000};[]) with full recovery.
    # Note: --fail-every N remains armed for subsequent LARGE (>=512B) allocs; keep post-.try check <512B.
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


@pytest.mark.tier3
def test_t3_10_parquet_alias_stale_file_version_and_db_isolation(run_kg, tmp_path: Path):
    """F12 x F11: Parquet alias stale FileVersion rejection alongside isolated .db connections."""
    expr = (
        'd::.db(:{});'
        'd("COPY (SELECT 11 AS held, 77 AS cold) TO \'ver.parquet\' (FORMAT PARQUET)");'
        't::.table("ver.parquet");'
        'alias::t;'
        'firstHeld::alias@"held";'
        'tLive::.table("ver.parquet");'
        'liveDb::.db(:{;"t";tLive});'
        'auxDb::.db(:{});'
        'auxDb("BEGIN");auxDb("CREATE TABLE notes(n BIGINT)");auxDb("INSERT INTO notes VALUES (1)");'
        '.df("ver.parquet");'
        'd("COPY (SELECT 999 AS held, 888 AS cold) TO \'ver.parquet\' (FORMAT PARQUET)");'
        'cachedHeld::alias@"held";'
        'staleCold::.try({alias@"cold"};[]);'
        'auxDb("ROLLBACK");'
        'reopenedCold::(.table("ver.parquet"))@"cold";'
        'liveHeld::liveDb("SELECT held FROM t");'
        'diskCold::auxDb("SELECT cold FROM read_parquet(\'ver.parquet\')");'
        '.p(.json([;firstHeld;cachedHeld;(staleCold@0);((staleCold@1)@"message");reopenedCold;liveHeld;diskCold]))'
    )
    proc = run_kg(expr, cwd=tmp_path, check=True)
    first_h, cached_h, stale_ok, stale_msg, reopened_c, live_h, disk_c = json.loads(proc.stdout.splitlines()[0])
    assert first_h == [11]
    assert cached_h == [11]
    assert stale_ok == 0
    assert "Parquet file changed" in stale_msg
    assert reopened_c == [888]
    assert live_h == 11
    assert disk_c == 888


@pytest.mark.tier3
def test_t3_11_slotfold_exact_notional_and_exactdot_parity(run_kg, repo_root: Path):
    """F8 x F1: exact_notional.kg foldNotional matches .exactdot; fixed-width Rust eval catches overflow."""
    prog = repo_root / "tests" / "v2" / "programs" / "exact_notional.kg"
    rows = [
        [9_223_372_036_854_775_807, 2],
        [9_223_372_036_854_775_807, -2],
        [100_025, 250],
        [99_980, -100],
        [100_110, 150],
    ]
    prices = [r[0] for r in rows]
    qtys = [r[1] for r in rows]
    expected = sum(p * q for p, q in rows)

    expr = (
        f'.l("{prog.as_posix()}");'
        f'rows::{_klong_literal(rows)};'
        f'px::{_klong_literal(prices)};'
        f'qt::{_klong_literal(qtys)};'
        'fRes::foldNotional(rows);'
        'dRes::.exactdot(px;qt);'
        '.p(.json([;(fRes=dRes);$fRes;$dRes]))'
    )
    proc = run_kg(["--strict", "2", "-e", expr], check=True)
    matched, f_str, d_str = json.loads(proc.stdout.splitlines()[0])
    assert matched == 1
    assert int(f_str) == expected
    assert int(d_str) == expected

    # Fixed-width non-bigint runtime check (exact_notional_eval) verifies overflow raises Kind::Range
    cargo_eval = subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "--manifest-path",
            str(repo_root / "native" / "Cargo.toml"),
            "-p",
            "klong-rt",
            "--no-default-features",
            "--test",
            "exact_notional_eval",
        ],
        cwd=str(repo_root),
        env=_cargo_env(),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert cargo_eval.returncode == 0, f"exact_notional_eval failed:\n{cargo_eval.stdout}\n{cargo_eval.stderr}"


@pytest.mark.tier3
@pytest.mark.network
def test_t3_12_recovery_closing_wal_rejection_and_hdb_seal_preservation(
    kg_bin: Path, repo_root: Path, free_tcp_port, tmp_path: Path
):
    """F9 x F7: malformed/short closing WAL rejected cleanly; restore + seal preserves HDB rows."""
    tp_dir = repo_root / "examples" / "stocks" / "tickerplant"
    shutil.copy2(tp_dir / "journal.kg", tmp_path / "journal.kg")
    (tmp_path / "transfer").mkdir()
    hdb_port, head_port = _distinct_ports(free_tcp_port, 2)
    hdb_addr = f"127.0.0.1:{hdb_port}"
    wal_path = tmp_path / "log" / "day-0.wal"

    with _kg_ipc_server(kg_bin, tp_dir / "head.kg", head_port, tmp_path, hdb_addr, log_name="head.log"):
        with _ipc_connect(head_port) as head_cli:
            assert head_cli.call("publish", 0, [10], [1], [100], [2]) == 1
            assert head_cli.call("publish", 1, [11], [2], [103], [4]) == 2
            with pytest.raises(AssertionError):
                head_cli.call("roll", 0)
            assert head_cli.request("closing") == 1

    backup = wal_path.read_bytes()

    # 1) Torn closing WAL (1-byte truncation) must reject without mutating WAL
    torn = backup[:-1]
    wal_path.write_bytes(torn)
    res_torn = subprocess.run(
        [str(kg_bin), str(tp_dir / "head.kg"), f"127.0.0.1:{head_port}", hdb_addr],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res_torn.returncode != 0
    assert "incomplete closing journal" in res_torn.stderr
    assert wal_path.read_bytes() == torn

    # 2) Short clean closing WAL (64-byte record truncation) must reject without mutating WAL
    short_clean = backup[:-64]
    wal_path.write_bytes(short_clean)
    res_short = subprocess.run(
        [str(kg_bin), str(tp_dir / "head.kg"), f"127.0.0.1:{head_port}", hdb_addr],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res_short.returncode != 0
    assert "journal does not reach the closing watermark" in res_short.stderr
    assert wal_path.read_bytes() == short_clean

    # 3) Restore intact closing WAL, bring up HDB + head, seal cleanly and verify archive
    wal_path.write_bytes(backup)
    with _kg_ipc_server(kg_bin, tp_dir / "hdb.kg", hdb_port, tmp_path, log_name="hdb.log"):
        with _kg_ipc_server(kg_bin, tp_dir / "head.kg", head_port, tmp_path, hdb_addr, log_name="head2.log"):
            with _ipc_connect(head_port) as head_cli:
                assert head_cli.call("roll", 0) == 2
        with _ipc_connect(hdb_port) as hdb_cli:
            assert hdb_cli.call("historyFrom", 0, 0, 8).tolist() == [
                [0, 10, 1, 100, 2],
                [1, 11, 2, 103, 4],
            ]
            assert hdb_cli.call("historyStats", 0).tolist() == [2, 1, 203, 6]


@pytest.mark.tier3
@pytest.mark.toolchain
def test_t3_13_kg_compile_wasm_and_mkdocs_strict_playground_alignment(
    kg_bin: Path, node_bin: str, mkdocs_build_strict, repo_root: Path, run_kg, tmp_path: Path
):
    """F13 x F14: kg compile wasm static output aligns with mkdocs strict playground assets."""
    wasm_out = tmp_path / "wasm_out"
    res_wasm = subprocess.run(
        [str(kg_bin), "compile", "wasm", "-o", str(wasm_out), str(repo_root / "examples" / "embedded" / "mavg.kg")],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert res_wasm.returncode == 0, f"kg compile wasm failed:\n{res_wasm.stdout}\n{res_wasm.stderr}"
    assert (wasm_out / "mavg.wasm").is_file()
    assert (wasm_out / "mavg.mjs").is_file()

    site_dir = tmp_path / "site"
    res_docs = mkdocs_build_strict(site_dir)
    assert res_docs.returncode == 0, f"mkdocs build --strict failed:\n{res_docs.stdout}\n{res_docs.stderr}"

    site_pg = site_dir / "assets" / "playground"
    assert (site_dir / "playground" / "index.html").is_file()
    assert (site_pg / "klong_wasm.wasm").is_file()
    assert (site_pg / "playground_core.mjs").is_file()
    assert (site_pg / "static" / "mavg.wasm").is_file()

    kg_mavg_proc = run_kg('.p(.json(.mavg(4; [4.0 8.0 12.0 16.0 20.0])))', check=True)
    kg_mavg = json.loads(kg_mavg_proc.stdout.splitlines()[0])

    node_script = f"""
import assert from "node:assert/strict";
import {{ instantiate }} from {json.dumps((wasm_out / "mavg.mjs").resolve().as_uri())};
import {{ createKlongSession, runStaticDemo }} from {json.dumps((site_pg / "playground_core.mjs").resolve().as_uri())};

const compiled = await instantiate({json.dumps(str(wasm_out / "mavg.wasm"))});
const compiledOut = [4.0, 8.0, 12.0, 16.0, 20.0].map((v) => compiled.step(v));
const siteStatic = await runStaticDemo("mavg", {json.dumps((site_pg / "static").resolve().as_uri() + "/")});
assert.deepEqual(compiledOut, siteStatic.outputs);
assert.deepEqual(compiledOut.slice(-2), {json.dumps(kg_mavg[-2:])});

const session = await createKlongSession({json.dumps(str(site_pg / "klong_wasm.wasm"))});
const r = session.eval(
  't::.table(:{{["sym" ["AAPL" "AAPL"]] ["ts" [10 20]] ["px" [100 105]]}});' +
  'q::.table(:{{["sym" ["AAPL"]] ["ts" [15]] ["bid" [99]]}});' +
  'j::.aj(t; q; ["sym" "ts"]);' +
  '[;(j@"bid");.exactdot([100 200];[3 4])]'
);
assert.equal(r.ok, true, r.error);
assert.equal(r.result, "[[:undefined 99] 1100]");
console.log("ALIGNED_OK");
"""
    node_proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", node_script],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert node_proc.returncode == 0, f"Node alignment check failed:\n{node_proc.stdout}\n{node_proc.stderr}"
    assert node_proc.stdout.strip() == "ALIGNED_OK"


@pytest.mark.tier3
def test_t3_14_correctness_inventory_gen_system_functions_docs_sync(repo_root: Path, python_bin: str, klong_interp):
    """F1 x F2: correctness inventory, gen_system_functions, and docs sync under -W error::SyntaxWarning."""
    proc = subprocess.run(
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
    assert proc.returncode == 0, (
        f"Inventory/gen_system_functions failed under -W error::SyntaxWarning:\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    k = klong_interp()
    non_fn_vars = {".srv.auth", ".srv.c", ".srv.e", ".srv.o", ".sys.cin", ".sys.cout", ".sys.cerr"}
    registered = {name for name in k.names() if name.startswith(".")} - non_fn_vars
    docs_text = (repo_root / "docs" / "system-functions.md").read_text(encoding="utf-8")
    coverage_text = (repo_root / "docs" / "correctness-coverage.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"^### `(\.[^`]+)`", docs_text, re.M))
    mapped = set(re.findall(r"`(\.[\w.]+)`", _section(coverage_text, "System interfaces and effects")))
    assert registered <= documented
    assert documented <= mapped


@pytest.mark.tier3
@pytest.mark.network
def test_t3_15_ipc_ws_undefined_and_duckdb_sql_null_round_trip(free_tcp_port):
    """F3 x F11: DuckDB SQL NULL -> :undefined round-tripped over IPC & WebSocket without np.inf."""
    server, server_loops = create_repl()
    client, client_loops = create_repl()
    ipc_port, ws_port = _distinct_ports(free_tcp_port, 2)
    ioloop = client_loops[0]
    ws_received: list = []

    async def _ws_handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            ws_received.append(msg)
            await ws.send(json.dumps({"seen": msg}))

    async def _start_ws():
        return await websockets.serve(_ws_handler, "127.0.0.1", ws_port)

    async def _stop_ws(srv):
        srv.close()
        await srv.wait_closed()

    ws_server = asyncio.run_coroutine_threadsafe(_start_ws(), ioloop).result(timeout=5.0)
    ws_handle = None
    try:
        with _capture_root_logs() as logs:
            assert _bounded_call(lambda: server(f'.srv("127.0.0.1:{ipc_port}")')) == 1
            _bounded_call(lambda: client(f'c::.cli("127.0.0.1:{ipc_port}")'))
            _bounded_call(
                lambda: server(
                    'd::.db(:{});'
                    'getNulls::{d("SELECT CASE WHEN i IN (0, 2047, 2048) THEN NULL ELSE i END '
                    'FROM range(2052) t(i) ORDER BY i")}'
                )
            )

            vals = _bounded_call(lambda: client("c(:getNulls,,0)"))
            assert len(vals) == 2052
            assert vals[0] is KLONG_UNDEFINED
            assert vals[2047] is KLONG_UNDEFINED
            assert vals[2048] is KLONG_UNDEFINED
            assert vals[2049] == 2049
            assert not any(isinstance(v, float) and math.isinf(v) for v in vals)

            client('.py("klongpy.ws")')
            for hook in (".srv.o", ".srv.c", ".srv.e"):
                assert client[hook] is KLONG_UNDEFINED
            client("wsInbox::[]")
            client(".ws.m::{wsInbox::wsInbox,,y;0}")
            ws_handle = client(f'w::.ws("ws://127.0.0.1:{ws_port}")')
            # Pass NULL indicator derived from IPC SQL query over WebSocket JSON
            client('w([;(:_(c("getNulls(0)@2048")));(c("getNulls(0)@2049"))])')

            _wait_until(
                lambda: len(ws_received) == 1 and len(client("wsInbox")) == 1,
                timeout=5.0,
                desc="WS round-trip from DuckDB IPC query",
            )
            assert ws_received[0] == [1, 2049]
            assert client("wsInbox") == [{"seen": [1, 2049]}]
            assert client(".wsc(w)") == 1
            ws_handle = None
            assert _bounded_call(lambda: client(".clic(c)")) == 1
            assert _bounded_call(lambda: server(".srv(0)")) == 1
        assert logs.errors == [], f"Logging errors during IPC/WS round-trip: {logs.errors}"
    finally:
        if ws_handle is not None and ws_handle.is_open():
            with contextlib.suppress(Exception):
                ws_handle.close()
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(_stop_ws(ws_server), ioloop).result(timeout=5.0)
        for interp in (client, server):
            with contextlib.suppress(Exception):
                interp[".system"]["closeEvent"].trigger()
        for loops in (client_loops, server_loops):
            with contextlib.suppress(Exception):
                _bounded_call(lambda l=loops: cleanup_repl(l), timeout=15.0)


@pytest.mark.tier3
@pytest.mark.network
def test_t3_16_web_http_serving_with_live_aj_mavg_query(free_tcp_port):
    """F3 x F4/F6: .web HTTP JSON endpoint serving live .aj + .mavg results with clean logging."""
    klong, loops = create_repl()
    port = free_tcp_port()
    handle = None
    try:
        with _capture_root_logs() as logs:
            klong('.py("klongpy.web")')
            klong(
                'trades::.table(:{["sym" ["AAPL" "AAPL" "AAPL"]] ["ts" [10 20 30]] ["px" [100.0 102.0 106.0]]});'
                'quotes::.table(:{["sym" ["AAPL" "AAPL"]] ["ts" [15 25]] ["bid" [99.0 103.0]]});'
                'quoteFn(q)::{[j ma];'
                'j::.aj(trades;quotes;["sym" "ts"]);'
                'ma::.mavg(2;j@"px");'
                ':{;"type";"application/json";"body";.json([;(j@"bid");ma])}};'
                'badFn(q)::{:{;"status";99}};'
                'get:::{;"/quote";quoteFn;"/bad";badFn}'
            )
            handle = klong(f'wh::.web("127.0.0.1:{port}";get;:{{}})')
            _wait_tcp_listening(port)

            status, ctype, body = _http_request("GET", port, "/quote")
            assert status == 200
            assert "application/json" in (ctype or "")
            bids, ma = json.loads(body)
            assert bids == [None, 99.0, 103.0]
            np.testing.assert_allclose(ma, [100.0, 101.0, 104.0], rtol=1e-12, atol=1e-12)

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                st_err, _, body_err = _http_request("GET", port, "/bad")
                assert st_err == 500
                assert body_err == "handler failed"
            assert "web GET /bad: handler failed:" in stderr_buf.getvalue()

            assert klong(".webc(wh)") == 1
            handle = None
        assert logs.errors == [], f"Logging formatting errors observed: {logs.errors}"
    finally:
        if handle is not None and getattr(handle, "runner", None) is not None:
            with contextlib.suppress(Exception):
                handle.close()
        with contextlib.suppress(Exception):
            klong[".system"]["closeEvent"].trigger()
        cleanup_repl(loops)
