"""Crash the live and historical servers on both sides of an end-of-day handoff."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
import json
import re
import shutil
import socket
import sqlite3
import subprocess
import struct
import sys
import threading
import time
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from examples.stocks.tickerplant.native_bench import NativeClients, native_session
from examples.stocks.tickerplant.profile_report import profile, subscriber_delivery
from examples.stocks.tickerplant.sweep_head import profiled_head, profiled_subscriber, render
from examples.stocks.tickerplant.journal import Journal, records
from tests.ipc_helpers import free_port
from .peer import connect
from .runtime import ROOT, PROGRAMS


EXAMPLE = ROOT / "examples/stocks/tickerplant"


@contextmanager
def journal_server(port, directory, *args):
    command = [sys.executable, "-m", "examples.stocks.tickerplant.journal", "serve",
               "--port", str(port), "--directory", str(directory), *args]
    with (directory.parent / "journal.log").open("ab") as log:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 10
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=.1):
                        break
                except OSError:
                    time.sleep(.025)
            else:
                pytest.fail((directory.parent / "journal.log").read_text())
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)


@pytest.fixture(autouse=True)
def stage_journal_for_generated_heads(tmp_path):
    shutil.copyfile(EXAMPLE / "journal.kg", tmp_path / "journal.kg")


def test_binary_file_primitives(kg, tmp_path):
    subprocess.run([*kg, str(PROGRAMS / "tickerplant_files.kg")], cwd=tmp_path, check=True, timeout=10)


def test_native_ticker_wal(kg, tmp_path):
    subprocess.run([*kg, str(PROGRAMS / "tickerplant_native_wal.kg"), str(EXAMPLE / "journal.kg")], cwd=tmp_path, check=True, timeout=15)


def test_archive_reconciles_sequence_before_receipt(kg, tmp_path):
    parsed = subprocess.run([*kg, "--strict", "2", "--dump-ast", str(EXAMPLE / "hdb.kg")],
                            cwd=tmp_path, check=True, capture_output=True, text=True, timeout=15).stdout
    statements = parsed.splitlines(keepends=True)
    admission = "".join(line for line in statements if line.startswith((
        '(call (sym history) (str "CREATE TEMP MACRO archive_integer',
        "(def (sym archiveCount)",
        "(def (sym verifyArchive)",
    )))
    assert admission == (ROOT / "docs/assets/verification/ArchiveAdmission.ast").read_text()
    seal = next(line for line in statements if line.startswith("(def (sym seal)"))
    transfer = re.findall(r'\(str "(?:INSERT INTO trades |,archive_integer\(seq\))[^"]*"\)', seal)
    storage = next(line for line in statements if line.startswith("(def (sym requireArchiveStorage)"))
    assert storage + "".join(line + "\n" for line in transfer) == (
        ROOT / "docs/assets/verification/ArchiveTransfer.ast"
    ).read_text()
    inserted = seal.index(transfer[0])
    validated = seal.index("(call (sym verifyArchive) (sym day) (sym first) (sym stop))", inserted)
    assert validated < seal.index('(call (sym history) (str "COMMIT"))')
    subprocess.run([*kg, "--strict", "2", str(PROGRAMS / "tickerplant_seal.kg")],
                   cwd=tmp_path, check=True, timeout=15)


@pytest.mark.parametrize("variant", ["production", "swap-projection", "round-projection", "floating-destination"])
def test_archive_transfer_preserves_source_payload(kg, tmp_path, variant):
    hdb = EXAMPLE / "hdb.kg"
    schema = "CREATE TABLE trades(dayno BIGINT,seq BIGINT,qty BIGINT,px BIGINT,sym BIGINT,ts BIGINT)"
    if variant == "floating-destination":
        schema = schema.replace("px BIGINT", "px DOUBLE")
    elif variant in ("swap-projection", "round-projection"):
        source = hdb.read_text()
        if variant == "swap-projection":
            before = "archive_integer(ts),archive_integer(sym)"
            after = "archive_integer(sym),archive_integer(ts)"
        else:
            before = "archive_integer(px)"
            after = "CAST(CAST(archive_integer(px) AS DOUBLE) AS BIGINT)"
        assert source.count(before) == 1
        hdb = tmp_path / "hdb.kg"
        hdb.write_text(source.replace(before, after))
    result = subprocess.run(
        [*kg, "--strict", "2", str(PROGRAMS / "tickerplant_archive_payload.kg"), str(hdb), schema],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    if variant == "floating-destination":
        assert result.returncode == 1 and "archive requires BIGINT destination columns" in result.stderr
        counts = ('db::.db("history.duckdb");.p(.json([;db("SELECT count(*) FROM trades");'
                  'db("SELECT count(*) FROM closed_days");db("SELECT count(*) FROM closing_quotes")]))')
        readback = subprocess.run(
            [*kg, "-e", counts],
            cwd=tmp_path, check=True, capture_output=True, text=True, timeout=15,
        )
        assert json.loads(readback.stdout.splitlines()[0]) == [0, 0, 0]
        return
    assert result.returncode == 0, result.stderr
    receipt, retry, rows = json.loads(result.stdout)
    assert receipt == retry == 9_007_199_254_740_995
    expected = [
        [9_007_199_254_740_993, -(1 << 63), -3, 9_007_199_254_740_997, 8],
        [9_007_199_254_740_994, 11, 7, 9_007_199_254_740_995, 5],
    ]
    assert all(type(word) is int for row in rows for word in row)
    if variant == "swap-projection":
        assert rows == [[seq, sym, ts, px, qty] for seq, ts, sym, px, qty in expected]
        assert rows != expected
    elif variant == "round-projection":
        assert rows == [[seq, ts, sym, int(float(px)), qty] for seq, ts, sym, px, qty in expected]
        assert rows != expected
    else:
        assert rows == expected
        reopen = subprocess.run(
            [*kg, "--strict", "2", "-e",
             f'.l("{hdb.as_posix()}");.p(.json(historyFrom(12;9007199254740993;8)))'],
            cwd=tmp_path, check=True, capture_output=True, text=True, timeout=15,
        )
        assert json.loads(reopen.stdout.splitlines()[0]) == expected


def test_external_writer_preserves_exact_coordinates(tmp_path):
    maximum = (1 << 63) - 1
    with closing(sqlite3.connect(tmp_path / "session.sqlite3")) as state, \
            closing(Journal(tmp_path, state, initial=(2, maximum - 1))) as writer:
        writer.request(["open", 0])
        with pytest.raises((TypeError, ValueError)):
            writer.request(["read", float(maximum - 1)])
        assert writer.request(["read", maximum - 1]) == []
        columns = [np.array([7])] * 4
        with pytest.raises((TypeError, ValueError)):
            writer.request(["append", 2.25, maximum - 1, *columns])
        assert writer.request(["append", 2, np.int64(maximum - 1), *columns]) == maximum
        wal = tmp_path / "day-2.wal"
        committed = wal.read_bytes()
        with pytest.raises((TypeError, ValueError)):
            writer.request(["append", 2, maximum, *columns])
        assert wal.read_bytes() == committed
        with pytest.raises((TypeError, ValueError)):
            writer.request(["beginClose", 2.25, maximum])
        assert writer.closing_end is None
        assert writer.request(["beginClose", 2, maximum]) == maximum


def test_external_writer_rejects_unrepresentable_roll(tmp_path):
    maximum = (1 << 63) - 1
    with closing(sqlite3.connect(tmp_path / "session.sqlite3")) as state, \
            closing(Journal(tmp_path, state, initial=(maximum, 0))) as writer:
        writer.request(["open", 0])
        writer.request(["read", 0])
        columns = [np.array([7])] * 4
        assert writer.request(["append", maximum, 0, *columns]) == 1
        with pytest.raises(ValueError):
            writer.request(["beginClose", maximum, 1])
        assert state.execute("SELECT closing_end FROM session").fetchone() == (None,)
        assert writer.request(["append", maximum, 1, *columns]) == 2


def scan_wal(kg, path, day, first):
    result = subprocess.run([*kg, str(PROGRAMS / "tickerplant_scan.kg"), str(path), str(day), str(first),
                             str(EXAMPLE / "journal.kg")],
                            cwd=path.parent, capture_output=True, text=True, timeout=10, check=True)
    return json.loads(result.stdout)


def test_tickerplant_duckdb_worker_budget(kg, tmp_path):
    expression = (
        f'.l("{(EXAMPLE / "head.kg").as_posix()}");startHead("");'
        f'.l("{(EXAMPLE / "hdb.kg").as_posix()}");'
        f'.l("{(PROGRAMS / "tickerplant_workers.kg").as_posix()}")'
    )
    subprocess.run([*kg, "-e", expression], cwd=tmp_path, check=True, timeout=20)


@contextmanager
def running(kg, script, port, directory, *args):
    address = f"127.0.0.1:{port}"
    with (directory / (script + ".log")).open("ab") as log:
        proc = subprocess.Popen([*kg, str(EXAMPLE / script), address, *args], cwd=directory,
                                stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 10
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with connect(port) as client:
                        assert client.request("1+1") == 2
                    break
                except ConnectionRefusedError:
                    time.sleep(0.025)
            else:
                pytest.fail((directory / (script + ".log")).read_text())
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
            proc.stdin.close()


def fault_script(tmp_path, original, boundary, replacement):
    source = (EXAMPLE / original).read_text()
    assert source.count(boundary) == 1
    script = tmp_path / ("fault-" + original)
    script.write_text(source.replace(boundary, replacement))
    return str(script)


def check_recovered_prefix(rows, expected, cursor):
    rows = np.asarray(rows).reshape(-1, 5)
    assert len(rows) >= cursor, f"recovered {len(rows)} rows below promised cursor {cursor}"
    np.testing.assert_array_equal(rows[:cursor], expected[:cursor])


@pytest.mark.parametrize("premature", [False, True], ids=["lost-reply", "premature-ack"])
def test_publish_reply_recovery(kg, tmp_path, unused_tcp_port_factory, premature):
    head = unused_tcp_port_factory()
    archive = "127.0.0.1:1"
    append = "logBatch(first;ts;sym;px;qty)"
    boundary = append + ";1];"
    # A test-only early acknowledgment bypasses the durable append. The other
    # variant exits immediately after the actual journal sync and before reply.
    # These runs exercise the premature-ack/crash and sync/lost-reply/crash
    # paths from Recovery.lean with an earlier acknowledged prefix.
    injection = (f":[first=0;{append};1];1];" if premature
                 else boundary + ":[first=0;0;.x(1)];")
    fault = fault_script(tmp_path, "head.kg", boundary, injection)
    expected = [[0, 10, 7, 101, 2], [1, 9, 4, 105, 5], [2, 8, 7, 103, 3]]
    with running(kg, fault, head, tmp_path, archive) as proc, connect(head) as writer:
        received = writer.call("publish", 0, [10], [7], [101], [2])
        assert received == 1
        args = (1, [9, 8], [4, 7], [105, 103], [5, 3])
        if premature:
            received = writer.call("publish", *args)
            assert received == 3
            check_recovered_prefix(writer.call("ticksFrom", 0, 8), expected, received)
        else:
            with pytest.raises((AssertionError, ConnectionError)):
                writer.call("publish", *args)
            assert proc.wait(timeout=5) == 1
    with running(kg, "head.kg", head, tmp_path, archive), connect(head) as reader:
        rows = reader.call("ticksFrom", 0, 8)
        if premature:
            with pytest.raises(AssertionError, match="below promised cursor 3"):
                check_recovered_prefix(rows, expected, received)
            check_recovered_prefix(rows, expected, 1)
            assert reader.request("nextSeq") == 1
        else:
            check_recovered_prefix(rows, expected, received)
            np.testing.assert_array_equal(rows, expected)
            assert reader.request("nextSeq") == 3


@pytest.mark.parametrize(("ignore_error", "retained"), [
    pytest.param(False, "none", id="lost-record"),
    pytest.param(False, "partial", id="torn-record"),
    pytest.param(False, "full", id="complete-record"),
    pytest.param(True, "none", id="premature-receipt"),
])
def test_publish_sync_failure_recovery(kg, tmp_path, unused_tcp_port_factory, ignore_error, retained):
    port = unused_tcp_port_factory()
    archive = "127.0.0.1:1"
    head_script = tmp_path / "sync-fault-head.kg"
    shutil.copyfile(EXAMPLE / "head.kg", head_script)
    journal_script = tmp_path / "journal.kg"
    journal_source = journal_script.read_text()
    sync = "        f(:sync);\n        s.next::end;"
    assert journal_source.count(sync) == 1
    failure = '.err("system";"injected WAL sync failure")'
    if ignore_error:
        failure = f'.try({{{failure}}};[])'
    journal_script.write_text(journal_source.replace(
        sync, f"        :[first=0;f(:sync);{failure}];\n        s.next::end;",
    ))
    path = tmp_path / "log/day-0.wal"
    expected = [[0, 10, 7, 101, 2], [1, 9, 4, 105, 5], [2, 8, 7, 103, 3]]
    pending = (1, [9, 8], [4, 7], [105, 103], [5, 3])

    with running(kg, str(head_script), port, tmp_path, archive), connect(port) as writer:
        received = writer.call("publish", 0, [10], [7], [101], [2])
        assert received == 1
        synced_prefix = path.read_bytes()
        if ignore_error:
            received = writer.call("publish", *pending)
            assert received == 3
            check_recovered_prefix(writer.call("ticksFrom", 0, 8), expected, received)
        else:
            with pytest.raises(AssertionError, match="injected WAL sync failure"):
                writer.call("publish", *pending)
            assert writer.request("nextSeq") == received
            assert writer.request('live("SELECT count(*) FROM rdb.ticks")') == received
            with pytest.raises(AssertionError, match="restart the head to replay the WAL"):
                writer.call("ticksFrom", 0, 8)

    # The writes completed and formed a valid record before the injected failure.
    # A failed sync leaves the retained extent of the pending frame uncertain.
    assert path.read_bytes().startswith(synced_prefix)
    report, batches = scan_wal(kg, path, 0, 0)
    assert report["status"] == "clean" and report["nextSeq"] == 3
    assert batches == [[0, [10], [7], [101], [2]], list(pending)]
    complete_size = path.stat().st_size
    kept_size = {"none": len(synced_prefix), "partial": complete_size - 1, "full": complete_size}[retained]
    with path.open("r+b") as wal_file:
        wal_file.truncate(kept_size)
    report, _ = scan_wal(kg, path, 0, 0)
    assert report["status"] == ("torn" if retained == "partial" else "clean")
    assert report["validBytes"] == (complete_size if retained == "full" else len(synced_prefix))
    journal_script.write_text(journal_source)

    with running(kg, "head.kg", port, tmp_path, archive), connect(port) as reader:
        rows = reader.call("ticksFrom", 0, 8)
        if ignore_error:
            with pytest.raises(AssertionError, match="below promised cursor 3"):
                check_recovered_prefix(rows, expected, received)
        else:
            check_recovered_prefix(rows, expected, received)
        recovered = 3 if retained == "full" else 1
        np.testing.assert_array_equal(np.asarray(rows).reshape(-1, 5), expected[:recovered])
        assert reader.request("nextSeq") == recovered
        if retained == "full":
            with pytest.raises(AssertionError, match="unexpected first sequence"):
                reader.call("publish", *pending)
        else:
            assert path.read_bytes() == synced_prefix
            assert reader.call("publish", *pending) == 3
        np.testing.assert_array_equal(reader.call("ticksFrom", 0, 8), expected)


def test_tickerplant_ack_restart_and_roll(kg, tmp_path):
    (tmp_path / "transfer").mkdir()
    head, hdb = free_port(), free_port()
    while head == hdb:
        hdb = free_port()
    peer = f"127.0.0.1:{hdb}"
    with running(kg, "head.kg", head, tmp_path, peer), connect(head) as writer:
        writer.request(f'.l("{PROGRAMS / "tickerplant.kg"}");1')
        with pytest.raises(AssertionError):
            writer.call("roll", 0)
    expected = [[0, 100, 4, 990, 2], [1, 102, 7, 800, 1], [2, 101, 4, 995, 3],
                [3, 103, 7, 801, 1]]
    with running(kg, "head.kg", head, tmp_path, peer), connect(head) as writer:
        assert writer.request("[;dayNo;closing;nextSeq]").tolist() == [0, 1, 4]
        with pytest.raises(AssertionError, match="pending rollover"):
            writer.call("publish", 4, np.array([104]), np.array([4]), np.array([998]), np.array([1]))
        boundary = 'history("COMMIT");stop'
        fault = fault_script(tmp_path, "hdb.kg", boundary, 'history("COMMIT");.x(1);stop')
        with running(kg, fault, hdb, tmp_path) as proc:
            with pytest.raises(AssertionError):
                writer.call("roll", 0)
            assert proc.wait(timeout=5) == 1
            assert writer.request("[;dayNo;closing;nextSeq]").tolist() == [0, 1, 4]
    with running(kg, "hdb.kg", hdb, tmp_path), connect(hdb) as hist:
        np.testing.assert_array_equal(hist.call("historyFrom", 0, 0, 8), expected)
        with running(kg, "head.kg", head, tmp_path, peer), connect(head) as writer:
            assert writer.request("[;dayNo;closing;nextSeq]").tolist() == [0, 1, 4]
            np.testing.assert_array_equal(writer.call("ticksFrom", 0, 8), expected)
            assert writer.call("roll", 0) == writer.call("roll", 0) == 4
            with pytest.raises(AssertionError):
                writer.call("roll", 1e-9)
            np.testing.assert_array_equal(writer.request("liveStats()"), [0, 0, 0, 0])
            assert writer.call("publish", 4, np.array([104]), np.array([4]), np.array([998]), np.array([1])) == 5
            assert writer.call("roll", 1) == 5
        np.testing.assert_array_equal(hist.call("historyStats", 0), [4, 6, 3586, 7])
        np.testing.assert_array_equal(hist.call("historyStats", 1), [1, 4, 998, 1])
        np.testing.assert_array_equal(hist.call("historyQuote", 0, 4), [2, 995])
        np.testing.assert_array_equal(hist.request('history("SELECT * FROM trades ORDER BY seq")'),
                                      [[0, *row] for row in expected] + [[1, 4, 104, 4, 998, 1]])


def test_tickerplant_subscriber_and_replay(kg, tmp_path):
    (tmp_path / "transfer").mkdir()
    ports = set()
    while len(ports) < 3:
        ports.add(free_port())
    head, hdb, sub = ports
    feed = f"127.0.0.1:{head}"
    with running(kg, "hdb.kg", hdb, tmp_path), running(kg, "head.kg", head, tmp_path, f"127.0.0.1:{hdb}"), connect(head) as writer:
        with running(kg, "subscriber.kg", sub, tmp_path, feed), connect(sub) as reader:
            assert writer.call("publish", 0, [10, 11], [1, 2], [101, 202], [3, 4]) == 2
            np.testing.assert_array_equal(reader.request("subStats()"), [2, 2, 7])
        assert writer.call("publish", 2, [12], [2], [204], [5]) == 3
        np.testing.assert_array_equal(writer.call("latest", 1), [0, 101])
        np.testing.assert_array_equal(writer.call("ticksFrom", 1, 8), [[1, 11, 2, 202, 4], [2, 12, 2, 204, 5]])
        assert writer.call("roll", 0) == 3
        with connect(hdb) as hist:
            np.testing.assert_array_equal(hist.call("historyFrom", 0, 1, 8), [[1, 11, 2, 202, 4], [2, 12, 2, 204, 5]])


def test_tickerplant_variable_batches_and_atomic_chunks(kg, tmp_path):
    port = free_port()
    with running(kg, "head.kg", port, tmp_path, "127.0.0.1:1"), connect(port) as writer:
        assert writer.request(f'.l("{PROGRAMS / "tickerplant_batches.kg"}");1') == 1


def test_tickerplant_two_publishers_claim_the_same_sequence(kg, tmp_path):
    port = free_port()
    ready = threading.Barrier(2)

    def submit(price):
        with connect(port) as writer:
            ready.wait(timeout=5)
            try:
                return writer.call("publish", 0, [10], [7], [price], [2])
            except AssertionError as error:
                assert "unexpected first sequence" in str(error)
                return 0

    with running(kg, "head.kg", port, tmp_path, "127.0.0.1:1"), ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(submit, [100, 101])) == [0, 1]
    with running(kg, "head.kg", port, tmp_path, "127.0.0.1:1"), connect(port) as writer:
        assert writer.request("nextSeq") == 1
        row = writer.call("ticksFrom", 0, 8).tolist()
        assert row in ([0, 10, 7, 100, 2], [0, 10, 7, 101, 2])


@pytest.mark.parametrize("rate,seconds", [(10000, .15), (0, 1.05)])
def test_tickerplant_pipelined_publisher(kg, tmp_path, rate, seconds):
    (tmp_path / "transfer").mkdir()
    ports = set()
    while len(ports) < 3:
        ports.add(free_port())
    head, hdb, subscriber = [f"127.0.0.1:{p}" for p in ports]
    with ExitStack() as hosts:
        for script, addr, peers in [("hdb.kg", hdb, []), ("head.kg", head, [hdb]),
                                    ("subscriber.kg", subscriber, [head])]:
            hosts.enter_context(running(kg, script, int(addr.split(":")[1]), tmp_path, *peers))
        result = subprocess.run([sys.executable, "-m", "examples.stocks.tickerplant.bench",
                                 "--head", head, "--hdb", hdb, "--subscriber", subscriber,
                                 "--in-flight", "4", "--batch-cycle", "64", "128", "--rate", str(rate),
                                 "--seconds", str(seconds), "--sessions", "2"], cwd=ROOT,
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        warm, measured = map(json.loads, result.stdout.splitlines())
        assert measured["first"] == warm["end"]
        assert measured["verified_rows"] == measured["end"] - measured["first"] >= max(64, rate * seconds)
        assert measured["in_flight"] == 4 and measured["subscribers"] == 1
        assert measured["live"]["round_trip"]["samples"] and measured["history"]["round_trip"]["samples"]
        checkpoints = measured["acknowledged_each_second"]
        assert len(checkpoints) == int(seconds)
        assert all(0 < n <= measured["acknowledged_by_deadline"] for n in checkpoints)


def test_tickerplant_wide_memory_fixture(kg, tmp_path):
    source = tmp_path / "sweep-head.kg"
    source.write_text(render((EXAMPLE / "head.kg").read_text(), 131072, True))
    expression = f'.l("{source.as_posix()}");startHead("");.l("{(PROGRAMS / "tickerplant_sweep.kg").as_posix()}")'
    subprocess.run([*kg, "-e", expression], cwd=tmp_path, check=True, timeout=20)


def test_tickerplant_sweep_journal_replay(kg, tmp_path):
    (tmp_path / "transfer").mkdir()
    ports = set()
    while len(ports) < 3:
        ports.add(free_port())
    head, hdb, journal = ports
    archive = f"127.0.0.1:{hdb}"
    directory = tmp_path / "log"
    password = tmp_path / "password"
    password.write_text("ReplayTest")
    source = tmp_path / "head-sweep.kg"
    source.write_text(render((EXAMPLE / "head.kg").read_text(), 65536, True, str(journal), password.read_text()))
    payload = np.arange(17)
    with running(kg, "hdb.kg", hdb, tmp_path):
        for restart in (False, True):
            with journal_server(journal, directory, "--password-file", str(password)):
                with running(kg, str(source), head, tmp_path, archive), connect(head) as client:
                    if not restart:
                        assert client.call("publish", 0, *([payload] * 4)) == 17
                    else:
                        assert client.request("nextSeq") == 17
                        result = client.call("ticksFrom", 0, 17)
                        np.testing.assert_array_equal(result, np.column_stack([payload] * 5))
                        assert client.call("publish", 17, *([payload] * 4)) == client.call("roll", 0) == 34
    path = directory / "day-0.wal"
    assert [seq for seq, _ in records(path, 0)] == [0, 17]
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="damaged"):
        list(records(path, 0))


def test_replay_after_wal_sync_before_publish_reply(kg, tmp_path):
    port = free_port()
    fault = tmp_path / "crash-head.kg"
    source = (EXAMPLE / "head.kg").read_text()
    commit = 'live("COMMIT");1}'
    assert source.count(commit) == 1
    fault.write_text(source.replace(commit, '.x(1);' + commit))
    values = np.array([11, 22, 33])
    with running(kg, str(fault), port, tmp_path, "127.0.0.1:1") as proc, connect(port) as writer:
        with pytest.raises((AssertionError, ConnectionError)):
            writer.call("publish", 0, *([values] * 4))
        assert proc.wait(timeout=5) != 0
    path = tmp_path / "log/day-0.wal"
    committed = path.read_bytes()
    for _ in range(2):
        with running(kg, "head.kg", port, tmp_path, "127.0.0.1:1"), connect(port) as reader:
            assert reader.request("nextSeq") == 3
            np.testing.assert_array_equal(reader.call("ticksFrom", 0, 8),
                                          np.column_stack([np.arange(3)] + [values] * 4))
            assert path.read_bytes() == committed
    assert not (tmp_path / "rdb.duckdb").exists()


@pytest.mark.parametrize("cut", [1, 9, 28, 31, 32, 63],
                         ids=["magic", "header", "before-header-crc", "header-crc", "before-payload", "payload"])
def test_replay_open_day_after_roll_with_torn_tail(kg, tmp_path, unused_tcp_port_factory, cut):
    (tmp_path / "transfer").mkdir()
    head, hdb = (unused_tcp_port_factory() for _ in range(2))
    log = tmp_path / "log"
    addresses = [f"127.0.0.1:{hdb}", str(log)]
    with running(kg, "hdb.kg", hdb, tmp_path), \
            running(kg, "head.kg", head, tmp_path, *addresses), connect(head) as writer:
        assert writer.call("publish", 0, [10], [1], [101], [2]) == writer.call("roll", 0) == 1
        assert writer.call("publish", 1, [11, 12], [2, 3], [102, 103], [3, 4]) == 3
        with pytest.raises(AssertionError):
            writer.call("publish", 3, [13], [7], [104.5], [5])
        assert writer.call("publish", 3, [13], [7], [104], [5]) == 4
    active = log / "day-1.wal"
    committed = active.read_bytes()
    # Simulate an interrupted append of the next one-trade KGT2 record.
    payload = struct.pack("<4q", 14, 2, 105, 1)
    header = struct.pack("<4sQQII", b"KGT2", 1, 4, 1, zlib.crc32(payload))
    tail = header + struct.pack("<I", zlib.crc32(header)) + payload
    active.write_bytes(committed + tail[:cut])
    report, batches = scan_wal(kg, active, 1, 1)
    assert report == dict(status="torn", reason="incomplete final record", validBytes=len(committed),
                          batches=2, nextSeq=4)
    assert batches == [[1, [11, 12], [2, 3], [102, 103], [3, 4]], [3, [13], [7], [104], [5]]]
    assert active.read_bytes() == committed + tail[:cut]
    with running(kg, "head.kg", head, tmp_path, *addresses), connect(head) as reader:
        assert reader.request("[;dayNo;dayFirst;nextSeq;closing]").tolist() == [1, 1, 4, 0]
        np.testing.assert_array_equal(reader.call("ticksFrom", 0, 8),
                                      [[1, 11, 2, 102, 3], [2, 12, 3, 103, 4], [3, 13, 7, 104, 5]])
        assert active.read_bytes() == committed
        assert reader.call("publish", 4, [14], [2], [105], [1]) == 5
    assert active.read_bytes() == committed + tail


@pytest.mark.parametrize(("broken", "damage", "error"), [
    (0, "header", "damaged journal header"),
    (1, "payload", "damaged journal record"),
    (2, "payload", "damaged journal record"),
    (1, "missing", "invalid or discontinuous journal record"),
])
def test_corrupt_wal_recovers_verified_prefix_and_resumes(kg, tmp_path, broken, damage, error):
    port = free_port()
    path = tmp_path / "log/day-0.wal"
    # Authoritative upstream feed, retained independently of the WAL.
    feed = [[0, [10], [1], [101], [2]], [1, [11, 12], [2, 1], [103, 104], [3, 4]],
            [3, [13], [5], [102], [7]]]
    boundaries = [0]
    with running(kg, "head.kg", port, tmp_path, "127.0.0.1:1"), connect(port) as writer:
        for batch in feed:
            assert writer.call("publish", *batch) == batch[0] + len(batch[1])
            boundaries.append(path.stat().st_size)
    original = path.read_bytes()
    damaged = bytearray(original)
    start, end = boundaries[broken:broken + 2]
    if damage == "missing":
        del damaged[start:end]
    else:
        offset = start + 20 if damage == "header" else end - 1
        damaged[offset] ^= 1
    path.write_bytes(damaged)
    report, batches = scan_wal(kg, path, 0, 0)
    assert report == dict(status="corrupt", reason=f"ticker WAL: {error}", validBytes=start,
                          batches=broken, nextSeq=feed[broken][0])
    assert batches == feed[:broken]
    proc = subprocess.run([*kg, str(EXAMPLE / "head.kg"), f"127.0.0.1:{port}", "127.0.0.1:1"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert proc.returncode != 0 and error in proc.stderr
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=.2)
    assert path.read_bytes() == damaged

    # Explicit offline repair. Keep the evidence and roll forward from the
    # reported boundary with the publisher's copy of the missing trades.
    saved = path.rename(tmp_path / "damaged.wal")
    with saved.open("rb") as source:
        path.write_bytes(source.read(report["validBytes"]))
    with running(kg, "head.kg", port, tmp_path, "127.0.0.1:1"), connect(port) as writer:
        assert writer.request("nextSeq") == report["nextSeq"]
        for batch in feed[report["batches"]:]:
            assert writer.call("publish", *batch) == batch[0] + len(batch[1])
        np.testing.assert_array_equal(writer.call("ticksFrom", 0, 8),
                                      [[0, 10, 1, 101, 2], [1, 11, 2, 103, 3],
                                       [2, 12, 1, 104, 4], [3, 13, 5, 102, 7]])
    assert saved.read_bytes() == damaged
    assert path.read_bytes() == original
    clean, batches = scan_wal(kg, path, 0, 0)
    assert clean == dict(status="clean", reason="", validBytes=len(original), batches=3, nextSeq=4)
    assert batches == feed


def test_head_rejects_roll_beyond_last_day(kg, tmp_path):
    maximum = (1 << 63) - 1
    port = free_port()
    directory = tmp_path / "log"
    with running(kg, "head.kg", port, tmp_path, "127.0.0.1:1", str(directory), str(maximum), "0"), connect(port) as client:
        assert client.call("publish", 0, [10], [1], [101], [2]) == 1
        with pytest.raises(AssertionError, match="trading day overflow"):
            client.call("roll", maximum)
        assert client.call("publish", 1, [11], [1], [102], [2]) == 2


def test_legacy_sweep_wal_resumes_at_hdb_checkpoint(kg, tmp_path):
    directory = tmp_path / "log"
    directory.mkdir()
    cols = np.array([[12, 13], [2, 2], [111, 115], [6, 7]], dtype="<i8")
    payload = cols.tobytes()
    legacy = struct.pack("<4sQQII", b"KGT1", 7, 200, 2, zlib.crc32(payload)) + payload
    path = directory / "day-7.wal"
    path.write_bytes(legacy)
    port = free_port()
    with running(kg, "head.kg", port, tmp_path, "127.0.0.1:1", str(directory), "7", "200"), connect(port) as client:
        assert client.request("[;dayNo;dayFirst;nextSeq]").tolist() == [7, 200, 202]
        np.testing.assert_array_equal(client.call("ticksFrom", 0, 8), np.column_stack([[200, 201], *cols]))
        assert client.call("publish", 202, [14], [5], [120], [2]) == 203
    assert path.read_bytes().startswith(legacy)
    assert [seq for seq, _ in records(path, 7)] == [200, 202]
    snapshot = tmp_path / "detached.wal"
    snapshot.write_bytes(path.read_bytes())
    report, batches = scan_wal(kg, snapshot, 7, 200)
    assert report == dict(status="clean", reason="", validBytes=snapshot.stat().st_size, batches=2, nextSeq=203)
    assert batches == [[200, *cols.tolist()], [202, [14], [5], [120], [2]]]


@pytest.mark.parametrize(("removed", "status", "error"), [
    (1, "torn", "incomplete closing journal"),
    (64, "clean", "journal does not reach the closing watermark"),
])
def test_damaged_closing_wal_requires_restoring_watermark(kg, tmp_path, unused_tcp_port_factory, removed, status, error):
    (tmp_path / "transfer").mkdir()
    head, hdb = (unused_tcp_port_factory() for _ in range(2))
    archive = f"127.0.0.1:{hdb}"
    path = tmp_path / "log/day-0.wal"
    with running(kg, "head.kg", head, tmp_path, archive), connect(head) as writer:
        assert writer.call("publish", 0, [10], [1], [100], [2]) == 1
        prefix = path.read_bytes()
        assert writer.call("publish", 1, [11], [2], [103], [4]) == 2
        with pytest.raises(AssertionError):
            writer.call("roll", 0)  # HDB offline after the closing watermark was recorded.
        assert writer.request("closing") == 1
    backup = path.read_bytes()
    path.write_bytes(backup[:-removed])
    scan, batches = scan_wal(kg, path, 0, 0)
    assert (scan["status"], scan["validBytes"], scan["nextSeq"]) == (status, len(prefix), 1)
    assert batches == [[0, [10], [1], [100], [2]]]
    proc = subprocess.run([*kg, str(EXAMPLE / "head.kg"), f"127.0.0.1:{head}", archive],
                          cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert proc.returncode != 0 and error in proc.stderr
    assert path.read_bytes() == backup[:-removed]
    path.write_bytes(backup)
    with running(kg, "hdb.kg", hdb, tmp_path), running(kg, "head.kg", head, tmp_path, archive), \
            connect(head) as writer, connect(hdb) as hist:
        assert writer.call("roll", 0) == 2
        np.testing.assert_array_equal(hist.call("historyFrom", 0, 0, 8), [[0, 10, 1, 100, 2], [1, 11, 2, 103, 4]])
        assert writer.call("publish", 2, [12], [2], [104], [1]) == 3


def test_wal_outage_blocks_publish_until_recovery(kg, tmp_path, unused_tcp_port_factory):
    log = tmp_path / "log"
    journal, head = (unused_tcp_port_factory() for _ in range(2))
    addresses = ["127.0.0.1:1", f"127.0.0.1:{journal}"]
    with journal_server(journal, log) as proc, running(kg, "head.kg", head, tmp_path, *addresses), connect(head) as writer:
        assert writer.call("publish", 0, [10], [1], [100], [2]) == 1
        proc.kill()
        proc.wait(timeout=5)
        with pytest.raises(AssertionError):
            writer.call("publish", 1, [11], [1], [101], [3])
        with pytest.raises(AssertionError, match="restart"):
            writer.call("ticksFrom", 0, 8)
    with journal_server(journal, log), running(kg, "head.kg", head, tmp_path, *addresses), connect(head) as writer:
        assert writer.request("nextSeq") == 1
        np.testing.assert_array_equal(writer.call("ticksFrom", 0, 8), [0, 10, 1, 100, 2])
        assert writer.call("publish", 1, [11], [1], [101], [3]) == 2


def test_restart_after_hdb_commit_and_wal_advance(kg, tmp_path):
    (tmp_path / "transfer").mkdir()
    head, hdb = free_port(), free_port()
    while head == hdb:
        hdb = free_port()
    addresses = [f"127.0.0.1:{hdb}"]
    clear = 'live("DELETE FROM rdb.ticks")'
    fault = fault_script(tmp_path, "head.kg", clear, ".x(1);" + clear)
    expected = [[0, 10, 1, 101, 2], [1, 8, 3, 105, 7], [2, 9, 1, 102, 4],
                [3, 16, 4, 104, 2], [4, 15, 3, 103, 1]]
    with running(kg, "hdb.kg", hdb, tmp_path):
        with running(kg, fault, head, tmp_path, *addresses) as proc, connect(head) as writer:
            assert writer.call("publish", 0, [10], [1], [101], [2]) == 1
            assert writer.call("publish", 1, [8, 9], [3, 1], [105, 102], [7, 4]) == 3
            with pytest.raises((AssertionError, ConnectionError)):
                writer.call("roll", 0)
            assert proc.wait(timeout=5) == 1
    with running(kg, "hdb.kg", hdb, tmp_path), connect(hdb) as hist:
        with running(kg, "head.kg", head, tmp_path, *addresses), connect(head) as writer:
            assert writer.request("[;dayNo;dayFirst;nextSeq;closing]").tolist() == [1, 3, 3, 0]
            assert writer.call("roll", 0) == 3
            np.testing.assert_array_equal(writer.request("liveStats()"), [0, 0, 0, 0])
            assert writer.call("publish", 3, [16, 15], [4, 3], [104, 103], [2, 1]) == 5
        with running(kg, "head.kg", head, tmp_path, *addresses), connect(head) as reader:
            assert reader.request("[;dayNo;dayFirst;nextSeq;closing]").tolist() == [1, 3, 5, 0]
            archived = hist.call("historyFrom", 0, 0, 8)
            live = reader.call("ticksFrom", 0, 8)
            np.testing.assert_array_equal(archived, expected[:3])
            np.testing.assert_array_equal(live, expected[3:])
            check_recovered_prefix(np.concatenate((archived, live)), expected, 5)


def test_native_head_takes_over_external_journal(kg, tmp_path, unused_tcp_port_factory):
    head, hdb, journal, second = (unused_tcp_port_factory() for _ in range(4))
    directory = tmp_path / "log"
    archive = f"127.0.0.1:{hdb}"
    (tmp_path / "transfer").mkdir()
    with journal_server(journal, directory), running(kg, "head.kg", head, tmp_path, archive, f"127.0.0.1:{journal}"), connect(head) as writer:
        assert writer.call("publish", 0, [101, 105], [2, 1], [250, 195], [3, 4]) == 2
        with pytest.raises(AssertionError):
            writer.call("roll", 0)
        contender = subprocess.run([*kg, str(EXAMPLE / "head.kg"), f"127.0.0.1:{second}", archive],
                                   cwd=tmp_path, capture_output=True, text=True, timeout=10)
        assert contender.returncode != 0 and "locked" in contender.stderr
    previous = (directory / "day-0.wal").read_bytes()
    with running(kg, "head.kg", head, tmp_path, archive), connect(head) as writer:
        assert writer.request("[;dayNo;closing;nextSeq]").tolist() == [0, 1, 2]
        np.testing.assert_array_equal(writer.call("ticksFrom", 0, 8), [[0, 101, 2, 250, 3], [1, 105, 1, 195, 4]])
        with running(kg, "hdb.kg", hdb, tmp_path):
            assert writer.call("roll", 0) == 2
        assert writer.call("publish", 2, [110], [4], [251], [1]) == 3
    assert (directory / "day-0.wal").read_bytes() == previous
    [(first, cols)] = records(directory / "day-1.wal", 1)
    assert first == 2
    np.testing.assert_array_equal(cols, [[110], [4], [251], [1]])


@pytest.mark.skipif(sys.platform == "win32", reason="uses a Unix process file-size limit")
def test_native_partial_wal_write_recovers_only_committed_batch(kg, tmp_path):
    head = free_port()
    # Limit just the child and let write() return EFBIG on the remainder of the second batch.
    limited = ["/bin/sh", "-c", 'ulimit -f 128 || exit 1; trap "" XFSZ; exec "$@"', "head", *kg]
    path = tmp_path / "log/day-0.wal"
    with running(limited, "head.kg", head, tmp_path, "127.0.0.1:1"), connect(head) as client:
        assert client.call("publish", 0, [10], [1], [100], [2]) == 1
        first_record = path.read_bytes()
        batch = np.arange(10000)
        with pytest.raises(AssertionError):
            client.call("publish", 1, *([batch] * 4))
        assert path.stat().st_size > len(first_record)
        with pytest.raises(AssertionError, match="restart"):
            client.request("liveStats()")
    with running(kg, "head.kg", head, tmp_path, "127.0.0.1:1"), connect(head) as client:
        assert path.read_bytes() == first_record
        assert client.request("nextSeq") == 1
        np.testing.assert_array_equal(client.call("ticksFrom", 0, 8), [0, 10, 1, 100, 2])
        assert client.call("publish", 1, *([batch] * 4)) == 10001


def test_one_native_writer_per_directory(kg, tmp_path, unused_tcp_port_factory):
    head, other = (unused_tcp_port_factory() for _ in range(2))
    with running(kg, "head.kg", head, tmp_path, "127.0.0.1:1"), connect(head) as client:
        # A second open in this interpreter must preserve the existing OS lock.
        assert client.request('*.try({journal.writer("log";0)};[])') == 0
        contender = subprocess.run([*kg, str(EXAMPLE / "head.kg"), f"127.0.0.1:{other}", "127.0.0.1:1"],
                                   cwd=tmp_path, capture_output=True, text=True, timeout=10)
        assert contender.returncode != 0 and "locked" in contender.stderr
        assert client.call("publish", 0, [110], [4], [251], [1]) == 1


def test_native_traffic_clients_and_rollover(kg, tmp_path, unused_tcp_port_factory):
    (tmp_path / "transfer").mkdir()
    head, hdb, sub1, sub2 = (unused_tcp_port_factory() for _ in range(4))
    addr = lambda p: f"127.0.0.1:{p}"
    args = SimpleNamespace(head=addr(head), hdb=addr(hdb), subscriber=[addr(sub1), addr(sub2)], query_hz=20)
    clients = NativeClients(kg[0], tmp_path, None)
    with ExitStack() as hosts:
        for script, port, peers in [("hdb.kg", hdb, []), ("head.kg", head, [addr(hdb)]),
                                    ("subscriber.kg", sub1, [addr(head)]), ("subscriber.kg", sub2, [addr(head)])]:
            hosts.enter_context(running(kg, script, port, tmp_path, *peers))
        seed = native_session(args, clients, 4000, .25, 64, 1, None)
        measured = native_session(args, clients, 50000, 1, 128, 4, (0, 0, seed["end"]))
        cmd = [sys.executable, "-m", "examples.stocks.tickerplant.native_bench", "--mode", "repeat",
               "--kg", kg[0], "--head", args.head, "--hdb", args.hdb,
               "--subscriber", args.subscriber[0], "--subscriber", args.subscriber[1],
               "--rate", "8192", "--batch", "128", "--depth", "2", "--workers", "1",
               "--confirm-seconds", "1", "--confirm-runs", "2", "--archive-probes", "2"]
        output = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True, timeout=25)
        repeats = [json.loads(line) for line in output.stdout.splitlines()]
        assert repeats[0]["result"]["archive_probes"][0]["hits"]["samples"] == 2
        assert [(row["phase"], row["result"]["day"], row["result"]["verified_rows"])
                for row in repeats] == [("repeat", 2, 8192), ("repeat", 3, 8192)]
    assert measured["verified_rows"] == 391 * 128
    assert measured["subscribers"] == 2
    assert measured["ack"]["samples"] == 391
    assert all(measured[k]["round_trip"]["samples"] for k in ("live", "history"))


def test_historical_quote_index_and_legacy_days(kg, tmp_path):
    (tmp_path / "transfer").mkdir()
    expression = f'.l("{EXAMPLE / "hdb.kg"}");.l("{PROGRAMS / "tickerplant_history.kg"}");1'
    subprocess.run([*kg, "-e", expression], cwd=tmp_path, check=True, capture_output=True)


def test_native_feed_keeps_configured_credentials(kg, tmp_path):
    password = tmp_path / "password"
    password.write_text("fixture\n")
    clients = NativeClients(kg[0], tmp_path, password)
    script = clients.script("feed-auth", 'emit(address("feed")~"feed:bench:fixture")',
                            library=EXAMPLE / "native_feed.kg")
    result = subprocess.run(script, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == 1


@pytest.mark.parametrize("age", [0, 4])
def test_native_small_message_feed(kg, tmp_path, unused_tcp_port_factory, age):
    (tmp_path / "transfer").mkdir()
    head, hdb, sub = (unused_tcp_port_factory() for _ in range(3))
    addr = lambda p: f"127.0.0.1:{p}"
    args = SimpleNamespace(head=addr(head), hdb=addr(hdb), subscriber=[addr(sub)], query_hz=20,
                           feed_message_rows=8, burst_messages=4, max_age_ms=age)
    c = NativeClients(kg[0], tmp_path, None)
    with ExitStack() as servers:
        for script, port, peers in [("hdb.kg", hdb, []), ("head.kg", head, [addr(hdb)]),
                                    ("subscriber.kg", sub, [addr(head)])]:
            servers.enter_context(running(kg, script, port, tmp_path, *peers))
        session = native_session(args, c, 4096, .51, 256, 1, None)
    assert session["verified_rows"] == 2096
    assert session["feed"]["first_arrival_to_ack"]["samples"] == session["ack"]["samples"]
    assert session["feed"]["messages"] == 262
    assert session["feed"]["max_batch"] <= 256
    if age:
        assert session["feed"]["batches"] > 9
    else:
        assert session["feed"]["batches"] == 9


def test_latest_quote_tail_restart_and_roll(kg, tmp_path):
    (tmp_path / "transfer").mkdir()
    hdb, head = free_port(), free_port()
    peer = f"127.0.0.1:{hdb}"
    with running(kg, "head.kg", head, tmp_path, peer), connect(head) as writer:
        assert writer.request(f'.l("{PROGRAMS / "tickerplant_tail.kg"}");1') == 1
    with running(kg, "hdb.kg", hdb, tmp_path), running(kg, "head.kg", head, tmp_path, peer), connect(head) as writer:
        np.testing.assert_array_equal(writer.call("latest", 9), [4097, 222])
        assert writer.call("roll", 0) == 4098
        assert len(writer.call("latest", 9)) == 0

def test_native_ticker_stage_and_delivery_trace(kg, tmp_path, unused_tcp_port_factory):
    (tmp_path / "transfer").mkdir()
    head, hdb, sub = (unused_tcp_port_factory() for _ in range(3))
    addr = lambda port: f"127.0.0.1:{port}"
    args = SimpleNamespace(head=addr(head), hdb=addr(hdb), subscriber=[addr(sub)], query_hz=20,
                           trace_dir=tmp_path / "traces", feed_message_rows=8, burst_messages=4, max_age_ms=4)
    head_script = tmp_path / "profile-head.kg"
    head_script.write_text(profiled_head((EXAMPLE / "head.kg").read_text()))
    sub_script = tmp_path / "profile-sub.kg"
    sub_script.write_text(profiled_subscriber((EXAMPLE / "subscriber.kg").read_text()))
    clients = NativeClients(kg[0], tmp_path, None)
    with ExitStack() as servers:
        for script, port, peers in [("hdb.kg", hdb, []), (str(head_script), head, [addr(hdb)]),
                                    (str(sub_script), sub, [addr(head)])]:
            servers.enter_context(running(kg, script, port, tmp_path, *peers))
        result = native_session(args, clients, 4096, .5, 256, 1, None)
    trace = json.loads((args.trace_dir / "day-0.json").read_text())
    head_events = [json.loads(s) for s in head_script.with_suffix(".kg.log").read_text().splitlines()
                   if s.startswith(('["stage"', '["wal_us"', '["parquet"'))]
    applied = [json.loads(s) for s in sub_script.with_suffix(".kg.log").read_text().splitlines() if s.startswith('["applied"')]
    report = profile(trace, head_events)
    assert report["wal"]["fdatasync"]["samples"] == result["feed"]["batches"]
    assert report["wal_bytes"] == result["verified_rows"] * 32 + 32 * result["feed"]["batches"]
    assert report["parquet"][1] == 2
    assert report["quote"]["handler"]["samples"] > 0
    [delivery] = subscriber_delivery(trace, [applied])
    assert delivery["first_arrival_to_applied"]["samples"] == result["feed"]["batches"]


def test_keyed_quote_cache_retains_over_2048_distinct_symbols_and_dups_without_sql_fallback(kg, tmp_path):
    head_src = (EXAMPLE / "head.kg").read_text(encoding="utf-8")
    assert "quoteSymbols" not in head_src
    assert "quotePrices" not in head_src
    assert "sqlQuote" not in head_src
    assert ".table(" in head_src
    assert re.search(r'\.index\([^;]+;\s*\["sym"\]\)', head_src)

    port = free_port()
    with running(kg, "head.kg", port, tmp_path, "127.0.0.1:1"), connect(port) as client:
        n = 4200
        ts = 10000 - np.arange(n, dtype=np.int64)
        syms = np.arange(n, dtype=np.int64)
        px = 10000 + np.arange(n, dtype=np.int64)
        qty = np.ones(n, dtype=np.int64)
        assert client.call("publish", 0, ts, syms, px, qty) == n

        np.testing.assert_array_equal(client.call("latest", 0), [0, 10000])
        np.testing.assert_array_equal(client.call("latest", 2047), [2047, 12047])
        np.testing.assert_array_equal(client.call("latest", 2048), [2048, 12048])
        np.testing.assert_array_equal(client.call("latest", 4199), [4199, 14199])
        assert len(client.call("latest", 99999)) == 0

        # Intra-batch duplicate symbols with out-of-order timestamps must follow arrival sequence.
        assert client.call(
            "publish",
            n,
            np.array([500, 100, 200, 50], dtype=np.int64),
            np.array([10, 4199, 10, 10], dtype=np.int64),
            np.array([111, 222, 333, 444], dtype=np.int64),
            np.array([1, 1, 1, 1], dtype=np.int64),
        ) == n + 4
        np.testing.assert_array_equal(client.call("latest", 10), [n + 3, 444])
        np.testing.assert_array_equal(client.call("latest", 4199), [n + 1, 222])
        np.testing.assert_array_equal(client.call("latest", 0), [0, 10000])
        np.testing.assert_array_equal(client.call("latest", 2048), [2048, 12048])

        # Single-row update batch
        assert client.call(
            "publish",
            n + 4,
            np.array([10], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([77777], dtype=np.int64),
            np.array([1], dtype=np.int64),
        ) == n + 5
        np.testing.assert_array_equal(client.call("latest", 0), [n + 4, 77777])


def test_keyed_quote_cache_rollback_atomicity_on_failed_publish_and_commit(kg, tmp_path):
    port = free_port()
    with running(kg, "head.kg", port, tmp_path, "127.0.0.1:1"), connect(port) as client:
        assert client.call(
            "publish",
            0,
            np.array([10, 20], dtype=np.int64),
            np.array([99, 7], dtype=np.int64),
            np.array([100, 200], dtype=np.int64),
            np.array([1, 1], dtype=np.int64),
        ) == 2

        # Validation / insert / WAL failures must leave quotes untouched.
        assert client.request('*.try({publish(2;,30;,99;,999;,:bad)};[])') == 0
        assert client.request('*.try({publish(2;,30;,99;,999.5;,1)};[])') == 0
        assert client.request('*.try({publish(999;,30;,99;,888;,1)};[])') == 0
        assert client.request('*.try({publish(2;[30 31];,99;[777 778];,1)};[])') == 0
        assert client.request('*.try({publish(2;[];[];[];[])};[])') == 0

        np.testing.assert_array_equal(client.call("latest", 99), [0, 100])
        np.testing.assert_array_equal(client.call("latest", 7), [1, 200])
        assert client.call(
            "publish",
            2,
            np.array([31], dtype=np.int64),
            np.array([55], dtype=np.int64),
            np.array([555], dtype=np.int64),
            np.array([1], dtype=np.int64),
        ) == 3
        np.testing.assert_array_equal(client.call("latest", 55), [2, 555])

    # COMMIT failure in --no-wal mode must roll back DuckDB and never mutate quotes.
    commit_port = free_port()
    swept_no_wal = render((EXAMPLE / "head.kg").read_text(), 131072, True)
    commit_anchor = 'live("COMMIT");1}'
    assert swept_no_wal.count(commit_anchor) == 1
    fault_head = tmp_path / "fault-commit-head.kg"
    fault_head.write_text(
        swept_no_wal.replace(
            commit_anchor,
            ':[first=0;live("COMMIT");.err("system";"injected commit failure")];1}',
        )
    )
    with running(kg, str(fault_head), commit_port, tmp_path, "127.0.0.1:1"), connect(commit_port) as client:
        assert client.call("publish", 0, [10], [99], [100], [1]) == 1
        with pytest.raises(AssertionError, match="injected commit failure"):
            client.call("publish", 1, [20], [99], [999], [1])
        with pytest.raises(AssertionError, match="restart the head to replay the WAL"):
            client.call("latest", 99)
        np.testing.assert_array_equal(client.request('.tget(quotes;99)'), [99, 0, 100])
        assert client.request('nextSeq') == 1


def test_keyed_quote_cache_roll_reset_multiday_and_wal_replay_over_2048(kg, tmp_path):
    (tmp_path / "transfer").mkdir()
    hdb, head = free_port(), free_port()
    while hdb == head:
        hdb = free_port()
    peer = f"127.0.0.1:{hdb}"

    with running(kg, "hdb.kg", hdb, tmp_path):
        with running(kg, "head.kg", head, tmp_path, peer), connect(head) as client:
            b0 = 1300
            assert client.call(
                "publish",
                0,
                np.arange(b0, dtype=np.int64),
                np.arange(b0, dtype=np.int64),
                1000 + np.arange(b0, dtype=np.int64),
                np.ones(b0, dtype=np.int64),
            ) == b0
            b1 = 1300
            assert client.call(
                "publish",
                b0,
                np.arange(b1, dtype=np.int64),
                b0 + np.arange(b1, dtype=np.int64),
                1000 + b0 + np.arange(b1, dtype=np.int64),
                np.ones(b1, dtype=np.int64),
            ) == b0 + b1
            assert client.call(
                "publish",
                b0 + b1,
                np.array([5], dtype=np.int64),
                np.array([0], dtype=np.int64),
                np.array([9000], dtype=np.int64),
                np.array([1], dtype=np.int64),
            ) == b0 + b1 + 1

        # Restart head so WAL replay rebuilds quotes across >2048 distinct symbols and multiple batches.
        with running(kg, "head.kg", head, tmp_path, peer), connect(head) as client:
            np.testing.assert_array_equal(client.call("latest", 0), [2600, 9000])
            np.testing.assert_array_equal(client.call("latest", 1300), [1300, 2300])
            np.testing.assert_array_equal(client.call("latest", 2047), [2047, 3047])
            np.testing.assert_array_equal(client.call("latest", 2048), [2048, 3048])
            np.testing.assert_array_equal(client.call("latest", 2599), [2599, 3599])
            assert len(client.call("latest", 9999)) == 0

            # roll(0) must clear the keyed quote cache.
            assert client.call("roll", 0) == 2601
            assert len(client.call("latest", 0)) == 0
            assert len(client.call("latest", 2048)) == 0
            assert len(client.call("latest", 2599)) == 0

            # Day 1: reuse O(1) keyed cache with >2048 distinct symbols (overlapping + new).
            n1 = 2500
            syms1 = 1000 + np.arange(n1, dtype=np.int64)
            px1 = 50000 + np.arange(n1, dtype=np.int64)
            assert client.call(
                "publish",
                2601,
                np.arange(n1, dtype=np.int64),
                syms1,
                px1,
                np.ones(n1, dtype=np.int64),
            ) == 2601 + n1
            assert len(client.call("latest", 0)) == 0
            np.testing.assert_array_equal(client.call("latest", 1000), [2601, 50000])
            np.testing.assert_array_equal(client.call("latest", 2048), [3649, 51048])
            np.testing.assert_array_equal(client.call("latest", 3499), [5100, 52499])


def test_keyed_quote_cache_sweep_no_wal_over_2048(kg, tmp_path):
    port = free_port()
    swept_head = tmp_path / "swept-no-wal-head.kg"
    swept_head.write_text(render((EXAMPLE / "head.kg").read_text(), 131072, True))
    with running(kg, str(swept_head), port, tmp_path, "127.0.0.1:1"), connect(port) as client:
        n = 3000
        assert client.call(
            "publish",
            0,
            np.arange(n, dtype=np.int64),
            np.arange(n, dtype=np.int64),
            500 + np.arange(n, dtype=np.int64),
            np.ones(n, dtype=np.int64),
        ) == n
        np.testing.assert_array_equal(client.call("latest", 0), [0, 500])
        np.testing.assert_array_equal(client.call("latest", 2047), [2047, 2547])
        np.testing.assert_array_equal(client.call("latest", 2048), [2048, 2548])
        np.testing.assert_array_equal(client.call("latest", 2999), [2999, 3499])
        assert len(client.call("latest", 5000)) == 0

        assert client.call("publish", n, [10], [0], [12345], [1]) == n + 1
        np.testing.assert_array_equal(client.call("latest", 0), [n, 12345])

