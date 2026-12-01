"""Opaque-box E2E tests for R2 Tickerplant: head.kg O(1) keyed quote cache & sweep_head.py."""
from contextlib import contextmanager
import json
import re
import shutil
import socket
import subprocess
import time

import numpy as np
import pytest

from tests.v2.peer import connect


def _tickerplant_dir(repo_root):
    return repo_root / "examples" / "stocks" / "tickerplant"


def _stage_tp_workspace(repo_root, tmp_path):
    tp_dir = _tickerplant_dir(repo_root)
    (tmp_path / "transfer").mkdir(exist_ok=True)
    shutil.copyfile(tp_dir / "journal.kg", tmp_path / "journal.kg")
    return tp_dir


def _run_head_expr(kg_bin, head_path, tmp_path, expr, *, timeout=30):
    full_expr = f'.l("{head_path.as_posix()}");{expr}'
    return subprocess.run(
        [str(kg_bin), "-e", full_expr],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@contextmanager
def _running_journal_server(python_bin, repo_root, port, wal_dir, log_dir):
    cmd = [
        python_bin,
        "-m",
        "examples.stocks.tickerplant.journal",
        "serve",
        "--port",
        str(port),
        "--directory",
        str(wal_dir),
    ]
    log_path = log_dir / "journal_server.log"
    with log_path.open("ab") as log:
        proc = subprocess.Popen(cmd, cwd=str(repo_root), stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 10.0
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except PermissionError:
                    raise
                except OSError:
                    time.sleep(0.025)
            else:
                pytest.fail(f"journal server failed to start:\n{log_path.read_text(errors='replace')}")
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)


@contextmanager
def _running_tp_kg(kg_bin, script_path, port, cwd, *extra_args):
    addr = f"127.0.0.1:{port}"
    log_path = cwd / f"{script_path.stem}_{port}.log"
    with log_path.open("ab") as log:
        proc = subprocess.Popen(
            [str(kg_bin), str(script_path), addr, *extra_args],
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 10.0
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with connect(port, timeout=10) as client:
                        assert client.request("1+1") == 2
                    break
                except PermissionError:
                    raise
                except (ConnectionRefusedError, OSError):
                    time.sleep(0.025)
            else:
                pytest.fail(f"{script_path.name} failed to listen:\n{log_path.read_text(errors='replace')}")
            yield proc
        finally:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# F7: Tickerplant head.kg O(1) keyed quote cache — Tier 1 (Happy Path)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_head_tier1_structural_contract_keyed_table_without_ring_or_sql_fallback(repo_root):
    head_src = (_tickerplant_dir(repo_root) / "head.kg").read_text(encoding="utf-8")

    # Old 2048-row quote ring and DuckDB sqlQuote fallback must be eliminated.
    assert "quoteSymbols" not in head_src, "head.kg still contains legacy 2048-row quoteSymbols ring"
    assert "quotePrices" not in head_src, "head.kg still contains legacy 2048-row quotePrices ring"
    assert "sqlQuote" not in head_src, "head.kg still contains legacy DuckDB sqlQuote fallback"

    # Must use a keyed native table (.table + .index(...; ["sym"])) and preserve public API anchors.
    assert ".table(" in head_src, "head.kg must back live quotes with a native .table"
    assert re.search(r'\.index\([^;]+;\s*\["sym"\]\)', head_src), (
        'head.kg must index its native quote table on ["sym"] for O(1) lookup'
    )
    assert "publish(first;ts;sym;px;qty)::{" in head_src
    assert "latest(sym)::{" in head_src


@pytest.mark.tier1
def test_head_tier1_retains_over_4096_distinct_symbols_and_returns_seq_px(repo_root, kg_bin, tmp_path):
    tp_dir = _stage_tp_workspace(repo_root, tmp_path)
    expr = (
        'startHead("127.0.0.1:0");'
        'publish(0; 100+!4200; !4200; 10000+!4200; 4200#1);'
        '.p(.json([;(latest(0));(latest(2047));(latest(2048));(latest(4199));(latest(99999))]))'
    )
    res = _run_head_expr(kg_bin, tp_dir / "head.kg", tmp_path, expr)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.splitlines()[0]) == [
        [0, 10000],
        [2047, 12047],
        [2048, 12048],
        [4199, 14199],
        [],
    ]


@pytest.mark.tier1
def test_head_tier1_publish_and_latest_repeated_updates_across_symbols(repo_root, kg_bin, tmp_path):
    tp_dir = _stage_tp_workspace(repo_root, tmp_path)
    expr = (
        'startHead("127.0.0.1:0");'
        's1::publish(0; [10 11 12]; [10 20 30]; [101 102 103]; [1 1 1]);'
        's2::publish(3; [13 14 15]; [10 20 40]; [104 105 406]; [2 2 2]);'
        's3::publish(6; ,16; ,20; ,207; ,3);'
        '.p(.json([;s1;s2;s3;(latest(10));(latest(20));(latest(30));(latest(40));(latest(50))]))'
    )
    res = _run_head_expr(kg_bin, tp_dir / "head.kg", tmp_path, expr)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.splitlines()[0]) == [
        3,
        6,
        7,
        [3, 104],
        [6, 207],
        [2, 103],
        [5, 406],
        [],
    ]


@pytest.mark.tier1
def test_head_tier1_sweep_head_generation_and_execution_compatibility(repo_root, kg_bin, python_bin, tmp_path):
    tp_dir = _stage_tp_workspace(repo_root, tmp_path)
    sweep = tp_dir / "sweep_head.py"
    head_kg = tp_dir / "head.kg"

    for extra in (["--no-wal"], ["--journal-port", "12345"], ["--profile", "--no-wal"]):
        proc = subprocess.run(
            [python_bin, str(sweep), "--source", str(head_kg), *extra],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"sweep_head.py {extra} failed:\n{proc.stderr}"

    swept_proc = subprocess.run(
        [python_bin, str(sweep), "--source", str(head_kg), "--no-wal"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    swept_head = tmp_path / "swept_head.kg"
    swept_head.write_text(swept_proc.stdout, encoding="utf-8")

    expr = (
        'startHead("127.0.0.1:0");'
        'publish(0; !2500; !2500; 500+!2500; 2500#1);'
        '.p(.json([;(latest(0));(latest(2499));(latest(7777))]))'
    )
    run_res = _run_head_expr(kg_bin, swept_head, tmp_path, expr)
    assert run_res.returncode == 0, run_res.stderr
    assert json.loads(run_res.stdout.splitlines()[0]) == [[0, 500], [2499, 2999], []]


@pytest.mark.tier1
@pytest.mark.network
def test_head_tier1_live_tcp_journal_and_head_integration(repo_root, kg_bin, python_bin, free_tcp_port, tmp_path):
    tp_dir = _stage_tp_workspace(repo_root, tmp_path)
    wal_dir = tmp_path / "remote_wal"
    wal_dir.mkdir()
    journal_port = free_tcp_port()
    head_port = free_tcp_port()
    hdb_port = free_tcp_port()
    hdb_addr = f"127.0.0.1:{hdb_port}"
    journal_addr = f"127.0.0.1:{journal_port}"

    with _running_journal_server(python_bin, repo_root, journal_port, wal_dir, tmp_path):
        with _running_tp_kg(kg_bin, tp_dir / "head.kg", head_port, tmp_path, hdb_addr, journal_addr):
            with connect(head_port, timeout=10) as client:
                next_seq = client.call(
                    "publish",
                    0,
                    np.arange(2200, dtype=np.int64),
                    np.arange(2200, dtype=np.int64),
                    1000 + np.arange(2200, dtype=np.int64),
                    np.ones(2200, dtype=np.int64),
                )
                assert next_seq == 2200
                np.testing.assert_array_equal(client.call("latest", 0), [0, 1000])
                np.testing.assert_array_equal(client.call("latest", 1000), [1000, 2000])
                np.testing.assert_array_equal(client.call("latest", 2199), [2199, 3199])
                assert len(client.call("latest", 9999)) == 0

                next_seq = client.call(
                    "publish",
                    2200,
                    np.array([2200], dtype=np.int64),
                    np.array([0], dtype=np.int64),
                    np.array([8888], dtype=np.int64),
                    np.array([5], dtype=np.int64),
                )
                assert next_seq == 2201
                np.testing.assert_array_equal(client.call("latest", 0), [2200, 8888])

        # Restart head against the same TCP journal server and verify WAL replay rebuilds quote cache.
        restarted_head_port = free_tcp_port()
        with _running_tp_kg(kg_bin, tp_dir / "head.kg", restarted_head_port, tmp_path, hdb_addr, journal_addr):
            with connect(restarted_head_port, timeout=10) as client:
                np.testing.assert_array_equal(client.call("latest", 0), [2200, 8888])
                np.testing.assert_array_equal(client.call("latest", 1000), [1000, 2000])
                np.testing.assert_array_equal(client.call("latest", 2199), [2199, 3199])
                assert len(client.call("latest", 9999)) == 0


# ---------------------------------------------------------------------------
# F7: Tickerplant head.kg O(1) keyed quote cache — Tier 2 (Boundary & Negative)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
def test_head_tier2_sparse_old_symbol_beyond_4096_ticks(repo_root, kg_bin, tmp_path):
    tp_dir = _stage_tp_workspace(repo_root, tmp_path)
    expr = (
        'startHead("127.0.0.1:0");'
        'i::!4097;s::(,99),4096#7;'
        'publish(0; i; s; 100+i; 4097#1);'
        'publish(4097; ,5000; ,9; ,222; ,1);'
        '.p(.json([;(latest(99));(latest(7));(latest(9));(latest(404))]))'
    )
    res = _run_head_expr(kg_bin, tp_dir / "head.kg", tmp_path, expr)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.splitlines()[0]) == [
        [0, 100],
        [4096, 4196],
        [4097, 222],
        [],
    ]


@pytest.mark.tier2
def test_head_tier2_reverse_and_out_of_order_timestamps_follow_arrival_seq(repo_root, kg_bin, tmp_path):
    tp_dir = _stage_tp_workspace(repo_root, tmp_path)
    expr = (
        'startHead("127.0.0.1:0");'
        'i::!4097;'
        'publish(0; |i; 4097#7; 100+i; 4097#1);'
        'publish(4097; ,5; ,7; ,9999; ,1);'
        '.p(.json([;(latest(7))]))'
    )
    res = _run_head_expr(kg_bin, tp_dir / "head.kg", tmp_path, expr)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.splitlines()[0]) == [[4097, 9999]]


@pytest.mark.tier2
def test_head_tier2_failed_publish_atomic_rollback_preserves_quote_cache(repo_root, kg_bin, tmp_path):
    tp_dir = _stage_tp_workspace(repo_root, tmp_path)
    expr = (
        'startHead("127.0.0.1:0");'
        'publish(0; [10 20]; [99 7]; [100 200]; [1 1]);'
        'rBadType::.try({publish(2; ,30; ,99; ,999; ,:bad)}; []);'
        'rWalFail::.try({publish(2; ,30; ,99; ,999.5; ,1)}; []);'
        'rSeqGap::.try({publish(999; ,30; ,99; ,888; ,1)}; []);'
        'rBadLen::.try({publish(2; [30 31]; ,99; [777 778]; ,1)}; []);'
        'rEmpty::.try({publish(2; []; []; []; [])}; []);'
        'post99::latest(99);post7::latest(7);'
        'seqAfter::publish(2; ,31; ,55; ,555; ,1);'
        '.p(.json([;'
        '[;(rBadType@0);((rBadType@1)@"kind");((rBadType@1)@"message")];'
        '[;(rWalFail@0);((rWalFail@1)@"kind");((rWalFail@1)@"message")];'
        '[;(rSeqGap@0);((rSeqGap@1)@"kind");((rSeqGap@1)@"message")];'
        '[;(rBadLen@0);((rBadLen@1)@"kind");((rBadLen@1)@"message")];'
        '[;(rEmpty@0);((rEmpty@1)@"kind");((rEmpty@1)@"message")];'
        'post99;post7;seqAfter;(latest(55));(latest(99))]))'
    )
    res = _run_head_expr(kg_bin, tp_dir / "head.kg", tmp_path, expr)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.splitlines()[0])

    assert out[0][0] == 0 and out[0][1] == "system" and "qty" in out[0][2]
    assert out[1][0] == 0 and out[1][1] == "type" and "WAL requires four signed integer vectors" in out[1][2]
    assert out[2] == [0, "range", "unexpected first sequence"]
    assert out[3] == [0, "range", "nonempty equal-length columns required"]
    assert out[4] == [0, "range", "nonempty equal-length columns required"]
    assert out[5] == [0, 100]
    assert out[6] == [1, 200]
    assert out[7] == 3
    assert out[8] == [2, 555]
    assert out[9] == [0, 100]


@pytest.mark.tier2
@pytest.mark.network
def test_head_tier2_roll_zero_clears_live_quote_cache(repo_root, kg_bin, free_tcp_port, tmp_path):
    tp_dir = _stage_tp_workspace(repo_root, tmp_path)
    hdb_port = free_tcp_port()
    head_port = free_tcp_port()
    hdb_addr = f"127.0.0.1:{hdb_port}"

    with _running_tp_kg(kg_bin, tp_dir / "hdb.kg", hdb_port, tmp_path):
        with _running_tp_kg(kg_bin, tp_dir / "head.kg", head_port, tmp_path, hdb_addr):
            with connect(head_port, timeout=10) as client:
                assert client.call(
                    "publish",
                    0,
                    np.array([10, 20], dtype=np.int64),
                    np.array([9, 12], dtype=np.int64),
                    np.array([222, 333], dtype=np.int64),
                    np.array([1, 2], dtype=np.int64),
                ) == 2
                np.testing.assert_array_equal(client.call("latest", 9), [0, 222])
                np.testing.assert_array_equal(client.call("latest", 12), [1, 333])

                assert client.call("roll", 0) == 2
                assert len(client.call("latest", 9)) == 0
                assert len(client.call("latest", 12)) == 0

                with pytest.raises(AssertionError, match="unexpected trading session"):
                    client.call("roll", 2)


@pytest.mark.tier2
@pytest.mark.network
def test_head_tier2_latest_before_start_or_unready_after_close_requires_replay(
    repo_root, kg_bin, python_bin, free_tcp_port, tmp_path
):
    tp_dir = _stage_tp_workspace(repo_root, tmp_path)

    # 1. Calling latest(sym) before startHead raises "restart the head to replay the WAL".
    pre_expr = 'r::.try({latest(9)}; []); .p(.json([;(r@0);((r@1)@"kind");((r@1)@"message")]))'
    pre_res = _run_head_expr(kg_bin, tp_dir / "head.kg", tmp_path, pre_expr)
    assert pre_res.returncode == 0, pre_res.stderr
    assert json.loads(pre_res.stdout.splitlines()[0]) == [0, "range", "restart the head to replay the WAL"]

    # 2. If closeSession fails mid-close (after ready::0), latest(sym) rejects until WAL replay.
    wal_dir = tmp_path / "remote_wal_close"
    wal_dir.mkdir()
    journal_port = free_tcp_port()
    head_port = free_tcp_port()
    hdb_port = free_tcp_port()
    hdb_addr = f"127.0.0.1:{hdb_port}"
    journal_addr = f"127.0.0.1:{journal_port}"

    with _running_journal_server(
        python_bin, repo_root, journal_port, wal_dir, tmp_path
    ) as j_proc:
        with _running_tp_kg(kg_bin, tp_dir / "head.kg", head_port, tmp_path, hdb_addr, journal_addr):
            with connect(head_port, timeout=10) as client:
                assert client.call(
                    "publish",
                    0,
                    np.array([10], dtype=np.int64),
                    np.array([9], dtype=np.int64),
                    np.array([222], dtype=np.int64),
                    np.array([1], dtype=np.int64),
                ) == 1
                np.testing.assert_array_equal(client.call("latest", 9), [0, 222])

                # Stop journal server so closeSession() aborts during beginClose with ready=0.
                j_proc.terminate()
                try:
                    j_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    j_proc.kill()
                    j_proc.wait(timeout=5)

                with pytest.raises(AssertionError, match=r"closeSession.*connection closed by peer"):
                    client.request("closeSession()")

                with pytest.raises(AssertionError, match="restart the head to replay the WAL"):
                    client.call("latest", 9)
