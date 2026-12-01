"""Opaque-box E2E tests for R3: Formal Verification & Hardening (F8-F12)."""
from contextlib import closing
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import zlib

import duckdb
import pytest

from klongpy.core import KLONG_UNDEFINED
from klongpy.errors import KlongRangeError, KlongTypeError
from klongpy.native_ext import native


AST_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|\(|\)')
KGT2_DAY = 7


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


def _kg_capabilities(run_kg) -> dict:
    proc = run_kg(["--capabilities"], check=True)
    return json.loads(proc.stdout)


def _kg_eval_json(run_kg, expr: str, *, strict: int = 2, extra_args=()):
    proc = run_kg(["--strict", str(strict), *extra_args, "-e", f".p(.json(*|[;{expr}]))"], check=True)
    return json.loads(proc.stdout.splitlines()[0])


def _encode_kgt2_frame(day: int, first: int, rows: int, payload: bytes) -> bytes:
    metadata = struct.pack("<4sqqiI", b"KGT2", day, first, rows, zlib.crc32(payload))
    return metadata + struct.pack("<I", zlib.crc32(metadata)) + payload


def _encode_kgt2_batch(day: int, first: int, columns: list[list[int]]) -> bytes:
    rows = len(columns[0])
    payload = struct.pack(f"<{4 * rows}q", *(word for col in columns for word in col))
    return _encode_kgt2_frame(day, first, rows, payload)


def _ast_subtree(statement: str, marker: str) -> str:
    start = statement.index(marker)
    depth = 0
    for token in AST_TOKEN.finditer(statement, start):
        if token.group() == "(":
            depth += 1
        elif token.group() == ")":
            depth -= 1
            if depth == 0:
                return statement[start:token.end()]
    raise AssertionError(f"Unclosed AST node for {marker}")


def _write_parquet(path: Path, sql: str, params=None) -> None:
    with closing(duckdb.connect()) as db:
        if params is None:
            db.execute(sql, [str(path)])
        else:
            db.execute(sql, [*params, str(path)])


def _run_journal_script(run_kg, repo_root: Path, work_dir: Path, body: str, *, strict: int = 2):
    journal_path = (repo_root / "examples" / "stocks" / "tickerplant" / "journal.kg").resolve()
    script = work_dir / "_run_journal.kg"
    script.write_text(f'.l("{journal_path.as_posix()}")\n{body}\n', encoding="utf-8")
    return run_kg(["--strict", str(strict), str(script)], cwd=work_dir)


def _run_hdb_script(run_kg, repo_root: Path, work_dir: Path, body: str, *, strict: int = 2):
    hdb_path = (repo_root / "examples" / "stocks" / "tickerplant" / "hdb.kg").resolve()
    script = work_dir / "_run_hdb.kg"
    script.write_text(f'.l("{hdb_path.as_posix()}")\n{body}\n', encoding="utf-8")
    return run_kg(["--strict", str(strict), str(script)], cwd=work_dir)


def _eval_notional(run_kg, repo_root: Path, work_dir: Path, expr: str) -> str:
    prog = (repo_root / "tests" / "v2" / "programs" / "exact_notional.kg").resolve()
    script = work_dir / "_notional_case.kg"
    script.write_text(f'.l("{prog.as_posix()}")\n{expr}\n', encoding="utf-8")
    proc = run_kg(["--strict", "2", str(script)], cwd=work_dir, check=True)
    return proc.stdout.strip()


# ===========================================================================
# F8: SlotFold.lean <-> Rust Interp notional fold refinement (exact_notional.kg)
# ===========================================================================


@pytest.mark.tier1
def test_f8_tier1_exact_notional_list_of_pairs(run_kg, klong_interp, repo_root, tmp_path):
    prog = (repo_root / "tests" / "v2" / "programs" / "exact_notional.kg").resolve()
    out = _eval_notional(
        run_kg,
        repo_root,
        tmp_path,
        '.p([;(foldNotional([[100 3] [250 4] [-50 2]]));(foldNotional([[9007199254740993 1] [1 2]]))])',
    )
    assert out == "[1200 9007199254740995]"

    interp = klong_interp(strict=2)
    interp(f'.l("{prog.as_posix()}")')
    assert interp("foldNotional([[100 3] [250 4] [-50 2]])") == 1200
    assert interp("foldNotional([[9007199254740993 1] [1 2]])") == 9007199254740995


@pytest.mark.tier1
def test_f8_tier1_exact_notional_packed_matrix(run_kg, klong_interp, repo_root, tmp_path):
    prog = (repo_root / "tests" / "v2" / "programs" / "exact_notional.kg").resolve()
    out = _eval_notional(
        run_kg,
        repo_root,
        tmp_path,
        ".p(foldNotional([3 2]:^[10 5 20 3 100 -1]))",
    )
    assert out == "10"

    interp = klong_interp(strict=2)
    interp(f'.l("{prog.as_posix()}")')
    assert interp("foldNotional([3 2]:^[10 5 20 3 100 -1])") == 10


@pytest.mark.tier1
def test_f8_tier1_cargo_exact_notional_ast(repo_root):
    proc = subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "--manifest-path",
            "native/Cargo.toml",
            "-p",
            "klong-core",
            "--test",
            "exact_notional_ast",
        ],
        cwd=str(repo_root),
        env=_cargo_env(),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"exact_notional_ast failed:\n{proc.stdout}\n{proc.stderr}"
    assert re.search(r"\b[1-9]\d* passed; 0 failed\b", proc.stdout), proc.stdout


@pytest.mark.tier1
def test_f8_tier1_cargo_exact_notional_eval_fixed_widths(repo_root):
    for extra in ([], ["--features", "int32"]):
        proc = subprocess.run(
            [
                "cargo",
                "test",
                "--locked",
                "--manifest-path",
                "native/Cargo.toml",
                "-p",
                "klong-rt",
                "--no-default-features",
                *extra,
                "--test",
                "exact_notional_eval",
            ],
            cwd=str(repo_root),
            env=_cargo_env(),
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"exact_notional_eval ({extra}) failed:\n{proc.stdout}\n{proc.stderr}"
        assert re.search(r"\b[1-9]\d* passed; 0 failed\b", proc.stdout), proc.stdout


@pytest.mark.tier1
@pytest.mark.toolchain
def test_f8_tier1_lean_slotfold_and_interp_refinement(repo_root):
    lean_bin = shutil.which("lean")
    if not lean_bin:
        pytest.fail(
            "Lean 4 toolchain ('lean') not found on PATH; R3 formal verification requires Lean 4.19.0 "
            "to run .github/verification/check-lean.sh and verify SlotFold.lean <-> Rust Interp refinement."
        )
    proc = subprocess.run(
        ["bash", ".github/verification/check-lean.sh"],
        cwd=str(repo_root),
        env=_cargo_env(),
        text=True,
        capture_output=True,
        timeout=240,
    )
    assert proc.returncode == 0, f"check-lean.sh failed:\n{proc.stdout}\n{proc.stderr}"
    assert "Checking docs/assets/verification/SlotFold.lean" in proc.stdout

    check_lean_text = (repo_root / ".github" / "verification" / "check-lean.sh").read_text(encoding="utf-8")
    assert any(tok in check_lean_text for tok in ("SlotFold", "ConcreteInterp", "stepCall")), (
        ".github/verification/check-lean.sh must run a SlotFold / Rust Interp refinement check, "
        "not only OrderedFold certificates"
    )

    ver_dir = repo_root / "docs" / "assets" / "verification"
    slotfold_text = (ver_dir / "SlotFold.lean").read_text(encoding="utf-8")
    assert "concrete_step_and_fold_refine_contract" in slotfold_text

    # Verify ConcreteInterp / concrete_step_and_fold_refine_contract is actually instantiated
    # or discharged by a theorem/instance in SlotFold.lean or a sibling Lean proof module.
    contract_marker = "exact ⟨hPlain.1, hPlain.2, hInvF, hSlotsF⟩"
    assert contract_marker in slotfold_text
    slotfold_tail = slotfold_text.split(contract_marker, 1)[1]
    companion_texts = [slotfold_tail] + [
        p.read_text(encoding="utf-8")
        for p in sorted(ver_dir.glob("*.lean"))
        if p.name != "SlotFold.lean"
    ]
    assert any(
        ("ConcreteInterp" in text or "concrete_step_and_fold_refine_contract" in text)
        and any(kw in text for kw in ("theorem ", "lemma ", "instance ", "def "))
        for text in companion_texts
    ), (
        "No Lean proof instantiates ConcreteInterp or discharges concrete_step_and_fold_refine_contract "
        "in docs/assets/verification/*.lean"
    )

    coverage_text = (repo_root / "docs" / "correctness-coverage.md").read_text(encoding="utf-8")
    assert "Discharge the single-step `stepCall` premise" not in coverage_text, (
        "SlotFold.lean <-> Rust Interp step-loop refinement obligation is still marked open in docs/correctness-coverage.md"
    )


@pytest.mark.tier2
def test_f8_tier2_empty_batch_returns_zero(run_kg, klong_interp, repo_root, tmp_path):
    prog = (repo_root / "tests" / "v2" / "programs" / "exact_notional.kg").resolve()
    out = _eval_notional(
        run_kg,
        repo_root,
        tmp_path,
        ".p([;(foldNotional([]));(foldNotional([0 2]:^[]))])",
    )
    assert out == "[0 0]"

    interp = klong_interp(strict=2)
    interp(f'.l("{prog.as_posix()}")')
    assert interp("foldNotional([])") == 0
    assert interp("foldNotional([0 2]:^[])") == 0


@pytest.mark.tier2
def test_f8_tier2_negative_prices_and_quantities_exact_cancellation(run_kg, repo_root, tmp_path):
    out = _eval_notional(
        run_kg,
        repo_root,
        tmp_path,
        ".p([;(foldNotional([[-100 5] [100 5] [-7 -3] [7 -3]]));"
        "(foldNotional([[9223372036854775807 2] [9223372036854775807 -2] [7 3]]))])",
    )
    assert out == "[0 21]"


@pytest.mark.tier2
def test_f8_tier2_fixed_width_product_overflow_stops_at_row0_before_cancel(repo_root):
    proc = subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "--manifest-path",
            "native/Cargo.toml",
            "-p",
            "klong-rt",
            "--no-default-features",
            "--test",
            "exact_notional_eval",
            "public_fold_reports_the_first_failing_operation_for_short_batches",
        ],
        cwd=str(repo_root),
        env=_cargo_env(),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"fixed-width product overflow check failed:\n{proc.stdout}\n{proc.stderr}"
    assert "1 passed; 0 failed" in proc.stdout


@pytest.mark.tier2
def test_f8_tier2_fixed_width_sum_overflow_at_later_row(repo_root):
    proc = subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "--manifest-path",
            "native/Cargo.toml",
            "-p",
            "klong-rt",
            "--no-default-features",
            "--features",
            "int32",
            "--test",
            "exact_notional_eval",
            "parsed_step_matches_checked_reference_for_full_width_generated_rows",
        ],
        cwd=str(repo_root),
        env=_cargo_env(),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"fixed-width sum overflow check failed:\n{proc.stdout}\n{proc.stderr}"
    assert "1 passed; 0 failed" in proc.stdout


@pytest.mark.tier2
def test_f8_tier2_caller_slots_and_locals_preserved_across_range_unwind(run_kg, repo_root, tmp_path):
    out = _eval_notional(
        run_kg,
        repo_root,
        tmp_path,
        'outer(a;b)::{[u v r]; u::a+100; v::b*3; '
        'r::.try({foldNotional([[10 2] [99] [3 4]])}; []); '
        '[;a;b;u;v;r@0;(r@1)@"kind";foldNotional([[5 6]])]}; '
        '.p(.json(outer(7; 9)))',
    )
    assert json.loads(out) == [7, 9, 107, 27, 0, "range", 30]


# ===========================================================================
# F9: Physical WAL / fdatasync / HDB commit <-> Recovery.lean
# ===========================================================================


@pytest.mark.tier1
def test_f9_tier1_kgt2_frame_roundtrip_write_read_scan(run_kg, repo_root, tmp_path):
    log_dir = tmp_path / "wal"
    p1 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'w::journal.writer([;"{log_dir.as_posix()}";{KGT2_DAY};10]; 0);'
        'opened::w([;:open;0]);'
        'eof::w([;:read;10]);'
        'e1::w([;:append;7;10;[100 101];[1 2];[500 505];[10 20]]);'
        'e2::w([;:append;7;12;[102];[3];[-99];[5]]);'
        '.p(.json([;opened;eof;e1;e2]))',
    )
    assert p1.returncode == 0, p1.stderr
    opened, eof, e1, e2 = json.loads(p1.stdout)
    assert opened == [KGT2_DAY, 10, 0]
    assert eof == []
    assert e1 == 12
    assert e2 == 13

    p2 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'w2::journal.writer([;"{log_dir.as_posix()}";{KGT2_DAY};10]; 0);'
        'w2([;:open;0]);'
        'b1::w2([;:read;10]);'
        'b2::w2([;:read;12]);'
        'b3::w2([;:read;13]);'
        'seen::[]; visit(b)::{seen::seen,,b; 1};'
        f'rep::journal.scan([;"{(log_dir / "day-7.wal").as_posix()}";{KGT2_DAY};10;visit]);'
        '.p(.json([;b1;b2;b3;rep;seen]))',
    )
    assert p2.returncode == 0, p2.stderr
    b1, b2, b3, rep, seen = json.loads(p2.stdout)
    expected_b1 = [10, [100, 101], [1, 2], [500, 505], [10, 20]]
    expected_b2 = [12, [102], [3], [-99], [5]]
    assert b1 == expected_b1
    assert b2 == expected_b2
    assert b3 == []
    wal_bytes = (log_dir / f"day-{KGT2_DAY}.wal").read_bytes()
    assert wal_bytes == _encode_kgt2_batch(KGT2_DAY, 10, expected_b1[1:]) + _encode_kgt2_batch(KGT2_DAY, 12, expected_b2[1:])
    assert rep == dict(status="clean", reason="", validBytes=len(wal_bytes), batches=2, nextSeq=13)
    assert seen == [expected_b1, expected_b2]


@pytest.mark.tier1
def test_f9_tier1_open_day_restart_preserves_acknowledged_prefix(run_kg, repo_root, tmp_path):
    log_dir = tmp_path / "wal_restart"
    p1 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'w::journal.writer([;"{log_dir.as_posix()}";0;0]; 0);'
        'w([;:open;0]); w([;:read;0]);'
        'e1::w([;:append;0;0;[10 11];[1 2];[100 101];[5 6]]);'
        'e2::w([;:append;0;2;[12 13 14];[2 1 3];[102 103 104];[7 8 9]]);'
        '.p(.json([;e1;e2]))',
    )
    assert p1.returncode == 0, p1.stderr
    assert json.loads(p1.stdout) == [2, 5]

    p2 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'w::journal.writer([;"{log_dir.as_posix()}";0;0]; 0);'
        'o::w([;:open;0]);'
        'r1::w([;:read;0]); r2::w([;:read;2]); r3::w([;:read;5]);'
        'e3::w([;:append;0;5;[15];[4];[105];[1]]);'
        '.p(.json([;o;r1;r2;r3;e3]))',
    )
    assert p2.returncode == 0, p2.stderr
    o, r1, r2, r3, e3 = json.loads(p2.stdout)
    assert o == [0, 0, 0]
    assert r1 == [0, [10, 11], [1, 2], [100, 101], [5, 6]]
    assert r2 == [2, [12, 13, 14], [2, 1, 3], [102, 103, 104], [7, 8, 9]]
    assert r3 == []
    assert e3 == 6


@pytest.mark.tier1
def test_f9_tier1_sync_durability_and_crc_verification(run_kg, python_bin, repo_root, tmp_path):
    bin_path = tmp_path / "synced.bin"
    got = _kg_eval_json(
        run_kg,
        f'f::.bfile("{bin_path.as_posix()}"; :create);'
        'f([;:write;8;[10 20 30]]);'
        's::f(:sync);'
        'sz::f(:size);'
        'f([;:seek;0]);'
        'v::f([;:read;8;3]);'
        '[;s;sz;v]',
    )
    assert got == [1, 24, [10, 20, 30]]
    assert struct.unpack("<3q", bin_path.read_bytes()) == (10, 20, 30)

    crc_check = subprocess.run(
        [python_bin, ".github/verification/check-crc32fast.py"],
        cwd=str(repo_root),
        env=_cargo_env(),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert crc_check.returncode == 0, f"check-crc32fast.py failed:\n{crc_check.stdout}\n{crc_check.stderr}"


@pytest.mark.tier1
def test_f9_tier1_hdb_seal_valid_commit_updates_archive_tables(run_kg, repo_root, tmp_path):
    transfer = tmp_path / "transfer"
    transfer.mkdir()
    _write_parquet(
        transfer / "day-0.parquet",
        "COPY (SELECT * FROM (VALUES "
        "(0::BIGINT, 100::BIGINT, 1::BIGINT, 500::BIGINT, 10::BIGINT),"
        "(1::BIGINT, 101::BIGINT, 2::BIGINT, 600::BIGINT, 20::BIGINT),"
        "(2::BIGINT, 102::BIGINT, 1::BIGINT, 525::BIGINT, 15::BIGINT)"
        ") t(seq, ts, sym, px, qty)) TO ? (FORMAT PARQUET)",
    )
    proc = _run_hdb_script(
        run_kg,
        repo_root,
        tmp_path,
        's1::seal(0; 0; 3); s2::seal(0; 0; 3);'
        'b::dayBounds(0); q1::historyQuote(0; 1); q2::historyQuote(0; 2);'
        'rows::historyFrom(0; 0; 10);'
        '.p(.json([;s1;s2;b;q1;q2;rows]))',
    )
    assert proc.returncode == 0, proc.stderr
    s1, s2, b, q1, q2, rows = json.loads(proc.stdout)
    assert s1 == 3 and s2 == 3
    assert b == [3, 0, 2]
    assert q1 == [2, 525]
    assert q2 == [1, 600]
    assert rows == [[0, 100, 1, 500, 10], [1, 101, 2, 600, 20], [2, 102, 1, 525, 15]]

    with closing(duckdb.connect(str(tmp_path / "history.duckdb"), read_only=True)) as db:
        assert db.execute("SELECT * FROM closed_days").fetchall() == [(0, 3, 0, 2)]
        assert db.execute("SELECT dayno, sym, seq, px FROM closing_quotes ORDER BY sym").fetchall() == [
            (0, 1, 2, 525),
            (0, 2, 1, 600),
        ]
        assert db.execute("SELECT seq, ts, sym, px, qty FROM trades ORDER BY seq").fetchall() == [
            (0, 100, 1, 500, 10),
            (1, 101, 2, 600, 20),
            (2, 102, 1, 525, 15),
        ]


@pytest.mark.tier1
@pytest.mark.toolchain
def test_f9_tier1_recovery_lean_and_wal_contract(run_kg, repo_root, tmp_path):
    journal_kg = repo_root / "examples" / "stocks" / "tickerplant" / "journal.kg"
    parsed = run_kg(["--strict", "2", "--dump-ast", str(journal_kg)], cwd=tmp_path, check=True).stdout
    lines = parsed.splitlines()
    statements = {
        name: next(line for line in lines if line.startswith(f"(def (sym {name})"))
        for name in ("magic2", "maxRows", "frame", "headerBody", "payload", "readPayload")
    }
    frame, header = statements["frame"], statements["headerBody"]
    payload, read_payload = statements["payload"], statements["readPayload"]
    expected_parts = {
        "Kgt2Fields.ast": [_ast_subtree(payload, f"(def (sym {n})") for n in ("d", "seq", "n", "checksum")],
        "Kgt2HeaderRanges.ast": [
            statements["magic2"],
            _ast_subtree(frame, "(def (sym h)"),
            _ast_subtree(frame, "(def (sym n)"),
            _ast_subtree(frame, "(def (sym pre)"),
            _ast_subtree(frame, '(m "~" (d "|"'),
            _ast_subtree(frame, '(cond (d ">"'),
            _ast_subtree(header, '(d "~" (sym magic1)'),
            _ast_subtree(header, "(call (sym payload)"),
            _ast_subtree(header, "(def (sym crc)"),
            _ast_subtree(header, '(cond (d ">"'),
        ],
        "Kgt2PayloadRanges.ast": [
            statements["maxRows"],
            _ast_subtree(payload, "(def (sym left)"),
            _ast_subtree(payload, '(cond (d "<" (sym left)'),
            _ast_subtree(read_payload, "(def (sym values)"),
            _ast_subtree(read_payload, "(call (sym require)"),
        ],
    }
    for asset, subtrees in expected_parts.items():
        expected_text = (repo_root / "docs" / "assets" / "verification" / asset).read_text(encoding="utf-8")
        assert "".join(node + "\n" for node in subtrees) == expected_text

    lean_bin = shutil.which("lean")
    if not lean_bin:
        pytest.fail(
            "Lean 4 toolchain ('lean') not found on PATH; cannot verify Recovery.lean, "
            "JournalFrames.lean, Kgt2Header.lean, and Archive.lean."
        )
    proc = subprocess.run(
        ["bash", ".github/verification/check-lean.sh"],
        cwd=str(repo_root),
        env=_cargo_env(),
        text=True,
        capture_output=True,
        timeout=240,
    )
    assert proc.returncode == 0, f"Recovery Lean verification failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.tier2
def test_f9_tier2_open_day_torn_tail_truncated_cleanly_on_restart(run_kg, repo_root, tmp_path):
    log_dir = tmp_path / "wal_torn"
    p1 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'w::journal.writer([;"{log_dir.as_posix()}";0;0]; 0);'
        'w([;:open;0]); w([;:read;0]);'
        'w([;:append;0;0;[10];[1];[100];[2]]);'
        'w([;:append;0;1;[11];[2];[200];[4]]); 1',
    )
    assert p1.returncode == 0, p1.stderr
    wal_path = log_dir / "day-0.wal"
    clean_bytes = wal_path.read_bytes()
    torn_bytes = clean_bytes + _encode_kgt2_batch(0, 2, [[12], [3], [300], [6]])[:17]
    wal_path.write_bytes(torn_bytes)

    p2 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'rep::journal.scan([;"{wal_path.as_posix()}";0;0]);'
        f'w::journal.writer([;"{log_dir.as_posix()}";0;0]; 0);'
        'w([;:open;0]);'
        'b1::w([;:read;0]); b2::w([;:read;1]); b3::w([;:read;2]);'
        'e3::w([;:append;0;2;[12];[3];[300];[6]]);'
        '.p(.json([;rep;b1;b2;b3;e3]))',
    )
    assert p2.returncode == 0, p2.stderr
    rep, b1, b2, b3, e3 = json.loads(p2.stdout)
    assert rep == dict(status="torn", reason="incomplete final record", validBytes=len(clean_bytes), batches=2, nextSeq=2)
    assert b1 == [0, [10], [1], [100], [2]]
    assert b2 == [1, [11], [2], [200], [4]]
    assert b3 == []
    assert e3 == 3
    assert wal_path.read_bytes() == clean_bytes + _encode_kgt2_batch(0, 2, [[12], [3], [300], [6]])


@pytest.mark.tier2
def test_f9_tier2_closing_day_1_byte_torn_journal_rejected_and_preserved(run_kg, repo_root, tmp_path):
    log_dir = tmp_path / "wal_close_torn"
    p1 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'w::journal.writer([;"{log_dir.as_posix()}";0;0]; 0);'
        'w([;:open;0]); w([;:read;0]);'
        'w([;:append;0;0;[10];[1];[100];[2]]);'
        'w([;:append;0;1;[11];[2];[200];[4]]);'
        'w([;:beginClose;0;2]); 1',
    )
    assert p1.returncode == 0, p1.stderr
    wal_path = log_dir / "day-0.wal"
    backup = wal_path.read_bytes()
    torn = backup[:-1]
    wal_path.write_bytes(torn)

    p2 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'rep::journal.scan([;"{wal_path.as_posix()}";0;0]);'
        f'w::journal.writer([;"{log_dir.as_posix()}";0;0]; 0);'
        'w([;:open;0]);'
        'b1::w([;:read;0]);'
        'err::.try({w([;:read;1])}; []);'
        '.p(.json([;rep;b1;err]))',
    )
    assert p2.returncode == 0, p2.stderr
    rep, b1, err = json.loads(p2.stdout)
    assert rep["status"] == "torn"
    assert b1 == [0, [10], [1], [100], [2]]
    assert err[0] == 0
    assert err[1]["kind"] == "system"
    assert "incomplete closing journal" in err[1]["message"]
    assert wal_path.read_bytes() == torn


@pytest.mark.tier2
def test_f9_tier2_closing_day_short_clean_wal_rejected(run_kg, repo_root, tmp_path):
    log_dir = tmp_path / "wal_close_short"
    p1 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'w::journal.writer([;"{log_dir.as_posix()}";0;0]; 0);'
        'w([;:open;0]); w([;:read;0]);'
        'w([;:append;0;0;[10];[1];[100];[2]]); 1',
    )
    assert p1.returncode == 0, p1.stderr
    wal_path = log_dir / "day-0.wal"
    prefix = wal_path.read_bytes()

    p2 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'w::journal.writer([;"{log_dir.as_posix()}";0;0]; 0);'
        'w([;:open;0]); w([;:read;0]); w([;:read;1]);'
        'w([;:append;0;1;[11];[2];[200];[4]]);'
        'w([;:beginClose;0;2]); 1',
    )
    assert p2.returncode == 0, p2.stderr
    assert len(wal_path.read_bytes()) == len(prefix) + 64
    wal_path.write_bytes(prefix)

    p3 = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'rep::journal.scan([;"{wal_path.as_posix()}";0;0]);'
        f'w::journal.writer([;"{log_dir.as_posix()}";0;0]; 0);'
        'w([;:open;0]); b1::w([;:read;0]);'
        'err::.try({w([;:read;1])}; []);'
        '.p(.json([;rep;b1;err]))',
    )
    assert p3.returncode == 0, p3.stderr
    rep, b1, err = json.loads(p3.stdout)
    assert rep == dict(status="clean", reason="", validBytes=len(prefix), batches=1, nextSeq=1)
    assert b1 == [0, [10], [1], [100], [2]]
    assert err[0] == 0
    assert err[1]["kind"] == "system"
    assert "journal does not reach the closing watermark" in err[1]["message"]
    assert wal_path.read_bytes() == prefix


@pytest.mark.tier2
def test_f9_tier2_corrupt_crc_and_sequence_gap_rejected(run_kg, repo_root, tmp_path):
    raw = _encode_kgt2_batch(0, 0, [[10], [1], [100], [2]])

    bad_hdr = tmp_path / "bad_hdr.wal"
    hdr_bytes = bytearray(raw)
    hdr_bytes[28] ^= 1
    bad_hdr.write_bytes(hdr_bytes)

    bad_pay = tmp_path / "bad_pay.wal"
    pay_bytes = bytearray(raw)
    pay_bytes[-1] ^= 1
    bad_pay.write_bytes(pay_bytes)

    gap_wal = tmp_path / "gap.wal"
    gap_wal.write_bytes(raw + _encode_kgt2_batch(0, 5, [[11], [2], [200], [4]]))

    proc = _run_journal_script(
        run_kg,
        repo_root,
        tmp_path,
        f'r1::journal.scan([;"{bad_hdr.as_posix()}";0;0]);'
        f'r2::journal.scan([;"{bad_pay.as_posix()}";0;0]);'
        f'r3::journal.scan([;"{gap_wal.as_posix()}";0;0]);'
        '.p(.json([;r1;r2;r3]))',
    )
    assert proc.returncode == 0, proc.stderr
    r1, r2, r3 = json.loads(proc.stdout)
    assert r1 == dict(status="corrupt", reason="ticker WAL: damaged journal header", validBytes=0, batches=0, nextSeq=0)
    assert r2 == dict(status="corrupt", reason="ticker WAL: damaged journal record", validBytes=0, batches=0, nextSeq=0)
    assert r3 == dict(
        status="corrupt",
        reason="ticker WAL: invalid or discontinuous journal record",
        validBytes=len(raw),
        batches=1,
        nextSeq=1,
    )


@pytest.mark.tier2
def test_f9_tier2_hdb_seal_adversarial_rejections_atomic_rollback(run_kg, repo_root, tmp_path):
    transfer = tmp_path / "transfer"
    transfer.mkdir()
    pq0 = transfer / "day-0.parquet"
    pq1 = transfer / "day-1.parquet"

    _write_parquet(
        pq0,
        "COPY (SELECT * FROM (VALUES "
        "(0::BIGINT, 100::BIGINT, 1::BIGINT, 500::BIGINT, 10::BIGINT),"
        "(1::BIGINT, 101::BIGINT, 2::BIGINT, 600::BIGINT, 20::BIGINT)"
        ") t(seq, ts, sym, px, qty)) TO ? (FORMAT PARQUET)",
    )
    pre_proc = _run_hdb_script(run_kg, repo_root, tmp_path, ".p(seal(0; 0; 2))")
    assert pre_proc.returncode == 0, pre_proc.stderr
    assert pre_proc.stdout.strip() == "2"

    expected_day0_trades = [
        (0, 0, 100, 1, 500, 10),
        (0, 1, 101, 2, 600, 20),
    ]
    expected_day0_closed = [(0, 2, 0, 1)]
    expected_day0_quotes = [(0, 1, 0, 500), (0, 2, 1, 600)]

    cases = [
        (
            "COPY (SELECT 2::BIGINT AS seq, 102::BIGINT AS ts, 1::BIGINT AS sym, 12.5::DECIMAL(4,1) AS px, 2::BIGINT AS qty) TO ? (FORMAT PARQUET)",
            2,
            3,
            "system",
            "archive requires integer trade columns",
        ),
        (
            "COPY (SELECT 2::BIGINT AS seq, 102::BIGINT AS ts, 1::BIGINT AS sym, 9223372036854775808::UBIGINT AS px, 2::BIGINT AS qty) TO ? (FORMAT PARQUET)",
            2,
            3,
            "system",
            "Type UINT64 with value 9223372036854775808",
        ),
        (
            "COPY (SELECT 2::BIGINT AS seq, 102::BIGINT AS ts, 1::BIGINT AS sym, NULL::BIGINT AS px, 2::BIGINT AS qty) TO ? (FORMAT PARQUET)",
            2,
            3,
            "range",
            "invalid archived sequence or payload",
        ),
        (
            "COPY (SELECT * FROM (VALUES (2::BIGINT, 102::BIGINT, 1::BIGINT, 100::BIGINT, 2::BIGINT), (2::BIGINT, 103::BIGINT, 1::BIGINT, 101::BIGINT, 3::BIGINT)) t(seq, ts, sym, px, qty)) TO ? (FORMAT PARQUET)",
            2,
            4,
            "range",
            "invalid archived sequence or payload",
        ),
        (
            "COPY (SELECT 2::BIGINT AS seq, 102::BIGINT AS ts, 1::BIGINT AS sym, 100::BIGINT AS px, 2::BIGINT AS qty) TO ? (FORMAT PARQUET)",
            4,
            4,
            "range",
            "invalid closing interval",
        ),
    ]

    for idx, (sql, first, stop, exp_kind, exp_substr) in enumerate(cases):
        _write_parquet(pq1, sql)
        proc = _run_hdb_script(
            run_kg,
            repo_root,
            tmp_path,
            f'r::.try({{seal(1; {first}; {stop})}}; []);'
            '.p(.json([;(r@0);((r@1)@"kind");((r@1)@"message")]))',
        )
        assert proc.returncode == 0, f"case {idx} crashed: {proc.stderr}"
        ok, kind, msg = json.loads(proc.stdout)
        assert ok == 0, f"case {idx} unexpectedly succeeded: {ok}"
        assert kind == exp_kind, (idx, kind, msg)
        assert exp_substr in msg, (idx, kind, msg)
        with closing(duckdb.connect(str(tmp_path / "history.duckdb"), read_only=True)) as db:
            assert db.execute("SELECT dayno, seq, ts, sym, px, qty FROM trades ORDER BY dayno, seq").fetchall() == expected_day0_trades
            assert db.execute("SELECT dayno, n, first_seq, last_seq FROM closed_days ORDER BY dayno").fetchall() == expected_day0_closed
            assert db.execute("SELECT dayno, sym, seq, px FROM closing_quotes ORDER BY dayno, sym").fetchall() == expected_day0_quotes

    _write_parquet(
        pq1,
        "COPY (SELECT * FROM (VALUES "
        "(2::BIGINT, 102::BIGINT, 1::BIGINT, 520::BIGINT, 5::BIGINT),"
        "(3::BIGINT, 103::BIGINT, 2::BIGINT, 610::BIGINT, 7::BIGINT)"
        ") t(seq, ts, sym, px, qty)) TO ? (FORMAT PARQUET)",
    )
    ok_proc = _run_hdb_script(run_kg, repo_root, tmp_path, ".p(seal(1; 2; 4))")
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert ok_proc.stdout.strip() == "4"
    with closing(duckdb.connect(str(tmp_path / "history.duckdb"), read_only=True)) as db:
        assert db.execute("SELECT dayno, seq, ts, sym, px, qty FROM trades ORDER BY dayno, seq").fetchall() == [
            *expected_day0_trades,
            (1, 2, 102, 1, 520, 5),
            (1, 3, 103, 2, 610, 7),
        ]
        assert db.execute("SELECT dayno, n, first_seq, last_seq FROM closed_days ORDER BY dayno").fetchall() == [
            (0, 2, 0, 1),
            (1, 2, 2, 3),
        ]
        assert db.execute("SELECT dayno, sym, seq, px FROM closing_quotes ORDER BY dayno, sym").fetchall() == [
            *expected_day0_quotes,
            (1, 1, 2, 520),
            (1, 2, 3, 610),
        ]


# ===========================================================================
# F10: Allocation-failure injection during construction
# ===========================================================================


@pytest.mark.tier1
def test_f10_tier1_table_construction_oom_clean_memory_unwind(run_kg):
    got = _kg_eval_json(
        run_kg,
        'reached::0; d:::{}; {x<800}{d,[;($x);[1 2]]; x+1}:~0; '
        'f(a)::{reached::1; .table(a)}; '
        'r::.try({f(d)}; []); [;reached;(r@0);((r@1)@"kind")]',
        extra_args=("--heap-limit", "128K"),
    )
    assert got == [1, 0, "memory"]


@pytest.mark.tier1
def test_f10_tier1_dict_construction_oom_clean_memory_unwind(run_kg):
    reached, ok, kind = _kg_eval_json(
        run_kg,
        'reached::0; d:::{}; '
        'r::.try({{x<5000}{reached::reached+1; d,[;x;x]; x+1}:~0}; []); '
        '[;reached;(r@0);((r@1)@"kind")]',
        extra_args=("--heap-limit", "64K"),
    )
    assert reached >= 100
    assert [ok, kind] == [0, "memory"]


@pytest.mark.tier1
def test_f10_tier1_arr_and_list_construction_oom_clean_memory_unwind(run_kg):
    got_arr = _kg_eval_json(
        run_kg,
        'reached::0; r::.try({reached::1; !10000}; []); [;reached;(r@0);((r@1)@"kind")]',
        extra_args=("--heap-limit", "32K"),
    )
    assert got_arr == [1, 0, "memory"]

    reached_list, ok_list, kind_list = _kg_eval_json(
        run_kg,
        "reached::0; r::.try({{reached::reached+1; ,x}'!1000}; []); [;reached;(r@0);((r@1)@\"kind\")]",
        extra_args=("--heap-limit", "64K"),
    )
    assert reached_list >= 50
    assert [ok_list, kind_list] == [0, "memory"]


@pytest.mark.tier1
def test_f10_tier1_string_construction_oom_clean_memory_unwind(run_kg):
    got = _kg_eval_json(
        run_kg,
        'reached::0; r::.try({reached::1; 100000#"a"}; []); [;reached;(r@0);((r@1)@"kind")]',
        extra_args=("--heap-limit", "32K"),
    )
    assert got == [1, 0, "memory"]


@pytest.mark.tier1
def test_f10_tier1_conformance_fail_every_and_rust_oom_tests(kg_bin, repo_root):
    conf = subprocess.run(
        [str(kg_bin), "--conformance", "--fail-every", "2"],
        input="!10000\n",
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert conf.returncode == 1
    assert conf.stdout.strip() == "error: memory"
    assert "panicked" not in conf.stderr

    for test_target in ("eval", "deferred_eval"):
        cargo_proc = subprocess.run(
            [
                "cargo",
                "test",
                "--locked",
                "--manifest-path",
                "native/Cargo.toml",
                "-p",
                "klong-core",
                "--test",
                test_target,
            ],
            cwd=str(repo_root),
            env=_cargo_env(),
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert cargo_proc.returncode == 0, f"{test_target} failed:\n{cargo_proc.stdout}\n{cargo_proc.stderr}"


@pytest.mark.tier2
def test_f10_tier2_oom_inside_try_followed_by_eval_in_same_interp(run_kg):
    cases = [
        (
            "table",
            "128K",
            'reached::0; d:::{}; {x<800}{d,[;($x);[1 2]]; x+1}:~0; '
            'f(a)::{reached::1; .table(a)}; r::.try({f(d)}; []); [;reached;(r@0);((r@1)@"kind");1+1]',
            1,
        ),
        (
            "dict",
            "64K",
            'reached::0; d:::{}; r::.try({{x<5000}{reached::reached+1; d,[;x;x]; x+1}:~0}; []); '
            '[;reached;(r@0);((r@1)@"kind");1+1]',
            100,
        ),
        (
            "arr",
            "32K",
            'reached::0; r::.try({reached::1; !10000}; []); [;reached;(r@0);((r@1)@"kind");1+1]',
            1,
        ),
        (
            "list",
            "64K",
            "reached::0; r::.try({{reached::reached+1; ,x}'!1000}; []); [;reached;(r@0);((r@1)@\"kind\");1+1]",
            50,
        ),
        (
            "string",
            "32K",
            'reached::0; r::.try({reached::1; 100000#"a"}; []); [;reached;(r@0);((r@1)@"kind");1+1]',
            1,
        ),
    ]
    for label, limit, expr, min_reached in cases:
        reached, ok, kind, after = _kg_eval_json(
            run_kg,
            expr,
            extra_args=("--heap-limit", limit),
        )
        assert reached >= min_reached, (label, reached, min_reached)
        assert [ok, kind, after] == [0, "memory", 2], (label, ok, kind, after)


@pytest.mark.tier2
def test_f10_tier2_keyed_table_insert_rollback_on_oom(run_kg):
    got = _kg_eval_json(
        run_kg,
        't::.table(:{["k" [1 2]] ["v" [10 20]]});'
        '.index(t; ["k"]);'
        "batch::{[;x;(10*x)]}'(!4000)+3;"
        'reached::0; ins(a)::{reached::1; .insert(t; a)};'
        'r::.try({ins(batch)}; []);'
        'preN::#t; preK::t@"k"; preV::t@"v";'
        '.insert(t; [3 30]);'
        '[;reached;(r@0);((r@1)@"kind");preN;preK;preV;(#t);(t@"k");(t@"v")]',
        extra_args=("--heap-limit", "512K"),
    )
    assert got == [1, 0, "memory", 2, [1, 2], [10, 20], 3, [1, 2, 3], [10, 20, 30]]


@pytest.mark.tier2
def test_f10_tier2_fail_every_small_n_sweep_never_panics(kg_bin, run_kg):
    saw_caught_or_oom = False
    saw_conformance_oom = False
    for n in range(1, 13):
        proc = run_kg(
            ["--fail-every", str(n), "-e", 'r::.try({!10000}; []); .p(.json([;(r@0);((r@1)@"kind");1+1]))']
        )
        assert "panicked" not in proc.stderr and "internal" not in proc.stderr.lower()
        assert proc.returncode in (0, 1), (n, proc.returncode, proc.stderr)
        if proc.returncode == 0:
            assert json.loads(proc.stdout.splitlines()[0]) == [0, "memory", 2]
            saw_caught_or_oom = True
        else:
            assert "memory error" in proc.stderr
            saw_caught_or_oom = True

        conf = subprocess.run(
            [str(kg_bin), "--conformance", "--fail-every", str(n)],
            input='t::.table(:{;"a";!10000;"b";!10000}); #t\n',
            text=True,
            capture_output=True,
            timeout=15,
        )
        assert "panicked" not in conf.stderr and "internal" not in conf.stderr.lower()
        assert conf.returncode in (0, 1), (n, conf.returncode, conf.stdout, conf.stderr)
        if conf.returncode == 1:
            assert conf.stdout.strip() == "error: memory", (n, conf.stdout, conf.stderr)
            saw_conformance_oom = True
        else:
            assert conf.stdout.strip() == "10000", (n, conf.stdout, conf.stderr)
    assert saw_caught_or_oom and saw_conformance_oom


@pytest.mark.tier2
def test_f10_tier2_strict_heap_limit_boundary_below_vs_above(run_kg):
    below = run_kg(["--heap-limit", "80000", "-e", "#!8000"])
    assert below.returncode == 1
    assert "memory error: out of memory" in below.stderr

    above = run_kg(["--heap-limit", "81920", "-e", "#!8000"], check=True)
    assert above.stdout.strip() == "8000"


@pytest.mark.tier2
def test_f10_tier2_shared_dag_oom_formatting_without_hang(run_kg):
    proc = run_kg(["--heap-limit", "2M", "--max-nest", "128", "-e", "30{[;x;x]}:*[1 2]"], timeout=3)
    assert proc.returncode == 1
    assert "panicked" not in proc.stderr
    assert "memory error" in proc.stderr or "range error" in proc.stderr


# ===========================================================================
# F11: SQL NULL and DECIMAL conversion
# ===========================================================================


@pytest.mark.tier1
def test_f11_tier1_sql_null_to_undefined_multi_and_single_col(run_kg, klong_interp):
    interp = klong_interp(strict=2)
    interp("d::.db(:{})")
    multi = interp('d("SELECT 1 AS a, NULL::BIGINT AS b UNION ALL SELECT 2, 3 ORDER BY 1")')
    assert len(multi) == 2
    assert list(multi[0]) == [1, KLONG_UNDEFINED]
    assert list(multi[1]) == [2, 3]

    single = interp('d("SELECT CASE WHEN i=1 THEN NULL ELSE i END FROM range(3) t(i) ORDER BY i")')
    assert list(single) == [0, KLONG_UNDEFINED, 2]

    got = _kg_eval_json(
        run_kg,
        'd::.db(:{});'
        '[;(d("SELECT 1 AS a, NULL::BIGINT AS b UNION ALL SELECT 2, 3 ORDER BY 1"));'
        '(d("SELECT CASE WHEN i=1 THEN NULL ELSE i END FROM range(3) t(i) ORDER BY i"))]',
    )
    assert got == [[[1, None], [2, 3]], [0, None, 2]]


@pytest.mark.tier1
def test_f11_tier1_decimal_scale_zero_exact_integers(run_kg, klong_interp):
    cases = [
        ("DECIMAL(2,0)", -99),
        ("DECIMAL(4,0)", -9999),
        ("DECIMAL(9,0)", 999999999),
        ("DECIMAL(18,0)", 9007199254740993),
        ("DECIMAL(38,0)", 12345678901234567890123456789012345678),
    ]
    interp = klong_interp(strict=2)
    interp("d::.db(:{})")
    queries = ";".join(f'$d("SELECT CAST(\'{val}\' AS {typ})")' for typ, val in cases)
    got = _kg_eval_json(run_kg, f"d::.db(:{{}}); [;{queries}]")
    assert got == [str(val) for _, val in cases]
    for typ, val in cases:
        py_got = interp(f'd("SELECT CAST(\'{val}\' AS {typ})")')
        assert isinstance(py_got, int) and py_got == val


@pytest.mark.tier1
def test_f11_tier1_decimal_positive_scale_to_float(run_kg, klong_interp):
    interp = klong_interp(strict=2)
    interp("d::.db(:{})")
    cases = [
        ("DECIMAL(4,1)", "12.5", 12.5),
        ("DECIMAL(10,2)", "-1234.56", -1234.56),
        ("DECIMAL(18,4)", "99.0001", 99.0001),
        ("DECIMAL(38,6)", "123456.789012", 123456.789012),
    ]
    for typ, lit, expected in cases:
        got = interp(f'd("SELECT CAST(\'{lit}\' AS {typ})")')
        assert isinstance(got, float)
        assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)

    kg_got = _kg_eval_json(
        run_kg,
        'd::.db(:{}); d("SELECT CAST(\'12.5\' AS DECIMAL(4,1)), CAST(\'-1234.56\' AS DECIMAL(10,2))")',
    )
    assert kg_got == [12.5, -1234.56]


@pytest.mark.tier1
def test_f11_tier1_decimal_zero_and_negative_values(run_kg, klong_interp):
    interp = klong_interp(strict=2)
    interp("d::.db(:{})")
    z0 = interp('d("SELECT CAST(\'0\' AS DECIMAL(10,0))")')
    n1 = interp('d("SELECT CAST(\'-1\' AS DECIMAL(10,0))")')
    z2 = interp('d("SELECT CAST(\'0.00\' AS DECIMAL(10,2))")')
    n2 = interp('d("SELECT CAST(\'-0.05\' AS DECIMAL(10,2))")')
    assert type(z0) is int and z0 == 0
    assert type(n1) is int and n1 == -1
    assert type(z2) is float and z2 == 0.0
    assert type(n2) is float and n2 == pytest.approx(-0.05)

    kg_got = _kg_eval_json(
        run_kg,
        'd::.db(:{});'
        'a::d("SELECT CAST(\'0\' AS DECIMAL(10,0))");'
        'b::d("SELECT CAST(\'-0.05\' AS DECIMAL(10,2))");'
        '[;$a;a;b]',
    )
    assert kg_got == ["0", 0, -0.05]


@pytest.mark.tier1
def test_f11_tier1_kg_vs_klong_interpreter_sql_parity(run_kg, klong_interp):
    sql = (
        "SELECT i::BIGINT AS id, "
        "CASE WHEN i=1 THEN NULL ELSE CAST('9007199254740993' AS DECIMAL(18,0))+i END AS exact_dec, "
        "CASE WHEN i=2 THEN NULL ELSE CAST('12.34' AS DECIMAL(10,2)) END AS frac_dec, "
        "CASE WHEN i=0 THEN NULL ELSE 'row-' || i::VARCHAR END AS label "
        "FROM range(4) t(i) ORDER BY i"
    )
    kg_json = _kg_eval_json(run_kg, f'd::.db(:{{}}); d("{sql}")')

    interp = klong_interp(strict=2)
    interp("d::.db(:{})")
    py_json = json.loads(interp(f'.json(d("{sql}"))'))
    assert kg_json == py_json
    assert kg_json == [
        [0, 9007199254740993, 12.34, None],
        [1, None, 12.34, "row-1"],
        [2, 9007199254740995, None, "row-2"],
        [3, 9007199254740996, 12.34, "row-3"],
    ]


@pytest.mark.tier2
def test_f11_tier2_single_col_numeric_fast_path_null_across_vector_boundaries(run_kg, klong_interp):
    interp = klong_interp(strict=2)
    interp("d::.db(:{})")
    indices = [0, 2046, 2047, 2048, 2049, 4095, 4096, 4097, 4104]
    for col_type, cast_expr, conv in (
        ("BIGINT", "i::BIGINT", int),
        ("DOUBLE", "(i::DOUBLE)+0.5", float),
    ):
        base_expected = [conv(i) if col_type == "BIGINT" else i + 0.5 for i in range(4105)]
        for null_idx in (None, 2047, 2048, 4096, 4104):
            if null_idx is None:
                sql = f"SELECT {cast_expr} FROM range(4105) t(i) ORDER BY i"
            else:
                sql = (
                    f"SELECT CASE WHEN i = {null_idx} THEN NULL ELSE {cast_expr} END "
                    "FROM range(4105) t(i) ORDER BY i"
                )
            got = list(interp(f'd("{sql}")'))
            assert len(got) == 4105, (col_type, null_idx)
            expected = list(base_expected)
            if null_idx is not None:
                expected[null_idx] = KLONG_UNDEFINED
                assert got[null_idx] is KLONG_UNDEFINED, (col_type, null_idx)
            assert got == expected, (col_type, null_idx)

            kg_len, kg_slice = _kg_eval_json(
                run_kg,
                f'd::.db(:{{}}); r::d("{sql}"); [;(#r);(r@[0 2046 2047 2048 2049 4095 4096 4097 4104])]',
            )
            assert kg_len == 4105, (col_type, null_idx)
            expected_slice = [None if idx == null_idx else base_expected[idx] for idx in indices]
            assert kg_slice == expected_slice, (col_type, null_idx, kg_slice)


@pytest.mark.tier2
def test_f11_tier2_decimal_38_0_extremes_and_profile_contract(run_kg, klong_interp):
    caps = _kg_capabilities(run_kg)
    has_bigint = "bigint" in caps.get("features", [])
    interp = klong_interp(strict=2)
    interp("d::.db(:{})")
    lo = -(10**38 - 1)
    hi = 10**38 - 1
    for extreme in (lo, hi):
        proc = run_kg(
            ["--strict", "2", "-e", f'd::.db(:{{}}); r::.try({{d("SELECT CAST(\'{extreme}\' AS DECIMAL(38,0))")}}; []); [;(r@0);$(r@1)]'],
            check=True,
        )
        out = proc.stdout.strip()
        if has_bigint:
            assert out == f'[1 "{extreme}"]'
            assert interp(f'd("SELECT CAST(\'{extreme}\' AS DECIMAL(38,0))")') == extreme
        else:
            assert out.startswith("[0 ")
            with pytest.raises(KlongRangeError):
                interp(f'd("SELECT CAST(\'{extreme}\' AS DECIMAL(38,0))")')


@pytest.mark.tier2
def test_f11_tier2_decimal_10_2_mixed_with_nulls(run_kg, klong_interp):
    sql = (
        "SELECT CASE WHEN i IN (0, 2047, 2048) THEN NULL "
        "ELSE CAST(((i-2)::VARCHAR || '.25') AS DECIMAL(10,2)) END "
        "FROM range(2051) t(i) ORDER BY i"
    )
    interp = klong_interp(strict=2)
    interp("d::.db(:{})")
    got = list(interp(f'd("{sql}")'))
    assert len(got) == 2051
    assert got[0] is KLONG_UNDEFINED
    assert got[1] == pytest.approx(-1.25)
    assert got[2] == pytest.approx(0.25)
    assert got[2047] is KLONG_UNDEFINED
    assert got[2048] is KLONG_UNDEFINED
    assert got[2049] == pytest.approx(2047.25)

    kg_sample = _kg_eval_json(run_kg, f'd::.db(:{{}}); r::d("{sql}"); r@[0 1 2047 2048 2049]')
    assert kg_sample == [None, -1.25, None, None, 2047.25]


@pytest.mark.tier2
def test_f11_tier2_all_null_column(run_kg, klong_interp):
    interp = klong_interp(strict=2)
    interp("d::.db(:{})")
    assert interp('d("SELECT NULL::BIGINT")') is KLONG_UNDEFINED
    assert list(interp('d("SELECT NULL::BIGINT FROM range(5)")')) == [KLONG_UNDEFINED] * 5
    assert list(interp('d("SELECT NULL::DECIMAL(10,2) FROM range(3)")')) == [KLONG_UNDEFINED] * 3

    kg_got = _kg_eval_json(
        run_kg,
        'd::.db(:{}); [;(d("SELECT NULL::BIGINT"));(d("SELECT NULL::BIGINT FROM range(3)"));(d("SELECT NULL::DECIMAL(10,2) FROM range(2)"))]',
    )
    assert kg_got == [None, [None, None, None], [None, None]]


@pytest.mark.tier2
def test_f11_tier2_unsupported_sql_and_temporal_without_cast_raise_type(run_kg, klong_interp):
    interp = klong_interp(strict=2)
    interp("d::.db(:{})")
    for sql in (
        "SELECT DATE '2024-03-09'",
        "SELECT TIMESTAMP '2024-03-09 01:02:03'",
        "SELECT [1, 2]",
    ):
        with pytest.raises(KlongTypeError):
            interp(f'd("{sql}")')
        got = _kg_eval_json(run_kg, f'd::.db(:{{}}); r::.try({{d("{sql}")}}; []); [;(r@0);((r@1)@"kind")]')
        assert got == [0, "type"]

    assert interp("d(\"SELECT CAST(DATE '2024-03-09' AS VARCHAR)\")") == "2024-03-09"
    assert interp("d(\"SELECT epoch_ns(make_timestamp_ns(946684800000000007))\")") == 946684800000000007


# ===========================================================================
# F12: Parquet alias column alignment
# ===========================================================================


@pytest.mark.tier1
def test_f12_tier1_parquet_table_and_alias_shared_lazy_reads(run_kg, klong_interp, tmp_path):
    pq = tmp_path / "trades.parquet"
    _write_parquet(
        pq,
        "COPY (SELECT * FROM (VALUES ('IBM', 100.0::DOUBLE, 2::BIGINT), ('AMD', 80.5, 4), ('NVDA', 120.25, 7)) t(sym, px, qty)) TO ? (FORMAT PARQUET)",
    )
    px, qty, alias_px = _kg_eval_json(
        run_kg,
        f't::.table("{pq.as_posix()}"); alias::t; [;(t@"px");(alias@"qty");(alias@"px")]',
    )
    assert px == [100.0, 80.5, 120.25]
    assert qty == [2, 4, 7]
    assert alias_px == px

    interp = klong_interp(strict=2)
    interp["p"] = str(pq)
    interp("t::.table(p); alias::t")
    assert list(interp('alias@"sym"')) == ["IBM", "AMD", "NVDA"]
    assert list(interp('t@"sym"')) == ["IBM", "AMD", "NVDA"]


@pytest.mark.tier1
def test_f12_tier1_metadata_only_row_count_and_schema(run_kg, klong_interp, tmp_path):
    pq = tmp_path / "lazy_meta.parquet"
    _write_parquet(
        pq,
        "COPY (SELECT i AS id, [i, i+1] AS unsupported_nested FROM range(4) t(i)) TO ? (FORMAT PARQUET)",
    )
    n_t, n_a, s_t, s_a = _kg_eval_json(
        run_kg,
        f't::.table("{pq.as_posix()}"); alias::t; [;(#t);(#alias);(.schema(t));(.schema(alias))]',
    )
    assert n_t == 4 and n_a == 4
    assert s_t == ["id", "unsupported_nested"]
    assert s_a == s_t

    interp = klong_interp(strict=2)
    interp["p"] = str(pq)
    t = interp("t::.table(p)")
    assert len(t) == 4
    assert t.columns == ["id", "unsupported_nested"]


@pytest.mark.tier1
def test_f12_tier1_projected_and_reordered_columns(run_kg, tmp_path):
    pq = tmp_path / "proj.parquet"
    _write_parquet(
        pq,
        "COPY (SELECT 1::BIGINT AS c1, 'alpha' AS c2, 3.5::DOUBLE AS c3 UNION ALL SELECT 2, 'beta', 4.5) TO ? (FORMAT PARQUET)",
    )
    p1, p2, absent = _kg_eval_json(
        run_kg,
        f't::.table("{pq.as_posix()}"); alias::t; [;(t@["c3" "c1"]);(alias@["c2" "c1" "c3"]);(alias@"absent")]',
    )
    assert p1 == [[3.5, 4.5], [1, 2]]
    assert p2 == [["alpha", "beta"], [1, 2], [3.5, 4.5]]
    assert absent is None


@pytest.mark.tier1
def test_f12_tier1_alias_vs_source_identical_alignment_multigroup(run_kg, tmp_path):
    pq = tmp_path / "aligned.parquet"
    _write_parquet(
        pq,
        "COPY (SELECT i AS seq, CASE WHEN i%3=0 THEN NULL ELSE 'S' || (i%5)::VARCHAR END AS sym, "
        "(i * 1.25)::DOUBLE AS px FROM range(2500) t(i)) TO ? (FORMAT PARQUET, ROW_GROUP_SIZE 1024)",
    )
    got = _kg_eval_json(
        run_kg,
        f't::.table("{pq.as_posix()}"); alias::t;'
        'a::alias@["px" "sym" "seq"]; b::t@["px" "sym" "seq"];'
        '[;(#t);(a~b);((alias@"seq")~t@"seq");((alias@"sym")~t@"sym");((alias@"px")~t@"px")]',
    )
    assert got == [2500, 1, 1, 1, 1]


@pytest.mark.tier1
def test_f12_tier1_sql_query_over_aliased_parquet_table(run_kg, tmp_path):
    pq = tmp_path / "sql_alias.parquet"
    _write_parquet(
        pq,
        "COPY (SELECT * FROM (VALUES ('IBM', 100::BIGINT, 2::BIGINT), ('AMD', 80, 4), ('IBM', 110, 3)) t(sym, px, qty)) TO ? (FORMAT PARQUET)",
    )
    got = _kg_eval_json(
        run_kg,
        f't::.table("{pq.as_posix()}"); alias::t;'
        'sql::.db(:{;"tape";alias});'
        'sql("SELECT sym, sum(qty), sum(px*qty) FROM tape GROUP BY sym ORDER BY sym")',
    )
    assert got == [["AMD", 4, 320], ["IBM", 5, 530]]


@pytest.mark.tier2
def test_f12_tier2_read_only_enforcement_on_both_t_and_alias(run_kg, klong_interp, tmp_path):
    pq = tmp_path / "ro.parquet"
    _write_parquet(pq, "COPY (SELECT 1::BIGINT AS k, 10::BIGINT AS v) TO ? (FORMAT PARQUET)")

    results = _kg_eval_json(
        run_kg,
        f't::.table("{pq.as_posix()}"); alias::t;'
        'ops::[;'
        '.try({.insert(t;[2 20])}; []);'
        '.try({.insert(alias;[2 20])}; []);'
        '.try({.index(t;,"k")}; []);'
        '.try({.index(alias;,"k")}; []);'
        '.try({.rindex(t)}; []);'
        '.try({.rindex(alias)}; []);'
        '.try({t,["v" ,99]}; []);'
        '.try({alias,["v" ,99]}; [])];'
        '{[;(x@0);((x@1)@"kind");((x@1)@"message")]}\'ops',
    )
    assert len(results) == 8
    for ok, kind, msg in results:
        assert ok == 0
        assert kind == "type"
        assert "read-only" in msg

    interp = klong_interp(strict=2)
    interp["p"] = str(pq)
    tbl = interp("t::.table(p); alias::t; alias")
    with pytest.raises(native().NativeError, match="read-only"):
        tbl["v"] = [99]


@pytest.mark.tier2
def test_f12_tier2_stale_file_version_detection_on_external_replacement(run_kg, tmp_path):
    pq = tmp_path / "stale.parquet"
    _write_parquet(pq, "COPY (SELECT 1::BIGINT AS a, 10::BIGINT AS b) TO ? (FORMAT PARQUET)")

    r1, r2, fresh = _kg_eval_json(
        run_kg,
        f't::.table("{pq.as_posix()}"); alias::t;'
        f'.df("{pq.as_posix()}");'
        f'd::.db(:{{}}); d("COPY (SELECT 2::BIGINT AS a, 20::BIGINT AS b, 30::BIGINT AS c) TO \'{pq.as_posix()}\' (FORMAT PARQUET)");'
        'r1::.try({alias@"b"}; []);'
        'r2::.try({t@"a"}; []);'
        'fresh::.table("' + pq.as_posix() + '")@"b";'
        '[;[;(r1@0);((r1@1)@"kind");((r1@1)@"message")];[;(r2@0);((r2@1)@"kind");((r2@1)@"message")];fresh]',
    )
    for r in (r1, r2):
        assert r[0] == 0
        assert r[1] == "system"
        assert "Parquet file changed; reopen the table" in r[2]
    assert fresh == [20]


@pytest.mark.tier2
def test_f12_tier2_cached_column_snapshot_vs_uncached_column_rejection(run_kg, tmp_path):
    pq = tmp_path / "snapshot.parquet"
    _write_parquet(pq, "COPY (SELECT 1::BIGINT AS held, 77::BIGINT AS cold) TO ? (FORMAT PARQUET)")

    h0, h1, c1, c2 = _kg_eval_json(
        run_kg,
        f't::.table("{pq.as_posix()}"); alias::t;'
        'h0::t@"held";'
        f'.df("{pq.as_posix()}");'
        f'd::.db(:{{}}); d("COPY (SELECT \'changed\' AS held, 99::BIGINT AS cold) TO \'{pq.as_posix()}\' (FORMAT PARQUET)");'
        'h1::alias@"held";'
        'c1::.try({alias@"cold"}; []);'
        'c2::.try({t@"cold"}; []);'
        '[;h0;h1;[;(c1@0);((c1@1)@"kind");((c1@1)@"message")];[;(c2@0);((c2@1)@"kind");((c2@1)@"message")]]',
    )
    assert h0 == [1]
    assert h1 == [1]
    for c in (c1, c2):
        assert c[0] == 0
        assert c[1] == "system"
        assert "Parquet file changed; reopen the table" in c[2]


@pytest.mark.tier2
def test_f12_tier2_unsupported_parquet_column_isolated_to_access(run_kg, tmp_path):
    pq = tmp_path / "mixed_cols.parquet"
    _write_parquet(
        pq,
        "COPY (SELECT * FROM (VALUES (1::BIGINT, [10, 20], 1.5::DOUBLE), (2, [30], 2.5)) t(id, nested, px)) TO ? (FORMAT PARQUET)",
    )
    bad1, bad2, ok_cols, sql_bad = _kg_eval_json(
        run_kg,
        f't::.table("{pq.as_posix()}"); alias::t;'
        'bad1::.try({t@"nested"}; []);'
        'bad2::.try({alias@"nested"}; []);'
        'okCols::alias@["id" "px"];'
        'sqlBad::.try({s::.db(:{;"bad";alias})}; []);'
        '[;[;(bad1@0);((bad1@1)@"kind")];[;(bad2@0);((bad2@1)@"kind")];okCols;[;(sqlBad@0);((sqlBad@1)@"kind")]]',
    )
    assert bad1 == [0, "type"]
    assert bad2 == [0, "type"]
    assert ok_cols == [[1, 2], [1.5, 2.5]]
    assert sql_bad == [0, "type"]


@pytest.mark.tier2
def test_f12_tier2_empty_zero_row_and_single_row_projection(run_kg, klong_interp, tmp_path):
    empty_pq = tmp_path / "empty.parquet"
    one_pq = tmp_path / "one.parquet"
    _write_parquet(empty_pq, "COPY (SELECT 42::BIGINT AS id WHERE false) TO ? (FORMAT PARQUET)")
    _write_parquet(one_pq, "COPY (SELECT 7::BIGINT AS id, NULL::DOUBLE AS missing) TO ? (FORMAT PARQUET)")

    n_e, s_e, e_id, ea_id, n_o, o_id, oa_id, oa_miss = _kg_eval_json(
        run_kg,
        f'e::.table("{empty_pq.as_posix()}"); ea::e;'
        f'o::.table("{one_pq.as_posix()}"); oa::o;'
        '[;(#e);(.schema(e));(e@"id");(ea@["id"]);(#o);(o@"id");(oa@["id"]);(oa@"missing")]',
    )
    assert n_e == 0
    assert s_e == ["id"]
    assert e_id == []
    assert ea_id == [[]]
    assert n_o == 1
    assert o_id == [7]
    assert oa_id == [[7]]
    assert oa_miss == [None]

    interp = klong_interp(strict=2)
    interp["pe"] = str(empty_pq)
    interp["po"] = str(one_pq)
    assert len(interp("e::.table(pe)")) == 0
    assert list(interp('e@"id"')) == []
    assert list(interp('o::.table(po); o@"missing"')) == [KLONG_UNDEFINED]
