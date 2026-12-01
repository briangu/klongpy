"""Independent storage readers, recovery after an interrupted writer, and a keyed replay model."""
from contextlib import closing
import gc
from importlib import import_module
from importlib.util import find_spec
import random
import weakref

import numpy as np
import pytest

from klongpy import KlongInterpreter
from klongpy.core import KLONG_UNDEFINED
from klongpy.native_ext import native
from .peer import connect, server
from .runtime import evaluate, load, required


driver = import_module("duckdb") if find_spec("duckdb") else None


@pytest.fixture
def storage_driver():
    if driver is None:
        required("The storage interoperability tests require the DuckDB Python client")
    return driver


def test_read_file_from_independent_engine(host, storage_driver, tmp_path):
    with closing(storage_driver.connect(str(tmp_path / "prices.db"))) as db:
        db.execute("CREATE TABLE ticks(id BIGINT, ts TIMESTAMP_NS, px BIGINT)")
        db.execute("INSERT INTO ticks VALUES (1, make_timestamp_ns(946684800000000001), NULL),"
                   "(2, make_timestamp_ns(946684800000000007), 9007199254740993)")
    prefix = 'd::.db("prices.db");'
    assert evaluate(host, prefix + 'd("SELECT epoch_ns(ts) FROM ticks ORDER BY id")', tmp_path) == (
        "[946684800000000001 946684800000000007]")
    assert evaluate(host, prefix + 'd("SELECT px FROM ticks WHERE px IS NOT NULL")', tmp_path) == "9007199254740993"


def test_independent_engine_read_after_commit(host, storage_driver, tmp_path):
    expr = ('d::.db("prices.db");d("CREATE TABLE ledger(id BIGINT PRIMARY KEY, px BIGINT)");'
            'd("BEGIN");d("INSERT INTO ledger VALUES (1, NULL), (2, 9007199254740993)");d("COMMIT");1')
    assert evaluate(host, expr, tmp_path) == "1"
    with closing(storage_driver.connect(str(tmp_path / "prices.db"), read_only=True)) as db:
        assert db.execute("SELECT * FROM ledger ORDER BY id").fetchall() == [(1, None), (2, 2**53 + 1)]


@pytest.mark.parametrize("writer,reader", [("kg", "kgpy"), ("kgpy", "kg")])
def test_schema_migration_survives_host_handoff(writer, reader, request, storage_driver, tmp_path):
    fixture = load("schema_history.kg")
    path = tmp_path / "trade ledger.duckdb"
    migrate = f'{fixture};migrateLedger("{path.name}")'
    append = f'{fixture};appendLedger("{path.name}")'
    assert evaluate(request.getfixturevalue(writer), migrate, tmp_path) == "1"
    assert evaluate(request.getfixturevalue(reader), append, tmp_path) == "[0 3]"

    with closing(storage_driver.connect(str(path), read_only=True)) as db:
        assert db.execute("SHOW TABLES").fetchall() == [("ledger",)]
        result = db.execute("SELECT * FROM ledger ORDER BY id")
        assert [column[0] for column in result.description] == ["id", "price", "venue"]
        assert result.fetchall() == [(1, 2**53 + 1, "XNAS"), (2, None, "XNAS"), (3, -7, "XNAS")]


def test_last_hosted_handle_releases_database(kg, tmp_path):
    interpreter = KlongInterpreter(backend="numpy")
    interpreter["path"] = str(tmp_path / "lifetime.db")
    interpreter('db::.db(path);db("CREATE TABLE answer AS SELECT 42 AS value");read::{db("SELECT value FROM answer")}')
    reader = interpreter["read"]
    owner = weakref.ref(interpreter)
    del interpreter
    gc.collect()
    assert reader() == 42

    del reader
    gc.collect()
    assert evaluate(kg, 'db::.db("lifetime.db");db("SELECT value FROM answer")', tmp_path) == "42"
    assert owner() is None


@pytest.mark.parametrize("kind", ["kg", "kgpy"])
def test_process_death_preserves_only_committed_data(kind, request, tmp_path, storage_driver):
    command = request.getfixturevalue(kind)
    with server(command, kind, tmp_path) as (port, process), connect(port) as peer:
        peer.request('d::.db("journal.db");d("CREATE TABLE journal(i BIGINT)");d("INSERT INTO journal VALUES (3)");1')
        peer.request('d("BEGIN");d("INSERT INTO journal VALUES (99)");1')
        assert peer.request('d("SELECT sum(i) FROM journal")') == 102
        # Stop our test child while its transaction is live. Verify durability using a fresh, independent reader.
        # Popen.kill is portable and sends no application-level shutdown signal on POSIX.
        process.kill()
        process.wait(timeout=5)
    with closing(storage_driver.connect(str(tmp_path / "journal.db"), read_only=True)) as db:
        assert db.execute("SELECT * FROM journal").fetchall() == [(3,)]


@pytest.mark.parametrize("kind", ["kg", "kgpy"])
def test_keyed_replay_against_python_model(kind, request, tmp_path):
    rng = random.Random(93871)
    model = {(0, 0): 7}
    with server(request.getfixturevalue(kind), kind, tmp_path) as (port, _), connect(port) as peer:
        peer.request('t::.table(:{;"acct";,0;"lot";,0;"qty";,7});.index(t;["acct" "lot"]);'
                     'd::.db(:{;"ledger";t});ingest::{.insert(t;x);1};1')
        for step in range(36):
            batch = [[rng.randrange(4), rng.randrange(3), rng.randrange(-150, 151)]
                     for _ in range(1 + step % 7)]
            if step % 3 == 0:
                batch.append([batch[0][0], batch[0][1], step])
            assert peer.call("ingest", np.array(batch, dtype=np.int64)) == 1
            for acct, lot, qty in batch:
                model[acct, lot] = qty
            expected = [[acct, lot, model[acct, lot]] for acct, lot in sorted(model)]
            result = peer.request('d("SELECT acct, lot, qty FROM ledger ORDER BY acct, lot")')
            if len(expected) == 1:  # One row is squeezed by the database interface.
                result = [result]
            np.testing.assert_array_equal(result, expected, err_msg=f"first inconsistent batch {step}")


def test_live_text_columns_across_scan_chunks(host, tmp_path):
    # More than two DuckDB vectors, with a null, short UTF-8 or externally stored
    # string on either side of each boundary. Read again after an unkeyed append.
    values = ["x"] * 4101
    values[3] = values[2048] = values[4099] = None
    values[2047] = "é" * 6
    values[2049] = values[4096] = 'a long "quoted" value'
    literals = [":undefined" if s is None else '"' + s.replace('"', '""') + '"' for s in values]
    source = ('col::[;' + ';'.join(literals) + ']\n'
              't::.table(:{;"text";col})\nd::.db(:{;"words";t})\n'
              'counts::{d("SELECT count(text), sum(length(text)) FROM words")}\n')
    (tmp_path / "words.kg").write_text(source, encoding="utf-8")
    count = sum(s is not None for s in values)
    chars = sum(len(s) for s in values if s is not None)
    expr = ('.l("words.kg");before::counts();.insert(t;,"additional long text");'
            '[;before;counts()]')
    assert evaluate(host, expr, tmp_path) == f"[[{count} {chars}] [{count + 1} {chars + 20}]]"


@pytest.mark.parametrize("kind", ["kg", "kgpy"])
def test_sql_result_text_preserves_embedded_nul_across_chunks(kind, request, tmp_path):
    with server(request.getfixturevalue(kind), kind, tmp_path) as (port, _), connect(port) as peer:
        peer.request('d::.db(:{});1')
        result = peer.request(
            'd("SELECT CASE i WHEN 2047 THEN NULL WHEN 2048 THEN \'a\' || chr(0) || \'é\' '
            'WHEN 4096 THEN \'long multibyte é\' || chr(0) || \'tail\' ELSE \'\' END '
            'FROM range(4098) AS t(i) ORDER BY i")'
        )
        expected = [""] * 4098
        expected[2047] = KLONG_UNDEFINED
        expected[2048] = "a\0é"
        expected[4096] = "long multibyte é\0tail"
        assert result.tolist() == expected


@pytest.mark.parametrize("kind", ["kg", "kgpy"])
def test_sql_result_integers_and_scale_zero_decimals_are_exact(kind, request, tmp_path):
    with server(request.getfixturevalue(kind), kind, tmp_path) as (port, _), connect(port) as peer:
        peer.request('d::.db(:{});1')
        for type_name, number in (
            ("TINYINT", -128),
            ("SMALLINT", -32768),
            ("INTEGER", -(2**31)),
            ("BIGINT", -(2**63)),
            ("UTINYINT", 2**8 - 1),
            ("USMALLINT", 2**16 - 1),
            ("UINTEGER", 2**32 - 1),
            ("UBIGINT", 2**64 - 1),
            ("HUGEINT", -(2**127)),
            ("UHUGEINT", 2**128 - 1),
            ("DECIMAL(4,0)", -9999),
            ("DECIMAL(9,0)", 999999999),
            ("DECIMAL(18,0)", 9007199254740993),
            ("DECIMAL(38,0)", -(10**38 - 1)),
        ):
            assert peer.request(f'$d("SELECT CAST(\'{number}\' AS {type_name})")') == str(number)


def test_read_only_parquet_table(host, tmp_path):
    assert evaluate(host, load("parquet_table.kg") + ";1", tmp_path) == "1"


@pytest.mark.parametrize("kind", ["kg", "kgpy"])
def test_parquet_table_over_ipc_loads_unread_columns(kind, request, tmp_path):
    with server(request.getfixturevalue(kind), kind, tmp_path) as (port, _), connect(port) as peer:
        peer.request("""d::.db(:{});d("COPY (SELECT 12 AS px, 3 AS qty) TO 'trade.parquet' (FORMAT PARQUET)");1""")
        tape = peer.request('.table("trade.parquet")')
        names, columns, key_count, _ = tape.__klong_ipc_columns__()
        assert [str(name) for name in names] == ["px", "qty"]
        assert key_count == 0
        np.testing.assert_array_equal(columns[0], [12])
        np.testing.assert_array_equal(columns[1], [3])


def test_parquet_literal_names_and_row_groups(host, storage_driver, tmp_path):
    path = tmp_path / "desk's tape[1].parquet"
    other = tmp_path / "desk's tape1.parquet"
    with closing(storage_driver.connect()) as db:
        db.execute("""COPY (SELECT i AS "bid""px", CASE WHEN i=2048 THEN NULL ELSE i END AS qty
                            FROM range(5000) t(i)) TO ? (FORMAT PARQUET, ROW_GROUP_SIZE 2048)""", [str(path)])
        db.execute("COPY (SELECT -1 AS qty) TO ? (FORMAT PARQUET)", [str(other)])
    query = f't::.table("{path.name}");.json([;#t;(t@"bid""px")@[0 2048 -1];(t@"qty")@[2047 2048 2049]])'
    assert evaluate(host, query, tmp_path) == '"[5000,[0,2048,4999],[2047,null,2049]]"'


def test_parquet_python_handle_is_read_only(storage_driver, tmp_path):
    path = tmp_path / "stocks.parquet"
    with closing(storage_driver.connect()) as db:
        db.execute("COPY (SELECT i AS px FROM range(3) t(i)) TO ? (FORMAT PARQUET)", [str(path)])
    engine = KlongInterpreter()
    engine["path"] = str(path)
    table = engine(".table(path)")
    assert len(table) == 3
    assert table.columns == ["px"]
    np.testing.assert_array_equal(table["px"], [0, 1, 2])
    with pytest.raises(native().NativeError, match="read-only"):
        table["px"] = [7, 8, 9]


def test_sql_decimal_and_null_across_chunks(host, tmp_path):
    expr = (
        'd::.db(:{});'
        'dec::d("SELECT CASE WHEN i IN (0,2048,4096) THEN NULL WHEN i=2047 THEN -0.05::DECIMAL(10,2) ELSE 12.34::DECIMAL(10,2) END FROM range(4098) t(i) ORDER BY i");'
        'big::d("SELECT CASE WHEN i=2048 THEN NULL ELSE 99999999999999999999999999999999999999::DECIMAL(38,0) END FROM range(2050) t(i) ORDER BY i");'
        'flag::d("SELECT CASE WHEN i<2048 THEN NULL ELSE (i%2=0)::BOOLEAN END FROM range(2050) t(i) ORDER BY i");'
        '.json([;dec@[0 2047 2048 4096 4097];$(big@0);big@2048;$(big@2049);flag@[0 2047 2048 2049]])'
    )
    assert evaluate(host, expr, tmp_path) == (
        '"[[null,-0.05,null,null,12.34],'
        '""99999999999999999999999999999999999999"",null,'
        '""99999999999999999999999999999999999999"",[null,null,1,0]]"'
    )


def test_parquet_alias_alignment_and_stale_python_handle(storage_driver, tmp_path):
    path = tmp_path / "aligned.parquet"
    with closing(storage_driver.connect()) as db:
        db.execute(
            """COPY (
                SELECT i::BIGINT AS c1,
                       (CASE WHEN i=2048 THEN NULL ELSE (i*0.5)::DECIMAL(10,2) END) AS c2
                FROM range(2050) t(i)
            ) TO ? (FORMAT PARQUET, ROW_GROUP_SIZE 2048)""",
            [str(path)],
        )

    engine = KlongInterpreter()
    engine["path"] = str(path)
    table = engine("t::.table(path);alias::t;t")
    assert table.columns == ["c1", "c2"]

    reordered = engine('alias@["c2" "c1"]')
    assert len(reordered) == 2
    assert reordered[0][2048] is KLONG_UNDEFINED
    assert reordered[0][2047] == pytest.approx(1023.5)
    assert int(reordered[1][2048]) == 2048
    assert engine(".schema(t)").tolist() == ["c1", "c2"]

    # Read-only enforcement via Python handle and Klong alias.
    with pytest.raises(native().NativeError, match="read-only"):
        table["c1"] = [0] * 2050
    for ro_expr in ('.insert(alias;[1 1.0])', '.index(alias;,"c1")'):
        with pytest.raises(Exception):
            engine(ro_expr)

    # Create a second handle with only c1 cached and c2 cold, then overwrite and delete file.
    cold_handle = engine("h::.table(path);h")
    np.testing.assert_array_equal(cold_handle["c1"][[0, 2048]], [0, 2048])

    path.unlink()
    with closing(storage_driver.connect()) as db:
        db.execute("COPY (SELECT 99::BIGINT AS c1, 1.5::DOUBLE AS c2) TO ? (FORMAT PARQUET)", [str(path)])

    # Cached column keeps snapshot; uncached cold column detects stale FileVersion.
    assert int(cold_handle["c1"][2048]) == 2048
    with pytest.raises(native().NativeError, match="Parquet file changed"):
        _ = cold_handle["c2"]

    path.unlink()
    assert int(cold_handle["c1"][0]) == 0
    with pytest.raises(native().NativeError):
        _ = cold_handle["c2"]
