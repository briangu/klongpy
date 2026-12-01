#![cfg(feature = "duckdb")]
//! Hardening tests for SQL `NULL`/DECIMAL conversion and Parquet alias column alignment.
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use klong_core::{Config, Error, Kind, Value};
use klong_host::{Console, HostPlatform};
use klong_rt::Runtime;

static DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

fn test_dir(name: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let id = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = base.join(format!("db_hardening_{name}_{id}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn new_rt() -> Runtime<HostPlatform> {
    Runtime::new(HostPlatform::new(Console::Buffer(Vec::new())), Config::default(), None)
}

fn eval_ok(rt: &mut Runtime<HostPlatform>, src: &str) -> Value {
    rt.run(src, "<test>")
        .unwrap_or_else(|e| panic!("eval failed for {src}: {:?}", e))
        .expect("expected value")
}

fn eval_err(rt: &mut Runtime<HostPlatform>, src: &str) -> Error {
    match rt.run(src, "<test>") {
        Err(e) => e,
        Ok(_) => panic!("expected error for {src}"),
    }
}

fn str_of(v: &Value) -> Option<&str> {
    match v {
        Value::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

#[test]
fn decimal_scale_zero_and_fractional_across_chunks() {
    let mut rt = new_rt();
    eval_ok(&mut rt, "d::.db(:{})");

    // In-width scale=0 extremes succeed with and without bigint.
    for (sql, expected) in [
        ("SELECT (-9999)::DECIMAL(4,0)", "-9999"),
        ("SELECT 0::DECIMAL(4,0)", "0"),
        ("SELECT 999999999::DECIMAL(9,0)", "999999999"),
        ("SELECT (-999999999)::DECIMAL(9,0)", "-999999999"),
    ] {
        let got = eval_ok(&mut rt, &format!("$d(\"{sql}\")"));
        assert_eq!(str_of(&got), Some(expected), "{sql}");
    }

    // 64-bit DECIMAL(18,0) extremes (> i32::MAX): exact with 64-bit Int or bigint, Kind::Range under int32 without bigint.
    let d18_pos = "SELECT 9007199254740993::DECIMAL(18,0)";
    let d18_neg = "SELECT (-9007199254740993)::DECIMAL(18,0)";
    #[cfg(any(not(feature = "int32"), feature = "bigint"))]
    {
        assert_eq!(
            str_of(&eval_ok(&mut rt, &format!("$d(\"{d18_pos}\")"))),
            Some("9007199254740993")
        );
        assert_eq!(
            str_of(&eval_ok(&mut rt, &format!("$d(\"{d18_neg}\")"))),
            Some("-9007199254740993")
        );
    }
    #[cfg(all(feature = "int32", not(feature = "bigint")))]
    {
        for sql in [d18_pos, d18_neg] {
            let err = eval_err(&mut rt, &format!("d(\"{sql}\")"));
            assert_eq!(err.kind, Kind::Range, "{sql}: {:?}", err);
            assert!(err.message.contains("exceeds the build width"));
        }
    }

    // 128-bit DECIMAL(38,0) extremes: exact under bigint, Kind::Range without bigint.
    let big_pos = "SELECT 99999999999999999999999999999999999999::DECIMAL(38,0)";
    let big_neg = "SELECT (-99999999999999999999999999999999999999)::DECIMAL(38,0)";
    #[cfg(feature = "bigint")]
    {
        assert_eq!(
            str_of(&eval_ok(&mut rt, &format!("$d(\"{big_pos}\")"))),
            Some("99999999999999999999999999999999999999")
        );
        assert_eq!(
            str_of(&eval_ok(&mut rt, &format!("$d(\"{big_neg}\")"))),
            Some("-99999999999999999999999999999999999999")
        );
    }
    #[cfg(not(feature = "bigint"))]
    {
        for sql in [big_pos, big_neg] {
            let err = eval_err(&mut rt, &format!("d(\"{sql}\")"));
            assert_eq!(err.kind, Kind::Range, "{sql}: {:?}", err);
            assert!(err.message.contains("exceeds the build width"));
        }
    }

    // Fractional decimals: DECIMAL(10,2), DECIMAL(18,4), DECIMAL(38,18), DECIMAL(38,30) (scale > 22) + NULL across 2048-row boundaries.
    let v = eval_ok(
        &mut rt,
        "d(\"SELECT CASE WHEN i IN (0, 2048, 4096) THEN NULL WHEN i=2047 THEN -0.05::DECIMAL(10,2) WHEN i=2049 THEN 0.00::DECIMAL(10,2) ELSE 12.34::DECIMAL(10,2) END FROM range(4098) t(i) ORDER BY i\")",
    );
    assert_eq!(v.len(), Some(4098));
    assert!(matches!(v.item(0), Value::Undefined));
    assert!((v.item(2047).as_flt().unwrap() - (-0.05)).abs() < 1e-12);
    assert!(matches!(v.item(2048), Value::Undefined));
    assert_eq!(v.item(2049).as_flt().unwrap(), 0.0);
    assert!((v.item(4095).as_flt().unwrap() - 12.34).abs() < 1e-12);
    assert!(matches!(v.item(4096), Value::Undefined));
    assert!((v.item(4097).as_flt().unwrap() - 12.34).abs() < 1e-12);

    let d18 = eval_ok(
        &mut rt,
        "d(\"SELECT CASE WHEN i=2048 THEN NULL ELSE -123.4567::DECIMAL(18,4) END FROM range(2050) t(i) ORDER BY i\")",
    );
    assert!((d18.item(0).as_flt().unwrap() - (-123.4567)).abs() < 1e-12);
    assert!(matches!(d18.item(2048), Value::Undefined));
    assert!((d18.item(2049).as_flt().unwrap() - (-123.4567)).abs() < 1e-12);

    let d38_18 = eval_ok(&mut rt, "d(\"SELECT 12345.678901234567890123::DECIMAL(38,18)\")");
    assert!((d38_18.as_flt().unwrap() - 12345.678901234568).abs() < 1e-9);

    let d38_30 = eval_ok(&mut rt, "d(\"SELECT 1.25::DECIMAL(38,30)\")");
    assert_eq!(d38_30.as_flt().unwrap(), 1.25);
}

#[test]
fn sql_null_across_chunk_boundaries_and_live_scan_widening() {
    let mut rt = new_rt();
    eval_ok(&mut rt, "d::.db(:{})");

    // Chunk 0 non-null -> Chunk 1 NULL at 2048, 2049, 4096 across types.
    for expr in [
        "SELECT CASE WHEN i IN (2048, 2049, 4096) THEN NULL ELSE i::BIGINT END FROM range(4098) t(i) ORDER BY i",
        "SELECT CASE WHEN i IN (2048, 2049, 4096) THEN NULL ELSE (i*0.5)::DOUBLE END FROM range(4098) t(i) ORDER BY i",
        "SELECT CASE WHEN i IN (2048, 2049, 4096) THEN NULL ELSE (i%2=0)::BOOLEAN END FROM range(4098) t(i) ORDER BY i",
        "SELECT CASE WHEN i IN (2048, 2049, 4096) THEN NULL ELSE i::INTEGER END FROM range(4098) t(i) ORDER BY i",
        "SELECT CASE WHEN i IN (2048, 2049, 4096) THEN NULL ELSE (i*0.25)::FLOAT END FROM range(4098) t(i) ORDER BY i",
        "SELECT CASE WHEN i IN (2048, 2049, 4096) THEN NULL ELSE ('r'||i::VARCHAR) END FROM range(4098) t(i) ORDER BY i",
        "SELECT CASE WHEN i IN (2048, 2049, 4096) THEN NULL ELSE (i::DECIMAL(10,2)) END FROM range(4098) t(i) ORDER BY i",
    ] {
        let v = eval_ok(&mut rt, &format!("d(\"{expr}\")"));
        assert_eq!(v.len(), Some(4098), "{expr}");
        assert!(!matches!(v.item(2047), Value::Undefined), "{expr}");
        assert!(matches!(v.item(2048), Value::Undefined), "{expr}");
        assert!(matches!(v.item(2049), Value::Undefined), "{expr}");
        assert!(matches!(v.item(4096), Value::Undefined), "{expr}");
        assert!(!matches!(v.item(4097), Value::Undefined), "{expr}");
    }

    // Chunk 0 all NULL -> Chunk 1 non-null at 2048.
    for expr in [
        "SELECT CASE WHEN i < 2048 THEN NULL ELSE 7::BIGINT END FROM range(2050) t(i) ORDER BY i",
        "SELECT CASE WHEN i < 2048 THEN NULL ELSE 1.5::DOUBLE END FROM range(2050) t(i) ORDER BY i",
        "SELECT CASE WHEN i < 2048 THEN NULL ELSE true::BOOLEAN END FROM range(2050) t(i) ORDER BY i",
        "SELECT CASE WHEN i < 2048 THEN NULL ELSE 'ok'::VARCHAR END FROM range(2050) t(i) ORDER BY i",
        "SELECT CASE WHEN i < 2048 THEN NULL ELSE 2.50::DECIMAL(10,2) END FROM range(2050) t(i) ORDER BY i",
    ] {
        let v = eval_ok(&mut rt, &format!("d(\"{expr}\")"));
        assert_eq!(v.len(), Some(2050), "{expr}");
        assert!(matches!(v.item(0), Value::Undefined), "{expr}");
        assert!(matches!(v.item(2047), Value::Undefined), "{expr}");
        assert!(!matches!(v.item(2048), Value::Undefined), "{expr}");
    }

    // Live table scan.rs: chunk 0 all :undefined -> chunk 1 non-null Int, Flt, Str (short + >12 B + embedded NUL).
    eval_ok(
        &mut rt,
        "nul::\"a\",(:#0),\"b\";\
         tlive::.table(:{;\"id\";!2051;\
           \"ii\";(2048#,:undefined),[;10;20;30];\
           \"ff\";(2048#,:undefined),[;1.5;2.5;3.5];\
           \"ss\";(2048#,:undefined),[;\"hi\";\"longer than twelve bytes\";nul]});\
         ld::.db(:{;\"live\";tlive})",
    );
    let r = eval_ok(&mut rt, "ld(\"SELECT count(*), count(ii), count(ff), count(ss) FROM live\")");
    assert_eq!(rt.interp.format(&r), "[2051 3 3 3]");
    let tail = eval_ok(&mut rt, "ld(\"SELECT ii, ff, ss FROM live WHERE id=2050\")");
    assert_eq!(tail.item(0).as_int(), Some(30));
    assert_eq!(tail.item(1).as_flt(), Some(3.5));
    assert_eq!(str_of(&tail.item(2)), Some("a\0b"));

    // Live table all :undefined -> queried -> .insert widens to Flt or Str (append_suffix fallback to snapshot).
    eval_ok(
        &mut rt,
        "tw::.table(:{;\"v\";2048#,:undefined});dw::.db(:{;\"w\";tw});dw(\"SELECT count(v) FROM w\")",
    );
    eval_ok(&mut rt, ".insert(tw; ,\"hello\")");
    assert_eq!(
        eval_ok(&mut rt, "dw(\"SELECT count(v) FROM w\")").as_int(),
        Some(1)
    );
    assert_eq!(
        str_of(&eval_ok(&mut rt, "dw(\"SELECT v FROM w WHERE v IS NOT NULL\")")),
        Some("hello")
    );

    eval_ok(
        &mut rt,
        "tf::.table(:{;\"v\";2048#,:undefined});df::.db(:{;\"f\";tf});df(\"SELECT count(v) FROM f\")",
    );
    eval_ok(&mut rt, ".insert(tf; ,2.25)");
    assert_eq!(
        eval_ok(&mut rt, "df(\"SELECT v FROM f WHERE v IS NOT NULL\")").as_flt(),
        Some(2.25)
    );

    // Ints -> .insert :undefined at row 2048.
    eval_ok(
        &mut rt,
        "ti::.table(:{;\"v\";!2048});di::.db(:{;\"ti\";ti});di(\"SELECT count(v) FROM ti\")",
    );
    eval_ok(&mut rt, ".insert(ti; ,:undefined)");
    let counts = eval_ok(&mut rt, "di(\"SELECT count(*), count(v) FROM ti\")");
    assert_eq!(rt.interp.format(&counts), "[2049 2048]");
    let _ = std::fs::remove_dir_all(&test_dir("cleanup"));
}

#[test]
fn parquet_alias_alignment_lazy_load_readonly_and_file_version() {
    let dir = test_dir("parquet");
    let pq = dir.join("multi.parquet");
    let pq_str = pq.to_str().unwrap().replace('"', "\"\"");

    let mut rt = new_rt();
    eval_ok(&mut rt, "d::.db(:{})");
    eval_ok(
        &mut rt,
        &format!(
            "d(\"COPY (SELECT i::BIGINT AS c1, (CASE WHEN i=2048 THEN NULL ELSE (i*0.5)::DECIMAL(10,2) END) AS c2, ('s'||i::VARCHAR) AS c3, [1,2] AS c4 FROM range(2050) t(i)) TO '{pq_str}' (FORMAT PARQUET, ROW_GROUP_SIZE 2048)\")"
        ),
    );

    eval_ok(&mut rt, &format!("t::.table(\"{pq_str}\");alias::t"));

    // Lazy loading: schema & length & c1 work without touching unsupported c4.
    assert_eq!(eval_ok(&mut rt, "#alias").as_int(), Some(2050));
    let alias_schema = eval_ok(&mut rt, ".schema(alias)");
    assert_eq!(
        rt.interp.format(&alias_schema),
        "[\"c1\" \"c2\" \"c3\" \"c4\"]"
    );
    assert_eq!(eval_ok(&mut rt, "(alias@\"c1\")@2048").as_int(), Some(2048));

    // Unsupported c4 fails without poisoning c2 or c3.
    let err_c4 = eval_err(&mut rt, "alias@\"c4\"");
    assert_eq!(err_c4.kind, Kind::Type);
    let c2_2048 = eval_ok(&mut rt, "(t@\"c2\")@[2047 2048 2049]");
    assert!((c2_2048.item(0).as_flt().unwrap() - 1023.5).abs() < 1e-12);
    assert!(matches!(c2_2048.item(1), Value::Undefined));
    assert!((c2_2048.item(2).as_flt().unwrap() - 1024.5).abs() < 1e-12);

    // Reordered, repeated, missing, and empty projections via alias preserve schema order on t.
    assert_eq!(
        str_of(&eval_ok(&mut rt, "((alias@[\"c3\" \"c1\"])@0)@2048")),
        Some("s2048")
    );
    assert_eq!(eval_ok(&mut rt, "((alias@[\"c3\" \"c1\"])@1)@2048").as_int(), Some(2048));
    let p3 = eval_ok(&mut rt, "alias@[\"c2\" \"c3\" \"c1\"]");
    assert_eq!(p3.len(), Some(3));
    assert!(matches!(p3.item(0).item(2048), Value::Undefined));
    assert_eq!(str_of(&p3.item(1).item(0)), Some("s0"));
    assert_eq!(p3.item(2).item(2049).as_int(), Some(2049));

    let rep = eval_ok(&mut rt, "alias@[\"c1\" \"c1\"]");
    assert_eq!(rep.len(), Some(2));
    assert_eq!(rep.item(0).item(5).as_int(), Some(5));
    assert_eq!(rep.item(1).item(5).as_int(), Some(5));

    let miss = eval_ok(&mut rt, "alias@[\"c1\" \"missing\"]");
    assert!(matches!(miss.item(1), Value::Undefined));

    let empty = eval_ok(&mut rt, "alias@[]");
    assert_eq!(empty.len(), Some(0));

    let t_schema = eval_ok(&mut rt, ".schema(t)");
    assert_eq!(
        rt.interp.format(&t_schema),
        "[\"c1\" \"c2\" \"c3\" \"c4\"]"
    );

    // Read-only enforcement on alias.
    for write_expr in [
        ".insert(alias;[1 1.0 \"a\" 0])",
        ".index(alias;,\"c1\")",
        ".rindex(alias)",
        "alias,[\"c1\" 2050#0]",
        ".tget(alias;0)",
    ] {
        let e = eval_err(&mut rt, write_expr);
        assert_eq!(e.kind, Kind::Type, "{write_expr}: {:?}", e);
    }

    // Stale FileVersion on overwrite (open new table where c1 is cached, c2/c3 are cold).
    eval_ok(&mut rt, &format!("v::.table(\"{pq_str}\");va::v; (va@\"c1\")@0"));
    // Replace file atomically so inode/size/mtime change.
    std::fs::remove_file(&pq).unwrap();
    eval_ok(
        &mut rt,
        &format!("d(\"COPY (SELECT 99::BIGINT AS c1, 1.0 AS c2) TO '{pq_str}' (FORMAT PARQUET)\")"),
    );
    // Cached c1 still readable, uncached c2 rejected via alias/v/.db/.aj.
    assert_eq!(eval_ok(&mut rt, "(v@\"c1\")@2048").as_int(), Some(2048));
    let stale_err = eval_err(&mut rt, "va@\"c2\"");
    assert_eq!(stale_err.kind, Kind::System);
    assert!(stale_err.message.contains("Parquet file changed"));
    let proj_err = eval_err(&mut rt, "va@[\"c1\" \"c2\"]");
    assert_eq!(proj_err.kind, Kind::System);
    let db_err = eval_err(&mut rt, ".db(:{;\"pq\";va})");
    assert_eq!(db_err.kind, Kind::System);
    eval_ok(&mut rt, "r::.table(:{;\"c1\";,0;\"x\";,1})");
    let aj_err = eval_err(&mut rt, ".aj(r;va;\"c1\")");
    assert_eq!(aj_err.kind, Kind::System);

    // Reopening sees the new file.
    let reopened = eval_ok(&mut rt, &format!(".table(\"{pq_str}\")@\"c1\""));
    assert_eq!(rt.interp.format(&reopened), "[99]");

    // Deletion while c2 is cold: cached c1 stays readable, c2 fails with System error.
    eval_ok(&mut rt, &format!("del::.table(\"{pq_str}\"); (del@\"c1\")@0"));
    std::fs::remove_file(&pq).unwrap();
    assert_eq!(eval_ok(&mut rt, "(del@\"c1\")@0").as_int(), Some(99));
    assert_eq!(eval_err(&mut rt, "del@\"c2\"").kind, Kind::System);

    let _ = std::fs::remove_dir_all(&dir);
}
