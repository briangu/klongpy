#![cfg(all(feature = "binary-files", feature = "sqlite"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use klong_core::{Config, Kind, Value};
use klong_host::{Console, HostPlatform};
use klong_rt::Runtime;

const JOURNAL_KG: &str = include_str!("../../../examples/stocks/tickerplant/journal.kg");
const MAX_ROWS: usize = 8_388_604;

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = base.join(format!("wal_durability_{label}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir under target/tmp");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn ieee_crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn encode_kgt2_frame(day: i64, first: i64, rows: i32, payload: &[u8]) -> Vec<u8> {
    let mut meta = Vec::with_capacity(28);
    meta.extend_from_slice(b"KGT2");
    meta.extend_from_slice(&day.to_le_bytes());
    meta.extend_from_slice(&first.to_le_bytes());
    meta.extend_from_slice(&rows.to_le_bytes());
    meta.extend_from_slice(&ieee_crc32(payload).to_le_bytes());
    assert_eq!(meta.len(), 28);
    let hdr_crc = ieee_crc32(&meta);
    let mut out = Vec::with_capacity(32 + payload.len());
    out.extend_from_slice(&meta);
    out.extend_from_slice(&hdr_crc.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn encode_kgt2_batch(day: i64, first: i64, cols: [&[i64]; 4]) -> Vec<u8> {
    let rows = cols[0].len();
    for col in &cols {
        assert_eq!(col.len(), rows);
    }
    let mut payload = Vec::with_capacity(rows * 32);
    for col in cols {
        for &w in col {
            payload.extend_from_slice(&w.to_le_bytes());
        }
    }
    encode_kgt2_frame(day, first, rows as i32, &payload)
}

fn new_host_runtime() -> Runtime<HostPlatform> {
    let mut rt = Runtime::new(
        HostPlatform::new(Console::Buffer(Vec::new())),
        Config {
            strict: 2,
            ..Config::default()
        },
        None,
    );
    rt.run(JOURNAL_KG, "journal.kg")
        .expect("journal.kg loads cleanly");
    rt
}

fn as_int(v: &Value) -> i64 {
    match v {
        Value::Int(n) => i64::from(*n),
        _ => panic!("expected integer value"),
    }
}

fn as_str(v: &Value) -> &str {
    match v {
        Value::Str(s) => s.as_str(),
        _ => panic!("expected string value"),
    }
}

#[test]
fn bfile_sync_data_and_sqlite_full_exclusive_checkpoint() {
    let tmp = TempDir::new("sync_sqlite");
    let bin_path = tmp.path().join("sync_check.bin");
    let wal_dir = tmp.path().join("wal");

    {
        let mut rt = new_host_runtime();
        let sync_res = rt
            .run(
                &format!(
                    "bf::.bfile(\"{}\"; :create); \
                     bf([;:write;8;[10 20 30]]); \
                     s::bf(:sync); \
                     sz::bf(:size); \
                     bf([;:seek;0]); \
                     rd::bf([;:read;8;3]); \
                     [;s;sz;rd]",
                    bin_path.display()
                ),
                "<bfile-sync>",
            )
            .expect("bfile write/sync/read")
            .expect("value");
        let items = sync_res.items().expect("items");
        assert_eq!(as_int(&items[0]), 1);
        assert_eq!(as_int(&items[1]), 24);
        let read_back: Vec<i64> = items[2].items().unwrap().iter().map(as_int).collect();
        assert_eq!(read_back, vec![10, 20, 30]);

        // Open journal writer & verify SQLite session table + exclusive locking.
        let open_res = rt
            .run(
                &format!(
                    "writer::export@\"writer\"; \
                     w::writer([;\"{}\";7;10]; 0); \
                     o::w([;:open;0]); \
                     e::w([;:read;10]); \
                     n1::w([;:append;7;10;[100 101];[1 2];[500 505];[10 20]]); \
                     [;o;e;n1]",
                    wal_dir.display()
                ),
                "<wal-open-append>",
            )
            .expect("wal open and append")
            .expect("value");
        let open_items = open_res.items().unwrap();
        assert_eq!(as_int(&open_items[2]), 12);

        // Second SQLite connection cannot write while writer holds EXCLUSIVE lock.
        let sqlite_path = wal_dir.join("session.sqlite3");
        let mut rt2 = new_host_runtime();
        let lock_err = rt2.run(
            &format!(
                "db2::.sqlite(\"{}\"); \
                 db2(\"BEGIN IMMEDIATE\")",
                sqlite_path.display()
            ),
            "<sqlite-lock-probe>",
        );
        assert!(
            matches!(lock_err, Err(e) if e.kind == Kind::System),
            "expected exclusive lock contention while first writer is alive"
        );
    }

    // After first runtime drops, a fresh runtime reopens the checkpoint and replays the synced WAL.
    let mut rt_reopen = new_host_runtime();
    let replay_res = rt_reopen
        .run(
            &format!(
                "db::.sqlite(\"{}/session.sqlite3\"); \
                 db(\"PRAGMA synchronous=FULL\"); \
                 syncMode::db(\"PRAGMA synchronous\"); \
                 lockMode::db(\"PRAGMA locking_mode\"); \
                 row::db(\"SELECT day,first_seq,closing_end FROM session WHERE id=1\"); \
                 [;syncMode;lockMode;row]",
                wal_dir.display()
            ),
            "<sqlite-verify>",
        )
        .expect("reopen session.sqlite3")
        .expect("value");
    let parts = replay_res.items().unwrap();
    // PRAGMA synchronous=FULL returns 2.
    assert_eq!(
        as_int(&parts[0].items().unwrap()[0].items().unwrap()[0]),
        2
    );
    assert_eq!(
        as_str(&parts[1].items().unwrap()[0].items().unwrap()[0]),
        "normal"
    );
    let session_row: Vec<Value> = parts[2].items().unwrap()[0].items().unwrap();
    assert_eq!(as_int(&session_row[0]), 7);
    assert_eq!(as_int(&session_row[1]), 10);
    assert!(matches!(session_row[2], Value::Undefined));
}

#[test]
fn open_day_torn_tail_truncates_only_pending_and_resumes() {
    let tmp = TempDir::new("open_torn");
    let wal_dir = tmp.path().join("wal");

    {
        let mut rt = new_host_runtime();
        rt.run(
            &format!(
                "writer::export@\"writer\"; \
                 w::writer([;\"{}\";0;0]; 0); \
                 w([;:open;0]); w([;:read;0]); \
                 w([;:append;0;0;[10];[1];[100];[2]]); \
                 w([;:append;0;1;[11];[2];[200];[4]])",
                wal_dir.display()
            ),
            "<seed-open>",
        )
        .expect("seed open WAL");
    }

    let wal_path = wal_dir.join("day-0.wal");
    let clean_bytes = fs::read(&wal_path).expect("read clean WAL");
    let pending_frame = encode_kgt2_batch(0, 2, [&[12], &[3], &[300], &[6]]);
    let mut torn_bytes = clean_bytes.clone();
    torn_bytes.extend_from_slice(&pending_frame[..17]);
    fs::write(&wal_path, &torn_bytes).expect("write torn tail");

    let mut rt = new_host_runtime();
    let res = rt
        .run(
            &format!(
                "writer::export@\"writer\"; \
                 w::writer([;\"{}\";0;0]; 0); \
                 w([;:open;0]); \
                 b1::w([;:read;0]); \
                 b2::w([;:read;1]); \
                 b3::w([;:read;2]); \
                 e3::w([;:append;0;2;[12];[3];[300];[6]]); \
                 [;b1;b2;b3;e3]",
                wal_dir.display()
            ),
            "<recover-open-torn>",
        )
        .expect("open-day torn tail recovers cleanly")
        .expect("value");
    let items = res.items().unwrap();
    assert_eq!(as_int(&items[0].items().unwrap()[0]), 0);
    assert_eq!(as_int(&items[1].items().unwrap()[0]), 1);
    assert!(items[2].is_empty());
    assert_eq!(as_int(&items[3]), 3);

    let mut expected_bytes = clean_bytes;
    expected_bytes.extend_from_slice(&pending_frame);
    assert_eq!(fs::read(&wal_path).unwrap(), expected_bytes);
}

#[test]
fn closing_day_1_byte_torn_journal_rejected_without_truncation() {
    let tmp = TempDir::new("close_torn");
    let wal_dir = tmp.path().join("wal");

    {
        let mut rt = new_host_runtime();
        rt.run(
            &format!(
                "writer::export@\"writer\"; \
                 w::writer([;\"{}\";0;0]; 0); \
                 w([;:open;0]); w([;:read;0]); \
                 w([;:append;0;0;[10];[1];[100];[2]]); \
                 w([;:append;0;1;[11];[2];[200];[4]]); \
                 w([;:beginClose;0;2])",
                wal_dir.display()
            ),
            "<seed-close-torn>",
        )
        .expect("seed closing WAL");
    }

    let wal_path = wal_dir.join("day-0.wal");
    let mut torn = fs::read(&wal_path).unwrap();
    torn.pop().expect("nonempty WAL");
    fs::write(&wal_path, &torn).expect("write 1-byte torn closing WAL");

    let mut rt = new_host_runtime();
    let Err(err) = rt.run(
        &format!(
            "writer::export@\"writer\"; \
             w::writer([;\"{}\";0;0]; 0); \
             w([;:open;0]); \
             b1::w([;:read;0]); \
             w([;:read;1])",
            wal_dir.display()
        ),
        "<replay-close-torn>",
    ) else {
        panic!("1-byte torn closing WAL must be rejected");
    };
    assert_eq!(err.kind, Kind::System);
    assert!(
        err.message.contains("incomplete closing journal"),
        "unexpected error message: {}",
        err.message
    );
    assert_eq!(fs::read(&wal_path).unwrap(), torn);
}

#[test]
fn closing_day_short_clean_wal_rejected_without_mutation() {
    let tmp = TempDir::new("close_short");
    let wal_dir = tmp.path().join("wal");

    {
        let mut rt = new_host_runtime();
        rt.run(
            &format!(
                "writer::export@\"writer\"; \
                 w::writer([;\"{}\";0;0]; 0); \
                 w([;:open;0]); w([;:read;0]); \
                 w([;:append;0;0;[10];[1];[100];[2]]); \
                 w([;:append;0;1;[11];[2];[200];[4]]); \
                 w([;:beginClose;0;2])",
                wal_dir.display()
            ),
            "<seed-close-short>",
        )
        .expect("seed closing WAL");
    }

    let wal_path = wal_dir.join("day-0.wal");
    let prefix = encode_kgt2_batch(0, 0, [&[10], &[1], &[100], &[2]]);
    assert!(fs::read(&wal_path).unwrap().starts_with(&prefix));
    fs::write(&wal_path, &prefix).expect("truncate WAL cleanly to first batch");

    let mut rt = new_host_runtime();
    let Err(err) = rt.run(
        &format!(
            "writer::export@\"writer\"; \
             w::writer([;\"{}\";0;0]; 0); \
             w([;:open;0]); \
             b1::w([;:read;0]); \
             w([;:read;1])",
            wal_dir.display()
        ),
        "<replay-close-short>",
    ) else {
        panic!("short clean closing WAL must be rejected");
    };
    assert_eq!(err.kind, Kind::System);
    assert!(
        err.message.contains("journal does not reach the closing watermark"),
        "unexpected error message: {}",
        err.message
    );
    assert_eq!(fs::read(&wal_path).unwrap(), prefix);
}

#[test]
fn corrupt_crc_discontinuous_and_overflow_frames_rejected_without_mutation() {
    let tmp = TempDir::new("corrupt_wal");
    let valid = encode_kgt2_batch(0, 0, [&[10], &[1], &[100], &[2]]);

    // 1. Corrupt header CRC
    let bad_hdr_path = tmp.path().join("bad_hdr.wal");
    let mut bad_hdr = valid.clone();
    bad_hdr[28] ^= 1;
    fs::write(&bad_hdr_path, &bad_hdr).unwrap();

    // 2. Corrupt payload CRC
    let bad_pay_path = tmp.path().join("bad_pay.wal");
    let mut bad_pay = valid.clone();
    let lsb_idx = bad_pay.len() - 8;
    bad_pay[lsb_idx] ^= 1;
    fs::write(&bad_pay_path, &bad_pay).unwrap();

    // 3. Discontinuous sequence after valid batch
    let gap_path = tmp.path().join("gap.wal");
    let mut gap = valid.clone();
    gap.extend_from_slice(&encode_kgt2_batch(0, 5, [&[11], &[2], &[200], &[4]]));
    fs::write(&gap_path, &gap).unwrap();

    // 4. Sequence overflow (FIRST + 4 > i64::MAX)
    let first = i64::MAX - 3;
    let overflow_path = tmp.path().join("overflow.wal");
    let overflow = encode_kgt2_frame(0, first, 4, &[]);
    fs::write(&overflow_path, &overflow).unwrap();

    // 5. Row count > MAX_ROWS
    let max_rows_path = tmp.path().join("max_rows.wal");
    let over_rows = encode_kgt2_frame(0, 0, (MAX_ROWS + 1) as i32, &[]);
    fs::write(&max_rows_path, &over_rows).unwrap();

    let mut rt = new_host_runtime();
    for (path, first_seq, exp_reason, exp_valid, exp_batches, exp_next) in [
        (
            &bad_hdr_path,
            0i64,
            "ticker WAL: damaged journal header",
            0i64,
            0i64,
            0i64,
        ),
        (
            &bad_pay_path,
            0i64,
            "ticker WAL: damaged journal record",
            0i64,
            0i64,
            0i64,
        ),
        (
            &gap_path,
            0i64,
            "ticker WAL: invalid or discontinuous journal record",
            valid.len() as i64,
            1i64,
            1i64,
        ),
        #[cfg(not(feature = "int32"))]
        (
            &overflow_path,
            first,
            "ticker WAL: journal sequence overflow",
            0i64,
            0i64,
            first,
        ),
        (
            &max_rows_path,
            0i64,
            "ticker WAL: invalid or discontinuous journal record",
            0i64,
            0i64,
            0i64,
        ),
    ] {
        let before = fs::read(path).unwrap();
        let rep = rt
            .run(
                &format!(
                    "scanner::export@\"scan\"; \
                     r::scanner([;\"{}\";0;{first_seq}]); \
                     [;(r@\"status\");(r@\"reason\");(r@\"validBytes\");(r@\"batches\");(r@\"nextSeq\")]",
                    path.display()
                ),
                "<scan-corrupt>",
            )
            .expect("scan returns corrupt report")
            .expect("value");
        let items = rep.items().unwrap();
        assert_eq!(as_str(&items[0]), "corrupt");
        assert_eq!(as_str(&items[1]), exp_reason);
        assert_eq!(as_int(&items[2]), exp_valid);
        assert_eq!(as_int(&items[3]), exp_batches);
        assert_eq!(as_int(&items[4]), exp_next);
        assert_eq!(fs::read(path).unwrap(), before);
    }

    #[cfg(feature = "int32")]
    {
        let before = fs::read(&overflow_path).unwrap();
        let Err(err) = rt.run(
            &format!(
                "scanner::export@\"scan\"; \
                 scanner([;\"{}\";0;0])",
                overflow_path.display()
            ),
            "<scan-overflow-int32>",
        ) else {
            panic!("64-bit WAL sequence header under int32 must fail with Kind::Range");
        };
        assert_eq!(err.kind, Kind::Range);
        assert_eq!(fs::read(&overflow_path).unwrap(), before);
    }

    // Also verify writer readBatch raises Kind::System on a corrupt WAL and leaves bytes untouched.
    let writer_dir = tmp.path().join("corrupt_writer");
    {
        let mut rt_w = new_host_runtime();
        rt_w.run(
            &format!(
                "writer::export@\"writer\"; w::writer([;\"{}\";0;0]; 0); w([;:open;0]); w([;:read;0])",
                writer_dir.display()
            ),
            "<init-corrupt-writer>",
        )
        .unwrap();
    }
    let writer_wal = writer_dir.join("day-0.wal");
    fs::write(&writer_wal, &bad_hdr).unwrap();
    let Err(err) = rt.run(
        &format!(
            "writer::export@\"writer\"; w::writer([;\"{}\";0;0]; 0); w([;:open;0]); w([;:read;0])",
            writer_dir.display()
        ),
        "<writer-corrupt>",
    ) else {
        panic!("writer rejects corrupt WAL");
    };
    assert_eq!(err.kind, Kind::System);
    assert!(err.message.contains("damaged journal header"));
    assert_eq!(fs::read(&writer_wal).unwrap(), bad_hdr);
}
