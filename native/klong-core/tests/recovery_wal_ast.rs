use klong_core::dump::dump;
use klong_core::parse::parse;
use klong_core::sym::Interner;

const JOURNAL_SOURCE: &str = include_str!("../../../examples/stocks/tickerplant/journal.kg");
const HDB_SOURCE: &str = include_str!("../../../examples/stocks/tickerplant/hdb.kg");
const STRICT: u8 = 2;

const KGT2_FIELDS_AST: &str = include_str!("../../../docs/assets/verification/Kgt2Fields.ast");
const KGT2_HEADER_RANGES_AST: &str =
    include_str!("../../../docs/assets/verification/Kgt2HeaderRanges.ast");
const KGT2_PAYLOAD_RANGES_AST: &str =
    include_str!("../../../docs/assets/verification/Kgt2PayloadRanges.ast");
const RECOVERY_JOURNAL_CONTROL_AST: &str =
    include_str!("../../../docs/assets/verification/RecoveryJournalControl.ast");
const ARCHIVE_ADMISSION_AST: &str =
    include_str!("../../../docs/assets/verification/ArchiveAdmission.ast");
const ARCHIVE_TRANSFER_AST: &str =
    include_str!("../../../docs/assets/verification/ArchiveTransfer.ast");
const HDB_SEAL_CONTROL_AST: &str =
    include_str!("../../../docs/assets/verification/HdbSealControl.ast");

fn parse_dumped_lines(source: &str, name: &str) -> Vec<String> {
    let mut syms = Interner::new();
    let mut module = None;
    let parsed = parse(source, name, &mut syms, &mut module, STRICT, 512, None)
        .expect("strict level 2 parse succeeds");
    assert!(module.is_none() && parsed.tree.lazy.is_none());
    let dumped = dump(&parsed.tree, &syms, &parsed.stmts);
    dumped.lines().map(ToOwned::to_owned).collect()
}

fn find_def<'a>(lines: &'a [String], name: &str) -> &'a str {
    let prefix = format!("(def (sym {name}) ");
    lines
        .iter()
        .find(|line| line.starts_with(&prefix))
        .unwrap_or_else(|| panic!("missing top-level definition {name}"))
}

fn ast_subtree<'a>(statement: &'a str, marker: &str) -> &'a str {
    let start = statement
        .find(marker)
        .unwrap_or_else(|| panic!("missing AST marker {marker:?} in {statement}"));
    let bytes = statement.as_bytes();
    let mut i = start;
    let mut depth = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        return &statement[start..=i];
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    panic!("unclosed AST node for {marker:?}");
}

fn join_lines(parts: &[&str]) -> String {
    let mut out = String::new();
    for part in parts {
        out.push_str(part);
        out.push('\n');
    }
    out
}

#[test]
fn journal_ast_matches_all_kgt2_and_recovery_snapshots() {
    let lines = parse_dumped_lines(JOURNAL_SOURCE, "journal.kg");
    let magic2 = find_def(&lines, "magic2");
    let max_rows = find_def(&lines, "maxRows");
    let frame = find_def(&lines, "frame");
    let header_body = find_def(&lines, "headerBody");
    let payload = find_def(&lines, "payload");
    let read_payload = find_def(&lines, "readPayload");

    let kgt2_fields = join_lines(&[
        ast_subtree(payload, "(def (sym d)"),
        ast_subtree(payload, "(def (sym seq)"),
        ast_subtree(payload, "(def (sym n)"),
        ast_subtree(payload, "(def (sym checksum)"),
    ]);
    assert_eq!(kgt2_fields, KGT2_FIELDS_AST);

    let kgt2_header_ranges = join_lines(&[
        magic2,
        ast_subtree(frame, "(def (sym h)"),
        ast_subtree(frame, "(def (sym n)"),
        ast_subtree(frame, "(def (sym pre)"),
        ast_subtree(frame, "(m \"~\" (d \"|\""),
        ast_subtree(frame, "(cond (d \">\""),
        ast_subtree(header_body, "(d \"~\" (sym magic1)"),
        ast_subtree(header_body, "(call (sym payload)"),
        ast_subtree(header_body, "(def (sym crc)"),
        ast_subtree(header_body, "(cond (d \">\""),
    ]);
    assert_eq!(kgt2_header_ranges, KGT2_HEADER_RANGES_AST);

    let kgt2_payload_ranges = join_lines(&[
        max_rows,
        ast_subtree(payload, "(def (sym left)"),
        ast_subtree(payload, "(cond (d \"<\" (sym left)"),
        ast_subtree(read_payload, "(def (sym values)"),
        ast_subtree(read_payload, "(call (sym require)"),
    ]);
    assert_eq!(kgt2_payload_ranges, KGT2_PAYLOAD_RANGES_AST);

    let journal_control = join_lines(&[
        find_def(&lines, "rewindLog"),
        find_def(&lines, "readBatch"),
        find_def(&lines, "writeRecord"),
        find_def(&lines, "rollLog"),
    ]);
    assert_eq!(journal_control, RECOVERY_JOURNAL_CONTROL_AST);

    if let Some(path) = std::env::var_os("KLONG_RECOVERY_JOURNAL_CERTIFICATE") {
        std::fs::write(path, &journal_control)
            .expect("write recovery journal AST certificate for Lean");
    }
}

#[test]
fn hdb_ast_matches_all_archive_and_seal_snapshots() {
    let lines = parse_dumped_lines(HDB_SOURCE, "hdb.kg");
    let create_macro = lines
        .iter()
        .find(|line| line.contains("CREATE TEMP MACRO archive_integer"))
        .expect("archive_integer macro statement");
    let create_trades = lines
        .iter()
        .find(|line| line.contains("CREATE TABLE IF NOT EXISTS trades("))
        .expect("trades table DDL");
    let create_closed_days = lines
        .iter()
        .find(|line| line.contains("CREATE TABLE IF NOT EXISTS closed_days("))
        .expect("closed_days table DDL");
    let create_closing_quotes = lines
        .iter()
        .find(|line| line.contains("CREATE TABLE IF NOT EXISTS closing_quotes("))
        .expect("closing_quotes table DDL");

    let archive_count = find_def(&lines, "archiveCount");
    let require_storage = find_def(&lines, "requireArchiveStorage");
    let verify_archive = find_def(&lines, "verifyArchive");
    let seal = find_def(&lines, "seal");

    let archive_admission = join_lines(&[create_macro, archive_count, verify_archive]);
    assert_eq!(archive_admission, ARCHIVE_ADMISSION_AST);

    let archive_transfer = join_lines(&[
        require_storage,
        ast_subtree(seal, "(str \"INSERT INTO trades "),
        ast_subtree(seal, "(str \",archive_integer(seq)"),
    ]);
    assert_eq!(archive_transfer, ARCHIVE_TRANSFER_AST);

    let hdb_seal_control = join_lines(&[
        create_trades,
        create_closed_days,
        create_closing_quotes,
        seal,
    ]);
    assert_eq!(hdb_seal_control, HDB_SEAL_CONTROL_AST);

    if let Some(path) = std::env::var_os("KLONG_RECOVERY_HDB_CERTIFICATE") {
        std::fs::write(path, &hdb_seal_control)
            .expect("write HDB seal AST certificate for Lean");
    }
}
