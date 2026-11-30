"""Check production KGT2 decoding against independently encoded byte ranges."""
import json
import re
import struct
import subprocess
import zlib

from .runtime import PROGRAMS, ROOT


JOURNAL = ROOT / "examples/stocks/tickerplant/journal.kg"
MAX_ROWS = 8_388_604
DAY = 23
FIRST = (1 << 63) - 4
INVALID = "ticker WAL: invalid or discontinuous journal record"
AST_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|\(|\)')


def encode_frame(day, first, rows, payload):
    metadata = struct.pack("<4sqqiI", b"KGT2", day, first, rows, zlib.crc32(payload))
    return metadata + struct.pack("<I", zlib.crc32(metadata)) + payload


def encode_batch(batch):
    first, *columns = batch
    rows = len(columns[0])
    payload = struct.pack(f"<{4 * rows}q", *(word for column in columns for word in column))
    return encode_frame(DAY, first, rows, payload)


def scan_files(kg, paths, first, directory, *, journal=JOURNAL):
    result = subprocess.run(
        [*kg, "--strict", "2", str(PROGRAMS / "tickerplant_scan_cuts.kg"), str(journal),
         str(DAY), str(first), *map(str, paths)],
        cwd=directory, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def ast_subtree(statement, marker):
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


def layout_ast_parts(parsed):
    names = ("magic2", "maxRows", "frame", "headerBody", "payload", "readPayload")
    lines = parsed.splitlines()
    statements = {
        name: next(line for line in lines if line.startswith(f"(def (sym {name})"))
        for name in names
    }
    frame, header = statements["frame"], statements["headerBody"]
    payload, read_payload = statements["payload"], statements["readPayload"]
    return {
        "Kgt2Fields.ast": [ast_subtree(payload, f"(def (sym {name})") for name in ("d", "seq", "n", "checksum")],
        "Kgt2HeaderRanges.ast": [
            statements["magic2"],
            ast_subtree(frame, "(def (sym h)"),
            ast_subtree(frame, "(def (sym n)"),
            ast_subtree(frame, "(def (sym pre)"),
            ast_subtree(frame, '(m "~" (d "|"'),
            ast_subtree(frame, '(cond (d ">"'),
            ast_subtree(header, '(d "~" (sym magic1)'),
            ast_subtree(header, "(call (sym payload)"),
            ast_subtree(header, "(def (sym crc)"),
            ast_subtree(header, '(cond (d ">"'),
        ],
        "Kgt2PayloadRanges.ast": [
            statements["maxRows"],
            ast_subtree(payload, "(def (sym left)"),
            ast_subtree(payload, '(cond (d "<" (sym left)'),
            ast_subtree(read_payload, "(def (sym values)"),
            ast_subtree(read_payload, "(call (sym require)"),
        ],
    }


def test_kgt2_native_parser_matches_typed_layout(kg, tmp_path):
    parsed = subprocess.run(
        [*kg, "--strict", "2", "--dump-ast", str(JOURNAL)],
        cwd=tmp_path, check=True, capture_output=True, text=True, timeout=15,
    ).stdout
    for asset, subtrees in layout_ast_parts(parsed).items():
        assert "".join(node + "\n" for node in subtrees) == (ROOT / "docs/assets/verification" / asset).read_text()


def test_kgt2_distinguishes_the_signed_crc_words_and_detects_shifted_field(kg, tmp_path):
    batch = [FIRST, [10], [3], [9_007_199_254_740_993], [3]]
    raw = encode_batch(batch)
    payload_crc, header_crc = struct.unpack_from("<II", raw, 24)
    assert payload_crc == 0xF57F5066 and header_crc == 0xE3E04309
    good = tmp_path / "valid.wal"
    good.write_bytes(raw)
    broken_header = tmp_path / "header-crc.wal"
    broken_header.write_bytes(raw[:28] + bytes([raw[28] ^ 1]) + raw[29:])
    broken_payload = tmp_path / "payload-crc.wal"
    metadata = raw[:24] + struct.pack("<I", payload_crc ^ 1)
    broken_payload.write_bytes(metadata + struct.pack("<I", zlib.crc32(metadata)) + raw[32:])

    valid, bad_header, bad_payload = scan_files(kg, [good, broken_header, broken_payload], FIRST, tmp_path)
    assert valid == [dict(status="clean", reason="", validBytes=len(raw), batches=1, nextSeq=FIRST + 1), [batch]]
    for observed, reason in ((bad_header, "damaged journal header"), (bad_payload, "damaged journal record")):
        assert observed == [dict(status="corrupt", reason=f"ticker WAL: {reason}", validBytes=0,
                                 batches=0, nextSeq=FIRST), []]

    source = JOURNAL.read_text()
    assert source.count("header@(24+!4)") == 1
    mutant = tmp_path / "journal.kg"
    mutant.write_text(source.replace("header@(24+!4)", "header@(23+!4)"))
    [shifted] = scan_files(kg, [good], FIRST, tmp_path, journal=mutant)
    assert shifted == bad_payload
    assert good.read_bytes() == raw


def test_kgt2_scan_keeps_exact_prefix_at_every_two_record_cut(kg, tmp_path):
    batches = [
        [FIRST, [10], [3], [9_007_199_254_740_993], [5]],
        [FIRST + 1, [11, 12], [5, -3], [21, -(1 << 63)], [3, 6]],
    ]
    record1, record2 = (encode_batch(batch) for batch in batches)
    data = record1 + record2
    boundaries = (0, len(record1), len(data))
    watermarks = (FIRST, FIRST + 1, FIRST + 3)

    paths = [tmp_path / f"cut-{cut}.wal" for cut in range(len(data) + 1)]
    for cut, path in enumerate(paths):
        path.write_bytes(data[:cut])

    scans = scan_files(kg, paths, FIRST, tmp_path)
    for cut, (path, (report, emitted)) in enumerate(zip(paths, scans, strict=True)):
        completed = max(i for i, boundary in enumerate(boundaries) if boundary <= cut)
        valid_bytes = boundaries[completed]
        clean = cut == valid_bytes
        assert report == dict(
            status="clean" if clean else "torn",
            reason="" if clean else "incomplete final record",
            validBytes=valid_bytes, batches=completed, nextSeq=watermarks[completed],
        ), cut
        assert emitted == batches[:completed], cut
        assert path.read_bytes() == data[:cut], cut


def test_kgt2_scan_validates_metadata_before_classifying_short_payload(kg, tmp_path):
    first = (1 << 63) - 1 - MAX_ROWS
    cases = [
        (DAY, first, MAX_ROWS, "torn", "incomplete final record"),
        (DAY, first, MAX_ROWS + 1, "corrupt", INVALID),
        (DAY, first, 0, "corrupt", INVALID),
        (DAY, first, -1, "corrupt", INVALID),
        (DAY + 1, first, 1, "corrupt", INVALID),
        (DAY, first + 1, 1, "corrupt", INVALID),
    ]
    paths = []
    for index, (day, sequence, rows, _, _) in enumerate(cases):
        path = tmp_path / f"header-{index}.wal"
        path.write_bytes(encode_frame(day, sequence, rows, b""))
        paths.append(path)

    cases_with_scans = zip(cases, scan_files(kg, paths, first, tmp_path), strict=True)
    for (_, _, _, status, reason), (report, emitted) in cases_with_scans:
        assert report == dict(status=status, reason=reason, validBytes=0, batches=0, nextSeq=first)
        assert emitted == []

    overflow = tmp_path / "overflow.wal"
    overflow.write_bytes(encode_frame(DAY, FIRST, 4, b""))
    [(report, emitted)] = scan_files(kg, [overflow], FIRST, tmp_path)
    assert report == dict(status="corrupt", reason="ticker WAL: journal sequence overflow",
                          validBytes=0, batches=0, nextSeq=FIRST)
    assert emitted == []
