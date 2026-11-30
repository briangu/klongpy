import JournalCrc
import JournalFrames
import JournalWords

namespace KlongSpec.Kgt2Header

open JournalWords (bytes magnitude residue signed)

structure Field where
  binding : String
  start : Nat
  width : Nat

def magic : List Nat := [75, 71, 84, 50]
def dayField : Field := ⟨"d", 4, 8⟩
def seqField : Field := ⟨"seq", 12, 8⟩
def rowsField : Field := ⟨"n", 20, 4⟩
def payloadCrcField : Field := ⟨"checksum", 24, 4⟩
def headerCrcField : Field := ⟨"crc", JournalFrames.metadataBytes, JournalFrames.headerCrcBytes⟩
def metadataFields : List Field := [dayField, seqField, rowsField, payloadCrcField]

def metadataRanges : List (Nat × Nat) :=
  (0, magic.length) :: metadataFields.map (fun f => (f.start, f.width))

theorem ranges_match_frame_model : metadataRanges = JournalFrames.metadataFields := by decide

theorem metadata_ranges_cover_each_byte_once :
    metadataRanges.flatMap (fun (start, width) => List.range' start width) =
      List.range JournalFrames.metadataBytes := by decide

def packSigned (width : Nat) (value : Int) : List Nat :=
  bytes width (residue (256 ^ width / 2) value)

def encodedTradeWords (words : List Int) : List UInt8 :=
  words.flatMap (fun word => (packSigned 8 word).map UInt8.ofNat)

theorem encoded_columns_preserve_wire_order (columns : List (List Int)) :
    (columns.map encodedTradeWords).flatten = encodedTradeWords columns.flatten := by
  induction columns with
  | nil => rfl
  | cons col rest ih =>
    simpa [encodedTradeWords, List.flatMap_append] using ih

-- A packed matrix supplies one update and generic columns supply one update
-- per column. When the encoder preserves the bytes, both compute the same CRC.
theorem payload_checksum_independent_of_column_chunking (seed : UInt32) (columns : List (List Int)) :
    JournalCrc.checksumChunks seed (columns.map encodedTradeWords) =
      JournalCrc.checksum seed (encodedTradeWords columns.flatten) := by
  rw [JournalCrc.checksum_chunks, encoded_columns_preserve_wire_order]

def slice (field : Field) (data : List Nat) : List Nat :=
  (data.drop field.start).take field.width

def unpack (field : Field) (data : List Nat) : Int :=
  signed (256 ^ field.width / 2) (magnitude (slice field data))

def metadata (day first rows : Int) (payloadCrc : UInt32) : List Nat :=
  magic ++ packSigned 8 day ++ packSigned 8 first ++ packSigned 4 rows ++ bytes 4 payloadCrc.toNat

@[simp] theorem metadata_length (day first rows : Int) (payloadCrc : UInt32) :
    (metadata day first rows payloadCrc).length = JournalFrames.metadataBytes := by
  simp [metadata, magic, packSigned, JournalFrames.metadataBytes]

private theorem slice_concat (field : Field) (before word after : List Nat)
    (start : before.length = field.start) (width : word.length = field.width) :
    slice field (before ++ word ++ after) = word := by
  unfold slice
  rw [← start, ← width, List.append_assoc, List.drop_left, List.take_left]

theorem extracts_day_bytes (day first rows : Int) (crc : UInt32) :
    slice dayField (metadata day first rows crc) = packSigned 8 day := by
  simpa only [metadata, List.append_assoc] using
    slice_concat dayField magic (packSigned 8 day)
      (packSigned 8 first ++ packSigned 4 rows ++ bytes 4 crc.toNat) (by decide)
      (by simp [dayField, packSigned])

theorem extracts_first_sequence_bytes (day first rows : Int) (crc : UInt32) :
    slice seqField (metadata day first rows crc) = packSigned 8 first := by
  simpa only [metadata, List.append_assoc] using
    slice_concat seqField (magic ++ packSigned 8 day) (packSigned 8 first)
      (packSigned 4 rows ++ bytes 4 crc.toNat) (by simp [magic, packSigned, seqField])
      (by simp [packSigned, seqField])

theorem extracts_row_count_bytes (day first rows : Int) (crc : UInt32) :
    slice rowsField (metadata day first rows crc) = packSigned 4 rows := by
  simpa only [metadata, List.append_assoc] using
    slice_concat rowsField (magic ++ packSigned 8 day ++ packSigned 8 first) (packSigned 4 rows)
      (bytes 4 crc.toNat) (by simp [magic, packSigned, rowsField])
      (by simp [packSigned, rowsField])

theorem extracts_payload_crc_bytes (day first rows : Int) (crc : UInt32) :
    slice payloadCrcField (metadata day first rows crc) = bytes 4 crc.toNat := by
  simpa only [metadata, List.append_assoc, List.append_nil] using
    slice_concat payloadCrcField (magic ++ packSigned 8 day ++ packSigned 8 first ++ packSigned 4 rows)
      (bytes 4 crc.toNat) [] (by simp [magic, packSigned, payloadCrcField])
      (by simp [payloadCrcField])

abbrev fitsWord (width : Nat) (n : Int) : Prop :=
  -(Int.ofNat (256 ^ width / 2)) ≤ n ∧ n < Int.ofNat (256 ^ width / 2)

theorem signed_metadata_roundtrip (day first rows : Int) (crc : UInt32)
    (dayFits : fitsWord 8 day) (firstFits : fitsWord 8 first) (rowsFit : fitsWord 4 rows) :
    unpack dayField (metadata day first rows crc) = day ∧
    unpack seqField (metadata day first rows crc) = first ∧
    unpack rowsField (metadata day first rows crc) = rows := by
  simp only [unpack, extracts_day_bytes, extracts_first_sequence_bytes, extracts_row_count_bytes,
    dayField, seqField, rowsField, packSigned]
  exact ⟨JournalWords.signed_word_round_trip 8 _ day (by decide) dayFits.1 dayFits.2,
    JournalWords.signed_word_round_trip 8 _ first (by decide) firstFits.1 firstFits.2,
    JournalWords.signed_word_round_trip 4 _ rows (by decide) rowsFit.1 rowsFit.2⟩

-- DuckDB/IPC do not enter this model. The CRC's 32 unsigned bits occupy
-- the same wire bytes as the signed i32 accepted by .bpack/.bunpack.
theorem signed_crc_uses_same_bits (crc : UInt32) :
    packSigned 4 (signed (2 ^ 31) crc.toNat) = bytes 4 crc.toNat := by
  have fits := crc.toNat_lt
  unfold packSigned
  change bytes 4 (residue (2 ^ 31) (signed (2 ^ 31) crc.toNat)) = _
  congr 1
  unfold residue signed
  split <;> split <;> omega

def metadataChecksum (words : List Nat) : UInt32 :=
  JournalCrc.checksum 0 (words.map UInt8.ofNat)

def fullFrame (day first rows : Int) (payload : List UInt8) : List Nat :=
  let words := metadata day first rows (JournalCrc.checksum 0 payload)
  words ++ bytes 4 (metadataChecksum words).toNat ++ payload.map UInt8.toNat

theorem full_frame_length (day first rows : Int) (payload : List UInt8) :
    (fullFrame day first rows payload).length = JournalFrames.headerBytes + payload.length := by
  simp [fullFrame, JournalFrames.headerBytes, JournalFrames.headerCrcBytes, Nat.add_assoc]

theorem metadata_read_is_crc_input (day first rows : Int) (payload : List UInt8) :
    (fullFrame day first rows payload).take JournalFrames.metadataBytes =
      metadata day first rows (JournalCrc.checksum 0 payload) := by
  unfold fullFrame
  rw [List.append_assoc, ← metadata_length day first rows (JournalCrc.checksum 0 payload), List.take_left]

theorem header_crc_is_the_next_word (day first rows : Int) (payload : List UInt8) :
    slice headerCrcField (fullFrame day first rows payload) =
      bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat := by
  exact slice_concat headerCrcField (metadata day first rows (JournalCrc.checksum 0 payload))
    (bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat)
    (payload.map UInt8.toNat) (by simp [headerCrcField])
    (by simp [headerCrcField, JournalFrames.headerCrcBytes])

theorem payload_starts_after_header_crc (day first rows : Int) (payload : List UInt8) :
    (fullFrame day first rows payload).drop JournalFrames.headerBytes = payload.map UInt8.toNat := by
  unfold fullFrame
  have headerSize :
      ((metadata day first rows (JournalCrc.checksum 0 payload)) ++
        bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat).length =
      JournalFrames.headerBytes := by
    simp [JournalFrames.headerBytes, JournalFrames.headerCrcBytes]
  rw [← headerSize, List.drop_left]

theorem crc_fields_decode_to_the_signed_comparison_values (day first rows : Int) (payload : List UInt8) :
    unpack payloadCrcField (metadata day first rows (JournalCrc.checksum 0 payload)) =
      signed (2 ^ 31) (JournalCrc.checksum 0 payload).toNat ∧
    unpack headerCrcField (fullFrame day first rows payload) =
      signed (2 ^ 31) (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat := by
  unfold unpack
  rw [extracts_payload_crc_bytes, header_crc_is_the_next_word]
  rw [JournalWords.magnitude_of_bytes 4 _ (UInt32.toNat_lt _),
    JournalWords.magnitude_of_bytes 4 _ (UInt32.toNat_lt _)]
  exact ⟨rfl, rfl⟩

private def numAst (n : Nat) : String := "(num " ++ toString n ++ ")"

private def Field.readAst (field : Field) : String :=
  "(def (sym " ++ field.binding ++ ") (m \"*\" (call (sym .bunpack) " ++ numAst field.width ++
  " (d \"@\" (sym header) (d \"+\" " ++ numAst field.start ++ " (m \"!\" " ++ numAst field.width ++ "))))))"

private def readAst (binding : String) (width : Nat) (count : String) : String :=
  "(def (sym " ++ binding ++ ") (call (sym file) (elist (qsym read) " ++ numAst width ++ " " ++ count ++ ")))"

private def lines (parts : List String) : String := String.intercalate "\n" parts ++ "\n"

def fieldsSource : String := lines (metadataFields.map Field.readAst)

def headerRangeSource : String := lines [
  "(def (sym magic2) (list " ++ String.intercalate " " (magic.map numAst) ++ "))",
  readAst "h" 1 (numAst JournalFrames.metadataBytes),
  "(def (sym n) (d \"&\" " ++ numAst magic.length ++ r##" (m "#" (sym h))))"##,
  r##"(def (sym pre) (d "#" (sym n) (sym h)))"##,
  r##"(m "~" (d "|" (d "~" (sym pre) (d "#" (sym n) (sym magic1))) (d "~" (sym pre) (d "#" (sym n) (sym magic2)))))"##,
  "(cond (d \">\" " ++ numAst JournalFrames.metadataBytes ++
    r##" (m "#" (sym h))) (sym torn) (call (sym headerBody) (sym file) (sym h) (sym day) (sym first)))"##,
  r##"(d "~" (sym magic1) (d "#" "## ++ numAst magic.length ++ " (sym header)))",
  "(call (sym payload) (sym file) (sym header) (num 1) (sym day) (sym first))",
  readAst "crc" 1 (numAst headerCrcField.width),
  "(cond (d \">\" " ++ numAst headerCrcField.width ++
    r##" (m "#" (sym crc))) (sym torn) (cond (d "~" (call (sym .crc32) (num 1) (sym header)) (m "*" (call (sym .bunpack) "## ++
    numAst headerCrcField.width ++
    r#" (sym crc)))) (call (sym payload) (sym file) (sym header) (num 0) (sym day) (sym first)) (call (sym bad) (str "damaged journal header"))))"#]

def payloadRangeSource : String :=
  let columns := 4
  let wordWidth := 8
  let short := r#"(d "<" (sym left) (d "*" "# ++ numAst (JournalFrames.payloadBytes 1) ++ " (sym n)))"
  let shape := r#"(def (sym cols) (d ":^" (elist "# ++ numAst columns ++
    r#" (sym n)) (call (sym readPayload) (sym file) (d "*" "# ++ numAst columns ++ " (sym n)))))"
  let matchesCrc := r#"(d "~" (sym checksum) (call (sym .crc32) "# ++ numAst wordWidth ++ " (sym cols)))"
  lines [
    "(def (sym maxRows) " ++ numAst JournalFrames.maxRows ++ ")",
    r#"(def (sym left) (d "-" (call (sym file) (qsym size)) (call (sym file) (qsym pos))))"#,
    "(cond " ++ short ++ r#" (cond (sym legacy) (call (sym bad) (str "incomplete legacy journal record with unchecked length")) (sym torn)) (call (fn 0 "# ++
      shape ++ " (cond " ++ matchesCrc ++ r#" (elist (str "batch") (sym end) (d "," (m "," (sym first)) (sym cols))) (call (sym bad) (str "damaged journal record"))))))"#,
    readAst "values" wordWidth "(sym n)",
    r##"(call (sym require) (d "~" (m "#" (sym values)) (sym n)) (str "journal shortened during read"))"##]

set_option maxRecDepth 4096 in
theorem fields_match_snapshot : fieldsSource = include_str "Kgt2Fields.ast" := by decide

set_option maxRecDepth 4096 in
theorem header_ranges_match_snapshot :
    headerRangeSource = include_str "Kgt2HeaderRanges.ast" := by decide

set_option maxRecDepth 4096 in
theorem payload_ranges_match_snapshot :
    payloadRangeSource = include_str "Kgt2PayloadRanges.ast" := by decide

end KlongSpec.Kgt2Header
