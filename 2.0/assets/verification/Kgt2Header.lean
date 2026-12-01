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

inductive CorruptReason where
  | invalidMagic
  | badHeaderCrc
  | discontinuousOrInvalid
  | seqOverflow
  | badPayloadCrc
  deriving DecidableEq, Repr

inductive FrameOutcome where
  | clean
  | torn
  | corrupt (reason : CorruptReason)
  | batch (endSeq : Int) (payload : List Nat) (consumed : Nat)
  deriving DecidableEq, Repr

inductive ScanStatus where
  | clean
  | torn
  | corrupt (reason : CorruptReason)
  deriving DecidableEq, Repr

structure ScanReport where
  validBytes : Nat
  batches : List (Int × List Nat)
  nextSeq : Int
  status : ScanStatus
  deriving DecidableEq, Repr

def maxSigned64 : Int := Int.ofNat (2 ^ 63 - 1)

def decodeFrame (expectedDay expectedFirst : Int) (input : List Nat) : FrameOutcome :=
  if input.length = 0 then
    .clean
  else
    let n := min 4 input.length
    let pre := input.take n
    if pre ≠ magic.take n then
      .corrupt .invalidMagic
    else if input.length < JournalFrames.headerBytes then
      .torn
    else
      let header := input.take JournalFrames.metadataBytes
      let expectedHdrCrc := bytes 4 (metadataChecksum header).toNat
      if slice headerCrcField input ≠ expectedHdrCrc then
        .corrupt .badHeaderCrc
      else
        let d := unpack dayField header
        let seq := unpack seqField header
        let rows := unpack rowsField header
        let expectedPayCrc := slice payloadCrcField header
        if d ≠ expectedDay ∨ seq ≠ expectedFirst ∨ rows < 1 ∨ rows > Int.ofNat JournalFrames.maxRows then
          .corrupt .discontinuousOrInvalid
        else
          let endSeq := seq + rows
          if ¬ (seq < endSeq) ∨ maxSigned64 < endSeq then
            .corrupt .seqOverflow
          else
            let rowCount := rows.toNat
            let needed := JournalFrames.frameBytes rowCount
            if input.length < needed then
              .torn
            else
              let payload := (input.drop JournalFrames.headerBytes).take (JournalFrames.payloadBytes rowCount)
              if bytes 4 (metadataChecksum payload).toNat ≠ expectedPayCrc then
                .corrupt .badPayloadCrc
              else
                .batch endSeq payload needed

private theorem map_uint8_ofNat_toNat (xs : List UInt8) :
    (xs.map UInt8.toNat).map UInt8.ofNat = xs := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => simp [UInt8.ofNat_toNat, ih]

private theorem metadata_starts_with_magic (day first rows : Int) (crc : UInt32) :
    ∃ tail, metadata day first rows crc = magic ++ tail :=
  ⟨packSigned 8 day ++ packSigned 8 first ++ packSigned 4 rows ++ bytes 4 crc.toNat,
    by simp [metadata, List.append_assoc]⟩

private theorem fullFrame_starts_with_magic (day first rows : Int) (payload : List UInt8) :
    ∃ tail, fullFrame day first rows payload = magic ++ tail := by
  obtain ⟨t, ht⟩ := metadata_starts_with_magic day first rows (JournalCrc.checksum 0 payload)
  exact ⟨t ++ bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat ++
    payload.map UInt8.toNat, by simp [fullFrame, ht, List.append_assoc]⟩

private theorem fullFrame_header_len (day first rows : Int) (payload : List UInt8) :
    (metadata day first rows (JournalCrc.checksum 0 payload) ++
      bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat).length =
      JournalFrames.headerBytes := by
  simp [JournalFrames.headerBytes, JournalFrames.headerCrcBytes]

private theorem slice_headerCrc_append (day first rows : Int) (payload : List UInt8) (rest : List Nat) :
    slice headerCrcField (fullFrame day first rows payload ++ rest) =
      bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat := by
  have hfull : fullFrame day first rows payload ++ rest =
      metadata day first rows (JournalCrc.checksum 0 payload) ++
        bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat ++
        (payload.map UInt8.toNat ++ rest) := by
    simp [fullFrame, List.append_assoc]
  rw [hfull]
  exact slice_concat headerCrcField _ _ _ (by simp [headerCrcField])
    (by simp [headerCrcField, JournalFrames.headerCrcBytes])

private theorem metadata_take_append (day first rows : Int) (payload : List UInt8) (rest : List Nat) :
    (fullFrame day first rows payload ++ rest).take JournalFrames.metadataBytes =
      metadata day first rows (JournalCrc.checksum 0 payload) := by
  have hlen : JournalFrames.metadataBytes ≤ (fullFrame day first rows payload).length := by
    rw [full_frame_length]
    unfold JournalFrames.headerBytes JournalFrames.headerCrcBytes
    omega
  rw [List.take_append_of_le_length hlen, metadata_read_is_crc_input]

private theorem payload_take_append (day first rows : Int) (payload : List UInt8) (rest : List Nat) :
    ((fullFrame day first rows payload ++ rest).drop JournalFrames.headerBytes).take payload.length =
      payload.map UInt8.toNat := by
  have hfull : fullFrame day first rows payload ++ rest =
      (metadata day first rows (JournalCrc.checksum 0 payload) ++
        bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat) ++
        (payload.map UInt8.toNat ++ rest) := by
    simp [fullFrame, List.append_assoc]
  rw [hfull, ← fullFrame_header_len day first rows payload, List.drop_left]
  have hplen : (payload.map UInt8.toNat).length = payload.length := by simp
  rw [← hplen, List.take_left]

private theorem fits_rows_of_bounds {rows : Int} (hPos : 1 ≤ rows) (hMax : rows ≤ Int.ofNat JournalFrames.maxRows) :
    fitsWord 4 rows := by
  unfold fitsWord JournalFrames.maxRows at *
  have h2 : (256 : Nat) ^ 4 / 2 = 2147483648 := by decide
  rw [h2]
  simp only [Int.ofNat_eq_coe] at *
  omega

theorem decodeFrame_fullFrame_append
    (day first rows : Int) (payload : List UInt8) (rest : List Nat)
    (dayFits : fitsWord 8 day) (firstFits : fitsWord 8 first)
    (rowsPos : 1 ≤ rows) (rowsMax : rows ≤ Int.ofNat JournalFrames.maxRows)
    (seqOk : first + rows ≤ maxSigned64)
    (payLen : payload.length = JournalFrames.payloadBytes rows.toNat) :
    decodeFrame day first (fullFrame day first rows payload ++ rest) =
      .batch (first + rows) (payload.map UInt8.toNat) (JournalFrames.frameBytes rows.toNat) := by
  have hLenNe : (fullFrame day first rows payload ++ rest).length ≠ 0 := by
    simp [full_frame_length, JournalFrames.headerBytes, JournalFrames.metadataBytes, JournalFrames.headerCrcBytes]
  have hMagic : (fullFrame day first rows payload ++ rest).take (min 4 (fullFrame day first rows payload ++ rest).length) =
      magic.take (min 4 (fullFrame day first rows payload ++ rest).length) := by
    obtain ⟨t, ht⟩ := fullFrame_starts_with_magic day first rows payload
    rw [ht, List.append_assoc, List.take_append_of_le_length (by simp [magic])]
  have hHdrGe : JournalFrames.headerBytes ≤ (fullFrame day first rows payload ++ rest).length := by
    simp [full_frame_length]; omega
  have hNeededLe : JournalFrames.frameBytes rows.toNat ≤ (fullFrame day first rows payload ++ rest).length := by
    simp [full_frame_length, JournalFrames.frameBytes, payLen]
  have hRound := signed_metadata_roundtrip day first rows (JournalCrc.checksum 0 payload)
    dayFits firstFits (fits_rows_of_bounds rowsPos rowsMax)
  have hPayCrc : bytes 4 (metadataChecksum (payload.map UInt8.toNat)).toNat =
      slice payloadCrcField (metadata day first rows (JournalCrc.checksum 0 payload)) := by
    rw [extracts_payload_crc_bytes]
    unfold metadataChecksum
    rw [map_uint8_ofNat_toNat]
  have hMagicNe : ¬ ((fullFrame day first rows payload ++ rest).take
      (min 4 (fullFrame day first rows payload ++ rest).length) ≠
      magic.take (min 4 (fullFrame day first rows payload ++ rest).length)) := by
    rw [hMagic]; simp
  have hHdrCrcNe : ¬ (slice headerCrcField (fullFrame day first rows payload ++ rest) ≠
      bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat) := by
    rw [slice_headerCrc_append]; simp
  have hDis : ¬ (day ≠ day ∨ first ≠ first ∨ rows < 1 ∨ rows > Int.ofNat JournalFrames.maxRows) := by omega
  have hOv : ¬ (¬ (first < first + rows) ∨ maxSigned64 < first + rows) := by omega
  have hPayCrcNe : ¬ (bytes 4 (metadataChecksum (payload.map UInt8.toNat)).toNat ≠
      slice payloadCrcField (metadata day first rows (JournalCrc.checksum 0 payload))) := by
    rw [hPayCrc]; simp
  unfold decodeFrame
  simp only [hLenNe, ↓reduceIte, hMagicNe, Nat.not_lt_of_le hHdrGe,
    metadata_take_append, hHdrCrcNe, hRound.1, hRound.2.1, hRound.2.2,
    hDis, hOv, Nat.not_lt_of_le hNeededLe, ← payLen, payload_take_append, hPayCrcNe]

theorem decodeFrame_fullFrame_roundtrip
    (day first rows : Int) (payload : List UInt8)
    (dayFits : fitsWord 8 day) (firstFits : fitsWord 8 first)
    (rowsPos : 1 ≤ rows) (rowsMax : rows ≤ Int.ofNat JournalFrames.maxRows)
    (seqOk : first + rows ≤ maxSigned64)
    (payLen : payload.length = JournalFrames.payloadBytes rows.toNat) :
    decodeFrame day first (fullFrame day first rows payload) =
      .batch (first + rows) (payload.map UInt8.toNat) (JournalFrames.frameBytes rows.toNat) := by
  simpa using decodeFrame_fullFrame_append day first rows payload []
    dayFits firstFits rowsPos rowsMax seqOk payLen

private theorem take_take_eq (xs : List α) (m n : Nat) : (xs.take m).take n = xs.take (min m n) := by
  induction xs generalizing m n with
  | nil => simp
  | cons _ _ ih =>
    cases m with
    | zero => simp
    | succ m =>
      cases n with
      | zero => simp
      | succ n => simp [List.take, ih, Nat.succ_min_succ]

private theorem drop_take_eq (xs : List α) (m n : Nat) :
    (xs.take m).drop n = (xs.drop n).take (m - n) := by
  induction xs generalizing m n with
  | nil => simp
  | cons _ _ ih =>
    cases m with
    | zero => simp
    | succ m =>
      cases n with
      | zero => simp
      | succ n => simp [List.take, List.drop, ih]

private theorem length_take_le (xs : List α) (n : Nat) (h : n ≤ xs.length) :
    (xs.take n).length = n := by
  simp [List.length_take, Nat.min_eq_left h]

private theorem take_append_ge (xs ys : List α) (n : Nat) (h : xs.length ≤ n) :
    (xs ++ ys).take n = xs ++ ys.take (n - xs.length) := by
  induction xs generalizing n with
  | nil => simp
  | cons _ _ ih =>
    cases n with
    | zero => simp at h
    | succ n =>
      simp only [List.cons_append, List.take, List.length_cons] at h ⊢
      rw [Nat.succ_sub_succ, ih n (by omega)]

private theorem uint32_eq_of_toNat_eq {a b : UInt32} (h : a.toNat = b.toNat) : a = b := by
  rw [← UInt32.toBitVec_inj]
  exact BitVec.eq_of_toNat_eq h

theorem decodeFrame_prefix_of_fullFrame
    (day first rows : Int) (payload : List UInt8) (cut : Nat)
    (dayFits : fitsWord 8 day) (firstFits : fitsWord 8 first)
    (rowsPos : 1 ≤ rows) (rowsMax : rows ≤ Int.ofNat JournalFrames.maxRows)
    (seqOk : first + rows ≤ maxSigned64)
    (payLen : payload.length = JournalFrames.payloadBytes rows.toNat)
    (short : cut < JournalFrames.frameBytes rows.toNat) :
    decodeFrame day first ((fullFrame day first rows payload).take cut) =
      if cut = 0 then .clean else .torn := by
  have hFullLen : (fullFrame day first rows payload).length = JournalFrames.frameBytes rows.toNat := by
    rw [full_frame_length, payLen, JournalFrames.frameBytes]
  have hCutLen : ((fullFrame day first rows payload).take cut).length = cut :=
    length_take_le _ cut (by omega)
  by_cases hZero : cut = 0
  · subst hZero
    simp [decodeFrame]
  · simp only [hZero, ↓reduceIte]
    have hMagic : ((fullFrame day first rows payload).take cut).take (min 4 cut) =
        magic.take (min 4 cut) := by
      obtain ⟨t, ht⟩ := fullFrame_starts_with_magic day first rows payload
      rw [take_take_eq, Nat.min_eq_right (Nat.min_le_right 4 cut), ht,
        List.take_append_of_le_length (by simp [magic]; omega)]
    have hMagicNe : ¬ (((fullFrame day first rows payload).take cut).take (min 4 cut) ≠
        magic.take (min 4 cut)) := by
      rw [hMagic]; simp
    by_cases hHdr : cut < JournalFrames.headerBytes
    · unfold decodeFrame
      simp only [hCutLen, hZero, ↓reduceIte, hMagicNe, hHdr]
    · have hHdrGe : JournalFrames.headerBytes ≤ cut := Nat.le_of_not_lt hHdr
      have hMetaTake : ((fullFrame day first rows payload).take cut).take JournalFrames.metadataBytes =
          metadata day first rows (JournalCrc.checksum 0 payload) := by
        have hMetaLe : JournalFrames.metadataBytes ≤ cut := by
          unfold JournalFrames.headerBytes JournalFrames.headerCrcBytes at hHdrGe; omega
        rw [take_take_eq, Nat.min_eq_right hMetaLe, metadata_read_is_crc_input]
      have hSliceHdr : slice headerCrcField ((fullFrame day first rows payload).take cut) =
          bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat := by
        unfold slice
        rw [drop_take_eq, take_take_eq,
          Nat.min_eq_right (by simp [headerCrcField, JournalFrames.headerBytes] at hHdrGe ⊢; omega)]
        exact header_crc_is_the_next_word day first rows payload
      have hRound := signed_metadata_roundtrip day first rows (JournalCrc.checksum 0 payload)
        dayFits firstFits (fits_rows_of_bounds rowsPos rowsMax)
      have hHdrCrcNe : ¬ (slice headerCrcField ((fullFrame day first rows payload).take cut) ≠
          bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat) := by
        rw [hSliceHdr]; simp
      have hDis : ¬ (day ≠ day ∨ first ≠ first ∨ rows < 1 ∨ rows > Int.ofNat JournalFrames.maxRows) := by omega
      have hOv : ¬ (¬ (first < first + rows) ∨ maxSigned64 < first + rows) := by omega
      unfold decodeFrame
      simp only [hCutLen, hZero, ↓reduceIte, hMagicNe, hHdr,
        hMetaTake, hHdrCrcNe, hRound.1, hRound.2.1, hRound.2.2, hDis, hOv, short]

theorem decodeFrame_rejects_corrupt_header_crc
    (day first rows : Int) (payload : List UInt8) (badCrc : List Nat)
    (crcLen : badCrc.length = JournalFrames.headerCrcBytes)
    (corrupt : badCrc ≠ bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat) :
    let meta := metadata day first rows (JournalCrc.checksum 0 payload)
    decodeFrame day first (meta ++ badCrc ++ payload.map UInt8.toNat) = .corrupt .badHeaderCrc := by
  dsimp only
  have hLenNe : (metadata day first rows (JournalCrc.checksum 0 payload) ++ badCrc ++ payload.map UInt8.toNat).length ≠ 0 := by
    simp [crcLen, JournalFrames.headerCrcBytes]
  have hMagic : (metadata day first rows (JournalCrc.checksum 0 payload) ++ badCrc ++ payload.map UInt8.toNat).take
      (min 4 (metadata day first rows (JournalCrc.checksum 0 payload) ++ badCrc ++ payload.map UInt8.toNat).length) =
      magic.take (min 4 (metadata day first rows (JournalCrc.checksum 0 payload) ++ badCrc ++ payload.map UInt8.toNat).length) := by
    obtain ⟨t, ht⟩ := metadata_starts_with_magic day first rows (JournalCrc.checksum 0 payload)
    rw [ht, List.append_assoc, List.append_assoc, List.take_append_of_le_length (by simp [magic])]
  have hHdrGe : JournalFrames.headerBytes ≤
      (metadata day first rows (JournalCrc.checksum 0 payload) ++ badCrc ++ payload.map UInt8.toNat).length := by
    simp [JournalFrames.headerBytes, JournalFrames.headerCrcBytes, crcLen]
  have hTakeMeta : (metadata day first rows (JournalCrc.checksum 0 payload) ++ badCrc ++ payload.map UInt8.toNat).take
      JournalFrames.metadataBytes = metadata day first rows (JournalCrc.checksum 0 payload) := by
    rw [List.append_assoc, ← metadata_length day first rows (JournalCrc.checksum 0 payload), List.take_left]
  have hSlice : slice headerCrcField (metadata day first rows (JournalCrc.checksum 0 payload) ++ badCrc ++ payload.map UInt8.toNat) =
      badCrc :=
    slice_concat headerCrcField _ badCrc _ (by simp [headerCrcField]) (by simp [headerCrcField, crcLen])
  have hMagicNe : ¬ ((metadata day first rows (JournalCrc.checksum 0 payload) ++ badCrc ++ payload.map UInt8.toNat).take
      (min 4 (metadata day first rows (JournalCrc.checksum 0 payload) ++ badCrc ++ payload.map UInt8.toNat).length) ≠
      magic.take (min 4 (metadata day first rows (JournalCrc.checksum 0 payload) ++ badCrc ++ payload.map UInt8.toNat).length)) := by
    rw [hMagic]; simp
  unfold decodeFrame
  simp only [hLenNe, ↓reduceIte, hMagicNe, Nat.not_lt_of_le hHdrGe, hTakeMeta, hSlice, if_pos corrupt]

theorem decodeFrame_rejects_corrupt_payload_crc
    (day first rows : Int) (payload : List UInt8) (badPayCrc : UInt32)
    (dayFits : fitsWord 8 day) (firstFits : fitsWord 8 first)
    (rowsPos : 1 ≤ rows) (rowsMax : rows ≤ Int.ofNat JournalFrames.maxRows)
    (seqOk : first + rows ≤ maxSigned64)
    (payLen : payload.length = JournalFrames.payloadBytes rows.toNat)
    (corrupt : badPayCrc ≠ JournalCrc.checksum 0 payload) :
    let meta := metadata day first rows badPayCrc
    let frame := meta ++ bytes 4 (metadataChecksum meta).toNat ++ payload.map UInt8.toNat
    decodeFrame day first frame = .corrupt .badPayloadCrc := by
  dsimp only
  have hLenNe : (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).length ≠ 0 := by
    simp
  have hMagic : (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).take
      (min 4 (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).length) =
      magic.take (min 4 (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).length) := by
    obtain ⟨t, ht⟩ := metadata_starts_with_magic day first rows badPayCrc
    rw [ht, List.append_assoc, List.append_assoc, List.take_append_of_le_length (by simp [magic])]
  have hHdrGe : JournalFrames.headerBytes ≤
      (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).length := by
    simp [JournalFrames.headerBytes, JournalFrames.headerCrcBytes]
  have hTakeMeta : (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).take
      JournalFrames.metadataBytes = metadata day first rows badPayCrc := by
    rw [List.append_assoc, ← metadata_length day first rows badPayCrc, List.take_left]
  have hSliceHdr : slice headerCrcField
      (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat) =
      bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat :=
    slice_concat headerCrcField _ _ _ (by simp [headerCrcField]) (by simp [headerCrcField, JournalFrames.headerCrcBytes])
  have hRound := signed_metadata_roundtrip day first rows badPayCrc
    dayFits firstFits (fits_rows_of_bounds rowsPos rowsMax)
  have hNeededLe : JournalFrames.frameBytes rows.toNat ≤
      (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).length := by
    simp [JournalFrames.frameBytes, JournalFrames.headerBytes, JournalFrames.headerCrcBytes, metadata_length, payLen]
    omega
  have hDropPay : ((metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).drop
      JournalFrames.headerBytes).take (JournalFrames.payloadBytes rows.toNat) = payload.map UInt8.toNat := by
    have hdrSize : (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat).length =
        JournalFrames.headerBytes := by
      simp [JournalFrames.headerBytes, JournalFrames.headerCrcBytes, metadata_length]
    rw [← hdrSize, List.drop_left, ← payLen]
    have hplen : (payload.map UInt8.toNat).length = payload.length := by simp
    rw [← hplen, List.take_length]
  have hCrcNe : bytes 4 (metadataChecksum (payload.map UInt8.toNat)).toNat ≠
      slice payloadCrcField (metadata day first rows badPayCrc) := by
    rw [extracts_payload_crc_bytes]
    unfold metadataChecksum
    rw [map_uint8_ofNat_toNat]
    intro hEq
    have hMag := congrArg JournalWords.magnitude hEq
    rw [JournalWords.magnitude_of_bytes 4 _ (UInt32.toNat_lt _),
      JournalWords.magnitude_of_bytes 4 _ (UInt32.toNat_lt _)] at hMag
    exact corrupt (uint32_eq_of_toNat_eq hMag.symm)
  have hMagicNe : ¬ ((metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).take
      (min 4 (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).length) ≠
      magic.take (min 4 (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat).length)) := by
    rw [hMagic]; simp
  have hHdrCrcNe : ¬ (slice headerCrcField
      (metadata day first rows badPayCrc ++ bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat ++ payload.map UInt8.toNat) ≠
      bytes 4 (metadataChecksum (metadata day first rows badPayCrc)).toNat) := by
    rw [hSliceHdr]; simp
  have hDis : ¬ (day ≠ day ∨ first ≠ first ∨ rows < 1 ∨ rows > Int.ofNat JournalFrames.maxRows) := by omega
  have hOv : ¬ (¬ (first < first + rows) ∨ maxSigned64 < first + rows) := by omega
  unfold decodeFrame
  simp only [hLenNe, ↓reduceIte, hMagicNe, Nat.not_lt_of_le hHdrGe,
    hTakeMeta, hHdrCrcNe, hRound.1, hRound.2.1, hRound.2.2,
    hDis, hOv, Nat.not_lt_of_le hNeededLe, hDropPay, if_pos hCrcNe]

theorem decodeFrame_rejects_discontinuous_seq
    (expectedDay expectedFirst day first rows : Int) (payload : List UInt8)
    (dayFits : fitsWord 8 day) (firstFits : fitsWord 8 first) (rowsFits : fitsWord 4 rows)
    (bad : day ≠ expectedDay ∨ first ≠ expectedFirst ∨ rows < 1 ∨ rows > Int.ofNat JournalFrames.maxRows) :
    decodeFrame expectedDay expectedFirst (fullFrame day first rows payload) =
      .corrupt .discontinuousOrInvalid := by
  have hLenNe : (fullFrame day first rows payload).length ≠ 0 := by
    simp [full_frame_length, JournalFrames.headerBytes, JournalFrames.metadataBytes, JournalFrames.headerCrcBytes]
  have hMagic : (fullFrame day first rows payload).take (min 4 (fullFrame day first rows payload).length) =
      magic.take (min 4 (fullFrame day first rows payload).length) := by
    obtain ⟨t, ht⟩ := fullFrame_starts_with_magic day first rows payload
    rw [ht, List.take_append_of_le_length (by simp [magic])]
  have hHdrGe : JournalFrames.headerBytes ≤ (fullFrame day first rows payload).length := by
    simp [full_frame_length]
  have hRound := signed_metadata_roundtrip day first rows (JournalCrc.checksum 0 payload)
    dayFits firstFits rowsFits
  have hMagicNe : ¬ ((fullFrame day first rows payload).take (min 4 (fullFrame day first rows payload).length) ≠
      magic.take (min 4 (fullFrame day first rows payload).length)) := by
    rw [hMagic]; simp
  have hHdrCrcNe : ¬ (slice headerCrcField (fullFrame day first rows payload) ≠
      bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat) := by
    rw [header_crc_is_the_next_word]; simp
  unfold decodeFrame
  simp only [hLenNe, ↓reduceIte, hMagicNe, Nat.not_lt_of_le hHdrGe, metadata_read_is_crc_input,
    hHdrCrcNe, hRound.1, hRound.2.1, hRound.2.2, bad]

theorem decodeFrame_rejects_overflow
    (day first rows : Int) (payload : List UInt8)
    (dayFits : fitsWord 8 day) (firstFits : fitsWord 8 first)
    (rowsPos : 1 ≤ rows) (rowsMax : rows ≤ Int.ofNat JournalFrames.maxRows)
    (overflow : maxSigned64 < first + rows) :
    decodeFrame day first (fullFrame day first rows payload) = .corrupt .seqOverflow := by
  have hLenNe : (fullFrame day first rows payload).length ≠ 0 := by
    simp [full_frame_length, JournalFrames.headerBytes, JournalFrames.metadataBytes, JournalFrames.headerCrcBytes]
  have hMagic : (fullFrame day first rows payload).take (min 4 (fullFrame day first rows payload).length) =
      magic.take (min 4 (fullFrame day first rows payload).length) := by
    obtain ⟨t, ht⟩ := fullFrame_starts_with_magic day first rows payload
    rw [ht, List.take_append_of_le_length (by simp [magic])]
  have hHdrGe : JournalFrames.headerBytes ≤ (fullFrame day first rows payload).length := by
    simp [full_frame_length]
  have hRound := signed_metadata_roundtrip day first rows (JournalCrc.checksum 0 payload)
    dayFits firstFits (fits_rows_of_bounds rowsPos rowsMax)
  have hMagicNe : ¬ ((fullFrame day first rows payload).take (min 4 (fullFrame day first rows payload).length) ≠
      magic.take (min 4 (fullFrame day first rows payload).length)) := by
    rw [hMagic]; simp
  have hHdrCrcNe : ¬ (slice headerCrcField (fullFrame day first rows payload) ≠
      bytes 4 (metadataChecksum (metadata day first rows (JournalCrc.checksum 0 payload))).toNat) := by
    rw [header_crc_is_the_next_word]; simp
  have hDis : ¬ (day ≠ day ∨ first ≠ first ∨ rows < 1 ∨ rows > Int.ofNat JournalFrames.maxRows) := by omega
  unfold decodeFrame
  simp only [hLenNe, ↓reduceIte, hMagicNe, Nat.not_lt_of_le hHdrGe, metadata_read_is_crc_input,
    hHdrCrcNe, hRound.1, hRound.2.1, hRound.2.2, hDis, overflow, or_true]

def scanBytesLoop (expectedDay : Int) :
    Nat → Int → Nat → List Nat → List (Int × List Nat) → ScanReport
  | 0, nextSeq, validBytes, _, acc =>
    ⟨validBytes, acc.reverse, nextSeq, .clean⟩
  | fuel + 1, nextSeq, validBytes, input, acc =>
    match decodeFrame expectedDay nextSeq input with
    | .clean => ⟨validBytes, acc.reverse, nextSeq, .clean⟩
    | .torn => ⟨validBytes, acc.reverse, nextSeq, .torn⟩
    | .corrupt reason => ⟨validBytes, acc.reverse, nextSeq, .corrupt reason⟩
    | .batch endSeq payload consumed =>
      if consumed = 0 then
        ⟨validBytes, acc.reverse, nextSeq, .corrupt .discontinuousOrInvalid⟩
      else
        scanBytesLoop expectedDay fuel endSeq (validBytes + consumed)
          (input.drop consumed) ((nextSeq, payload) :: acc)

def scanBytes (expectedDay firstSeq : Int) (input : List Nat) : ScanReport :=
  scanBytesLoop expectedDay input.length firstSeq 0 input []

structure EncodedBatch where
  rows : Nat
  payload : List UInt8

def encodedStream (day first : Int) : List EncodedBatch → List Nat
  | [] => []
  | b :: rest => fullFrame day first b.rows b.payload ++ encodedStream day (first + b.rows) rest

def ValidBatch (b : EncodedBatch) : Prop :=
  0 < b.rows ∧ b.rows ≤ JournalFrames.maxRows ∧ b.payload.length = JournalFrames.payloadBytes b.rows

def ValidStream (day first : Int) : List EncodedBatch → Prop
  | [] => fitsWord 8 day ∧ fitsWord 8 first
  | b :: rest => ValidBatch b ∧ fitsWord 8 first ∧ first + b.rows ≤ maxSigned64 ∧
      ValidStream day (first + b.rows) rest

def expectedBatches (first : Int) : List EncodedBatch → List (Int × List Nat)
  | [] => []
  | b :: rest => (first, b.payload.map UInt8.toNat) :: expectedBatches (first + b.rows) rest

def streamRows : List EncodedBatch → Nat
  | [] => 0
  | b :: rest => b.rows + streamRows rest

def streamCut (first : Int) (batches : List EncodedBatch) (cut validBytes : Nat)
    (acc : List (Int × List Nat)) : ScanReport :=
  match batches with
  | [] => ⟨validBytes, acc.reverse, first, .clean⟩
  | b :: rest =>
    let fb := JournalFrames.frameBytes b.rows
    if cut < fb then
      ⟨validBytes, acc.reverse, first, if cut = 0 then .clean else .torn⟩
    else
      streamCut (first + b.rows) rest (cut - fb) (validBytes + fb)
        ((first, b.payload.map UInt8.toNat) :: acc)

private theorem scanBytesLoop_encodedStream_cut
    (day first : Int) (batches : List EncodedBatch) (cut validBytes : Nat)
    (acc : List (Int × List Nat)) (fuel : Nat)
    (hDay : fitsWord 8 day) (hStream : ValidStream day first batches)
    (hCut : cut ≤ (encodedStream day first batches).length)
    (hFuel : ((encodedStream day first batches).take cut).length ≤ fuel) :
    scanBytesLoop day fuel first validBytes ((encodedStream day first batches).take cut) acc =
      streamCut first batches cut validBytes acc := by
  induction batches generalizing first cut validBytes acc fuel with
  | nil =>
    have hZero : cut = 0 := Nat.eq_zero_of_le_zero (by simpa [encodedStream] using hCut)
    subst hZero
    cases fuel with
    | zero => rfl
    | succ _ => simp [scanBytesLoop, streamCut, decodeFrame]
  | cons b rest ih =>
    rcases hStream with ⟨⟨hbPos, hbMax, hbLen⟩, hFirstFits, hSeqOk, hRest⟩
    have hFrameLen : (fullFrame day first b.rows b.payload).length = JournalFrames.frameBytes b.rows := by
      rw [full_frame_length, hbLen, JournalFrames.frameBytes]
    have hPos : 0 < JournalFrames.frameBytes b.rows := by
      unfold JournalFrames.frameBytes JournalFrames.headerBytes JournalFrames.headerCrcBytes
      omega
    have hToNat : (b.rows : Int).toNat = b.rows := rfl
    by_cases hCutZero : cut = 0
    · subst hCutZero
      cases fuel with
      | zero => simp [scanBytesLoop, streamCut, hPos]
      | succ f => simp [scanBytesLoop, streamCut, decodeFrame, hPos]
    · have hNonzeroFuel : ∃ fuel', fuel = fuel' + 1 := by
        cases fuel with
        | zero =>
          rw [length_take_le _ cut hCut] at hFuel
          omega
        | succ f => exact ⟨f, rfl⟩
      obtain ⟨f, rfl⟩ := hNonzeroFuel
      by_cases hShort : cut < JournalFrames.frameBytes b.rows
      · have hTake : ((encodedStream day first (b :: rest)).take cut) =
            (fullFrame day first b.rows b.payload).take cut := by
          simp only [encodedStream]
          exact List.take_append_of_le_length (by omega)
        have hDec := decodeFrame_prefix_of_fullFrame day first b.rows b.payload cut
          hDay hFirstFits (by omega) (Int.ofNat_le.mpr hbMax) hSeqOk (by simpa using hbLen) (by simpa using hShort)
        simp only [scanBytesLoop, hTake, hDec, hCutZero, ↓reduceIte, streamCut, hShort]
      · have hGe : JournalFrames.frameBytes b.rows ≤ cut := Nat.le_of_not_lt hShort
        have hTakeAppend : (encodedStream day first (b :: rest)).take cut =
            fullFrame day first b.rows b.payload ++
              (encodedStream day (first + b.rows) rest).take (cut - JournalFrames.frameBytes b.rows) := by
          simp only [encodedStream]
          rw [take_append_ge _ _ cut (by omega), hFrameLen]
        have hDec := decodeFrame_fullFrame_append day first b.rows b.payload
          ((encodedStream day (first + b.rows) rest).take (cut - JournalFrames.frameBytes b.rows))
          hDay hFirstFits (by omega) (Int.ofNat_le.mpr hbMax) hSeqOk (by simpa using hbLen)
        have hDropAppend : ((encodedStream day first (b :: rest)).take cut).drop (JournalFrames.frameBytes b.rows) =
            (encodedStream day (first + b.rows) rest).take (cut - JournalFrames.frameBytes b.rows) := by
          rw [hTakeAppend, ← hFrameLen, List.drop_left]
        have hCutRest : cut - JournalFrames.frameBytes b.rows ≤ (encodedStream day (first + b.rows) rest).length := by
          simp only [encodedStream, List.length_append, hFrameLen] at hCut
          omega
        have hFuelRest : ((encodedStream day (first + b.rows) rest).take (cut - JournalFrames.frameBytes b.rows)).length ≤ f := by
          rw [length_take_le _ _ hCutRest]
          rw [length_take_le _ _ hCut] at hFuel
          omega
        simp only [scanBytesLoop, hTakeAppend, hToNat, hDec, Nat.ne_of_gt hPos, ↓reduceIte, streamCut, hShort]
        rw [← hTakeAppend, hDropAppend]
        exact ih (first + b.rows) (cut - JournalFrames.frameBytes b.rows)
          (validBytes + JournalFrames.frameBytes b.rows) ((first, b.payload.map UInt8.toNat) :: acc)
          f hRest hCutRest hFuelRest

theorem scanBytes_encodedStream_cut
    (day first : Int) (batches : List EncodedBatch) (cut : Nat)
    (hDay : fitsWord 8 day) (hStream : ValidStream day first batches)
    (hCut : cut ≤ (encodedStream day first batches).length) :
    scanBytes day first ((encodedStream day first batches).take cut) =
      streamCut first batches cut 0 [] := by
  exact scanBytesLoop_encodedStream_cut day first batches cut 0 [] _ hDay hStream hCut (Nat.le_refl _)

theorem encodedStream_append (day first : Int) (xs ys : List EncodedBatch) :
    encodedStream day first (xs ++ ys) =
      encodedStream day first xs ++ encodedStream day (first + Int.ofNat (streamRows xs)) ys := by
  induction xs generalizing first with
  | nil => simp [encodedStream, streamRows]
  | cons b rest ih =>
    simp only [List.cons_append, encodedStream, streamRows, List.append_assoc]
    congr 1
    rw [ih (first + b.rows)]
    have hSum : first + b.rows + Int.ofNat (streamRows rest) = first + Int.ofNat (b.rows + streamRows rest) := by
      simp only [Int.ofNat_eq_coe]; omega
    rw [hSum]

theorem streamCut_append_pending (day first : Int) (durable : List EncodedBatch)
    (pending : EncodedBatch) (partialBytes validBytes : Nat) (acc : List (Int × List Nat))
    (hStream : ValidStream day first durable)
    (hShort : partialBytes < JournalFrames.frameBytes pending.rows) (hPos : 0 < partialBytes) :
    streamCut first (durable ++ [pending]) ((encodedStream day first durable).length + partialBytes) validBytes acc =
      ⟨validBytes + (encodedStream day first durable).length,
       acc.reverse ++ expectedBatches first durable,
       first + Int.ofNat (streamRows durable),
       .torn⟩ := by
  induction durable generalizing first validBytes acc with
  | nil =>
    have hNe : partialBytes ≠ 0 := Nat.ne_of_gt hPos
    simp [encodedStream, streamCut, streamRows, expectedBatches, hShort, hNe]
  | cons b rest ih =>
    rcases hStream with ⟨⟨_, _, hbLen⟩, _, _, hRest⟩
    have hFrameLen : (fullFrame day first b.rows b.payload).length = JournalFrames.frameBytes b.rows := by
      rw [full_frame_length, hbLen, JournalFrames.frameBytes]
    have hNotShort : ¬ ((fullFrame day first b.rows b.payload ++ encodedStream day (first + b.rows) rest).length + partialBytes <
        JournalFrames.frameBytes b.rows) := by
      rw [List.length_append, hFrameLen]
      omega
    have hSub : (fullFrame day first b.rows b.payload ++ encodedStream day (first + b.rows) rest).length + partialBytes - JournalFrames.frameBytes b.rows =
        (encodedStream day (first + b.rows) rest).length + partialBytes := by
      rw [List.length_append, hFrameLen]
      omega
    simp only [List.cons_append, streamCut, encodedStream, hNotShort, ↓reduceIte]
    rw [hSub, ih (first + b.rows) (validBytes + JournalFrames.frameBytes b.rows)
      ((first, b.payload.map UInt8.toNat) :: acc) hRest]
    simp only [List.length_append, hFrameLen, streamRows, expectedBatches, List.reverse_cons,
      List.append_assoc, ScanReport.mk.injEq, and_true]
    exact ⟨by omega, rfl, by simp only [Int.ofNat_eq_coe, Int.natCast_add]; omega⟩

end KlongSpec.Kgt2Header
