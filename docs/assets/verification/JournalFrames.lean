import Init

namespace KlongSpec.JournalFrames

-- KGT2 stores magic, day, first sequence, row count and payload CRC in the
-- first read. The header CRC is a separate four-byte read at offset 28.
def metadataFields : List (Nat × Nat) := [(0, 4), (4, 8), (12, 8), (20, 4), (24, 4)]
def metadataBytes : Nat := 28
def headerCrcBytes : Nat := 4
def headerBytes : Nat := metadataBytes + headerCrcBytes
def maxRows : Nat := 8388604
def maxCoordinate : Nat := 2 ^ 63 - 1
def payloadBytes (rows : Nat) : Nat := 4 * 8 * rows
def frameBytes (rows : Nat) : Nat := headerBytes + payloadBytes rows

theorem metadata_fields_fit (offset width : Nat)
    (field : (offset, width) ∈ metadataFields) : offset + width ≤ metadataBytes := by
  simp [metadataFields] at field
  unfold metadataBytes
  omega

theorem bounded_frame_leaves_envelope_space (rows : Nat) (allowed : rows ≤ maxRows) :
    frameBytes rows + 96 ≤ 2 ^ 28 := by
  unfold frameBytes headerBytes metadataBytes headerCrcBytes payloadBytes
  unfold maxRows at allowed
  omega

-- This is the i64 value of the journal decoder's machine addition.
def signedEnd (first rows : Nat) : Int :=
  let word := (first + rows) % 2 ^ 64
  if word ≤ maxCoordinate then (word : Int) else (word : Int) - 2 ^ 64

theorem positive_end_guard (first rows : Nat) (coordinate : first ≤ maxCoordinate)
    (nonempty : 0 < rows) (allowed : rows ≤ maxRows) :
    (first : Int) < signedEnd first rows ↔ first + rows ≤ maxCoordinate := by
  have wordFits : first + rows < 2 ^ 64 := by
    unfold maxCoordinate at coordinate
    unfold maxRows at allowed
    omega
  unfold signedEnd
  rw [Nat.mod_eq_of_lt wordFits]
  by_cases sumFits : first + rows ≤ maxCoordinate
  · simp [sumFits]
    omega
  · have negative : (first + rows : Int) - 2 ^ 64 < 0 := by omega
    simp only [sumFits, if_false, iff_false]
    omega

inductive ReadState where
  | clean
  | torn
  | complete
  deriving DecidableEq, Repr

-- Prefix of a valid frame, with successful I/O from a stationary file.
-- In particular, magic, day, sequence, row count and CRC checks succeed
-- whenever their complete data is available.
def frameState (rows available : Nat) : ReadState :=
  if min available metadataBytes = 0 then .clean
  else if min available metadataBytes < metadataBytes then .torn
  else if min (available - metadataBytes) headerCrcBytes < headerCrcBytes then .torn
  else if available - headerBytes < payloadBytes rows then .torn
  else .complete

theorem frame_state_of_length (rows available : Nat) :
    frameState rows available =
      if available = 0 then .clean
      else if available < frameBytes rows then .torn else .complete := by
  unfold frameState frameBytes headerBytes metadataBytes headerCrcBytes payloadBytes
  by_cases zero : available = 0
  · simp [zero]
  by_cases metadataShort : available < 28
  · have short : available < 28 + 4 + 4 * 8 * rows := by omega
    simp [Nat.min_eq_left (Nat.le_of_lt metadataShort), zero, metadataShort, short]
  · have metadataFull : 28 ≤ available := by omega
    by_cases crcShort : available - 28 < 4
    · have short : available < 28 + 4 + 4 * 8 * rows := by omega
      simp [Nat.min_eq_right metadataFull, Nat.min_eq_left (Nat.le_of_lt crcShort), zero, crcShort, short]
    · have crcFull : 4 ≤ available - 28 := by omega
      have remaining : (available - (28 + 4) < 4 * 8 * rows) ↔
          (available < 28 + 4 + 4 * 8 * rows) := by omega
      simp [Nat.min_eq_right metadataFull, Nat.min_eq_right crcFull, zero, remaining]

def encodedBytes : List Nat → Nat
  | [] => 0
  | rows :: tail => frameBytes rows + encodedBytes tail

-- The first component retains the row count of each emitted batch.
-- Summing it and adding the start gives the scanner's next sequence.
def scanCut : List Nat → Nat → List Nat × ReadState
  | [], _ => ([], .clean)
  | rows :: tail, available =>
    match frameState rows available with
    | .clean => ([], .clean)
    | .torn => ([], .torn)
    | .complete =>
      let rest := scanCut tail (available - frameBytes rows)
      (rows :: rest.1, rest.2)

theorem scan_complete_prefix (done rest : List Nat) (available : Nat) :
    scanCut (done ++ rest) (encodedBytes done + available) =
      (done ++ (scanCut rest available).1, (scanCut rest available).2) := by
  induction done with
  | nil => simp [encodedBytes]
  | cons rows done ih =>
    simp only [List.cons_append, encodedBytes, Nat.add_assoc]
    have full : frameState rows (frameBytes rows + (encodedBytes done + available)) = .complete := by
      rw [frame_state_of_length]
      have nonempty : frameBytes rows + (encodedBytes done + available) ≠ 0 := by
        unfold frameBytes headerBytes metadataBytes headerCrcBytes
        omega
      simp [nonempty]
    simp only [scanCut, full, Nat.add_sub_cancel_left]
    rw [ih]

theorem scan_partial_next_frame (done tail : List Nat) (rows within : Nat)
    (short : within < frameBytes rows) :
    scanCut (done ++ rows :: tail) (encodedBytes done + within) =
      (done, if within = 0 then .clean else .torn) := by
  rw [scan_complete_prefix]
  by_cases empty : within = 0 <;>
    simp [scanCut, frame_state_of_length, short, empty]

theorem scan_complete_history (history : List Nat) :
    scanCut history (encodedBytes history) = (history, .clean) := by
  simpa [scanCut] using scan_complete_prefix history [] 0

-- Any cut at or before the end of a finite history is either its end or
-- precisely a complete prefix and one partial next frame. A zero-byte
-- partial next frame represents the boundary between the two records.
theorem every_cut (history : List Nat) (cut : Nat) (fits : cut ≤ encodedBytes history) :
    cut = encodedBytes history ∨
      ∃ done rows tail within, history = done ++ rows :: tail ∧
        cut = encodedBytes done + within ∧ within < frameBytes rows := by
  induction history generalizing cut with
  | nil => exact Or.inl (Nat.eq_zero_of_le_zero fits)
  | cons rows tail ih =>
    by_cases short : cut < frameBytes rows
    · exact Or.inr ⟨[], rows, tail, cut, rfl, by simp [encodedBytes], short⟩
    · simp only [encodedBytes] at fits ⊢
      have remaining : cut - frameBytes rows ≤ encodedBytes tail := by omega
      rcases ih _ remaining with last | ⟨done, next, tail', within, shape, length, range⟩
      · exact Or.inl (by omega)
      · refine Or.inr ⟨rows :: done, next, tail', within, ?_, ?_, range⟩
        · simp [shape]
        · simp only [encodedBytes]; omega

-- After a failed sync, any prefix of the last valid frame might survive.
-- The scanner's batch count selects payloads in their original order.
theorem failed_sync_retained_rows {Row : Type} (durable : List (List Row))
    (pending : List Row) (retained : Nat) (fits : retained ≤ frameBytes pending.length) :
    let batches := durable ++ [pending]
    let report := scanCut (batches.map List.length)
      (encodedBytes (durable.map List.length) + retained)
    (batches.take report.1.length).flatten =
      (if retained = frameBytes pending.length then batches.flatten else durable.flatten) ∧
    report.2 = (if retained = frameBytes pending.length ∨ retained = 0 then .clean else .torn) := by
  dsimp only
  simp only [List.map_append, List.map_cons, List.map_nil]
  by_cases full : retained = frameBytes pending.length
  · subst retained
    rw [scan_complete_prefix]
    have last := scan_complete_history [pending.length]
    simp only [encodedBytes, Nat.add_zero] at last
    have takeAll : (durable ++ [pending]).take (durable ++ [pending]).length = _ := List.take_length
    simp only [List.length_append, List.length_cons, List.length_nil] at takeAll
    simp [last, takeAll]
  · have short : retained < frameBytes pending.length := by omega
    rw [scan_partial_next_frame _ [] _ _ short]
    simp [full]

end KlongSpec.JournalFrames
