import Init

namespace KlongSpec.JournalCrc

-- Reflected IEEE CRC-32. Each octet enters low bit first.
def bitStep (crc : UInt32) : UInt32 :=
  (crc >>> 1) ^^^ (if crc &&& 1 == 0 then 0 else 0xedb88320)

def bits : Nat → UInt32 → UInt32
  | 0, crc => crc
  | n + 1, crc => bits n (bitStep crc)

def rawByte (crc : UInt32) (byte : UInt8) : UInt32 :=
  bits 8 (crc ^^^ byte.toUInt32)

def byteStep (seed : UInt32) (byte : UInt8) : UInt32 :=
  ~~~(rawByte (~~~seed) byte)

def checksum (seed : UInt32) (bytes : List UInt8) : UInt32 :=
  bytes.foldl byteStep seed

-- Complementing at each model step agrees with complementing only at the
-- beginning and end of a bytewise update.
theorem checksum_eq_raw_fold (seed : UInt32) (bytes : List UInt8) :
    checksum seed bytes = ~~~(bytes.foldl rawByte (~~~seed)) := by
  induction bytes generalizing seed with
  | nil => simp [checksum]
  | cons byte rest ih =>
    simp only [checksum, List.foldl_cons] at ih ⊢
    rw [ih]
    simp [byteStep]

theorem checksum_append (seed : UInt32) (left right : List UInt8) :
    checksum seed (left ++ right) = checksum (checksum seed left) right :=
  List.foldl_append

def checksumChunks (seed : UInt32) (parts : List (List UInt8)) : UInt32 :=
  parts.foldl checksum seed

theorem checksum_chunks (seed : UInt32) (parts : List (List UInt8)) :
    checksumChunks seed parts = checksum seed parts.flatten := by
  induction parts generalizing seed with
  | nil => rfl
  | cons part parts ih =>
    simp only [checksumChunks, List.foldl_cons] at ih ⊢
    simp [List.flatten_cons, checksum_append, ih]

set_option maxRecDepth 4096 in
theorem reference_vector :
    checksum 0 [49, 50, 51, 52, 53, 54, 55, 56, 57] = 0xcbf43926 := by decide

abbrev Update := UInt32 → List UInt8 → UInt32

def ReadsPrefix (width : Nat) (update : Update) : Prop :=
  ∀ seed bytes, width ≤ bytes.length → update seed bytes = (bytes.take width).foldl rawByte seed

-- Model a fixed number of consecutive fold_16 calls with their slice advances.
def foldBlocks (advance : Nat) (block : Update) : Nat → Update
  | 0, seed, _ => seed
  | n + 1, seed, bytes =>
      foldBlocks advance block n (block seed bytes) (bytes.drop advance)

theorem foldBlocks_eq (advance : Nat) (block : Update)
    (correct : ReadsPrefix advance block) (n : Nat) :
    ReadsPrefix (n * advance) (foldBlocks advance block n) := by
  induction n with
  | zero => simp [ReadsPrefix, foldBlocks]
  | succ n ih =>
    intro seed bytes length
    have enough : advance + n * advance ≤ bytes.length := by
      simpa [Nat.succ_mul, Nat.add_comm] using length
    have first : advance ≤ bytes.length := by omega
    have rest : n * advance ≤ (bytes.drop advance).length := by
      simp [List.length_drop]
      omega
    rw [foldBlocks, ih _ _ rest, correct _ _ first, Nat.succ_mul,
      Nat.add_comm (n * advance) advance, List.take_add, List.foldl_append]

-- Execute a while stage, threading raw state and retaining its unconsumed suffix.
def stage (width : Nat) (positive : 0 < width) (update : Update)
    (seed : UInt32) (bytes : List UInt8) : UInt32 × List UInt8 :=
  if width ≤ bytes.length then
    stage width positive update (update seed bytes) (bytes.drop width)
  else (seed, bytes)
termination_by bytes.length
decreasing_by simp [List.length_drop]; omega

theorem stage_eq (width : Nat) (positive : 0 < width) (update : Update)
    (correct : ReadsPrefix width update)
    (seed : UInt32) (bytes : List UInt8) :
    (stage width positive update seed bytes).2.length < width ∧
      (stage width positive update seed bytes).2.foldl rawByte
        (stage width positive update seed bytes).1 = bytes.foldl rawByte seed := by
  rw [stage]
  split
  · rename_i enough
    rw [correct _ _ enough]
    obtain ⟨hs, hfold⟩ := stage_eq width positive update correct
      ((bytes.take width).foldl rawByte seed) (bytes.drop width)
    exact ⟨hs, hfold.trans (by rw [← List.foldl_append, List.take_append_drop])⟩
  · rename_i short
    exact ⟨Nat.lt_of_not_ge short, rfl⟩
termination_by bytes.length
decreasing_by simp [List.length_drop]; omega

structure Control where
  blockFactor : Nat
  unrollCount : Nat
  unrollAdvance : Nat
  residualGuard : Nat
  residualAdvance : Nat

def lockedControl : Control :=
  ⟨16, 4, 16, 16, 16⟩

def coordinates (control : Control) : String :=
  s!"{control.blockFactor} {control.unrollCount} {control.unrollAdvance} " ++
    s!"{control.residualGuard} {control.residualAdvance}\n"

-- The CRC checker extracts these coordinates from a closed syntax template
-- for the actual Cargo-resolved update_fast_16, including guards, complements,
-- statement order, and the final update_short dispatch.
theorem locked_control_matches_certificate :
    coordinates lockedControl = include_str "JournalCrc.plan" := by decide

theorem residual_guard_is_advance :
    lockedControl.residualGuard = lockedControl.residualAdvance := rfl

def portableUpdate (block finish : Update) (seed : UInt32) (bytes : List UInt8) : UInt32 :=
  let control := lockedControl
  let grouped := stage (control.blockFactor * control.unrollCount) (by decide)
    (foldBlocks control.unrollAdvance block control.unrollCount) (~~~seed) bytes
  let residual := stage control.residualAdvance (by decide) block grouped.1 grouped.2
  finish (~~~residual.1) residual.2

-- Exactly one block and a short final update are the local obligations.
-- The guards and slice advances certified above yield the result at any length.
theorem portable_update_refines_checksum (block finish : Update)
    (blockCorrect : ReadsPrefix 16 block)
    (finishCorrect : ∀ seed bytes, bytes.length < 16 → finish seed bytes = checksum seed bytes)
    (seed : UInt32) (bytes : List UInt8) :
    portableUpdate block finish seed bytes = checksum seed bytes := by
  let grouped := stage 64 (by decide) (foldBlocks 16 block 4) (~~~seed) bytes
  let residual := stage 16 (by decide) block grouped.1 grouped.2
  have groupOk := stage_eq 64 (by decide) (foldBlocks 16 block 4)
    (foldBlocks_eq 16 block blockCorrect 4) (~~~seed) bytes
  have remainderOk := stage_eq 16 (by decide) block blockCorrect grouped.1 grouped.2
  change finish (~~~residual.1) residual.2 = checksum seed bytes
  rw [finishCorrect _ _ remainderOk.1, checksum_eq_raw_fold, checksum_eq_raw_fold]
  simp only [UInt32.not_not]
  rw [remainderOk.2, groupOk.2]

end KlongSpec.JournalCrc
