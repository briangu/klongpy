import Init

namespace KlongSpec.JournalWords

-- Least significant byte first. Values and byte positions are naturals here.
def bytes : Nat → Nat → List Nat
  | 0, _ => []
  | w + 1, v => v % 256 :: bytes w (v / 256)

def magnitude : List Nat → Nat
  | [] => 0
  | b :: rest => b + 256 * magnitude rest

@[simp] theorem byte_count (w v : Nat) : (bytes w v).length = w := by
  induction w generalizing v <;> simp [bytes, *]

theorem byte_range (b w v : Nat) (member : b ∈ bytes w v) : b < 256 := by
  induction w generalizing v with
  | zero => simp [bytes] at member
  | succ w ih =>
    simp only [bytes, List.mem_cons] at member
    rcases member with rfl | h
    · exact Nat.mod_lt _ (by decide)
    · exact ih _ h

theorem magnitude_of_bytes (w v : Nat) (fits : v < 256 ^ w) :
    magnitude (bytes w v) = v := by
  induction w generalizing v with
  | zero => simp at fits; simp [bytes, magnitude, fits]
  | succ w ih =>
    have fitsDiv : v / 256 < 256 ^ w := by
      apply (Nat.div_lt_iff_lt_mul (by decide : 0 < 256)).mpr
      simpa [Nat.pow_succ] using fits
    simpa [bytes, magnitude, ih _ fitsDiv] using Nat.mod_add_div v 256

-- Four- and eight-byte fields are signed. One-byte fields use the unsigned magnitude.
def residue (half : Nat) (v : Int) : Nat :=
  if v < 0 then (v + 2 * (half : Int)).toNat else v.toNat

def signed (half word : Nat) : Int :=
  if word < half then (word : Int) else (word : Int) - 2 * (half : Int)

theorem signed_word_round_trip (w half : Nat) (v : Int)
    (width : 256 ^ w = 2 * half) (low : -(half : Int) ≤ v) (high : v < (half : Int)) :
    signed half (magnitude (bytes w (residue half v))) = v := by
  have fits : residue half v < 256 ^ w := by
    rw [width]; unfold residue; split <;> omega
  rw [magnitude_of_bytes _ _ fits]
  unfold signed residue
  split <;> split <;> omega

-- An expected field count makes both a short final field and trailing bytes observable.
def readWords (w : Nat) : Nat → List Nat → Option (List Nat)
  | 0, rest => if rest.isEmpty then some [] else none
  | n + 1, input =>
    if input.length < w then none
    else (readWords w n (input.drop w)).map (magnitude (input.take w) :: ·)

theorem stream_round_trip (w : Nat) (xs : List Nat) (fits : ∀ x ∈ xs, x < 256 ^ w) :
    readWords w xs.length (xs.flatMap (bytes w)) = some xs := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    have length := byte_count w x
    have take : ((bytes w x) ++ rest.flatMap (bytes w)).take w = bytes w x := by
      conv => lhs; arg 1; rw [← length]
      simp
    have drop : ((bytes w x) ++ rest.flatMap (bytes w)).drop w = rest.flatMap (bytes w) := by
      conv => lhs; arg 1; rw [← length]
      simp
    have h := ih (fun y hy => fits y (List.mem_cons_of_mem x hy))
    simp [readWords, take, drop, magnitude_of_bytes w x (fits x List.mem_cons_self), h]

theorem exact_stream_length (w n : Nat) (input values : List Nat)
    (success : readWords w n input = some values) : input.length = n * w := by
  induction n generalizing input values with
  | zero =>
    cases input <;> simp_all [readWords]
  | succ n ih =>
    unfold readWords at success
    split at success
    · contradiction
    · cases h : readWords w n (input.drop w) with
      | none => simp [h] at success
      | some rest =>
        have size := ih _ _ h
        simp only [List.length_drop] at size
        rw [Nat.succ_mul]; omega

end KlongSpec.JournalWords
