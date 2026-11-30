import BigintAdd

namespace KlongSpec.BigintOrder
open BigintAdd

-- The checker fingerprints Ord delegation, slice comparison and canonicality.
set_option maxRecDepth 4096 in
theorem certified_sources : (include_str "BigintOrder.plan") =
    "10fa9b5d9089a00c6928c1cc92e21cec3ac9890a1f422f73aa3883d5caecd4e8\nb65f17fd81c5ebf7b2ad944a075908f277616380deb97d43d9f0ff040efbaf4c\n2657cee2a9a11c4ab779d77060005b995130a1d799586ecc9706268d08d2fb4b\n" := by decide

private theorem magnitude_append (r : Nat) (xs ys : List Nat) :
    magnitude r (xs ++ ys) = magnitude r xs + r^xs.length * magnitude r ys := by
  induction xs with
  | nil => simp [magnitude]
  | cons x xs ih =>
    simp only [List.cons_append, magnitude, ih, List.length_cons, Nat.mul_add, Nat.pow_succ]
    rw [Nat.mul_comm (r^xs.length) r, Nat.mul_assoc r]
    omega

private theorem below_capacity (r : Nat) (_pos : 0 < r) (xs : List Nat) (valid : Digits r xs) :
    magnitude r xs < r^xs.length := by
  induction xs with
  | nil => simp [magnitude]
  | cons x xs ih =>
    have hx := valid x List.mem_cons_self
    have tail := ih (fun d hd => valid d (List.mem_cons_of_mem x hd))
    have bound := Nat.mul_le_mul_left r (show magnitude r xs + 1 ≤ r^xs.length by omega)
    rw [Nat.mul_succ] at bound
    simp only [magnitude, List.length_cons, Nat.pow_succ, Nat.mul_comm _ r]
    omega

-- The head is now the most significant limb.
private def value (r : Nat) (high : List Nat) := magnitude r high.reverse

private theorem high_cons (r h : Nat) (t : List Nat) :
    value r (h::t) = value r t + r^t.length*h := by
  simp [value, magnitude_append, magnitude]

private theorem low_bound (r : Nat) (pos : 0 < r) (high : List Nat) (valid : Digits r high) :
    value r high < r^high.length := by
  have h := below_capacity r pos high.reverse (fun d hd => valid d (by simpa using hd))
  simpa [value] using h

-- Iterator::cmp compares the first unequal pair in iterator order.
def lex : List Nat → List Nat → Ordering
  | [], [] => .eq
  | [], _::_ => .lt
  | _::_, [] => .gt
  | x::xs, y::ys =>
    if x < y then .lt else if y < x then .gt else lex xs ys

private theorem lower_head (scale l x h y : Nat) (ltail : l < scale) (smaller : x < y) :
    l + scale*x < h + scale*y := by
  have bound := Nat.mul_le_mul_left scale (show x + 1 ≤ y by omega)
  rw [Nat.mul_succ] at bound
  omega

private theorem lex_equal_lengths (r : Nat) (pos : 0 < r) (xs ys : List Nat)
    (len : xs.length = ys.length) (left : Digits r xs) (right : Digits r ys) :
    lex xs ys = compare (value r xs) (value r ys) := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all [lex, value, magnitude] <;> rfl
  | cons x xs ih =>
    cases ys with
    | nil => simp at len
    | cons y ys =>
      have lengths : xs.length = ys.length := by simpa using len
      have lx : Digits r xs := fun d hd => left d (List.mem_cons_of_mem x hd)
      have ry : Digits r ys := fun d hd => right d (List.mem_cons_of_mem y hd)
      rw [lex, high_cons, high_cons, ← lengths]
      by_cases hxy : x < y
      · rw [if_pos hxy]
        exact (Nat.compare_eq_lt.2 (lower_head _ _ _ _ _ (low_bound r pos xs lx) hxy)).symm
      · rw [if_neg hxy]
        by_cases hyx : y < x
        · rw [if_pos hyx]
          have bound := low_bound r pos ys ry
          rw [← lengths] at bound
          exact (Nat.compare_eq_gt.2 (lower_head _ _ _ _ _ bound hyx)).symm
        · rw [if_neg hyx, ih ys lengths lx ry]
          have equal : x = y := by omega
          subst y
          cases h : compare (value r xs) (value r ys) with
          | lt => exact (Nat.compare_eq_lt.2 (Nat.add_lt_add_right (Nat.compare_eq_lt.1 h) _)).symm
          | gt => exact (Nat.compare_eq_gt.2 (Nat.add_lt_add_right (Nat.compare_eq_gt.1 h) _)).symm
          | eq => rw [Nat.compare_eq_eq.1 h]; exact (Nat.compare_eq_eq.2 rfl).symm

def normal : List Nat → Prop
  | [] => True
  | h::_ => 0 < h

private theorem shorter_value (r : Nat) (pos : 0 < r) (xs ys : List Nat)
    (shorter : xs.length < ys.length) (left : Digits r xs) (right : normal ys) :
    value r xs < value r ys := by
  cases ys with
  | nil => simp at shorter
  | cons h t =>
    have room : xs.length ≤ t.length := by simp only [List.length_cons] at shorter; omega
    have low := low_bound r pos xs left
    have cap := Nat.pow_le_pow_right pos room
    have first : 1 ≤ h := right
    have high := Nat.mul_le_mul_left (r^t.length) first
    rw [Nat.mul_one] at high
    rw [high_cons]
    omega

def cmpLimbs (a b : List Nat) : Ordering :=
  if a.length < b.length then .lt
  else if b.length < a.length then .gt
  else lex a.reverse b.reverse

-- Empty is zero. A nonempty input must have a nonzero last limb. No length
-- limit or allocation bound appears in the magnitude comparison model.
theorem cmpLimbs_correct (r : Nat) (pos : 0 < r) (a b : List Nat)
    (ad : Digits r a) (bd : Digits r b) (an : normal a.reverse) (bn : normal b.reverse) :
    cmpLimbs a b = compare (magnitude r a) (magnitude r b) := by
  have av : Digits r a.reverse := fun d h => ad d (by simpa using h)
  have bv : Digits r b.reverse := fun d h => bd d (by simpa using h)
  unfold cmpLimbs
  split
  next h =>
    apply Eq.symm ∘ Nat.compare_eq_lt.2
    simpa [value] using shorter_value r pos a.reverse b.reverse (by simpa using h) av bn
  next h =>
    split
    next j =>
      apply Eq.symm ∘ Nat.compare_eq_gt.2
      simpa [value] using shorter_value r pos b.reverse a.reverse (by simpa using j) bv an
    next j =>
      simpa [value] using lex_equal_lengths r pos a.reverse b.reverse (by simp; omega) av bv

set_option maxRecDepth 4096 in
theorem certified_normalization : (include_str "BigintNormalize.plan") =
    "db206abbabcbcb5836ae8e089a458c75c3c878f27fcf22738a4e544b1e4ef699\n9aa277c1e1597000a1170a3cbdae583079885c66ebb2d33ac527a28056121525\n2657cee2a9a11c4ab779d77060005b995130a1d799586ecc9706268d08d2fb4b\nb7f8cffb3afbfde520bf193030a8c96354943e43d76bd261ef92afca1ca7abe2\nc133ca9aad203fbcbc7ef4ed8111417117d3ce334957eda08e11705f88b1ef26\n" := by decide

-- rposition finds the final nonzero limb, keeping through that limb.
-- Scanning the reverse view first strips only leading zeros.
private def keepHigh : List Nat → List Nat
  | [] => []
  | 0::rest => keepHigh rest
  | (n+1)::rest => (n+1)::rest

def normalizedDigits (xs : List Nat) : List Nat := (keepHigh xs.reverse).reverse

private theorem keep_high_spec (xs : List Nat) :
    normal (keepHigh xs) ∧ ∃ n, xs = List.replicate n 0 ++ keepHigh xs := by
  induction xs with
  | nil => exact ⟨True.intro, 0, rfl⟩
  | cons d rest ih =>
    cases d with
    | zero =>
      obtain ⟨canonical, n, shape⟩ := ih
      refine ⟨canonical, n+1, ?_⟩
      simpa only [List.replicate_succ, List.cons_append, keepHigh] using congrArg (List.cons 0) shape
    | succ d => exact ⟨by simp [keepHigh, normal], 0, rfl⟩

private theorem keep_high_value (r : Nat) (xs : List Nat) : value r (keepHigh xs) = value r xs := by
  induction xs with
  | nil => rfl
  | cons d rest ih =>
    cases d with
    | zero => simpa [keepHigh, high_cons] using ih
    | succ d => rfl

-- The retained prefix ends in the last nonzero digit, or is empty. All
-- discarded digits are zero. Storage migration may change capacity alone.
theorem normalize_preserves_magnitude (r : Nat) (xs : List Nat) (digits : Digits r xs) :
    normal (normalizedDigits xs).reverse ∧
    Digits r (normalizedDigits xs) ∧ magnitude r (normalizedDigits xs) = magnitude r xs ∧
    ∃ n, xs = normalizedDigits xs ++ List.replicate n 0 := by
  obtain ⟨canonical, n, shape⟩ := keep_high_spec xs.reverse
  have kept : xs = normalizedDigits xs ++ List.replicate n 0 := by
    simpa [normalizedDigits, List.reverse_append] using congrArg List.reverse shape
  refine ⟨by simpa [normalizedDigits] using canonical, ?_, ?_, n, kept⟩
  · intro d hd
    apply digits
    rw [kept]
    exact List.mem_append_left _ hd
  · simpa [value, normalizedDigits] using keep_high_value r xs.reverse

-- Scanning the little-endian storage from its low end reverses this answer.
example : cmpLimbs [0, 2] [1, 1] = .gt ∧ lex [0, 2] [1, 1] = .lt := by decide

-- A redundant high zero makes length ordering disagree with magnitude.
example : cmpLimbs [] [0] = .lt ∧ magnitude 256 [] = magnitude 256 [0] := by decide

end KlongSpec.BigintOrder
