import Init

namespace KlongSpec.Exact

inductive Op where
  | add | sub | mul | div
  deriving DecidableEq

inductive Operand where
  | integer (value : Int)
  | other

inductive Outcome where
  | integer (value : Int)
  | typeError | rangeError
  deriving DecidableEq

-- lo and hi are the signed bounds of the build. With bigint, all integers fit.
structure Profile where
  lo : Int
  hi : Int
  bigint : Bool

def Profile.accepts (p : Profile) (z : Int) : Prop :=
  p.bigint = true ∨ (p.lo ≤ z ∧ z ≤ p.hi)

instance (p : Profile) (z : Int) : Decidable (p.accepts z) :=
  inferInstanceAs (Decidable (_ ∨ (_ ∧ _)))

def finish (p : Profile) (z : Int) : Outcome :=
  if p.accepts z then .integer z else .rangeError

def eval (p : Profile) (op : Op) : Operand → Operand → Outcome
  | .integer a, .integer b =>
    match op with
    | .add => finish p (a + b)
    | .sub => finish p (a - b)
    | .mul => finish p (a * b)
    | .div => if b = 0 ∨ a % b ≠ 0 then .rangeError else finish p (a / b)
  | _, _ => .typeError

theorem finish_ok (p : Profile) (n z : Int) :
    finish p n = .integer z ↔ p.accepts n ∧ n = z := by
  unfold finish
  split <;> simp_all

-- Relational specification; the division clause uses multiplication alone.
def means (op : Op) (a b z : Int) : Prop :=
  match op with
  | .add => a + b = z
  | .sub => a - b = z
  | .mul => a * b = z
  | .div => b ≠ 0 ∧ z * b = a

theorem correct (p : Profile) (op : Op) (a b z : Int) :
    eval p op (.integer a) (.integer b) = .integer z ↔
      means op a b z ∧ p.accepts z := by
  cases op with
  | add | sub | mul =>
    simp only [eval, means, finish_ok]
    constructor <;> rintro ⟨h₁, h₂⟩ <;> simp_all
  | div =>
    by_cases hb : b = 0
    · simp [eval, means, hb]
    · constructor
      · intro h
        simp only [eval, hb, false_or] at h
        split at h
        · contradiction
        · obtain ⟨ha, rfl⟩ := (finish_ok _ _ _).mp h
          exact ⟨⟨hb, Int.ediv_mul_cancel (Int.dvd_of_emod_eq_zero (by omega))⟩, ha⟩
      · rintro ⟨⟨_, rfl⟩, ha⟩
        simp [eval, hb, Int.mul_ediv_cancel _ hb, finish, ha]

theorem integers_never_type_error (p : Profile) (op : Op) (a b : Int) :
    eval p op (.integer a) (.integer b) ≠ .typeError := by
  cases op <;> simp [eval, finish] <;> split <;> simp_all
  split <;> simp

theorem range_iff (p : Profile) (op : Op) (a b : Int) :
    eval p op (.integer a) (.integer b) = .rangeError ↔
      ¬ ∃ z, means op a b z ∧ p.accepts z := by
  constructor
  · rintro h ⟨z, hz⟩
    have success := (correct p op a b z).mpr hz
    simp [h] at success
  · intro h
    cases e : eval p op (.integer a) (.integer b) with
    | integer z => exact (h ⟨z, (correct p op a b z).mp e⟩).elim
    | typeError => exact (integers_never_type_error p op a b e).elim
    | rangeError => rfl

theorem nonintegers (p : Profile) (op : Op) (x : Operand) :
    eval p op .other x = .typeError ∧ eval p op x .other = .typeError := by
  cases x <;> exact ⟨rfl, rfl⟩

-- This is the observation made by the Rust harness: checked_* returns Some
-- exactly when narrowing the i128 oracle to the signed machine width succeeds.
def checked (p : Profile) (n : Int) : Option Int :=
  if p.lo ≤ n ∧ n ≤ p.hi then some n else none

def afterChecked (p : Profile) (n : Int) : Outcome :=
  match checked p n with
  | some value => .integer value
  | none => if p.bigint then .integer n else .rangeError

theorem checked_dispatch_eq_finish (p : Profile) (n : Int) :
    afterChecked p n = finish p n := by
  by_cases fits : p.lo ≤ n ∧ n ≤ p.hi <;> cases hb : p.bigint <;>
    simp [afterChecked, checked, finish, Profile.accepts, fits, hb]

-- A signed i64 covers every i32 operand too. Its endpoints bound the i128
-- oracle used for both machine widths in the Kani proofs.
theorem wide_oracle_fits (a b : Int)
    (ha : -(2^63) ≤ a ∧ a < 2^63) (hb : -(2^63) ≤ b ∧ b < 2^63) :
    (-(2^127) ≤ a + b ∧ a + b < 2^127) ∧
    (-(2^127) ≤ a * b ∧ a * b < 2^127) := by
  have absBound (x : Int) (hx : -(2^63) ≤ x ∧ x < 2^63) : x.natAbs ≤ 2^63 := by
    rcases Int.natAbs_eq_iff.mp (rfl : x.natAbs = x.natAbs) with h | h <;> omega
  have prod := Nat.mul_le_mul (absBound a ha) (absBound b hb)
  rw [← Int.natAbs_mul] at prod
  rcases Int.natAbs_eq_iff.mp (rfl : (a*b).natAbs = (a*b).natAbs) with h | h <;> omega

-- Rust signed division truncates toward zero. At an exact quotient the
-- truncating observation and the multiplicative contract agree for either sign.
theorem truncating_division_correct (a b z : Int) (hb : b ≠ 0) :
    (a.tmod b = 0 ∧ a.tdiv b = z) ↔ means .div a b z := by
  constructor
  · rintro ⟨hz, rfl⟩
    exact ⟨hb, Int.tdiv_mul_cancel_of_tmod_eq_zero hz⟩
  · rintro ⟨_, rfl⟩
    exact ⟨Int.tmod_eq_zero_of_dvd (Int.dvd_mul_left _ _), Int.mul_tdiv_cancel _ hb⟩

theorem subtraction_oracle_fits (a b : Int)
    (ha : -(2^63) ≤ a ∧ a < 2^63) (hb : -(2^63) ≤ b ∧ b < 2^63) :
    -(2^127) ≤ a - b ∧ a - b < 2^127 := by omega

-- For ordinary bigint :% and ! the remainder may be nonzero. Its magnitude
-- and sign distinguish truncation toward zero from division rounded down.
theorem truncating_pair (a b : Int) (hb : b ≠ 0) :
    a.tdiv b * b + a.tmod b = a ∧
    (a.tmod b).natAbs < b.natAbs ∧
    (0 ≤ a → 0 ≤ a.tmod b) ∧ (a ≤ 0 → a.tmod b ≤ 0) := by
  refine ⟨Int.tdiv_add_tmod' a b, ?_, Int.tmod_nonneg b, ?_⟩
  · rw [Int.natAbs_tmod]
    exact Nat.mod_lt _ (Int.natAbs_pos.mpr hb)
  · intro ha
    have nonneg := Int.tmod_nonneg b (a := -a) (by omega)
    rw [Int.neg_tmod] at nonneg
    omega

-- u and v are the leading powers of two of positive magnitudes a and b.
-- Relative to u/v, a/b lies strictly between one half and two. The runtime
-- resolves the remaining one-bit ambiguity with a single comparison.
theorem ratio_binade (a b u v : Nat) (hu : 0 < u) (hv : 0 < v)
    (ha : u ≤ a ∧ a < 2*u) (hb : v ≤ b ∧ b < 2*v) :
    if a*v < b*u then b*u ≤ 2*(a*v) ∧ a*v < b*u
    else b*u ≤ a*v ∧ a*v < 2*(b*u) := by
  have below : a*v < 2*(b*u) := calc
    a*v < (2*u)*v := Nat.mul_lt_mul_of_pos_right ha.2 hv
    _ = 2*(v*u) := by rw [Nat.mul_assoc, Nat.mul_comm u v]
    _ ≤ 2*(b*u) := Nat.mul_le_mul_left 2 (Nat.mul_le_mul_right u hb.1)
  have above : b*u < 2*(a*v) := calc
    b*u < (2*v)*u := Nat.mul_lt_mul_of_pos_right hb.2 hu
    _ = 2*(u*v) := by rw [Nat.mul_assoc, Nat.mul_comm v u]
    _ ≤ 2*(a*v) := Nat.mul_le_mul_left 2 (Nat.mul_le_mul_right v ha.1)
  split <;> omega

-- When the numerator's leading bit is farther left, shifting the denominator
-- compares the same two values as cross-multiplying by their leading powers.
theorem compare_shifted_denominator (a b exponent offset : Nat) :
    (a < b * 2^offset) ↔ (a * 2^exponent < b * 2^(offset+exponent)) := by
  rw [Nat.pow_add, ← Nat.mul_assoc, Nat.mul_lt_mul_right (Nat.pow_pos (by decide : 0 < 2))]

theorem compare_shifted_numerator (a b exponent offset : Nat) :
    (a * 2^offset < b) ↔ (a * 2^(offset+exponent) < b * 2^exponent) := by
  rw [Nat.pow_add, ← Nat.mul_assoc, Nat.mul_lt_mul_right (Nat.pow_pos (by decide : 0 < 2))]

-- n and d express a nonnegative magnitude in units of one target ULP.
-- Rounding operates at the final spacing, including the subnormal spacing.
def nearestEven (n d : Nat) : Nat :=
  let q := n / d
  let r := n % d
  if r > d - r ∨ (r = d - r ∧ q % 2 = 1) then q + 1 else q

theorem nearestEven_spec (n d : Nat) (hd : 0 < d) :
    let q := n / d
    let r := n % d
    let z := nearestEven n d
    (z = q ∨ z = q + 1) ∧
    (z = q → r ≤ d - r) ∧ (z = q + 1 → d - r ≤ r) ∧
    (r = d - r → z % 2 = 0) := by
  have hr := Nat.mod_lt n hd
  simp only [nearestEven]
  split <;> omega

-- Implementation form after dividing: shift the remainder left by one
-- and inspect the low bit of the quotient on an exact tie.
theorem doubled_remainder_decision (n d : Nat) (hd : 0 < d) :
    let q := n / d
    let r := n % d
    nearestEven n d =
      if 2*r > d ∨ (2*r = d ∧ q % 2 = 1) then q + 1 else q := by
  have := Nat.mod_lt n hd
  simp only [nearestEven]
  split <;> split <;> omega

-- The Rust divider shifts only one operand. Removing the common power of
-- two preserves both the rounded quotient and its tie decision.
theorem nearestEven_cancel (a b c : Nat) (hb : 0 < b) (hc : 0 < c) :
    nearestEven (a*c) (b*c) = nearestEven a b := by
  rw [doubled_remainder_decision _ _ (Nat.mul_pos hb hc), doubled_remainder_decision _ _ hb]
  simp only [Nat.mul_div_mul_right _ _ hc, Nat.mul_mod_mul_right, ← Nat.mul_assoc,
    Nat.mul_lt_mul_right hc, Nat.mul_right_cancel_iff hc]

theorem ratio_shifted_operands (a b m k : Nat) (hb : 0 < b) :
    nearestEven (a * 2^m) (b * 2^k) =
      if k ≤ m then nearestEven (a * 2^(m-k)) b else nearestEven a (b * 2^(k-m)) := by
  split
  · rename_i h
    have shift : a * 2^m = (a * 2^(m-k)) * 2^k := by
      rw [Nat.mul_assoc, ← Nat.pow_add, show m-k+k = m by omega]
    rw [shift]
    exact nearestEven_cancel _ _ _ hb (Nat.pow_pos (by decide))
  · rename_i h
    have shift : b * 2^k = (b * 2^(k-m)) * 2^m := by
      rw [Nat.mul_assoc, ← Nat.pow_add, show k-m+m = k by omega]
    rw [shift]
    exact nearestEven_cancel _ _ _ (Nat.mul_pos hb (Nat.pow_pos (by decide))) (Nat.pow_pos (by decide))

-- Absolute error measured in numerator units. Multiplying by the common
-- positive denominator preserves the order of distances to the exact ratio.
def roundingError (n d z : Nat) : Nat := (n - z*d) + (z*d - n)

theorem nearestEven_minimizes (n d candidate : Nat) (hd : 0 < d) :
    roundingError n d (nearestEven n d) ≤ roundingError n d candidate := by
  let q := n / d
  let r := n % d
  have hr : r < d := Nat.mod_lt _ hd
  have parts : r + q*d = n := by simpa [q, r, Nat.mul_comm] using Nat.mod_add_div n d
  obtain ⟨choice, lower, upper, _⟩ := nearestEven_spec n d hd
  change nearestEven n d = q ∨ nearestEven n d = q + 1 at choice
  change nearestEven n d = q → r ≤ d - r at lower
  change nearestEven n d = q+1 → d - r ≤ r at upper
  by_cases below : candidate ≤ q
  · have h := Nat.mul_le_mul_right d below
    rcases choice with hz | hz
    · simp only [roundingError, hz]; omega
    · have := upper hz
      simp only [roundingError, hz, Nat.add_mul, Nat.one_mul]; omega
  · have h := Nat.mul_le_mul_right d (show q+1 ≤ candidate by omega)
    rw [Nat.add_mul, Nat.one_mul] at h
    rcases choice with hz | hz
    · have := lower hz
      simp only [roundingError, hz]; omega
    · simp only [roundingError, hz, Nat.add_mul, Nat.one_mul]; omega

-- After scaling, the rounded significand stays within the target precision,
-- with one additional exact value allowed for carry into the next binade.
theorem rounded_significand_fits (n d p : Nat) (hd : 0 < d)
    (upper : n < 2^p * d) :
    nearestEven n d ≤ 2^p := by
  have qlt := (Nat.div_lt_iff_lt_mul hd).mpr upper
  obtain ⟨hz, _⟩ := nearestEven_spec n d hd
  rcases hz with h | h <;> omega

theorem normal_significand_has_leading_bit (n d p : Nat) (hd : 0 < d)
    (lower : 2^p * d ≤ n) :
    2^p ≤ nearestEven n d := by
  have qlo := (Nat.le_div_iff_mul_le hd).mpr lower
  obtain ⟨hz, _⟩ := nearestEven_spec n d hd
  rcases hz with h | h <;> omega

-- Measure all finite magnitudes in units of the minimum subnormal. At spacing
-- 2^k the local nearest integer is also nearest among representable values
-- with finer or coarser spacing. The smallest binade includes zero/subnormals.
theorem nearest_across_binades (n d k leading j sig : Nat) (hd : 0 < d)
    (inBinade : k = 0 ∨ leading * 2^k * d ≤ n)
    (significand : sig < 2 * leading) :
    roundingError n d (nearestEven n (2^k*d) * 2^k) ≤
      roundingError n d (sig * 2^j) := by
  have hd' : 0 < 2^k * d := Nat.mul_pos (Nat.pow_pos (by decide)) hd
  have grid (q : Nat) :
      roundingError n d (nearestEven n (2^k*d) * 2^k) ≤ roundingError n d (q*2^k) := by
    simpa only [roundingError, Nat.mul_assoc] using nearestEven_minimizes n (2^k*d) q hd'
  by_cases order : k ≤ j
  · obtain ⟨delta, rfl⟩ := Nat.exists_eq_add_of_le order
    simpa only [Nat.pow_add, Nat.mul_right_comm, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
      using grid (sig * 2^delta)
  · have prev : j + 1 ≤ k := by omega
    have hpow : 2^(j+1) ≤ 2^k := Nat.pow_le_pow_right (by decide) prev
    have hc : sig * 2^j ≤ leading * 2^k := calc
      sig * 2^j ≤ (2*leading) * 2^j := Nat.mul_le_mul_right _ (Nat.le_of_lt significand)
      _ = leading * 2^(j+1) := by simp [Nat.pow_succ, Nat.mul_left_comm, Nat.mul_comm, Nat.mul_assoc]
      _ ≤ leading * 2^k := Nat.mul_le_mul_left _ hpow
    have low : leading * 2^k * d ≤ n := inBinade.resolve_left (by omega)
    have hs := Nat.mul_le_mul_right d hc
    apply Nat.le_trans (grid leading)
    unfold roundingError
    omega

-- e is the binade exponent in minimum-subnormal units, clamped at zero
-- for magnitudes below one unit. f is the number of stored fraction bits.
-- Subtracting f with saturation is the minimum-spacing clamp in ratio().
theorem selected_spacing_rounds_globally (n d e f : Nat) (hd : 0 < d)
    (lower : e = 0 ∨ 2^e * d ≤ n) (upper : n < 2^(e+1) * d) :
    let k := e - f
    let z := nearestEven n (2^k*d)
    z ≤ 2^(f+1) ∧
    (k > 0 → 2^f ≤ z) ∧
    ∀ j sig, sig < 2 * 2^f →
      roundingError n d (z * 2^k) ≤ roundingError n d (sig * 2^j) := by
  dsimp only
  have bound : e + 1 ≤ (f + 1) + (e - f) := by omega
  have hpow := Nat.mul_le_mul_right d (Nat.pow_le_pow_right (by decide : 0 < 2) bound)
  rw [Nat.pow_add 2 (f+1) (e-f), Nat.mul_assoc] at hpow
  have hd' : 0 < 2^(e-f)*d := Nat.mul_pos (Nat.pow_pos (by decide)) hd
  have low (h : 0 < e - f) : 2^f * 2^(e-f) * d ≤ n := by
    rw [← Nat.pow_add, show f + (e-f) = e by omega]
    exact lower.resolve_left (by omega)
  refine ⟨rounded_significand_fits _ _ _ hd' (Nat.lt_of_lt_of_le upper hpow), ?_, ?_⟩
  · intro hk
    exact normal_significand_has_leading_bit _ _ _ hd' (by simpa [Nat.mul_assoc] using low hk)
  · intro j sig hsig
    exact nearest_across_binades _ _ _ _ _ _ hd (by
      by_cases hk : e-f = 0
      · exact Or.inl hk
      · exact Or.inr (low (by omega))) hsig

-- Locate the ratio's binade in minimum-subnormal units by comparing the
-- leading-bit estimates. A negative exponent is clamped to zero here because
-- every such magnitude uses the minimum spacing.
def ratioGridExponent (n d : Nat) : Nat :=
  let estimate := n.log2 - d.log2
  if n < d * 2^estimate then estimate - 1 else estimate

private theorem shifted_log2 (a m : Nat) (ha : 0 < a) :
    (a*2^m).log2 = a.log2 + m := by
  have positive := Nat.ne_of_gt (Nat.mul_pos ha (Nat.pow_pos (by decide : 0 < 2) (n := m)))
  apply Nat.le_antisymm
  · have lt : (a*2^m).log2 < a.log2+m+1 := (Nat.log2_lt positive).2 (by
      rw [show a.log2+m+1 = (a.log2+1)+m by omega, Nat.pow_add]
      exact Nat.mul_lt_mul_of_pos_right Nat.lt_log2_self (Nat.pow_pos (by decide)))
    omega
  · apply (Nat.le_log2 positive).2
    rw [Nat.pow_add]
    exact Nat.mul_le_mul_right _ (Nat.log2_self_le (Nat.ne_of_gt ha))

-- Reconstruct the clamped exponent from the original bit lengths. The
-- comparison shifts the denominator when the numerator has more bits and
-- the numerator otherwise, just as the runtime does before choosing spacing.
theorem exponent_from_unscaled_magnitudes (a b m : Nat) (ha : 0 < a) :
    let up := a.log2-b.log2
    let down := b.log2-a.log2
    let below := if b.log2 ≤ a.log2 then decide (a < b*2^up) else decide (a*2^down < b)
    ratioGridExponent (a*2^m) b = m + up - (down + if below then 1 else 0) := by
  dsimp only
  unfold ratioGridExponent
  rw [shifted_log2 a m ha]
  by_cases order : b.log2 ≤ a.log2
  · have down : b.log2-a.log2 = 0 := by omega
    have off : a.log2+m-b.log2 = (a.log2-b.log2)+m := by omega
    simp only [if_pos order, down, Nat.zero_add, off, Nat.pow_add, ← Nat.mul_assoc,
      Nat.mul_lt_mul_right (Nat.pow_pos (by decide : 0 < 2)), decide_eq_true_eq]
    split <;> omega
  · have up : a.log2-b.log2 = 0 := by omega
    let down := b.log2-a.log2
    have off : a.log2+m-b.log2 = m-down := by dsimp [down]; omega
    simp only [if_neg order, up, Nat.add_zero, off, decide_eq_true_eq]
    by_cases large : down ≤ m
    · have splitPower : a*2^m = (a*2^down)*2^(m-down) := by
        rw [Nat.mul_assoc, ← Nat.pow_add, show down+(m-down) = m by omega]
      simp only [splitPower, Nat.mul_lt_mul_right (Nat.pow_pos (by decide : 0 < 2))]
      dsimp [down]
      split <;> omega
    · have small : m-down = 0 := by omega
      simp only [small]
      dsimp [down] at *
      split <;> split <;> omega

theorem ratio_grid_binade (n d : Nat) (hn : 0 < n) (hd : 0 < d) :
    let e := ratioGridExponent n d
    (e = 0 ∨ 2^e*d ≤ n) ∧ n < 2^(e+1)*d := by
  dsimp only
  let estimate := n.log2 - d.log2
  have nd := Nat.log2_self_le (Nat.ne_of_gt hn)
  have dd := Nat.log2_self_le (Nat.ne_of_gt hd)
  have nu := Nat.lt_log2_self (n := n)
  have du := Nat.lt_log2_self (n := d)
  by_cases zero : estimate = 0
  · have ord : n.log2 ≤ d.log2 := by dsimp [estimate] at zero; omega
    have bound := Nat.pow_le_pow_right (by decide : 0 < 2) (show n.log2+1 ≤ d.log2+1 by omega)
    have twice := Nat.mul_le_mul_right 2 dd
    rw [Nat.pow_succ] at bound
    have h : ratioGridExponent n d = 0 := by simp [ratioGridExponent, ← show estimate = n.log2-d.log2 from rfl, zero]
    rw [h]
    simp only [true_or, true_and, Nat.zero_add, Nat.pow_one]
    rw [Nat.pow_succ] at nu
    omega
  · have eqn : n.log2 = estimate + d.log2 := by dsimp [estimate] at *; omega
    have high : n < 2^(estimate+1)*d := calc
      n < 2^(n.log2+1) := nu
      _ = 2^(estimate+1) * 2^d.log2 := by rw [← Nat.pow_add, eqn]; congr 1; omega
      _ ≤ _ := Nat.mul_le_mul_left _ dd
    have low : 2^(estimate-1)*d ≤ n := by
      have bound := Nat.mul_le_mul_left (2^(estimate-1)) (Nat.le_of_lt du)
      rw [← Nat.pow_add, show estimate-1+(d.log2+1) = n.log2 by omega] at bound
      exact Nat.le_trans bound nd
    by_cases below : n < d*2^estimate
    · have he : ratioGridExponent n d = estimate-1 := if_pos below
      rw [he, show estimate-1+1 = estimate by omega]
      exact ⟨Or.inr low, by simpa [Nat.mul_comm] using below⟩
    · have he : ratioGridExponent n d = estimate := if_neg below
      rw [he]
      exact ⟨Or.inr (by rw [Nat.mul_comm]; omega), high⟩

-- From arbitrary positive magnitudes through binade selection, one-sided
-- scaling and rounding. This includes a carry beyond the final finite binade;
-- the bit encoder decides when that carry is the infinity encoding.
theorem rounded_ratio_minimizes (a b m f : Nat) (ha : 0 < a) (hb : 0 < b) :
    let n := a * 2^m
    let e := ratioGridExponent n b
    let k := e - f
    let z := if k ≤ m then nearestEven (a * 2^(m-k)) b else nearestEven a (b * 2^(k-m))
    z ≤ 2^(f+1) ∧ (k > 0 → 2^f ≤ z) ∧
      ∀ j sig, sig < 2 * 2^f →
        roundingError n b (z * 2^k) ≤ roundingError n b (sig * 2^j) := by
  dsimp only
  rw [← ratio_shifted_operands _ _ _ _ hb]
  obtain ⟨lo, hi⟩ := ratio_grid_binade (a*2^m) b (Nat.mul_pos ha (Nat.pow_pos (by decide))) hb
  simpa only [Nat.mul_comm b] using selected_spacing_rounds_globally _ _ _ f hb lo hi

-- On the last interval before a significand carry, a midpoint rounds up
-- exactly when the lower neighbour is odd. In the last finite binade that
-- carry produces the infinity bit pattern.
theorem odd_neighbor_carry (q r d : Nat) (hd : 0 < d) (rem : r < d) (odd : q % 2 = 1) :
    nearestEven (q*d+r) d = q+1 ↔ d ≤ 2*r := by
  have div : (q*d+r) / d = q := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hd, Nat.div_eq_of_lt rem, Nat.zero_add]
  have mod : (q*d+r) % d = r := by
    rw [Nat.mul_comm q d, Nat.mul_add_mod, Nat.mod_eq_of_lt rem]
  rw [doubled_remainder_decision _ _ hd]
  simp only [div, mod, odd, and_true]
  split <;> omega

-- Half the smallest subnormal ties to zero. An arbitrarily small positive
-- excess over exactly half must instead deliver one subnormal unit.
theorem first_subnormal (k : Nat) (hk : 0 < k) :
    nearestEven k (2*k) = 0 ∧ nearestEven (k+1) (2*k) = 1 := by
  have hq : k / (2*k) = 0 := Nat.div_eq_of_lt (by omega)
  have hr : k % (2*k) = k := Nat.mod_eq_of_lt (by omega)
  by_cases one : k = 1
  · subst k; decide
  · have hq' : (k+1) / (2*k) = 0 := Nat.div_eq_of_lt (by omega)
    have hr' : (k+1) % (2*k) = k+1 := Nat.mod_eq_of_lt (by omega)
    simp [nearestEven, hq, hr, hq', hr'] <;> omega

-- The lowest grid point is even, so equality at half a unit rounds to zero.
theorem rounded_zero_iff (n d : Nat) (hd : 0 < d) :
    nearestEven n d = 0 ↔ 2*n ≤ d := by
  rw [doubled_remainder_decision n d hd]
  by_cases small : n < d
  · simp only [Nat.div_eq_of_lt small, Nat.mod_eq_of_lt small]
    split <;> omega
  · have hq : 0 < n / d := Nat.div_pos (by omega) hd
    split <;> omega

-- The final finite significand is odd. In its spacing, the exact
-- halfway value rounds up to the next binade (the infinity encoding).
theorem rounded_above_last_iff (n d last : Nat) (hd : 0 < d)
    (odd : last % 2 = 1) :
    last < nearestEven n d ↔ (2*last + 1)*d ≤ 2*n := by
  have remainder := Nat.mod_lt n hd
  have decomposition := Nat.div_add_mod n d
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc, Nat.mul_comm last d]
  rw [doubled_remainder_decision n d hd]
  by_cases below : n / d < last
  · have bound := Nat.mul_le_mul_left d (show n/d + 1 ≤ last by omega)
    rw [Nat.mul_add, Nat.mul_one] at bound
    split <;> omega
  · by_cases above : last < n / d
    · have bound := Nat.mul_le_mul_left d (show last + 1 ≤ n/d by omega)
      rw [Nat.mul_add, Nat.mul_one] at bound
      split <;> omega
    · have same : n / d = last := by omega
      rw [same] at decomposition ⊢
      split <;> omega

-- For positive magnitudes, bit lengths are log2 + 1, so their signed
-- difference is also the signed difference of their log2 values.
theorem separated_magnitudes (a b k : Nat) (ha : 0 < a)
    (gap : (a.log2 : Int) - (b.log2 : Int) > (k : Int)) :
    b * 2^k < a := by
  have power := Nat.pow_le_pow_right (by decide : 0 < 2)
    (show b.log2 + 1 + k ≤ a.log2 by omega)
  have lower := Nat.log2_self_le (Nat.ne_of_gt ha)
  have upper := Nat.mul_lt_mul_of_pos_right (Nat.lt_log2_self (n := b))
    (Nat.pow_pos (by decide : 0 < 2) (n := k))
  rw [← Nat.pow_add] at upper
  omega

-- minUnit is the magnitude of the most negative subnormal exponent.
theorem early_underflow_rounds_to_zero (a b minUnit : Nat) (hb : 0 < b)
    (gap : (a.log2 : Int) - (b.log2 : Int) < -((minUnit : Int) + 1)) :
    nearestEven (a * 2^minUnit) b = 0 := by
  have h := separated_magnitudes b a (minUnit+1) hb (by omega)
  rw [Nat.pow_succ, ← Nat.mul_assoc, Nat.mul_comm _ 2] at h
  exact (rounded_zero_iff _ _ hb).2 (Nat.le_of_lt h)

-- If the positive bit-length shortcut fires, the ratio is already larger
-- than the first power of two above the representable finite binades.
theorem early_overflow_above_last_binade (a b maxExponent : Nat) (ha : 0 < a)
    (gap : (a.log2 : Int) - (b.log2 : Int) > (maxExponent : Int) + 1) :
    b * 2^(maxExponent+1) < a :=
  separated_magnitudes a b (maxExponent+1) ha (by omega)

end KlongSpec.Exact
