namespace KlongSpec.ExactRound

/-!
Exact integer rounding (`.exactround`) and pro-rata penny-conservation proofs.

Models Klong's `.exactround(n; d; :halfup)` and `.exactround(n; d; :even)` (round-half-to-even /
banker's rounding) for any integer numerator `n` and positive denominator `d > 0`:
1. Exact sign symmetry (`round(-n, d) = -round(n, d)`) for both modes.
2. Exactness on integer multiples (`round(q * d, d) = q`).
3. Tight error bound (`2 * |round(n, d) * d - n| ≤ d`) for both modes.
4. Banker's tie-breaking (`:even` always yields an even integer on exact half-ties).
5. Pro-rata penny conservation (`allocateResidual` preserves `sum = total` with zero drift).
-/

/-- Unsigned magnitude rounding for `a : Nat`, `d : Nat` (`d > 0`): half-up (away from zero). -/
def roundNatHalfUp (a d : Nat) : Nat :=
  let q := a / d
  let r := a % d
  if 2 * r ≥ d then q + 1 else q

/-- Unsigned magnitude rounding for `a : Nat`, `d : Nat` (`d > 0`): half-to-even. -/
def roundNatHalfEven (a d : Nat) : Nat :=
  let q := a / d
  let r := a % d
  if 2 * r > d then q + 1
  else if 2 * r < d then q
  else if q % 2 == 0 then q else q + 1

/-- Signed `.exactround(n; d; :halfup)` for `d > 0`. -/
def roundHalfUp (n : Int) (d : Nat) : Int :=
  if n < 0 then -((roundNatHalfUp n.natAbs d : Nat) : Int)
  else ((roundNatHalfUp n.natAbs d : Nat) : Int)

/-- Signed `.exactround(n; d; :even)` for `d > 0`. -/
def roundHalfEven (n : Int) (d : Nat) : Int :=
  if n < 0 then -((roundNatHalfEven n.natAbs d : Nat) : Int)
  else ((roundNatHalfEven n.natAbs d : Nat) : Int)

private theorem roundNatHalfUp_zero (d : Nat) (hd : 0 < d) : roundNatHalfUp 0 d = 0 := by
  unfold roundNatHalfUp
  have hMod : 0 % d = 0 := Nat.zero_mod d
  have hDiv : 0 / d = 0 := Nat.zero_div d
  simp [hMod, hDiv]
  omega

private theorem roundNatHalfEven_zero (d : Nat) (hd : 0 < d) : roundNatHalfEven 0 d = 0 := by
  unfold roundNatHalfEven
  have hMod : 0 % d = 0 := Nat.zero_mod d
  have hDiv : 0 / d = 0 := Nat.zero_div d
  simp [hMod, hDiv, hd]

/-- Exact sign symmetry for `:halfup`: `.exactround(-n; d; :halfup) = -.exactround(n; d; :halfup)`. -/
theorem roundHalfUp_neg_symm (n : Int) (d : Nat) (hd : 0 < d) :
    roundHalfUp (-n) d = -roundHalfUp n d := by
  unfold roundHalfUp
  rw [Int.natAbs_neg]
  by_cases hNeg : n < 0
  · have hPos : ¬ (-n < 0) := by omega
    simp [hNeg, hPos]
  · by_cases hZero : n = 0
    · subst hZero
      simp [roundNatHalfUp_zero d hd]
    · have hNegOpp : -n < 0 := by omega
      simp [hNeg, hNegOpp]

/-- Exact sign symmetry for `:even`: `.exactround(-n; d; :even) = -.exactround(n; d; :even)`. -/
theorem roundHalfEven_neg_symm (n : Int) (d : Nat) (hd : 0 < d) :
    roundHalfEven (-n) d = -roundHalfEven n d := by
  unfold roundHalfEven
  rw [Int.natAbs_neg]
  by_cases hNeg : n < 0
  · have hPos : ¬ (-n < 0) := by omega
    simp [hNeg, hPos]
  · by_cases hZero : n = 0
    · subst hZero
      simp [roundNatHalfEven_zero d hd]
    · have hNegOpp : -n < 0 := by omega
      simp [hNeg, hNegOpp]

private theorem roundNatHalfUp_mul (q d : Nat) (hd : 0 < d) : roundNatHalfUp (q * d) d = q := by
  unfold roundNatHalfUp
  have hDiv : (q * d) / d = q := Nat.mul_div_cancel q hd
  have hMod : (q * d) % d = 0 := Nat.mul_mod_left q d
  simp [hDiv, hMod]
  omega

private theorem roundNatHalfEven_mul (q d : Nat) (hd : 0 < d) : roundNatHalfEven (q * d) d = q := by
  unfold roundNatHalfEven
  have hDiv : (q * d) / d = q := Nat.mul_div_cancel q hd
  have hMod : (q * d) % d = 0 := Nat.mul_mod_left q d
  simp [hDiv, hMod]
  omega

/-- Exact multiples round without change under `:halfup`. -/
theorem roundHalfUp_exact_multiple (q : Int) (d : Nat) (hd : 0 < d) :
    roundHalfUp (q * (d : Int)) d = q := by
  unfold roundHalfUp
  have hAbs : (q * (d : Int)).natAbs = q.natAbs * d := by
    rw [Int.natAbs_mul, Int.natAbs_ofNat]
  rw [hAbs, roundNatHalfUp_mul q.natAbs d hd]
  by_cases hq : q < 0
  · have hMulNeg : q * (d : Int) < 0 := Int.mul_neg_of_neg_of_pos hq (Int.ofNat_pos.mpr hd)
    simp only [hMulNeg, ↓reduceIte]
    omega
  · have hMulNonneg : ¬ (q * (d : Int) < 0) := by
      have hGe : 0 ≤ q := by omega
      have hProd : 0 ≤ q * (d : Int) := Int.mul_nonneg hGe (Int.ofNat_nonneg d)
      omega
    simp only [hMulNonneg, ↓reduceIte]
    omega

/-- Exact multiples round without change under `:even`. -/
theorem roundHalfEven_exact_multiple (q : Int) (d : Nat) (hd : 0 < d) :
    roundHalfEven (q * (d : Int)) d = q := by
  unfold roundHalfEven
  have hAbs : (q * (d : Int)).natAbs = q.natAbs * d := by
    rw [Int.natAbs_mul, Int.natAbs_ofNat]
  rw [hAbs, roundNatHalfEven_mul q.natAbs d hd]
  by_cases hq : q < 0
  · have hMulNeg : q * (d : Int) < 0 := Int.mul_neg_of_neg_of_pos hq (Int.ofNat_pos.mpr hd)
    simp only [hMulNeg, ↓reduceIte]
    omega
  · have hMulNonneg : ¬ (q * (d : Int) < 0) := by
      have hGe : 0 ≤ q := by omega
      have hProd : 0 ≤ q * (d : Int) := Int.mul_nonneg hGe (Int.ofNat_nonneg d)
      omega
    simp only [hMulNonneg, ↓reduceIte]
    omega

private theorem div_mul_sub_eq (a d : Nat) :
    (((a / d : Nat) : Int) * (d : Int) - (a : Int)) = -((a % d : Nat) : Int) := by
  have hDivMod : (a / d) * d + a % d = a := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod a d
  have hInt : (((a / d : Nat) : Int) * (d : Int)) + ((a % d : Nat) : Int) = (a : Int) := by
    exact_mod_cast hDivMod
  omega

private theorem div_succ_mul_sub_eq (a d : Nat) (hd : 0 < d) :
    (((a / d + 1 : Nat) : Int) * (d : Int) - (a : Int)) = ((d - a % d : Nat) : Int) := by
  have hRemLt : a % d < d := Nat.mod_lt a hd
  have hSub := div_mul_sub_eq a d
  have hDist : (((a / d + 1 : Nat) : Int) * (d : Int)) = (((a / d : Nat) : Int) * (d : Int)) + (d : Int) := by
    push_cast
    rw [Int.add_mul, Int.one_mul]
  omega

private theorem roundNatHalfUp_error (a d : Nat) (hd : 0 < d) :
    2 * Int.natAbs (((roundNatHalfUp a d : Nat) : Int) * (d : Int) - (a : Int)) ≤ d := by
  unfold roundNatHalfUp
  have hRemLt : a % d < d := Nat.mod_lt a hd
  by_cases hGe : 2 * (a % d) ≥ d
  · simp only [hGe, ↓reduceIte]
    rw [div_succ_mul_sub_eq a d hd, Int.natAbs_ofNat]
    omega
  · simp only [hGe, ↓reduceIte]
    rw [div_mul_sub_eq a d, Int.natAbs_neg, Int.natAbs_ofNat]
    omega

private theorem roundNatHalfEven_error (a d : Nat) (hd : 0 < d) :
    2 * Int.natAbs (((roundNatHalfEven a d : Nat) : Int) * (d : Int) - (a : Int)) ≤ d := by
  unfold roundNatHalfEven
  have hRemLt : a % d < d := Nat.mod_lt a hd
  by_cases hGt : 2 * (a % d) > d
  · simp only [hGt, ↓reduceIte]
    rw [div_succ_mul_sub_eq a d hd, Int.natAbs_ofNat]
    omega
  · by_cases hLt : 2 * (a % d) < d
    · simp only [hGt, hLt, ↓reduceIte]
      rw [div_mul_sub_eq a d, Int.natAbs_neg, Int.natAbs_ofNat]
      omega
    · by_cases hEven : (a / d) % 2 = 0
      · simp only [hGt, hLt, hEven, beq_self_eq_true, ↓reduceIte]
        rw [div_mul_sub_eq a d, Int.natAbs_neg, Int.natAbs_ofNat]
        omega
      · have hBeq : ((a / d) % 2 == 0) = false := beq_false_of_ne hEven
        simp only [hGt, hLt, hBeq, Bool.false_eq_true, ↓reduceIte]
        rw [div_succ_mul_sub_eq a d hd, Int.natAbs_ofNat]
        omega

/-- Tight rounding error bound for `:halfup`: `|roundHalfUp(n, d) * d - n| ≤ d / 2`. -/
theorem roundHalfUp_error_bound (n : Int) (d : Nat) (hd : 0 < d) :
    2 * Int.natAbs (roundHalfUp n d * (d : Int) - n) ≤ d := by
  unfold roundHalfUp
  by_cases hNeg : n < 0
  · simp only [hNeg, ↓reduceIte]
    have hNegMul : -((roundNatHalfUp n.natAbs d : Nat) : Int) * (d : Int) =
        -(((roundNatHalfUp n.natAbs d : Nat) : Int) * (d : Int)) := Int.neg_mul _ _
    have hEq : -((roundNatHalfUp n.natAbs d : Nat) : Int) * (d : Int) - n =
        -(((roundNatHalfUp n.natAbs d : Nat) : Int) * (d : Int) - (n.natAbs : Int)) := by
      rw [hNegMul]; omega
    rw [hEq, Int.natAbs_neg]
    exact roundNatHalfUp_error n.natAbs d hd
  · simp only [hNeg, ↓reduceIte]
    have hEq : (n.natAbs : Int) = n := by omega
    rw [← hEq]
    exact roundNatHalfUp_error n.natAbs d hd

/-- Tight rounding error bound for `:even`: `|roundHalfEven(n, d) * d - n| ≤ d / 2`. -/
theorem roundHalfEven_error_bound (n : Int) (d : Nat) (hd : 0 < d) :
    2 * Int.natAbs (roundHalfEven n d * (d : Int) - n) ≤ d := by
  unfold roundHalfEven
  by_cases hNeg : n < 0
  · simp only [hNeg, ↓reduceIte]
    have hNegMul : -((roundNatHalfEven n.natAbs d : Nat) : Int) * (d : Int) =
        -(((roundNatHalfEven n.natAbs d : Nat) : Int) * (d : Int)) := Int.neg_mul _ _
    have hEq : -((roundNatHalfEven n.natAbs d : Nat) : Int) * (d : Int) - n =
        -(((roundNatHalfEven n.natAbs d : Nat) : Int) * (d : Int) - (n.natAbs : Int)) := by
      rw [hNegMul]; omega
    rw [hEq, Int.natAbs_neg]
    exact roundNatHalfEven_error n.natAbs d hd
  · simp only [hNeg, ↓reduceIte]
    have hEq : (n.natAbs : Int) = n := by omega
    rw [← hEq]
    exact roundNatHalfEven_error n.natAbs d hd

/-- Banker's tie-breaking: on an exact half-tie `(2*k + 1) * h` divided by `2 * h` (`h > 0`),
    `roundNatHalfEven` always returns an even natural number. -/
theorem roundNatHalfEven_tie_is_even (k h : Nat) (hh : 0 < h) :
    roundNatHalfEven (k * (2 * h) + h) (2 * h) % 2 = 0 := by
  unfold roundNatHalfEven
  have h2h : 0 < 2 * h := by omega
  have hDiv : (k * (2 * h) + h) / (2 * h) = k := by
    rw [Nat.mul_comm k (2 * h), Nat.mul_add_div h2h, Nat.div_eq_of_lt (by omega : h < 2 * h)]
    omega
  have hMod : (k * (2 * h) + h) % (2 * h) = h := by
    rw [Nat.mul_comm k (2 * h), Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega : h < 2 * h)]
  simp only [hDiv, hMod]
  have hNotGt : ¬ (2 * h > 2 * h) := by omega
  have hNotLt : ¬ (2 * h < 2 * h) := by omega
  simp only [hNotGt, hNotLt, ↓reduceIte]
  by_cases hEven : k % 2 = 0
  · simp [hEven]
  · have hBeq : (k % 2 == 0) = false := beq_false_of_ne hEven
    simp [hBeq]
    omega

/-! ### Pro-rata penny conservation (exact integer-cent target scaling) -/

def listSum : List Int → Int
  | [] => 0
  | x :: xs => x + listSum xs

/-- Add `delta` to index `idx` of `xs` (when `idx < xs.length`). -/
def addAt : List Int → Nat → Int → List Int
  | [], _, _ => []
  | x :: xs, 0, delta => (x + delta) :: xs
  | x :: xs, idx + 1, delta => x :: addAt xs idx delta

/-- Allocate the exact rounding residual `total - listSum scaled` to bucket `idx`. -/
def allocateResidual (total : Int) (scaled : List Int) (idx : Nat) : List Int :=
  addAt scaled idx (total - listSum scaled)

private theorem listSum_addAt (xs : List Int) (idx : Nat) (delta : Int) (hLt : idx < xs.length) :
    listSum (addAt xs idx delta) = listSum xs + delta := by
  induction xs generalizing idx with
  | nil => cases hLt
  | cons x xs ih =>
    cases idx with
    | zero => simp [addAt, listSum]; omega
    | succ i =>
      have hLt' : i < xs.length := Nat.lt_of_succ_lt_succ hLt
      simp [addAt, listSum, ih i hLt']
      omega

/-- Exact penny-conservation theorem: distributing the rounding residual to any valid symbol
    bucket preserves `listSum (allocateResidual total scaled idx) = total` with zero drift. -/
theorem allocateResidual_conserves_total (total : Int) (scaled : List Int) (idx : Nat)
    (hLt : idx < scaled.length) :
    listSum (allocateResidual total scaled idx) = total := by
  unfold allocateResidual
  rw [listSum_addAt scaled idx (total - listSum scaled) hLt]
  omega

end KlongSpec.ExactRound
