import BigintAdd

set_option linter.unusedVariables false

namespace KlongSpec.BigintToom

def eval0 (x0 x1 x2 : Int) := x0
def eval1 (x0 x1 x2 : Int) := x0 + x1 + x2
def evalNeg1 (x0 x1 x2 : Int) := x0 - x1 + x2
def evalNeg2 (x0 x1 x2 : Int) := x0 - 2 * x1 + 4 * x2

def w0 (x0 x1 x2 y0 y1 y2 : Int) := x0 * y0
def w1 (x0 x1 x2 y0 y1 y2 : Int) := x0 * y1 + x1 * y0
def w2 (x0 x1 x2 y0 y1 y2 : Int) := x0 * y2 + x1 * y1 + x2 * y0
def w3 (x0 x1 x2 y0 y1 y2 : Int) := x1 * y2 + x2 * y1
def w4 (x0 x1 x2 y0 y1 y2 : Int) := x2 * y2

theorem evaluation_points (x0 x1 x2 y0 y1 y2 : Int) :
    eval0 x0 x1 x2 * eval0 y0 y1 y2 = w0 x0 x1 x2 y0 y1 y2 ∧
    eval1 x0 x1 x2 * eval1 y0 y1 y2 =
      w0 x0 x1 x2 y0 y1 y2 + w1 x0 x1 x2 y0 y1 y2 +
      w2 x0 x1 x2 y0 y1 y2 + w3 x0 x1 x2 y0 y1 y2 + w4 x0 x1 x2 y0 y1 y2 ∧
    evalNeg1 x0 x1 x2 * evalNeg1 y0 y1 y2 =
      w0 x0 x1 x2 y0 y1 y2 - w1 x0 x1 x2 y0 y1 y2 +
      w2 x0 x1 x2 y0 y1 y2 - w3 x0 x1 x2 y0 y1 y2 + w4 x0 x1 x2 y0 y1 y2 ∧
    evalNeg2 x0 x1 x2 * evalNeg2 y0 y1 y2 =
      w0 x0 x1 x2 y0 y1 y2 - 2*w1 x0 x1 x2 y0 y1 y2 +
      4*w2 x0 x1 x2 y0 y1 y2 - 8*w3 x0 x1 x2 y0 y1 y2 +
      16*w4 x0 x1 x2 y0 y1 y2 := by
  simp only [eval0, eval1, evalNeg1, evalNeg2, w0, w1, w2, w3, w4,
    Int.mul_add, Int.add_mul, Int.mul_sub, Int.sub_mul,
    Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  constructor
  · trivial
  constructor
  · omega
  · constructor
    · omega
    · rw [show (2 : Int) * 2 = 4 by decide,
          show (2 : Int) * 4 = 8 by decide,
          show (4 : Int) * 4 = 16 by decide]
      omega

/- These equations are the exactness obligations for `/ 3` and both `>> 1`
steps in the locked interpolation sequence. They also retain signed values. -/
theorem interpolation
    (r0 r1 r2 r3 r4 t3 t1 t2 comp3 comp2 comp1 : Int)
    (div3 : 3 * t3 = r3 - r1)
    (half1 : 2 * t1 = r1 - r2)
    (start2 : t2 = r2 - r0)
    (half3 : 2 * (comp3 - 2*r4) = t2 - t3)
    (finish2 : comp2 = t2 + t1 - r4)
    (finish1 : comp1 = t1 - comp3) :
    (r1 = r0 + comp1 + comp2 + comp3 + r4 ∧
     r2 = r0 - comp1 + comp2 - comp3 + r4 ∧
     r3 = r0 - 2*comp1 + 4*comp2 - 8*comp3 + 16*r4) := by
  omega

theorem interpolation_recovers_coefficients
    (x0 x1 x2 y0 y1 y2 r0 r1 r2 r3 r4 t3 t1 t2 comp3 comp2 comp1 : Int)
    (points :
      r0 = w0 x0 x1 x2 y0 y1 y2 ∧
      r1 = w0 x0 x1 x2 y0 y1 y2 + w1 x0 x1 x2 y0 y1 y2 +
        w2 x0 x1 x2 y0 y1 y2 + w3 x0 x1 x2 y0 y1 y2 + w4 x0 x1 x2 y0 y1 y2 ∧
      r2 = w0 x0 x1 x2 y0 y1 y2 - w1 x0 x1 x2 y0 y1 y2 +
        w2 x0 x1 x2 y0 y1 y2 - w3 x0 x1 x2 y0 y1 y2 + w4 x0 x1 x2 y0 y1 y2 ∧
      r3 = w0 x0 x1 x2 y0 y1 y2 - 2*w1 x0 x1 x2 y0 y1 y2 +
        4*w2 x0 x1 x2 y0 y1 y2 - 8*w3 x0 x1 x2 y0 y1 y2 +
        16*w4 x0 x1 x2 y0 y1 y2 ∧ r4 = w4 x0 x1 x2 y0 y1 y2)
    (div3 : 3*t3 = r3-r1) (half1 : 2*t1 = r1-r2) (start2 : t2=r2-r0)
    (half3 : 2*(comp3-2*r4)=t2-t3)
    (finish2 : comp2=t2+t1-r4) (finish1 : comp1=t1-comp3) :
    comp1 = w1 x0 x1 x2 y0 y1 y2 ∧ comp2 = w2 x0 x1 x2 y0 y1 y2 ∧
      comp3 = w3 x0 x1 x2 y0 y1 y2 := by
  obtain ⟨e1, e2, e3⟩ := interpolation r0 r1 r2 r3 r4 t3 t1 t2 comp3 comp2 comp1
    div3 half1 start2 half3 finish2 finish1
  omega

theorem recompose (base acc w0 w1 w2 w3 w4 : Int) :
    acc + w0 + base*w1 + (base*base)*w2 + (base*base*base)*w3 +
        (base*base*base*base)*w4 =
      acc + (w0 + base*(w1 + base*(w2 + base*(w3 + base*w4)))) := by
  simp only [Int.mul_add, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  omega

theorem product_of_three_chunks (base x0 x1 x2 y0 y1 y2 : Int) :
    (x0 + base * (x1 + base * x2)) * (y0 + base * (y1 + base * y2)) =
      w0 x0 x1 x2 y0 y1 y2 + base * (w1 x0 x1 x2 y0 y1 y2 + base *
        (w2 x0 x1 x2 y0 y1 y2 + base * (w3 x0 x1 x2 y0 y1 y2 + base *
          w4 x0 x1 x2 y0 y1 y2))) := by
  simp only [w0, w1, w2, w3, w4, Int.add_mul, Int.mul_add]
  ac_rfl

-- The division by three truncates toward zero, and signed right shifts by
-- one round down. Evaluation at the five points makes each dividend exact.
theorem exact_signed_interpolation (c0 c1 c2 c3 c4 : Int) :
    let r1 := c0 + c1 + c2 + c3 + c4
    let r2 := c0 - c1 + c2 - c3 + c4
    let r3 := c0 - 2*c1 + 4*c2 - 8*c3 + 16*c4
    let t3 := (r3 - r1).tdiv 3
    let t1 := (r1 - r2) / 2
    let t2 := r2 - c0
    let third := (t2 - t3) / 2 + 2*c4
    3*t3 = r3-r1 ∧ 2*t1 = r1-r2 ∧ 2*(third-2*c4) = t2-t3 ∧
      t1 - third = c1 ∧ t2 + t1 - c4 = c2 ∧ third = c3 := by
  dsimp only
  have div3 : (c0 - 2*c1 + 4*c2 - 8*c3 + 16*c4) - (c0 + c1 + c2 + c3 + c4) =
      (-c1 + c2 - 3*c3 + 5*c4) * 3 := by omega
  rw [div3, Int.mul_tdiv_cancel _ (by decide)]
  omega

theorem evaluation_magnitudes_lt_seven (bound : Nat) (positive : 0 < bound)
    (x0 x1 x2 : Int) (h0 : x0.natAbs < bound) (h1 : x1.natAbs < bound)
    (h2 : x2.natAbs < bound) :
    (eval0 x0 x1 x2).natAbs < 7*bound ∧
      (eval1 x0 x1 x2).natAbs < 7*bound ∧
      (evalNeg1 x0 x1 x2).natAbs < 7*bound ∧
      (evalNeg2 x0 x1 x2).natAbs < 7*bound := by
  have add01 := Int.natAbs_add_le x0 x1
  have add012 := Int.natAbs_add_le (x0 + x1) x2
  have sub01 := Int.natAbs_sub_le x0 x1
  have sub012 := Int.natAbs_add_le (x0 - x1) x2
  have twice := Int.natAbs_mul (2 : Int) x1
  have four := Int.natAbs_mul (4 : Int) x2
  have subTwice := Int.natAbs_sub_le x0 (2*x1)
  have addFour := Int.natAbs_add_le (x0 - 2*x1) (4*x2)
  simp only [eval0, eval1, evalNeg1, evalNeg2, Int.natAbs_ofNat] at *
  omega

theorem evaluation_fits_extra_limb (radix i : Nat) (radixLarge : 7 < radix)
    (x0 x1 x2 : Int)
    (h0 : x0.natAbs < radix^i) (h1 : x1.natAbs < radix^i)
    (h2 : x2.natAbs < radix^i) :
    (eval0 x0 x1 x2).natAbs < radix^(i+1) ∧
      (eval1 x0 x1 x2).natAbs < radix^(i+1) ∧
      (evalNeg1 x0 x1 x2).natAbs < radix^(i+1) ∧
      (evalNeg2 x0 x1 x2).natAbs < radix^(i+1) := by
  have basePositive : 0 < radix^i := Nat.pow_pos (by omega)
  obtain ⟨hEval0, hEval1, hEvalNeg1, hEvalNeg2⟩ :=
    evaluation_magnitudes_lt_seven (radix^i) basePositive x0 x1 x2 h0 h1 h2
  have sevenBelow : 7 * radix^i < radix * radix^i :=
    (Nat.mul_lt_mul_right basePositive).2 radixLarge
  rw [Nat.pow_succ, Nat.mul_comm (radix^i) radix]
  exact ⟨Nat.lt_trans hEval0 sevenBelow, Nat.lt_trans hEval1 sevenBelow,
    Nat.lt_trans hEvalNeg1 sevenBelow, Nat.lt_trans hEvalNeg2 sevenBelow⟩

theorem normalized_length_from_magnitude (radix i : Nat) (positive : 0 < radix)
    (limbs : List Nat) (nonempty : limbs ≠ []) (normal : BigintAdd.Normal limbs)
    (magnitudeBound : BigintAdd.magnitude radix limbs < radix^(i+1)) :
    limbs.length ≤ i+1 := by
  have lower := BigintAdd.normal_magnitude_ge radix limbs nonempty normal
  by_cases enough : limbs.length ≤ i+1
  · exact enough
  · have exponent : i+1 ≤ limbs.length-1 := by omega
    have powers := Nat.pow_le_pow_right positive exponent
    exfalso
    omega

theorem evaluated_normalized_length (radix i : Nat) (radixLarge : 7 < radix)
    (x0 x1 x2 : Int) (h0 : x0.natAbs < radix^i) (h1 : x1.natAbs < radix^i)
    (h2 : x2.natAbs < radix^i) (value : Int) (limbs : List Nat)
    (selected : value = eval0 x0 x1 x2 ∨ value = eval1 x0 x1 x2 ∨
      value = evalNeg1 x0 x1 x2 ∨ value = evalNeg2 x0 x1 x2)
    (represents : BigintAdd.magnitude radix limbs = value.natAbs)
    (normal : BigintAdd.Normal limbs) :
    limbs.length ≤ i+1 := by
  by_cases empty : limbs = []
  · simp [empty]
  · have fits := evaluation_fits_extra_limb radix i radixLarge x0 x1 x2 h0 h1 h2
    have valueFits : value.natAbs < radix^(i+1) := by
      rcases fits with ⟨at0, at1, atNeg1, atNeg2⟩
      rcases selected with equal | equal | equal | equal
      · simpa [equal] using at0
      · simpa [equal] using at1
      · simpa [equal] using atNeg1
      · simpa [equal] using atNeg2
    apply normalized_length_from_magnitude radix i (by omega) limbs empty normal
    rw [represents]
    exact valueFits

theorem chunk_magnitude_fits (radix i : Nat) (positive : 0 < radix)
    (chunk : List Nat) (valid : BigintAdd.Digits radix chunk)
    (lengthBound : chunk.length ≤ i) :
    BigintAdd.magnitude radix chunk < radix^i := by
  have valueBound := BigintAdd.magnitude_lt_power radix chunk valid
  exact Nat.lt_of_lt_of_le valueBound (Nat.pow_le_pow_right positive lengthBound)

theorem evaluated_chunks_normalize_to_extra_limb (radix i : Nat) (radixLarge : 7 < radix)
    (chunk0 chunk1 chunk2 normalized : List Nat)
    (valid0 : BigintAdd.Digits radix chunk0) (valid1 : BigintAdd.Digits radix chunk1)
    (valid2 : BigintAdd.Digits radix chunk2)
    (length0 : chunk0.length ≤ i) (length1 : chunk1.length ≤ i)
    (length2 : chunk2.length ≤ i) (value : Int)
    (selected : value = eval0 (BigintAdd.magnitude radix chunk0) (BigintAdd.magnitude radix chunk1)
        (BigintAdd.magnitude radix chunk2) ∨
      value = eval1 (BigintAdd.magnitude radix chunk0) (BigintAdd.magnitude radix chunk1)
        (BigintAdd.magnitude radix chunk2) ∨
      value = evalNeg1 (BigintAdd.magnitude radix chunk0) (BigintAdd.magnitude radix chunk1)
        (BigintAdd.magnitude radix chunk2) ∨
      value = evalNeg2 (BigintAdd.magnitude radix chunk0) (BigintAdd.magnitude radix chunk1)
        (BigintAdd.magnitude radix chunk2))
    (represents : BigintAdd.magnitude radix normalized = value.natAbs)
    (normal : BigintAdd.Normal normalized) : normalized.length ≤ i+1 := by
  have positive : 0 < radix := by omega
  apply evaluated_normalized_length radix i radixLarge
    (BigintAdd.magnitude radix chunk0) (BigintAdd.magnitude radix chunk1)
      (BigintAdd.magnitude radix chunk2)
  · simpa using chunk_magnitude_fits radix i positive chunk0 valid0 length0
  · simpa using chunk_magnitude_fits radix i positive chunk1 valid1 length1
  · simpa using chunk_magnitude_fits radix i positive chunk2 valid2 length2
  · simpa using selected
  · exact represents
  · exact normal

theorem radices_32_and_64_exceed_seven : 7 < 2^32 ∧ 7 < 2^64 := by decide

/- In this branch x.len>256, x.len≤y.len and y.len<2*x.len. Each evaluated
operand is assumed to normalize to at most i+1 limbs; this is the explicit
carry premise for sums such as x0+x1+x2. -/
theorem evaluation_children_decrease (xLen yLen childX childY : Nat)
    (large : 256 < xLen) (_ordered : xLen ≤ yLen) (_notHalf : yLen < 2*xLen)
    (childXBound : childX ≤ yLen/3 + 2) (childYBound : childY ≤ yLen/3 + 2) :
    childX + childY < xLen + yLen := by
  omega

end KlongSpec.BigintToom
