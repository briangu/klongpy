import BigintAdd

namespace KlongSpec.BigintMul
open BigintAdd (magnitude Digits)

/- `num-bigint`'s portable `mul_with_carry` evaluates this step in a type
twice as wide as a digit.  `fitsWide` is the exact implementation assumption:
the product plus incoming carry must be below radix^2.  The executable Kani
certificate checks that assumption for every u32/u64 input to the extracted
production body. -/
def widenedStep (radix a b carry : Nat) : Nat × Nat :=
  let total := a * b + carry
  (total % radix, total / radix)

theorem widened_step_identity (radix a b carry : Nat) (positive : 0 < radix) :
    let (digit, nextCarry) := widenedStep radix a b carry
    digit < radix ∧ digit + radix * nextCarry = a * b + carry := by
  simp only [widenedStep]
  exact ⟨Nat.mod_lt _ positive, Nat.mod_add_div _ _⟩

theorem widened_step_carry_range (radix a b carry : Nat) (positive : 0 < radix)
    (fitsWide : a * b + carry < radix * radix) :
    (widenedStep radix a b carry).2 < radix := by
  simp only [widenedStep]
  exact (Nat.div_lt_iff_lt_mul positive).2 fitsWide

/- This is the loop invariant used by scalar multiplication.  It intentionally
does not model `mac3`, Karatsuba, or Toom multiplication. -/
def scalarDigits (radix scalar : Nat) : List Nat → Nat → List Nat × Nat
  | [], carry => ([], carry)
  | digit :: rest, carry =>
      let (out, next) := widenedStep radix digit scalar carry
      let (suffix, final) := scalarDigits radix scalar rest next
      (out :: suffix, final)

theorem bounded_product_and_carry (radix a b carry : Nat) (positive : 0 < radix)
    (aFit : a < radix) (bFit : b < radix) (carryFit : carry < radix) :
    a * b + carry < radix * radix := by
  by_cases aZero : a = 0
  · simp [aZero, carryFit, Nat.lt_of_lt_of_le carryFit
      (Nat.le_mul_of_pos_left radix positive)]
  · have aPositive : 0 < a := Nat.zero_lt_of_ne_zero aZero
    have product : a * b < a * radix := (Nat.mul_lt_mul_left aPositive).2 bFit
    have subtotal : a * b + carry < a * radix + radix := Nat.add_lt_add product carryFit
    have scaled : (a + 1) * radix ≤ radix * radix :=
      Nat.mul_le_mul_right radix (Nat.add_one_le_iff.mpr aFit)
    simp only [Nat.add_mul, Nat.one_mul] at scaled
    exact Nat.lt_of_lt_of_le subtotal scaled

theorem one_limb_contract (radix a b carry : Nat) (positive : 0 < radix)
    (fitsWide : a * b + carry < radix * radix) :
    let (digit, nextCarry) := widenedStep radix a b carry
    digit < radix ∧ nextCarry < radix ∧
      digit + radix * nextCarry = a * b + carry := by
  obtain ⟨digitFit, identity⟩ := widened_step_identity radix a b carry positive
  exact ⟨digitFit, widened_step_carry_range radix a b carry positive fitsWide, identity⟩

theorem scalar_low_and_suffix
    (radix span scalar digit rest out outRest carry next final : Nat)
    (low : out + radix * next = digit * scalar + carry)
    (suffix : outRest + span * final = scalar * rest + next) :
    (out + radix * outRest) + (span * radix) * final =
      scalar * (digit + radix * rest) + carry := by
  have commute : radix * (scalar * rest) = scalar * (radix * rest) := by
    simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  have commuteDigit : digit * scalar = scalar * digit := Nat.mul_comm _ _
  rw [Nat.mul_comm span radix, Nat.mul_assoc radix span final,
    Nat.add_assoc out, ← Nat.mul_add, suffix,
    Nat.mul_add radix (scalar * rest) next,
    Nat.mul_add scalar digit (radix * rest), commute]
  omega

theorem scalar_digits_correct (radix scalar : Nat) (positive : 0 < radix)
    (scalarFit : scalar < radix) (digits : List Nat) (carry : Nat)
    (digitsFit : Digits radix digits) (carryFit : carry < radix) :
    let (output, finalCarry) := scalarDigits radix scalar digits carry
    output.length = digits.length ∧ Digits radix output ∧ finalCarry < radix ∧
      magnitude radix output + radix ^ digits.length * finalCarry =
        scalar * magnitude radix digits + carry := by
  induction digits generalizing carry with
  | nil => simp [scalarDigits, magnitude, Digits, carryFit]
  | cons digit rest ih =>
    have digitFit : digit < radix := digitsFit digit (by simp)
    have restFit : Digits radix rest := fun d member =>
      digitsFit d (List.mem_cons_of_mem digit member)
    have totalFits := bounded_product_and_carry radix digit scalar carry positive
      digitFit scalarFit carryFit
    cases step : widenedStep radix digit scalar carry with
    | mk out next =>
      obtain ⟨outFit, nextFit, low⟩ :=
        step ▸ one_limb_contract radix digit scalar carry positive totalFits
      cases suffix : scalarDigits radix scalar rest next with
      | mk outRest final =>
        obtain ⟨length, outputFit, finalFit, high⟩ :=
          suffix ▸ ih next restFit nextFit
        simp only [scalarDigits, step, suffix]
        refine ⟨by simp [length], ?_, finalFit, ?_⟩
        · intro d member
          rcases List.mem_cons.mp member with rfl | tail
          · exact outFit
          · exact outputFit d tail
        · simp only [magnitude, List.length_cons, Nat.pow_succ]
          exact scalar_low_and_suffix radix (radix ^ rest.length) scalar digit
            (magnitude radix rest) out (magnitude radix outRest) carry next final low high

theorem scalar_multiplication_exact (radix scalar : Nat) (positive : 0 < radix)
    (scalarFit : scalar < radix) (digits : List Nat) (digitsFit : Digits radix digits) :
    let (output, finalCarry) := scalarDigits radix scalar digits 0
    output.length = digits.length ∧ Digits radix output ∧ finalCarry < radix ∧
      magnitude radix output + radix ^ digits.length * finalCarry =
        scalar * magnitude radix digits := by
  simpa using scalar_digits_correct radix scalar positive scalarFit digits 0 digitsFit positive

-- The in-place digit loop only extends its buffer if its final carry is nonzero.
def scalarOutput (radix scalar : Nat) (digits : List Nat) : List Nat :=
  let (output, carry) := scalarDigits radix scalar digits 0
  BigintAdd.finishCarry output carry

theorem scalar_output_exact (radix scalar : Nat) (positive : 0 < radix)
    (scalarFit : scalar < radix) (digits : List Nat) (digitsFit : Digits radix digits) :
    Digits radix (scalarOutput radix scalar digits) ∧
      magnitude radix (scalarOutput radix scalar digits) = scalar * magnitude radix digits := by
  have result := scalar_multiplication_exact radix scalar positive scalarFit digits digitsFit
  cases trace : scalarDigits radix scalar digits 0 with
  | mk output carry =>
    rw [trace] at result
    obtain ⟨len, valid, fits, exactValue⟩ := result
    simp only [scalarOutput, trace, BigintAdd.finishCarry]
    split
    · rename_i zero
      exact ⟨valid, by simpa [zero] using exactValue⟩
    · constructor
      · intro digit member
        rcases List.mem_append.mp member with kept | high
        · exact valid digit kept
        · simpa [List.mem_singleton.mp high] using fits
      · simpa [BigintAdd.magnitude_append, magnitude, len] using exactValue

theorem scalar_output_normal (radix scalar : Nat) (positive : 0 < radix)
    (nonzero : 0 < scalar) (scalarFit : scalar < radix) (digits : List Nat)
    (digitsFit : Digits radix digits) (normal : BigintAdd.Normal digits) :
    BigintAdd.Normal (scalarOutput radix scalar digits) := by
  have result := scalar_multiplication_exact radix scalar positive scalarFit digits digitsFit
  cases trace : scalarDigits radix scalar digits 0 with
  | mk output carry =>
    rw [trace] at result
    obtain ⟨len, valid, _, exactValue⟩ := result
    simp only [scalarOutput, trace, BigintAdd.finishCarry]
    split
    · rename_i zero
      intro highZero
      obtain ⟨lower, shape⟩ := List.getLast?_eq_some_iff.mp highZero
      have smaller := BigintAdd.magnitude_lt_power radix lower
        (fun d member => valid d (shape.symm ▸ List.mem_append_left [0] member))
      have width : lower.length + 1 = digits.length := by simpa [shape] using len
      have low := BigintAdd.normal_magnitude_ge radix digits (by
        intro empty
        simp [empty] at width) normal
      have same : digits.length - 1 = lower.length := by omega
      rw [same] at low
      have product := Nat.le_mul_of_pos_left (magnitude radix digits) nonzero
      simp [shape, zero, BigintAdd.magnitude_append, magnitude] at exactValue
      omega
    · rename_i nonzeroCarry
      simpa [BigintAdd.Normal] using nonzeroCarry

end KlongSpec.BigintMul
