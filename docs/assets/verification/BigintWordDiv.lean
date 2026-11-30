import BigintAdd

namespace KlongSpec.BigintWordDiv

open KlongSpec.BigintAdd (magnitude Digits)

def wordStep (radix divisor remainder digit : Nat) : Nat × Nat :=
  let total := remainder * radix + digit
  (total / divisor, total % divisor)

def wordDiv (radix divisor : Nat) : List Nat → List Nat × Nat
  | [] => ([], 0)
  | digit :: higher =>
      let (quotientHigher, remainderHigher) := wordDiv radix divisor higher
      let (quotientDigit, remainder) := wordStep radix divisor remainderHigher digit
      (quotientDigit :: quotientHigher, remainder)

theorem word_step_correct (radix divisor remainder digit : Nat)
    (divisorPositive : 0 < divisor) (remainderFit : remainder < divisor)
    (digitFit : digit < radix) :
    let (quotient, nextRemainder) := wordStep radix divisor remainder digit
    quotient < radix ∧ nextRemainder < divisor ∧
      remainder * radix + digit = quotient * divisor + nextRemainder := by
  simp only [wordStep]
  have totalBound : remainder * radix + digit < divisor * radix := by
    have scaled := Nat.mul_le_mul_right radix (Nat.add_one_le_iff.mpr remainderFit)
    simp only [Nat.add_mul, Nat.one_mul] at scaled
    have next : remainder * radix + digit < remainder * radix + radix := by omega
    omega
  refine ⟨(Nat.div_lt_iff_lt_mul divisorPositive).2 ?_, Nat.mod_lt _ divisorPositive, ?_⟩
  · simpa [Nat.mul_comm] using totalBound
  · rw [Nat.mul_comm]
    simpa [Nat.mul_comm] using (Nat.div_add_mod (remainder * radix + digit) divisor).symm

theorem word_div_correct (radix divisor : Nat) (divisorPositive : 0 < divisor)
    (digits : List Nat) (digitsFit : Digits radix digits) :
    let (quotient, remainder) := wordDiv radix divisor digits
    quotient.length = digits.length ∧ Digits radix quotient ∧ remainder < divisor ∧
      magnitude radix digits = divisor * magnitude radix quotient + remainder := by
  induction digits with
  | nil => simp [wordDiv, magnitude, Digits, divisorPositive]
  | cons digit higher ih =>
    have digitFit := digitsFit digit (by simp)
    have higherFit : Digits radix higher := fun d member =>
      digitsFit d (List.mem_cons_of_mem digit member)
    cases highRun : wordDiv radix divisor higher with
    | mk quotientHigher remainderHigher =>
      obtain ⟨highLength, highDigits, highRemainder, highEquation⟩ := highRun ▸ ih higherFit
      cases lowRun : wordStep radix divisor remainderHigher digit with
      | mk quotientDigit remainder =>
        obtain ⟨quotientFit, remainderFit, stepEquation⟩ := lowRun ▸
          word_step_correct radix divisor remainderHigher digit divisorPositive highRemainder digitFit
        simp only [wordDiv, highRun, lowRun]
        refine ⟨by simp [highLength], ?_, remainderFit, ?_⟩
        · intro d member
          rcases List.mem_cons.mp member with rfl | tail
          · exact quotientFit
          · exact highDigits d tail
        · simp only [magnitude]
          rw [highEquation, Nat.mul_add]
          have commute : radix * (divisor * magnitude radix quotientHigher) =
              divisor * (radix * magnitude radix quotientHigher) := by
            simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
          have stepCommute : digit + radix * remainderHigher =
              divisor * quotientDigit + remainder := by
            simpa [Nat.add_comm, Nat.mul_comm] using stepEquation
          rw [Nat.mul_add]
          omega

def signedQuotient (negative : Bool) (magnitudeValue : Nat) : Int :=
  if negative then -(Int.ofNat magnitudeValue) else Int.ofNat magnitudeValue

theorem signed_truncation_rule (negative : Bool) (divisor quotient remainder : Nat)
    (magnitudeValue : Nat)
    (equation : magnitudeValue = divisor * quotient + remainder) :
    signedQuotient negative magnitudeValue = Int.ofNat divisor * signedQuotient negative quotient +
      signedQuotient negative remainder := by
  cases negative <;>
    simp_all [signedQuotient, Int.ofNat_add, Int.ofNat_mul, Int.mul_neg, Int.neg_add]

theorem exact_division_by_three (radix : Nat) (digits quotient : List Nat)
    (run : wordDiv radix 3 digits = (quotient, 0))
    (digitsFit : Digits radix digits) :
    magnitude radix digits = 3 * magnitude radix quotient := by
  have result := word_div_correct radix 3 (by decide) digits digitsFit
  rw [run] at result
  simpa using result.2.2.2

end KlongSpec.BigintWordDiv
