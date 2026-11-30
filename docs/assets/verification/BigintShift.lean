import BigintMul

namespace KlongSpec.BigintShift

open BigintAdd (Digits magnitude)

-- The source certificate checks that the locked `biguint_shl2` loop computes
-- this quotient/remainder step with unsigned word operations.  Writing the
-- mathematical step this way makes its connection to scalar multiplication
-- explicit and independent of a particular 32- or 64-bit limb width.
def shiftStep (radix k digit carry : Nat) : Nat × Nat :=
  let total := digit * 2 ^ k + carry
  (total % radix, total / radix)

theorem shift_step_is_widened_multiply (radix k digit carry : Nat) :
    shiftStep radix k digit carry = BigintMul.widenedStep radix digit (2 ^ k) carry := rfl

abbrev LimbStep := Nat → Nat → Nat × Nat

-- This is precisely the boundary discharged by the two Kani harnesses: for
-- a valid source limb and the bounded carry produced by the preceding limb,
-- the locked shift/or step implements the mathematical step and produces a
-- carry suitable for the next iteration.
def SourceStepCorrect (radix k : Nat) (step : LimbStep) : Prop :=
  ∀ digit carry, digit < radix → carry < 2 ^ k →
    step digit carry = shiftStep radix k digit carry ∧ (step digit carry).2 < 2 ^ k

def sourceDigits (step : LimbStep) : List Nat → Nat → List Nat × Nat
  | [], carry => ([], carry)
  | digit :: rest, carry =>
      let (out, next) := step digit carry
      let (suffix, final) := sourceDigits step rest next
      (out :: suffix, final)

def shiftDigits (radix k : Nat) : List Nat → Nat → List Nat × Nat
  | [], carry => ([], carry)
  | digit :: rest, carry =>
      let (out, next) := shiftStep radix k digit carry
      let (suffix, final) := shiftDigits radix k rest next
      (out :: suffix, final)

theorem source_digits_refine_shift (radix k : Nat) (step : LimbStep)
    (stepCorrect : SourceStepCorrect radix k step) (digits : List Nat) (carry : Nat)
    (digitsFit : Digits radix digits) (carryFit : carry < 2 ^ k) :
    sourceDigits step digits carry = shiftDigits radix k digits carry ∧
      (sourceDigits step digits carry).2 < 2 ^ k := by
  induction digits generalizing carry with
  | nil => simp [sourceDigits, shiftDigits, carryFit]
  | cons digit rest ih =>
    have digitFit : digit < radix := digitsFit digit (by simp)
    have restFit : Digits radix rest := fun d member =>
      digitsFit d (List.mem_cons_of_mem digit member)
    obtain ⟨stepEq, nextFit⟩ := stepCorrect digit carry digitFit carryFit
    cases sourceStep : step digit carry with
    | mk out next =>
      have shiftStep : shiftStep radix k digit carry = (out, next) := stepEq.symm.trans sourceStep
      obtain ⟨suffixEq, finalFit⟩ := ih next restFit (by simpa [sourceStep] using nextFit)
      constructor
      · simp [sourceDigits, sourceStep, shiftDigits, shiftStep, suffixEq]
      · simpa [sourceDigits, sourceStep] using finalFit

theorem shift_digits_are_scalar_digits (radix k : Nat) (digits : List Nat) (carry : Nat) :
    shiftDigits radix k digits carry = BigintMul.scalarDigits radix (2 ^ k) digits carry := by
  induction digits generalizing carry with
  | nil => rfl
  | cons digit rest ih =>
    simp only [shiftDigits, BigintMul.scalarDigits, shift_step_is_widened_multiply]
    cases BigintMul.widenedStep radix digit (2 ^ k) carry with
    | mk out next => simp [ih]

def shiftOutput (radix k : Nat) (digits : List Nat) : List Nat :=
  let (output, carry) := shiftDigits radix k digits 0
  BigintAdd.finishCarry output carry

def sourceShiftOutput (step : LimbStep) (digits : List Nat) : List Nat :=
  let (output, carry) := sourceDigits step digits 0
  BigintAdd.finishCarry output carry

theorem source_output_refines_shift (radix k : Nat) (step : LimbStep)
    (stepCorrect : SourceStepCorrect radix k step) (digits : List Nat)
    (digitsFit : Digits radix digits) :
    sourceShiftOutput step digits = shiftOutput radix k digits := by
  have initial : 0 < 2 ^ k := Nat.two_pow_pos k
  have run := (source_digits_refine_shift radix k step stepCorrect digits 0 digitsFit initial).1
  simp [sourceShiftOutput, shiftOutput, run]

theorem shift_output_is_scalar_output (radix k : Nat) (digits : List Nat) :
    shiftOutput radix k digits = BigintMul.scalarOutput radix (2 ^ k) digits := by
  simp [shiftOutput, BigintMul.scalarOutput, shift_digits_are_scalar_digits]

-- `k` is `trailing_zeros` of a nontrivial one-limb power-of-two scalar.
-- No bound on the input length occurs. `scalar_output_exact` covers both
-- outcomes of the production `if carry != 0 { push(carry) }`.
theorem nontrivial_power_of_two_shift_exact (wordBits k : Nat)
    (_wordPositive : 0 < wordBits) (_nontrivial : 0 < k) (withinWord : k < wordBits)
    (digits : List Nat) (digitsFit : Digits (2 ^ wordBits) digits) :
    Digits (2 ^ wordBits) (shiftOutput (2 ^ wordBits) k digits) ∧
      magnitude (2 ^ wordBits) (shiftOutput (2 ^ wordBits) k digits) =
        2 ^ k * magnitude (2 ^ wordBits) digits := by
  rw [shift_output_is_scalar_output]
  apply BigintMul.scalar_output_exact
  · exact Nat.two_pow_pos wordBits
  · have step : 2 ^ k < 2 ^ (k + 1) := Nat.pow_lt_pow_succ (by decide)
    have room : k + 1 ≤ wordBits := by omega
    exact Nat.lt_of_lt_of_le step (Nat.pow_le_pow_right (by decide) room)
  · exact digitsFit

theorem source_power_of_two_shift_exact (wordBits k : Nat) (step : LimbStep)
    (stepCorrect : SourceStepCorrect (2 ^ wordBits) k step)
    (wordPositive : 0 < wordBits) (nontrivial : 0 < k) (withinWord : k < wordBits)
    (digits : List Nat) (digitsFit : Digits (2 ^ wordBits) digits) :
    Digits (2 ^ wordBits) (sourceShiftOutput step digits) ∧
      magnitude (2 ^ wordBits) (sourceShiftOutput step digits) =
        2 ^ k * magnitude (2 ^ wordBits) digits := by
  rw [source_output_refines_shift (2 ^ wordBits) k step stepCorrect digits digitsFit]
  exact nontrivial_power_of_two_shift_exact wordBits k wordPositive nontrivial withinWord
    digits digitsFit

-- The two match arms before the power-of-two branch are semantically
-- separate: zero clears the owned value, and one leaves its storage alone.
def ownedScalarRoute (radix scalar k : Nat) (digits : List Nat) : List Nat :=
  if scalar = 0 then [] else if scalar = 1 then digits else shiftOutput radix k digits

theorem owned_scalar_zero (radix k : Nat) (digits : List Nat) :
    ownedScalarRoute radix 0 k digits = [] := by simp [ownedScalarRoute]

theorem owned_scalar_one (radix k : Nat) (digits : List Nat) :
    ownedScalarRoute radix 1 k digits = digits := by simp [ownedScalarRoute]

theorem owned_nontrivial_power_of_two_exact (wordBits k : Nat)
    (wordPositive : 0 < wordBits) (nontrivial : 0 < k) (withinWord : k < wordBits)
    (digits : List Nat) (digitsFit : Digits (2 ^ wordBits) digits) :
    let scalar := 2 ^ k
    Digits (2 ^ wordBits) (ownedScalarRoute (2 ^ wordBits) scalar k digits) ∧
      magnitude (2 ^ wordBits) (ownedScalarRoute (2 ^ wordBits) scalar k digits) =
        scalar * magnitude (2 ^ wordBits) digits := by
  have notZero : 2 ^ k ≠ 0 := Nat.ne_of_gt (Nat.two_pow_pos k)
  have notOne : 2 ^ k ≠ 1 := by
    have : 1 < 2 ^ k := Nat.one_lt_two_pow (by omega)
    omega
  simp only [ownedScalarRoute, notZero, if_false, notOne]
  exact nontrivial_power_of_two_shift_exact wordBits k wordPositive nontrivial withinWord
    digits digitsFit

theorem widths_32_and_64_supported : 0 < 32 ∧ 0 < 64 := by decide

end KlongSpec.BigintShift
