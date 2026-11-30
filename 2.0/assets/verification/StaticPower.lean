import Init

namespace KlongSpec.StaticPower

def wordPow {width : Nat} (base : BitVec width) : Nat → BitVec width
  | 0 => 1
  | n + 1 => wordPow base n * base

private theorem word_pow_add {width : Nat} (base : BitVec width) (a b : Nat) :
    wordPow base (a + b) = wordPow base a * wordPow base b := by
  induction b with
  | zero => simp [wordPow]
  | succ b ih => simp [wordPow, ih, Nat.add_assoc, BitVec.mul_assoc]

private theorem squared_power {width : Nat} (base : BitVec width) (n : Nat) :
    wordPow (base * base) n = wordPow base (2 * n) := by
  induction n with
  | zero => simp [wordPow]
  | succ n ih =>
    rw [wordPow, ih, Nat.mul_succ, word_pow_add]
    simp [wordPow, BitVec.mul_assoc, BitVec.mul_comm]

-- The C helper keeps its accumulator and squared base in the selected
-- unsigned word type. BitVec multiplication is therefore exactly the C
-- unsigned multiplication, reduced modulo 2^width after every step.
def ipowLoop {width : Nat} (result base : BitVec width) (exponent : Nat) : BitVec width :=
  if exponent = 0 then result
  else
    ipowLoop (if exponent % 2 = 1 then result * base else result)
      (base * base) (exponent / 2)
termination_by exponent
decreasing_by omega

theorem ipow_loop_correct {width : Nat} (result base : BitVec width) (exponent : Nat) :
    ipowLoop result base exponent = result * wordPow base exponent := by
  induction exponent using Nat.strongRecOn generalizing result base with
  | ind exponent ih =>
    by_cases zero : exponent = 0
    · simp [ipowLoop, zero, wordPow]
    · let half := exponent / 2
      have decrease : half < exponent := by simp [half]; omega
      rw [ipowLoop, if_neg zero, ih half decrease]
      have split : exponent = 2 * half + exponent % 2 := by simp [half]; omega
      have modBound := Nat.mod_lt exponent (by decide : 0 < 2)
      have bit : exponent % 2 = 0 ∨ exponent % 2 = 1 := by omega
      rcases bit with even | odd
      · rw [if_neg (by omega), split, even, squared_power]
        simp [wordPow]
      · rw [if_pos odd, split, odd, squared_power]
        simp [wordPow, word_pow_add, BitVec.mul_assoc, BitVec.mul_comm]

def ipow {width : Nat} (base : BitVec width) (exponent : Nat) : BitVec width :=
  ipowLoop 1 base exponent

theorem ipow_correct {width : Nat} (base : BitVec width) (exponent : Nat) :
    ipow base exponent = wordPow base exponent := by
  simp [ipow, ipow_loop_correct]

theorem ipow_unsigned_value {width : Nat} (base : BitVec width) (exponent : Nat) :
    (ipow base exponent).toNat = base.toNat ^ exponent % 2 ^ width := by
  rw [ipow_correct]
  induction exponent with
  | zero => rfl
  | succ n ih =>
    simp only [wordPow, BitVec.toNat_mul, ih, Nat.pow_succ, Nat.mod_mul_mod]

-- These are the constant exponent shapes exercised by the generated-C
-- harness: zero, one, an even exponent, and an odd exponent with several
-- squaring iterations.
theorem selected_constant_exponents {width : Nat} (base : BitVec width) :
    ipow base 0 = 1 ∧ ipow base 1 = base ∧
      ipow base 6 = wordPow base 6 ∧ ipow base 13 = wordPow base 13 := by
  simp [ipow_correct, wordPow]

end KlongSpec.StaticPower
