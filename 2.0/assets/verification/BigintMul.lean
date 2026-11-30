import Init

namespace KlongSpec.BigintMul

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

theorem one_limb_contract (radix a b carry : Nat) (positive : 0 < radix)
    (fitsWide : a * b + carry < radix * radix) :
    let (digit, nextCarry) := widenedStep radix a b carry
    digit < radix ∧ nextCarry < radix ∧
      digit + radix * nextCarry = a * b + carry := by
  obtain ⟨digitFit, identity⟩ := widened_step_identity radix a b carry positive
  exact ⟨digitFit, widened_step_carry_range radix a b carry positive fitsWide, identity⟩

end KlongSpec.BigintMul
