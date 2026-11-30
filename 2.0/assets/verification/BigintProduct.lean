import BigintMac
import BigintOrder

namespace KlongSpec.BigintProduct

open KlongSpec.BigintAdd (magnitude Digits magnitude_append)
open KlongSpec.BigintOrder (normal normalizedDigits normalize_preserves_magnitude)
open KlongSpec.BigintMac

def lowZeros (count : Nat) (digits : List Nat) : List Nat :=
  List.replicate count 0 ++ digits

def stripLow : List Nat → Nat × List Nat
  | [] => (0, [])
  | 0 :: rest =>
      let (count, trimmed) := stripLow rest
      (count + 1, trimmed)
  | digit :: rest => (0, digit :: rest)

def AllZero (digits : List Nat) : Prop := ∀ digit ∈ digits, digit = 0

theorem strip_low_shape (digits : List Nat) :
    let (count, trimmed) := stripLow digits
    digits = lowZeros count trimmed := by
  induction digits with
  | nil => simp [stripLow, lowZeros]
  | cons digit rest ih =>
    cases digit with
    | zero =>
      cases found : stripLow rest with
      | mk count trimmed =>
        have tailShape : rest = lowZeros count trimmed := by simpa [found] using ih
        simp only [stripLow, found]
        rw [tailShape]
        simp [lowZeros, List.replicate_succ, List.cons_append]
    | succ digit => simp [stripLow, lowZeros]

theorem strip_low_empty_iff (digits : List Nat) :
    (stripLow digits).2 = [] ↔ AllZero digits := by
  induction digits with
  | nil => simp [stripLow, AllZero]
  | cons digit rest ih =>
    cases digit with
    | zero =>
      cases found : stripLow rest with
      | mk count trimmed =>
        have tailIff : trimmed = [] ↔ AllZero rest := by simpa [found] using ih
        simp [stripLow, found, AllZero, tailIff]
    | succ digit =>
      simp [stripLow, AllZero]

theorem low_zeros_magnitude (radix count : Nat) (digits : List Nat) :
    magnitude radix (lowZeros count digits) = radix ^ count * magnitude radix digits := by
  rw [lowZeros, magnitude_append, List.length_replicate,
    zero_buffer_magnitude, Nat.zero_add]

theorem low_zeros_digits (radix count : Nat) (positive : 0 < radix)
    (digits : List Nat) (valid : Digits radix digits) :
    Digits radix (lowZeros count digits) := by
  intro digit member
  rcases List.mem_append.mp member with zero | kept
  · rw [List.mem_replicate] at zero
    exact zero.2 ▸ positive
  · exact valid digit kept

/- `mac3` strips these low-zero prefixes, adds both offsets to `acc`, orders
the remaining operands by length, and enters this branch exactly when the
shorter trimmed operand has at most 32 limbs. -/
def shortProduct (macStep : MacStep)
    (addStep : KlongSpec.BigintAdd.LimbStep) (leftZeros rightZeros : Nat)
    (short long : List Nat) : List Nat :=
  let raw := schoolbook macStep addStep
    (List.replicate (long.length + short.length + 1) 0) long short
  normalizedDigits (lowZeros (leftZeros + rightZeros) raw)

theorem short_product_exact (radix : Nat) (positive : 0 < radix)
    (macStep : MacStep) (macCorrect : StepCorrect radix macStep)
    (addStep : KlongSpec.BigintAdd.LimbStep)
    (addCorrect : KlongSpec.BigintAdd.StepCorrect radix addStep)
    (leftZeros rightZeros : Nat) (short long : List Nat)
    (shortFit : Digits radix short) (longFit : Digits radix long)
    (_ordered : short.length ≤ long.length) (_shortRoute : short.length ≤ 32) :
    let result := shortProduct macStep addStep leftZeros rightZeros short long
    normal result.reverse ∧ Digits radix result ∧
      magnitude radix result =
        magnitude radix (lowZeros leftZeros short) *
          magnitude radix (lowZeros rightZeros long) := by
  let raw := schoolbook macStep addStep
    (List.replicate (long.length + short.length + 1) 0) long short
  have rawCorrect := schoolbook_correct radix positive macStep macCorrect addStep addCorrect
    long short (List.replicate (long.length + short.length + 1) 0)
    longFit shortFit (zero_buffer_digits radix _ positive) (by simp) (by simp [zero_buffer_magnitude])
  have rawFit : Digits radix raw := by simpa [raw] using rawCorrect.2.1
  have rawValue : magnitude radix raw = magnitude radix long * magnitude radix short := by
    simpa [raw, zero_buffer_magnitude] using rawCorrect.2.2
  have shiftedFit := low_zeros_digits radix (leftZeros + rightZeros) positive raw rawFit
  have normalized := normalize_preserves_magnitude radix
    (lowZeros (leftZeros + rightZeros) raw) shiftedFit
  simp only [shortProduct, raw]
  refine ⟨normalized.1, normalized.2.1, ?_⟩
  rw [normalized.2.2.1, low_zeros_magnitude, rawValue,
    low_zeros_magnitude, low_zeros_magnitude, Nat.pow_add]
  simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]

theorem all_zero_operand (radix count : Nat) :
    magnitude radix (lowZeros count []) = 0 := by
  simp [low_zeros_magnitude, magnitude]

theorem portable_short_product (radix : Nat) (positive : 0 < radix)
    (leftZeros rightZeros : Nat) (short long : List Nat)
    (shortFit : Digits radix short) (longFit : Digits radix long)
    (ordered : short.length ≤ long.length) (shortRoute : short.length ≤ 32) :
    let result := shortProduct (KlongSpec.BigintMac.widenedStep radix)
      (KlongSpec.BigintAdd.widenedStep radix) leftZeros rightZeros short long
    normal result.reverse ∧ Digits radix result ∧
      magnitude radix result =
        magnitude radix (lowZeros leftZeros short) *
          magnitude radix (lowZeros rightZeros long) := by
  exact short_product_exact radix positive _ (KlongSpec.BigintMac.widened_step_correct radix positive)
    _ (KlongSpec.BigintAdd.widened_step_correct radix positive) leftZeros rightZeros short long
      shortFit longFit ordered shortRoute

def productWrapper (radix : Nat) (left right : List Nat) : List Nat :=
  let (leftZeros, leftTrimmed) := stripLow left
  let (rightZeros, rightTrimmed) := stripLow right
  if leftTrimmed = [] ∨ rightTrimmed = [] then []
  else
    let (short, long) := if leftTrimmed.length < rightTrimmed.length
      then (leftTrimmed, rightTrimmed) else (rightTrimmed, leftTrimmed)
    if short.length ≤ 32 then
      shortProduct (KlongSpec.BigintMac.widenedStep radix)
        (KlongSpec.BigintAdd.widenedStep radix) leftZeros rightZeros short long
    else []

theorem product_wrapper_short_exact (radix : Nat) (positive : 0 < radix)
    (left right : List Nat) (leftFit : Digits radix left) (rightFit : Digits radix right)
    (shortEnough : min (stripLow left).2.length (stripLow right).2.length ≤ 32) :
    let result := productWrapper radix left right
    normal result.reverse ∧ Digits radix result ∧
      magnitude radix result = magnitude radix left * magnitude radix right := by
  cases leftFound : stripLow left with
  | mk leftZeros leftTrimmed =>
    cases rightFound : stripLow right with
    | mk rightZeros rightTrimmed =>
      have leftShape := strip_low_shape left
      have rightShape := strip_low_shape right
      rw [leftFound] at leftShape
      rw [rightFound] at rightShape
      have leftTrimmedFit : Digits radix leftTrimmed := by
        intro digit member
        apply leftFit digit
        rw [leftShape, lowZeros]
        exact List.mem_append_right _ member
      have rightTrimmedFit : Digits radix rightTrimmed := by
        intro digit member
        apply rightFit digit
        rw [rightShape, lowZeros]
        exact List.mem_append_right _ member
      simp only [productWrapper, leftFound, rightFound]
      by_cases zero : leftTrimmed = [] ∨ rightTrimmed = []
      · rw [if_pos zero]
        rcases zero with leftZero | rightZero
        · subst leftTrimmed
          simp [normal, Digits, leftShape, low_zeros_magnitude, magnitude]
        · subst rightTrimmed
          simp [normal, Digits, rightShape, low_zeros_magnitude, magnitude]
      · rw [if_neg zero]
        by_cases ordered : leftTrimmed.length < rightTrimmed.length
        · simp only [if_pos ordered]
          have route : leftTrimmed.length ≤ 32 := by
            rw [leftFound, rightFound] at shortEnough
            simp [Nat.min_eq_left (Nat.le_of_lt ordered)] at shortEnough
            exact shortEnough
          rw [if_pos route]
          have result := portable_short_product radix positive leftZeros rightZeros
            leftTrimmed rightTrimmed leftTrimmedFit rightTrimmedFit
              (Nat.le_of_lt ordered) route
          simpa [leftShape, rightShape] using result
        · simp only [if_neg ordered]
          have reverse : rightTrimmed.length ≤ leftTrimmed.length := Nat.le_of_not_gt ordered
          have route : rightTrimmed.length ≤ 32 := by
            rw [leftFound, rightFound] at shortEnough
            simp [Nat.min_eq_right reverse] at shortEnough
            exact shortEnough
          rw [if_pos route]
          have result := portable_short_product radix positive rightZeros leftZeros
            rightTrimmed leftTrimmed rightTrimmedFit leftTrimmedFit reverse route
          rw [leftShape, rightShape, Nat.mul_comm]
          simpa [shortProduct, Nat.add_comm] using result

end KlongSpec.BigintProduct
