import BigintOrder

namespace KlongSpec.BigintSub

open BigintAdd (LimbStep Digits magnitude)

def StepCorrect (radix : Nat) (step : LimbStep) : Prop :=
  ∀ left right borrow, left < radix → right < radix → borrow ≤ 1 →
    let (limb, nextBorrow) := step left right borrow
    limb < radix ∧ nextBorrow ≤ 1 ∧ limb + right + borrow = left + radix * nextBorrow

def widenedStep (radix : Nat) : LimbStep := fun left right borrow =>
  if left < right + borrow then (left + radix - (right + borrow), 1)
  else (left - (right + borrow), 0)

theorem widened_step_correct (radix : Nat) : StepCorrect radix (widenedStep radix) := by
  intro left right borrow leftFit rightFit borrowBit
  by_cases needsBorrow : left < right + borrow
  · simp only [widenedStep, if_pos needsBorrow, Nat.mul_one]
    exact ⟨by omega, by omega, by omega⟩
  · simp only [widenedStep, if_neg needsBorrow, Nat.mul_zero, Nat.add_zero]
    exact ⟨by omega, by omega, by omega⟩

-- In addition to portable sbb and sub2, these fingerprints identify the
-- forwarding macro and invocation, owned-left Sub, and borrowed SubAssign.
set_option maxRecDepth 4096 in
theorem certified_sources :
    (include_str "BigintSub.plan") =
      "5f35669a0cf2b1038fd11711d9cb55dbf098c922765f5a141cbf2cca58b1f5d1\n" ++
      "c5a4fead3934f90d616db6e825fbd4aa54018ec2f47c36e3ba47ee0161d921dc\n" ++
      "33d40af6d97d567848d65a28b4db150523864eecf10c0878e82fe6b5ff63bec8\n" ++
      "6088738cdfe6da3eb13c38af73eebaf248c2850a1e4e4cce559ebc591e2cae79\n" ++
      "1db2b5e324c420c349d9fa831fc1efe1f2c32840619144e8865537dd8f9f6bf3\n" ++
      "0068bb79b0d75c81cf5ca365d259e468759f9de0a87a264ff20e92f4b3e2b2e6\n" := by
  decide

-- sub2 first zips matching limbs. With an exhausted right slice, it
-- subtracts zero until borrow clears and leaves the remaining left limbs
-- alone. A right suffix longer than the left is saved for the final check.
def subtractLimbs (step : LimbStep) : List Nat → List Nat → Nat → List Nat × Nat × List Nat
  | [], right, borrow => ([], borrow, right)
  | limb :: left, right, borrow =>
    if right = [] ∧ borrow = 0 then
      (limb :: left, 0, [])
    else
      let (digit, nextBorrow) := step limb (right.headD 0) borrow
      let (suffix, finalBorrow, extraRight) := subtractLimbs step left right.tail nextBorrow
      (digit :: suffix, finalBorrow, extraRight)

private theorem low_and_suffix (radix span lhs rhs digit leftRest rightRest outRest incoming next excess : Nat)
    (low : digit + rhs + incoming = lhs + radix * next)
    (suffix : outRest + rightRest + next = leftRest + span * excess) :
    (digit + radix * outRest) + (rhs + radix * rightRest) + incoming =
      lhs + radix * leftRest + (span * radix) * excess := by
  have scaled := congrArg (fun n => radix * n) suffix
  simp only [Nat.mul_add, ← Nat.mul_assoc] at scaled
  rw [Nat.mul_comm span radix]
  omega

theorem subtract_limbs_correct (radix : Nat) (positive : 0 < radix) (step : LimbStep)
    (stepCorrect : StepCorrect radix step)
    (left right : List Nat) (borrow : Nat)
    (wellLeft : Digits radix left) (wellRight : Digits radix right) (borrowBit : borrow ≤ 1) :
    let (result, finalBorrow, extraRight) := subtractLimbs step left right borrow
    result.length = left.length ∧ Digits radix result ∧ finalBorrow ≤ 1 ∧
      extraRight = right.drop left.length ∧
        magnitude radix result + magnitude radix right + borrow =
          magnitude radix left + radix ^ left.length * (finalBorrow + magnitude radix extraRight) := by
  induction left generalizing right borrow with
  | nil =>
    simp [subtractLimbs, Digits, magnitude, borrowBit, Nat.add_comm]
  | cons a rest ih =>
    by_cases clear : right = [] ∧ borrow = 0
    · rcases clear with ⟨rfl, rfl⟩
      simp [subtractLimbs, wellLeft, magnitude]
    · simp only [subtractLimbs, if_neg clear]
      have aFit : a < radix := wellLeft a (by simp)
      have bFit : right.headD 0 < radix := by
        cases right with
        | nil => exact positive
        | cons b _ => exact wellRight b (by simp)
      have rightSuffix : Digits radix right.tail := by
        cases right with
        | nil => simp [Digits]
        | cons b bs => exact fun limb member => wellRight limb (List.mem_cons_of_mem b member)
      have leftSuffix : Digits radix rest := fun limb member => wellLeft limb (by simp [member])
      have expandedRight : magnitude radix right =
          right.headD 0 + radix * magnitude radix right.tail := by
        cases right <;> simp [magnitude]
      cases lowResult : step a (right.headD 0) borrow with
      | mk digit next =>
        obtain ⟨digitFit, nextBit, lowEq⟩ :=
          lowResult ▸ stepCorrect a (right.headD 0) borrow aFit bFit borrowBit
        cases highResult : subtractLimbs step rest right.tail next with
        | mk out remainder =>
          obtain ⟨final, extra⟩ := remainder
          obtain ⟨outLen, outFit, finalBit, extraDrop, highEq⟩ :=
            highResult ▸ ih right.tail next leftSuffix rightSuffix nextBit
          simp only
          refine ⟨by simp [outLen], ?_, finalBit, ?_, ?_⟩
          · intro limb member
            rcases List.mem_cons.mp member with rfl | tailMem
            · exact digitFit
            · exact outFit limb tailMem
          · rw [extraDrop]
            cases right <;> simp
          · rw [expandedRight]
            simp only [magnitude, List.length_cons, Nat.pow_succ]
            exact low_and_suffix _ _ _ _ _ _ _ _ _ _ _ lowEq highEq

private theorem magnitude_fits (radix : Nat) (limbs : List Nat)
    (digits : Digits radix limbs) : magnitude radix limbs < radix ^ limbs.length := by
  induction limbs with
  | nil => simp [magnitude]
  | cons limb tail ih =>
    have low : limb < radix := digits limb (by simp)
    have high : magnitude radix tail < radix ^ tail.length :=
      ih (fun cell member => digits cell (by simp [member]))
    simp only [magnitude, List.length_cons, Nat.pow_succ]
    calc
      limb + radix * magnitude radix tail < radix + radix * magnitude radix tail :=
        Nat.add_lt_add_right low _
      _ = radix * (magnitude radix tail + 1) := by rw [Nat.mul_add, Nat.mul_one, Nat.add_comm]
      _ ≤ radix * radix ^ tail.length := Nat.mul_le_mul_left radix (by omega)
      _ = radix ^ tail.length * radix := Nat.mul_comm _ _

private theorem magnitude_zero_iff (radix : Nat) (positive : 0 < radix) (limbs : List Nat) :
    magnitude radix limbs = 0 ↔ ∀ limb ∈ limbs, limb = 0 := by
  induction limbs with
  | nil => simp [magnitude]
  | cons limb tail ih => simp [magnitude, Nat.mul_eq_zero, Nat.ne_of_gt positive, ih]

-- sub2 returns normally exactly when its final borrow is clear and its
-- untouched right suffix is zero. On failure the in-place result is ignored.
theorem sub2_matches_unsigned_subtraction (radix : Nat) (positive : 0 < radix)
    (step : LimbStep) (stepCorrect : StepCorrect radix step)
    (left right : List Nat) (wellLeft : Digits radix left) (wellRight : Digits radix right) :
    let (result, finalBorrow, extraRight) := subtractLimbs step left right 0
    let accepts := finalBorrow = 0 ∧ ∀ limb ∈ extraRight, limb = 0
    (accepts ↔ magnitude radix right ≤ magnitude radix left) ∧
      (accepts → magnitude radix result = magnitude radix left - magnitude radix right) := by
  cases answer : subtractLimbs step left right 0 with
  | mk result rest =>
    obtain ⟨finalBorrow, extraRight⟩ := rest
    obtain ⟨length, digits, _, _, exactness⟩ :=
      answer ▸ subtract_limbs_correct radix positive step stepCorrect left right 0 wellLeft wellRight (by decide)
    have bounded : magnitude radix result < radix ^ left.length := by
      rw [← length]
      exact magnitude_fits radix result digits
    let accepts := finalBorrow = 0 ∧ ∀ limb ∈ extraRight, limb = 0
    have clears : accepts ↔ finalBorrow + magnitude radix extraRight = 0 := by
      simp [accepts, magnitude_zero_iff radix positive]
    have successful (h : accepts) :
        magnitude radix result + magnitude radix right = magnitude radix left := by
      simpa [clears.mp h] using exactness
    refine ⟨⟨fun h => by have eq := successful h; omega, ?_⟩, fun h => by
      have eq := successful h
      omega⟩
    intro fits
    apply clears.mpr
    by_cases cleared : finalBorrow + magnitude radix extraRight = 0
    · exact cleared
    · have scale : radix ^ left.length ≤ radix ^ left.length * (finalBorrow + magnitude radix extraRight) := by
        simpa using Nat.mul_le_mul_left (radix ^ left.length)
          (show 1 ≤ finalBorrow + magnitude radix extraRight by omega)
      omega

theorem borrow_propagates_across_zero_suffix (radix count : Nat) :
    subtractLimbs (widenedStep radix) (List.replicate count 0) [] 1 =
      (List.replicate count (radix - 1), 1, []) := by
  induction count with
  | zero => rfl
  | succ count ih => simp [List.replicate_succ, subtractLimbs, widenedStep, ih]

theorem borrow_crosses_zero_limbs :
    subtractLimbs (widenedStep 256) [0, 0, 19, 23] [1] 0 = ([255, 255, 18, 23], 0, []) := by
  decide

-- The owned forwarding macro calls Sub::sub(left, &right). That delegates
-- to left -= right and returns left. SubAssign overwrites the left digits and
-- normalizes once, following a successful sub2 call.
def ownedSub (step : LimbStep) (normalize : List Nat → List Nat)
    (left right : List Nat) : Option (List Nat) :=
  let (result, finalBorrow, extraRight) := subtractLimbs step left right 0
  if finalBorrow = 0 ∧ extraRight.all (· == 0) = true then
    some (normalize result)
  else none

def NormalizeCorrect (radix : Nat) (normalize : List Nat → List Nat) : Prop :=
  ∀ limbs, Digits radix limbs →
    Digits radix (normalize limbs) ∧ BigintOrder.normal (normalize limbs).reverse ∧
    magnitude radix (normalize limbs) = magnitude radix limbs

theorem owned_subtraction_correct (radix : Nat) (positive : 0 < radix) (step : LimbStep)
    (stepCorrect : StepCorrect radix step) (normalize : List Nat → List Nat)
    (normalizeCorrect : NormalizeCorrect radix normalize) (left right : List Nat)
    (wellLeft : Digits radix left) (wellRight : Digits radix right) :
    match ownedSub step normalize left right with
    | none => magnitude radix left < magnitude radix right
    | some result => magnitude radix right ≤ magnitude radix left ∧
        magnitude radix result = magnitude radix left - magnitude radix right ∧
        Digits radix result ∧ BigintOrder.normal result.reverse := by
  cases answer : subtractLimbs step left right 0 with
  | mk raw remainder =>
    obtain ⟨borrow, extra⟩ := remainder
    obtain ⟨ordered, difference⟩ :=
      answer ▸ sub2_matches_unsigned_subtraction radix positive step stepCorrect left right wellLeft wellRight
    obtain ⟨_, rawDigits, _, _, _⟩ :=
      answer ▸ subtract_limbs_correct radix positive step stepCorrect left right 0 wellLeft wellRight (by decide)
    simp only [ownedSub, answer, List.all_eq_true, beq_iff_eq]
    by_cases clears : borrow = 0 ∧ ∀ limb ∈ extra, limb = 0
    · rw [if_pos clears]
      obtain ⟨digits, canonical, preserved⟩ := normalizeCorrect raw rawDigits
      exact ⟨ordered.mp clears, preserved.trans (difference clears), digits, canonical⟩
    · rw [if_neg clears]
      exact Nat.lt_of_not_ge (clears ∘ ordered.mpr)

theorem owned_widened_subtraction_correct (radix : Nat) (positive : 0 < radix)
    (left right : List Nat) (wellLeft : Digits radix left) (wellRight : Digits radix right) :
    match ownedSub (widenedStep radix) BigintOrder.normalizedDigits left right with
    | none => magnitude radix left < magnitude radix right
    | some result => magnitude radix right ≤ magnitude radix left ∧
        magnitude radix result = magnitude radix left - magnitude radix right ∧
        Digits radix result ∧ BigintOrder.normal result.reverse := by
  apply owned_subtraction_correct radix positive _ (widened_step_correct radix) _ ?_
    left right wellLeft wellRight
  intro limbs valid
  obtain ⟨canonical, digits, sameValue, _⟩ := BigintOrder.normalize_preserves_magnitude radix limbs valid
  exact ⟨digits, canonical, sameValue⟩

example : ownedSub (widenedStep 256) BigintOrder.normalizedDigits [0, 1] [255] = some [1] := by
  decide

private theorem order_normal_is_add_normal (limbs : List Nat)
    (normal : BigintOrder.normal limbs.reverse) : BigintAdd.Normal limbs := by
  unfold BigintAdd.Normal
  intro topZero
  rw [← List.head?_reverse] at topZero
  cases reversed : limbs.reverse with
  | nil => simp [reversed] at topZero
  | cons head tail =>
    have positive : 0 < head := by simpa [BigintOrder.normal, reversed] using normal
    simp [reversed] at topZero
    omega

private theorem add_normal_is_order_normal (limbs : List Nat)
    (normal : BigintAdd.Normal limbs) : BigintOrder.normal limbs.reverse := by
  unfold BigintAdd.Normal at normal
  rw [← List.head?_reverse] at normal
  cases reversed : limbs.reverse with
  | nil => simp [BigintOrder.normal]
  | cons head tail =>
    have nonzero : head ≠ 0 := by
      intro zero
      apply normal
      simp [reversed, zero]
    simpa [BigintOrder.normal, reversed] using Nat.pos_of_ne_zero nonzero

structure SignedLimbs where
  sign : BigintAdd.Signed.Sign
  limbs : List Nat

def signedValue (radix : Nat) (operand : SignedLimbs) : Int :=
  BigintAdd.Signed.value ⟨operand.sign, magnitude radix operand.limbs⟩

def CanonicalSignedLimbs (radix : Nat) (operand : SignedLimbs) : Prop :=
  Digits radix operand.limbs ∧ BigintOrder.normal operand.limbs.reverse ∧
    (operand.sign = .zero ↔ magnitude radix operand.limbs = 0)

def zeroSignedLimbs : SignedLimbs := ⟨.zero, []⟩

-- This is the signed owned-add dispatch, expressed over the limb storage it
-- actually manipulates.  `none` represents an impossible checked-subtraction
-- failure after the magnitude comparison has selected the larger operand.
def ownedSignedLimbAdd (radix leftCap rightCap : Nat)
    (left right : SignedLimbs) : Option SignedLimbs :=
  match left.sign, right.sign with
  | _, .zero => some left
  | .zero, _ => some right
  | .plus, .plus | .minus, .minus =>
      some ⟨left.sign, BigintAdd.ownedMagnitudeAdd (BigintAdd.widenedStep radix)
        left.limbs right.limbs leftCap rightCap⟩
  | .plus, .minus | .minus, .plus =>
      match BigintOrder.cmpLimbs left.limbs right.limbs with
      | .eq => some zeroSignedLimbs
      | .gt => (ownedSub (widenedStep radix) BigintOrder.normalizedDigits
          left.limbs right.limbs).map (⟨left.sign, ·⟩)
      | .lt => (ownedSub (widenedStep radix) BigintOrder.normalizedDigits
          right.limbs left.limbs).map (⟨right.sign, ·⟩)

private theorem owned_opposing_limb_add_correct (radix leftCap rightCap : Nat)
    (positive : 0 < radix) (leftSign rightSign : BigintAdd.Signed.Sign)
    (opposite : (leftSign = .plus ∧ rightSign = .minus) ∨
      (leftSign = .minus ∧ rightSign = .plus))
    (left right : List Nat) (wellLeft : Digits radix left) (wellRight : Digits radix right)
    (normalLeft : BigintOrder.normal left.reverse)
    (normalRight : BigintOrder.normal right.reverse) :
    ∃ result, ownedSignedLimbAdd radix leftCap rightCap ⟨leftSign, left⟩ ⟨rightSign, right⟩ =
        some result ∧ CanonicalSignedLimbs radix result ∧
        signedValue radix result = signedValue radix ⟨leftSign, left⟩ +
          signedValue radix ⟨rightSign, right⟩ := by
  let selectedLeft := leftSign
  let selectedRight := rightSign
  rcases opposite with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  all_goals
    simp only [ownedSignedLimbAdd]
    rw [BigintOrder.cmpLimbs_correct radix positive left right
      wellLeft wellRight normalLeft normalRight]
    cases compared : compare (magnitude radix left) (magnitude radix right)
    · have smaller := Nat.compare_eq_lt.mp compared
      cases subtraction : ownedSub (widenedStep radix) BigintOrder.normalizedDigits right left with
      | none =>
        have failure := owned_widened_subtraction_correct radix positive right left wellRight wellLeft
        rw [subtraction] at failure
        omega
      | some difference =>
        have success := owned_widened_subtraction_correct radix positive right left wellRight wellLeft
        rw [subtraction] at success
        rcases success with ⟨_, value, digits, normal⟩
        refine ⟨⟨selectedRight, difference⟩, by simp [selectedRight, subtraction], ⟨digits, normal, ?_⟩, ?_⟩
        · simp [value]; omega
        · simp [signedValue, BigintAdd.Signed.value, selectedRight, value] <;> omega
    · have equal := Nat.compare_eq_eq.mp compared
      refine ⟨zeroSignedLimbs, rfl, ?_, ?_⟩
      · simp [CanonicalSignedLimbs, zeroSignedLimbs, Digits, BigintOrder.normal, magnitude]
      · simp [signedValue, zeroSignedLimbs, BigintAdd.Signed.value, magnitude, equal]
        omega
    · have larger := Nat.compare_eq_gt.mp compared
      cases subtraction : ownedSub (widenedStep radix) BigintOrder.normalizedDigits left right with
      | none =>
        have failure := owned_widened_subtraction_correct radix positive left right wellLeft wellRight
        rw [subtraction] at failure
        omega
      | some difference =>
        have success := owned_widened_subtraction_correct radix positive left right wellLeft wellRight
        rw [subtraction] at success
        rcases success with ⟨_, value, digits, normal⟩
        refine ⟨⟨selectedLeft, difference⟩, by simp [selectedLeft, subtraction], ⟨digits, normal, ?_⟩, ?_⟩
        · simp [value]; omega
        · simp [signedValue, BigintAdd.Signed.value, selectedLeft, value] <;> omega

theorem owned_signed_limb_add_correct (radix leftCap rightCap : Nat)
    (radixLarge : 1 < radix) (left right : SignedLimbs)
    (leftCanonical : CanonicalSignedLimbs radix left)
    (rightCanonical : CanonicalSignedLimbs radix right) :
    ∃ result, ownedSignedLimbAdd radix leftCap rightCap left right = some result ∧
      CanonicalSignedLimbs radix result ∧
      signedValue radix result = signedValue radix left + signedValue radix right := by
  rcases left with ⟨leftSign, left⟩
  rcases right with ⟨rightSign, right⟩
  rcases leftCanonical with ⟨wellLeft, normalLeft, canonicalLeft⟩
  rcases rightCanonical with ⟨wellRight, normalRight, canonicalRight⟩
  change leftSign = .zero ↔ magnitude radix left = 0 at canonicalLeft
  change rightSign = .zero ↔ magnitude radix right = 0 at canonicalRight
  have addNormalLeft := order_normal_is_add_normal left normalLeft
  have addNormalRight := order_normal_is_add_normal right normalRight
  cases leftSign with
  | zero =>
    cases rightSign with
    | zero =>
      refine ⟨⟨.zero, left⟩, rfl, ⟨wellLeft, normalLeft, canonicalLeft⟩, ?_⟩
      simp [signedValue, BigintAdd.Signed.value]
    | minus =>
      refine ⟨⟨.minus, right⟩, rfl, ⟨wellRight, normalRight, canonicalRight⟩, ?_⟩
      simp [signedValue, BigintAdd.Signed.value]
    | plus =>
      refine ⟨⟨.plus, right⟩, rfl, ⟨wellRight, normalRight, canonicalRight⟩, ?_⟩
      simp [signedValue, BigintAdd.Signed.value]
  | minus =>
    cases rightSign with
    | zero =>
      refine ⟨⟨.minus, left⟩, rfl, ⟨wellLeft, normalLeft, canonicalLeft⟩, ?_⟩
      simp [signedValue, BigintAdd.Signed.value]
    | minus =>
      let sum := BigintAdd.ownedMagnitudeAdd (BigintAdd.widenedStep radix)
        left right leftCap rightCap
      obtain ⟨sumDigits, sumNormal, sumValue⟩ :=
        BigintAdd.owned_magnitude_add_correct radix radixLarge _
          (BigintAdd.widened_step_correct radix (by omega)) left right leftCap rightCap
          wellLeft wellRight addNormalLeft addNormalRight
      change magnitude radix sum = magnitude radix left + magnitude radix right at sumValue
      have leftPositive : 0 < magnitude radix left :=
        Nat.pos_of_ne_zero (fun zero => (by simpa using canonicalLeft.mpr zero))
      refine ⟨⟨.minus, sum⟩, rfl, ⟨sumDigits, add_normal_is_order_normal sum sumNormal, ?_⟩, ?_⟩
      · simp [sumValue]
        omega
      · simp only [signedValue, BigintAdd.Signed.value]
        rw [sumValue]
        simpa only [Int.neg_add] using
          congrArg Neg.neg (Int.ofNat_add (magnitude radix left) (magnitude radix right))
    | plus =>
      exact owned_opposing_limb_add_correct radix leftCap rightCap (by omega) .minus .plus
        (by simp) left right wellLeft wellRight normalLeft normalRight
  | plus =>
    cases rightSign with
    | zero =>
      refine ⟨⟨.plus, left⟩, rfl, ⟨wellLeft, normalLeft, canonicalLeft⟩, ?_⟩
      simp [signedValue, BigintAdd.Signed.value]
    | plus =>
      let sum := BigintAdd.ownedMagnitudeAdd (BigintAdd.widenedStep radix)
        left right leftCap rightCap
      obtain ⟨sumDigits, sumNormal, sumValue⟩ :=
        BigintAdd.owned_magnitude_add_correct radix radixLarge _
          (BigintAdd.widened_step_correct radix (by omega)) left right leftCap rightCap
          wellLeft wellRight addNormalLeft addNormalRight
      change magnitude radix sum = magnitude radix left + magnitude radix right at sumValue
      have leftPositive : 0 < magnitude radix left :=
        Nat.pos_of_ne_zero (fun zero => (by simpa using canonicalLeft.mpr zero))
      refine ⟨⟨.plus, sum⟩, rfl, ⟨sumDigits, add_normal_is_order_normal sum sumNormal, ?_⟩, ?_⟩
      · simp [sumValue]
        omega
      · simp only [signedValue, BigintAdd.Signed.value]
        rw [sumValue]
        exact Int.ofNat_add (magnitude radix left) (magnitude radix right)
    | minus =>
      exact owned_opposing_limb_add_correct radix leftCap rightCap (by omega) .plus .minus
        (by simp) left right wellLeft wellRight normalLeft normalRight

end KlongSpec.BigintSub
