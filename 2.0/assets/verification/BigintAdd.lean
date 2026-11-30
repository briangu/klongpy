import Init

namespace KlongSpec.BigintAdd

abbrev LimbStep := Nat → Nat → Nat → Nat × Nat

def magnitude (radix : Nat) : List Nat → Nat
  | [] => 0
  | limb :: rest => limb + radix * magnitude radix rest

def Digits (radix : Nat) (limbs : List Nat) : Prop :=
  ∀ limb ∈ limbs, limb < radix

def StepCorrect (radix : Nat) (step : LimbStep) : Prop :=
  ∀ left right carry, left < radix → right < radix → carry ≤ 1 →
    let (limb, nextCarry) := step left right carry
    limb < radix ∧ nextCarry ≤ 1 ∧ limb + radix * nextCarry = left + right + carry

def widenedStep (radix : Nat) : LimbStep := fun left right carry =>
  let total := left + right + carry
  (total % radix, total / radix)

theorem widened_step_correct (radix : Nat) (positive : 0 < radix) :
    StepCorrect radix (widenedStep radix) := by
  intro left right carry hLeft hRight hCarry
  unfold widenedStep
  have totalBound : left + right + carry < 2 * radix := by omega
  have carryBound : (left + right + carry) / radix < 2 :=
    (Nat.div_lt_iff_lt_mul positive).2 totalBound
  exact ⟨Nat.mod_lt _ positive, by omega, Nat.mod_add_div _ _⟩

-- The source certificate identifies the portable adc and __add2 bodies
-- extracted by check-bigint-add.py. The per-limb Kani checks discharge the
-- widened arithmetic relation for both 2^32 and 2^64.
theorem certified_sources :
    (include_str "BigintAdd.plan") =
      "81649ae4015bb084ef6a8cdcfa809ec7201b95ce5fbf7da9e07d801855bf3016\n" ++
      "d1b06c3b31f1c80854b359a223e53c1a087eb458b23de94cf8683a30b1967875\n" := by
  decide

-- __add2 receives a left slice at least as long as its right slice. The low
-- loop zips matching limbs. When the right slice ends, it adds zero on the
-- right until carry clears, then retains the unchanged left suffix.
def addLimbs (step : LimbStep) : List Nat → List Nat → Nat → List Nat × Nat
  | [], _, carry => ([], carry)
  | limb :: left, right, carry =>
    if right = [] ∧ carry = 0 then
      (limb :: left, 0)
    else
      let (digit, nextCarry) := step limb (right.headD 0) carry
      let (suffix, finalCarry) := addLimbs step left right.tail nextCarry
      (digit :: suffix, finalCarry)

theorem low_and_suffix (radix span lhs rhs digit leftRest rightRest outRest carry next final : Nat)
    (low : digit + radix * next = lhs + rhs + carry)
    (suffix : outRest + span * final = leftRest + rightRest + next) :
    (digit + radix * outRest) + (span * radix) * final =
      (lhs + radix * leftRest) + (rhs + radix * rightRest) + carry := by
  rw [Nat.mul_comm span radix, Nat.mul_assoc radix span final,
    Nat.add_assoc digit, ← Nat.mul_add, suffix,
    Nat.mul_add radix (leftRest + rightRest) next, Nat.mul_add radix leftRest rightRest]
  omega

theorem add_limbs_correct (radix : Nat) (positive : 0 < radix) (step : LimbStep)
    (stepCorrect : StepCorrect radix step)
    (left right : List Nat) (carry : Nat) (extent : right.length ≤ left.length)
    (wellLeft : Digits radix left) (wellRight : Digits radix right) (carryBit : carry ≤ 1) :
    let (result, finalCarry) := addLimbs step left right carry
    result.length = left.length ∧ Digits radix result ∧ finalCarry ≤ 1 ∧
      magnitude radix result + radix ^ left.length * finalCarry =
        magnitude radix left + magnitude radix right + carry := by
  induction left generalizing right carry with
  | nil =>
    have empty : right = [] := List.length_eq_zero_iff.mp (by simpa using extent)
    simp [empty, addLimbs, Digits, magnitude, carryBit]
  | cons a rest ih =>
    by_cases clear : right = [] ∧ carry = 0
    · simp only [addLimbs, if_pos clear]
      rcases clear with ⟨rfl, rfl⟩
      simp [wellLeft, magnitude]
    · simp only [addLimbs, if_neg clear]
      have aFit : a < radix := wellLeft a (by simp)
      have bFit : right.headD 0 < radix := by
        cases right with
        | nil => exact positive
        | cons b _ => exact wellRight b (by simp)
      have nextExtent : right.tail.length ≤ rest.length := by
        cases right <;> simp_all
      have rightSuffix : Digits radix right.tail := by
        cases right with
        | nil => simp [Digits]
        | cons b bs =>
          intro limb member
          exact wellRight limb (List.mem_cons_of_mem b member)
      have leftSuffix : Digits radix rest := fun limb member => wellLeft limb (by simp [member])
      have expandedRight : magnitude radix right =
          right.headD 0 + radix * magnitude radix right.tail := by
        cases right <;> simp [magnitude]
      cases lowResult : step a (right.headD 0) carry with
      | mk digit next =>
        obtain ⟨digitFit, nextBit, lowEq⟩ :=
          lowResult ▸ stepCorrect a (right.headD 0) carry aFit bFit carryBit
        cases highResult : addLimbs step rest right.tail next with
        | mk out final =>
          obtain ⟨outLen, outFit, finalBit, highEq⟩ :=
            highResult ▸ ih right.tail next nextExtent leftSuffix rightSuffix nextBit
          simp only
          refine ⟨by simp [outLen], ?_, finalBit, ?_⟩
          · intro limb member
            rcases List.mem_cons.mp member with rfl | tailMem
            · exact digitFit
            · exact outFit limb tailMem
          · rw [expandedRight]
            simp only [magnitude, List.length_cons, Nat.pow_succ]
            exact low_and_suffix _ _ _ _ _ _ _ _ _ _ _ lowEq highEq

theorem unsigned_magnitude_addition (radix : Nat) (positive : 0 < radix)
    (left right : List Nat) (extent : right.length ≤ left.length)
    (wellLeft : Digits radix left) (wellRight : Digits radix right) :
    let (result, finalCarry) := addLimbs (widenedStep radix) left right 0
    magnitude radix result + radix ^ left.length * finalCarry =
      magnitude radix left + magnitude radix right := by
  cases computed : addLimbs (widenedStep radix) left right 0 with
  | mk result final =>
    have resultCorrect := add_limbs_correct radix positive _ (widened_step_correct radix positive)
      left right 0 extent wellLeft wellRight (by decide)
    rw [computed] at resultCorrect
    simpa using resultCorrect.2.2.2

-- Fingerprints of the owned forwarding route and the compiled wrapper and
-- storage source identify the Rust control interpreted below.
theorem certified_owned_sources :
    (include_str "BigintOwnedAdd.plan") =
      "319e2bafcce61b937d7171a3c72b24a56965d29baab29daef786d1cf9f0efb18\n" ++
      "ac346ea99930238a9d582087e6518ce9821028bc434942b637d9f1f640019093\n" := by
  decide

-- Canonical BigUint slices have no most-significant zero limb.
def Normal (limbs : List Nat) : Prop := limbs.getLast? ≠ some 0

theorem magnitude_append (radix : Nat) (left right : List Nat) :
    magnitude radix (left ++ right) =
      magnitude radix left + radix ^ left.length * magnitude radix right := by
  induction left with
  | nil => simp [magnitude]
  | cons head rest ih =>
    simp only [List.cons_append, magnitude, ih, List.length_cons, Nat.pow_succ]
    rw [Nat.mul_comm (radix ^ rest.length) radix, Nat.mul_assoc, Nat.mul_add, Nat.add_assoc]

theorem magnitude_lt_power (radix : Nat) (limbs : List Nat)
    (valid : Digits radix limbs) : magnitude radix limbs < radix ^ limbs.length := by
  induction limbs with
  | nil => simp [magnitude]
  | cons head rest ih =>
    have limit := ih (fun limb member => valid limb (List.mem_cons_of_mem head member))
    have upper : magnitude radix rest + 1 ≤ radix ^ rest.length := by omega
    have scaled := Nat.mul_le_mul_left radix upper
    have top := valid head (by simp)
    simp only [Nat.mul_add, Nat.mul_one] at scaled
    simp only [magnitude, List.length_cons, Nat.pow_succ]
    rw [Nat.mul_comm (radix ^ rest.length) radix]
    omega

theorem normal_magnitude_ge (radix : Nat) (limbs : List Nat) (nonempty : limbs ≠ [])
    (normal : Normal limbs) : radix ^ (limbs.length - 1) ≤ magnitude radix limbs := by
  cases last : limbs.getLast? with
  | none => exact False.elim (nonempty (List.getLast?_eq_none_iff.mp last))
  | some top =>
    have topNonzero : top ≠ 0 := by
      intro h
      exact normal (h ▸ last)
    obtain ⟨rest, rfl⟩ := List.getLast?_eq_some_iff.mp last
    rw [magnitude_append]
    have enough := Nat.mul_le_mul_left (radix ^ rest.length) (show 1 ≤ top by omega)
    simp only [List.length_append, List.length_singleton, Nat.add_sub_cancel, magnitude,
      Nat.mul_zero, Nat.add_zero, Nat.mul_one] at enough ⊢
    omega

-- AddAssign extends the selected buffer with the right high slice when its
-- capacity won but its length was shorter. The remaining input is the low
-- slice of the original right operand.
def prepare (left right : List Nat) : List Nat × List Nat :=
  if left.length < right.length then
    (left ++ right.drop left.length, right.take left.length)
  else (left, right)

theorem prepare_correct (radix : Nat) (left right : List Nat)
    (validLeft : Digits radix left) (validRight : Digits radix right) :
    let (buffer, addend) := prepare left right
    buffer.length = max left.length right.length ∧ addend.length ≤ buffer.length ∧
      Digits radix buffer ∧ Digits radix addend ∧
      magnitude radix buffer + magnitude radix addend =
        magnitude radix left + magnitude radix right := by
  by_cases shorter : left.length < right.length
  · have lowLen : (right.take left.length).length = left.length :=
      List.length_take.trans (Nat.min_eq_left (Nat.le_of_lt shorter))
    have highLen : left.length + (right.drop left.length).length = right.length := by
      rw [List.length_drop]
      omega
    simp only [prepare, if_pos shorter, List.length_append]
    refine ⟨highLen.trans (Nat.max_eq_right (Nat.le_of_lt shorter)).symm,
      by rw [lowLen, highLen]; omega, ?_, ?_, ?_⟩
    · intro limb member
      rcases List.mem_append.mp member with member | member
      · exact validLeft limb member
      · exact validRight limb (List.mem_of_mem_drop member)
    · exact fun limb member => validRight limb (List.mem_of_mem_take member)
    · have splitRight := magnitude_append radix (right.take left.length) (right.drop left.length)
      rw [List.take_append_drop, lowLen] at splitRight
      rw [magnitude_append, splitRight]
      omega
  · simp [prepare, shorter, Nat.max_eq_left (Nat.le_of_not_gt shorter), validLeft, validRight]
    omega

def finishCarry (limbs : List Nat) (carry : Nat) : List Nat :=
  if carry = 0 then limbs else limbs ++ [carry]

def addInBuffer (step : LimbStep) (left right : List Nat) : List Nat :=
  let (buffer, addend) := prepare left right
  let (limbs, carry) := addLimbs step buffer addend 0
  finishCarry limbs carry

theorem add_in_buffer_correct (radix : Nat) (radixLarge : 1 < radix) (step : LimbStep)
    (stepCorrect : StepCorrect radix step) (left right : List Nat)
    (wellLeft : Digits radix left) (wellRight : Digits radix right)
    (normalLeft : Normal left) (normalRight : Normal right) :
    Digits radix (addInBuffer step left right) ∧ Normal (addInBuffer step left right) ∧
      magnitude radix (addInBuffer step left right) = magnitude radix left + magnitude radix right := by
  have prep := prepare_correct radix left right wellLeft wellRight
  cases prepared : prepare left right with
  | mk buffer addend =>
    rw [prepared] at prep
    obtain ⟨size, extent, validBuffer, validAddend, total⟩ := prep
    have run := add_limbs_correct radix (by omega) step stepCorrect buffer addend 0
      extent validBuffer validAddend (by decide)
    cases added : addLimbs step buffer addend 0 with
    | mk limbs carry =>
      rw [added] at run
      obtain ⟨len, valid, carryBit, sum⟩ := run
      rw [Nat.add_zero, total] at sum
      simp only [addInBuffer, prepared, added]
      by_cases none : carry = 0
      · rw [none, Nat.mul_zero, Nat.add_zero] at sum
        refine ⟨by simpa [finishCarry, none], ?_, by simpa [finishCarry, none]⟩
        simp only [finishCarry, if_pos none, Normal]
        intro topZero
        obtain ⟨lower, shape⟩ := List.getLast?_eq_some_iff.mp topZero
        have less := magnitude_lt_power radix lower
          (fun limb member => valid limb (shape.symm ▸ List.mem_append_left [0] member))
        rw [shape, magnitude_append] at sum
        simp [magnitude] at sum
        have prefixSize : lower.length + 1 = max left.length right.length := by
          simpa [shape, size] using len
        by_cases ownsMax : right.length ≤ left.length
        · rw [Nat.max_eq_left ownsMax] at prefixSize
          have low := normal_magnitude_ge radix left (by
            intro empty
            simp [empty] at prefixSize) normalLeft
          have eqSize : left.length - 1 = lower.length := by omega
          rw [eqSize] at low
          omega
        · rw [Nat.max_eq_right (Nat.le_of_not_ge ownsMax)] at prefixSize
          have low := normal_magnitude_ge radix right (by
            intro empty
            simp [empty] at prefixSize) normalRight
          have eqSize : right.length - 1 = lower.length := by omega
          rw [eqSize] at low
          omega
      · have one : carry = 1 := by omega
        simp only [finishCarry, one, Nat.one_ne_zero, if_false]
        refine ⟨?_, by simp [Normal], ?_⟩
        · intro limb member
          rcases List.mem_append.mp member with member | member
          · exact valid limb member
          · simpa using (List.mem_singleton.mp member ▸ radixLarge)
        · rw [magnitude_append, len]
          simpa [magnitude, one] using sum

-- The owned forwarding macro selects the greater-capacity buffer and uses
-- left on a tie. Sum and canonicality hold independently of capacity.
def ownedMagnitudeAdd (step : LimbStep) (left right : List Nat) (leftCap rightCap : Nat) : List Nat :=
  if leftCap ≥ rightCap then addInBuffer step left right else addInBuffer step right left

theorem owned_magnitude_add_correct (radix : Nat) (radixLarge : 1 < radix) (step : LimbStep)
    (stepCorrect : StepCorrect radix step) (left right : List Nat) (leftCap rightCap : Nat)
    (wellLeft : Digits radix left) (wellRight : Digits radix right)
    (normalLeft : Normal left) (normalRight : Normal right) :
    let result := ownedMagnitudeAdd step left right leftCap rightCap
    Digits radix result ∧ Normal result ∧
      magnitude radix result = magnitude radix left + magnitude radix right := by
  unfold ownedMagnitudeAdd
  split
  · exact add_in_buffer_correct radix radixLarge step stepCorrect left right
      wellLeft wellRight normalLeft normalRight
  · rw [Nat.add_comm (magnitude radix left)]
    exact add_in_buffer_correct radix radixLarge step stepCorrect right left
      wellRight wellLeft normalRight normalLeft

end KlongSpec.BigintAdd

namespace KlongSpec.BigintAdd.Signed

-- Exact addition converts both operands to owned BigInt values. The source
-- checker selects that Add<BigInt> for BigInt implementation, its macro,
-- from_biguint and ZERO from the resolved dependency.
set_option maxRecDepth 4096 in
theorem certified_signed_sources :
    (include_str "BigintSignedAdd.plan") =
      "ca5b07b05450b47e4ba4abbd0e2833a170e69ad2721f94faddc08a7aed1fe93d\n" ++
      "e210797f6638a71f2b330175b137369db3b66bd77a1ec83b3397532d11e3b764\n" ++
      "2e373a0a1bc1804ba2e6762baed2d505f56d64a1b4e92c10b35ced99ae6c4754\n" ++
      "80ac176e5bdfe8dba5a4b50e16ca16f27be3582211accd06b94b12ac9d2c0d53\n" := by
  decide

inductive Sign where
  | minus
  | zero
  | plus
  deriving DecidableEq

structure Operand where
  sign : Sign
  magnitude : Nat

def zero : Operand := ⟨.zero, 0⟩

def value (operand : Operand) : Int :=
  match operand.sign with
  | .minus => -(Int.ofNat operand.magnitude)
  | .zero => 0
  | .plus => Int.ofNat operand.magnitude

def Canonical (operand : Operand) : Prop :=
  operand.sign = .zero ↔ operand.magnitude = 0

def fromMagnitude (sign : Sign) (magnitude : Nat) : Operand :=
  if sign = .zero ∨ magnitude = 0 then zero else ⟨sign, magnitude⟩

theorem from_magnitude_canonical (sign : Sign) (magnitude : Nat) :
    Canonical (fromMagnitude sign magnitude) := by
  unfold fromMagnitude
  split <;> simp_all [Canonical, zero]

theorem from_magnitude_value (sign : Sign) (magnitude : Nat) :
    value (fromMagnitude sign magnitude) = value ⟨sign, magnitude⟩ := by
  cases sign <;> by_cases h : magnitude = 0 <;> simp [fromMagnitude, value, h, zero]

structure Magnitudes where
  add : Nat → Nat → Nat
  sub : Nat → Nat → Nat
  order : Nat → Nat → Ordering

structure Correct (ops : Magnitudes) : Prop where
  add : ∀ a b, ops.add a b = a + b
  sub : ∀ a b, b ≤ a → ops.sub a b = a - b
  order : ∀ a b, ops.order a b = compare a b

def opposing (ops : Magnitudes) (a b : Operand) : Operand :=
  match ops.order a.magnitude b.magnitude with
  | .lt => fromMagnitude b.sign (ops.sub b.magnitude a.magnitude)
  | .gt => fromMagnitude a.sign (ops.sub a.magnitude b.magnitude)
  | .eq => zero

def ownedAdd (ops : Magnitudes) (a b : Operand) : Operand :=
  match a.sign, b.sign with
  | _, .zero => a
  | .zero, _ => b
  | .plus, .plus | .minus, .minus => fromMagnitude a.sign (ops.add a.magnitude b.magnitude)
  | .plus, .minus | .minus, .plus => opposing ops a b

theorem opposing_canonical (ops : Magnitudes) (a b : Operand) : Canonical (opposing ops a b) := by
  unfold opposing
  split <;> first | exact from_magnitude_canonical _ _ | simp [Canonical, zero]

theorem owned_add_canonical (ops : Magnitudes) (a b : Operand)
    (hA : Canonical a) (hB : Canonical b) : Canonical (ownedAdd ops a b) := by
  cases h1 : a.sign <;> cases h2 : b.sign <;>
    simp_all [ownedAdd, from_magnitude_canonical, opposing_canonical]

theorem opposing_value (ops : Magnitudes) (h : Correct ops) (a b : Nat) (s t : Sign)
    (opposite : (s = .plus ∧ t = .minus) ∨ (s = .minus ∧ t = .plus)) :
    value (opposing ops ⟨s, a⟩ ⟨t, b⟩) = value ⟨s, a⟩ + value ⟨t, b⟩ := by
  rcases opposite with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  all_goals
    simp only [opposing, h.order]
    cases order : compare a b
    · have less := Nat.compare_eq_lt.mp order
      rw [h.sub b a (by omega), from_magnitude_value]
      simp [value] <;> omega
    · have equal := Nat.compare_eq_eq.mp order
      simp [value, zero, equal] <;> omega
    · have greater := Nat.compare_eq_gt.mp order
      rw [h.sub a b (by omega), from_magnitude_value]
      simp [value] <;> omega

theorem owned_add_value (ops : Magnitudes) (h : Correct ops) (a b : Operand) :
    value (ownedAdd ops a b) = value a + value b := by
  rcases a with ⟨sa, a⟩
  rcases b with ⟨sb, b⟩
  cases sa <;> cases sb <;>
    simp only [ownedAdd, from_magnitude_value]
  all_goals first
    | exact opposing_value ops h a b _ _ (by decide)
    | simp [value, h.add] <;> omega

theorem opposing_selects_left (ops : Magnitudes) (h : Correct ops) (a b : Operand)
    (larger : b.magnitude < a.magnitude) (signed : a.sign ≠ .zero) :
    opposing ops a b = ⟨a.sign, a.magnitude - b.magnitude⟩ := by
  have order : compare a.magnitude b.magnitude = .gt := Nat.compare_eq_gt.mpr larger
  have nonzero : a.magnitude - b.magnitude ≠ 0 := by omega
  simp [opposing, h.order, order, h.sub _ _ (Nat.le_of_lt larger), fromMagnitude, signed, nonzero]

theorem opposing_selects_right (ops : Magnitudes) (h : Correct ops) (a b : Operand)
    (larger : a.magnitude < b.magnitude) (signed : b.sign ≠ .zero) :
    opposing ops a b = ⟨b.sign, b.magnitude - a.magnitude⟩ := by
  have order : compare a.magnitude b.magnitude = .lt := Nat.compare_eq_lt.mpr larger
  have nonzero : b.magnitude - a.magnitude ≠ 0 := by omega
  simp [opposing, h.order, order, h.sub _ _ (Nat.le_of_lt larger), fromMagnitude, signed, nonzero]

theorem equal_opposite_magnitudes_cancel (ops : Magnitudes) (h : Correct ops) (a : Nat) :
    ownedAdd ops ⟨.plus, a⟩ ⟨.minus, a⟩ = zero ∧
      ownedAdd ops ⟨.minus, a⟩ ⟨.plus, a⟩ = zero := by
  have equal : compare a a = .eq := Nat.compare_eq_eq.mpr rfl
  simp [ownedAdd, opposing, h.order, equal]

theorem owned_add_refines_integer_add (ops : Magnitudes) (h : Correct ops) (a b : Operand)
    (hA : Canonical a) (hB : Canonical b) :
    Canonical (ownedAdd ops a b) ∧ value (ownedAdd ops a b) = value a + value b :=
  ⟨owned_add_canonical ops a b hA hB, owned_add_value ops h a b⟩

end KlongSpec.BigintAdd.Signed
