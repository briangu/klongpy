import BigintAdd

namespace KlongSpec.BigintMac

open KlongSpec.BigintAdd (magnitude Digits)

abbrev MacStep := Nat → Nat → Nat → Nat → Nat × Nat

def StepCorrect (radix : Nat) (step : MacStep) : Prop :=
  ∀ destination input scalar carry,
    destination < radix → input < radix → scalar < radix → carry < radix →
    let (digit, nextCarry) := step destination input scalar carry
    digit < radix ∧ nextCarry < radix ∧
      digit + radix * nextCarry = destination + input * scalar + carry

def widenedStep (radix : Nat) : MacStep := fun destination input scalar carry =>
  let total := destination + input * scalar + carry
  (total % radix, total / radix)

/- The concrete u32/u64 Kani harness discharges this premise for all four
digit inputs against the extracted production `mac_with_carry` body. -/
theorem widened_step_contract (radix destination input scalar carry : Nat)
    (positive : 0 < radix)
    (fitsWide : destination + input * scalar + carry < radix * radix) :
    let (digit, nextCarry) := widenedStep radix destination input scalar carry
    digit < radix ∧ nextCarry < radix ∧
      digit + radix * nextCarry = destination + input * scalar + carry := by
  simp only [widenedStep]
  exact ⟨Nat.mod_lt _ positive,
    (Nat.div_lt_iff_lt_mul positive).2 fitsWide,
    Nat.mod_add_div _ _⟩

/- Model the zipped inner loop of `mac_digit`. The production caller splits
the destination at input.length, so this model requires equal prefix lengths. -/
theorem widened_step_correct (radix : Nat) (positive : 0 < radix) :
    StepCorrect radix (widenedStep radix) := by
  intro destination input scalar carry destinationFit inputFit scalarFit carryFit
  apply widened_step_contract radix destination input scalar carry positive
  cases radix with
  | zero => omega
  | succ top =>
    have product := Nat.mul_le_mul (Nat.le_of_lt_succ inputFit) (Nat.le_of_lt_succ scalarFit)
    simp only [Nat.succ_mul, Nat.mul_succ]
    omega

def macDigits (step : MacStep) : List Nat → List Nat → Nat → Nat → List Nat × Nat
  | [], _, _, carry => ([], carry)
  | destination :: destinations, input :: inputs, scalar, carry =>
      let (digit, next) := step destination input scalar carry
      let (suffix, final) := macDigits step destinations inputs scalar next
      (digit :: suffix, final)
  | _ :: _, [], _, carry => ([], carry)

theorem low_and_suffix
    (radix span scalar destination destinations input inputs out outputs carry next final : Nat)
    (low : out + radix * next = destination + input * scalar + carry)
    (suffix : outputs + span * final = destinations + scalar * inputs + next) :
    (out + radix * outputs) + (span * radix) * final =
      (destination + radix * destinations) +
        scalar * (input + radix * inputs) + carry := by
  have commuteInput : input * scalar = scalar * input := Nat.mul_comm _ _
  have commuteTail : radix * (scalar * inputs) = scalar * (radix * inputs) := by
    simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  rw [Nat.mul_comm span radix, Nat.mul_assoc radix span final,
    Nat.add_assoc out, ← Nat.mul_add, suffix,
    Nat.mul_add radix (destinations + scalar * inputs) next,
    Nat.mul_add radix destinations (scalar * inputs), commuteTail,
    Nat.mul_add scalar input (radix * inputs)]
  omega

theorem mac_digits_correct (radix : Nat) (step : MacStep)
    (stepCorrect : StepCorrect radix step)
    (destinations inputs : List Nat) (scalar carry : Nat)
    (sameLength : destinations.length = inputs.length)
    (destinationsFit : Digits radix destinations)
    (inputsFit : Digits radix inputs) (scalarFit : scalar < radix)
    (carryFit : carry < radix) :
    let (output, finalCarry) := macDigits step destinations inputs scalar carry
    output.length = destinations.length ∧ Digits radix output ∧ finalCarry < radix ∧
      magnitude radix output + radix ^ destinations.length * finalCarry =
        magnitude radix destinations + scalar * magnitude radix inputs + carry := by
  induction destinations generalizing inputs carry with
  | nil =>
    have empty : inputs = [] := List.length_eq_zero_iff.mp (sameLength ▸ rfl)
    simp [empty, macDigits, magnitude, Digits, carryFit]
  | cons destination destinations ih =>
    cases inputs with
    | nil => simp at sameLength
    | cons input inputs =>
      have tailLength : destinations.length = inputs.length := by simpa using sameLength
      have destinationFit : destination < radix := destinationsFit destination (by simp)
      have inputFit : input < radix := inputsFit input (by simp)
      have destinationsTailFit : Digits radix destinations := fun d member =>
        destinationsFit d (List.mem_cons_of_mem destination member)
      have inputsTailFit : Digits radix inputs := fun d member =>
        inputsFit d (List.mem_cons_of_mem input member)
      cases stepped : step destination input scalar carry with
      | mk out next =>
        obtain ⟨outFit, nextFit, low⟩ := stepped ▸ stepCorrect destination input scalar carry
          destinationFit inputFit scalarFit carryFit
        cases suffix : macDigits step destinations inputs scalar next with
        | mk outputs final =>
          obtain ⟨outputLength, outputFit, finalFit, high⟩ := suffix ▸
            ih inputs next tailLength destinationsTailFit inputsTailFit nextFit
          simp only [macDigits, stepped, suffix]
          refine ⟨by simp [outputLength], ?_, finalFit, ?_⟩
          · intro d member
            rcases List.mem_cons.mp member with rfl | tail
            · exact outFit
            · exact outputFit d tail
          · simp only [magnitude, List.length_cons, Nat.pow_succ]
            exact low_and_suffix radix (radix ^ destinations.length) scalar destination
              (magnitude radix destinations) input (magnitude radix inputs) out
              (magnitude radix outputs) carry next final low high

/- This composes the inner zip with the actual portable `__add2(a_hi,
&[carry_lo])` shape. `suffix` is the high destination slice and must contain
at least one limb, exactly the extent required by `__add2`. The returned final
bit models the production overflow assertion rather than silently assuming it. -/
def macDigitWithSuffix (macStep : MacStep) (addStep : KlongSpec.BigintAdd.LimbStep)
    (lowDest suffix inputs : List Nat) (scalar : Nat) : List Nat × Nat :=
  if scalar = 0 then (lowDest ++ suffix, 0) else
    let (low, carry) := macDigits macStep lowDest inputs scalar 0
    let (high, finalCarry) := KlongSpec.BigintAdd.addLimbs addStep suffix [carry] 0
    (low ++ high, finalCarry)

theorem compose_inner_and_high
    (span highSpan low carry initial product high final suffix : Nat)
    (inner : low + span * carry = initial + product)
    (added : high + highSpan * final = suffix + carry) :
    low + span * high + (span * highSpan) * final =
      initial + span * suffix + product := by
  rw [Nat.mul_assoc span highSpan final, Nat.add_assoc, ← Nat.mul_add, added]
  rw [Nat.mul_add]
  omega

theorem mac_digit_with_suffix_correct (radix : Nat) (positive : 0 < radix)
    (macStep : MacStep) (macCorrect : StepCorrect radix macStep)
    (addStep : KlongSpec.BigintAdd.LimbStep)
    (addCorrect : KlongSpec.BigintAdd.StepCorrect radix addStep)
    (lowDest suffix inputs : List Nat) (scalar : Nat)
    (prefixLength : lowDest.length = inputs.length) (highRoom : 1 ≤ suffix.length)
    (prefixFit : Digits radix lowDest) (suffixFit : Digits radix suffix)
    (inputsFit : Digits radix inputs) (scalarFit : scalar < radix) :
    let (output, finalCarry) :=
      macDigitWithSuffix macStep addStep lowDest suffix inputs scalar
    output.length = lowDest.length + suffix.length ∧ Digits radix output ∧
      finalCarry ≤ 1 ∧
      magnitude radix output + radix ^ (lowDest.length + suffix.length) * finalCarry =
        magnitude radix (lowDest ++ suffix) + scalar * magnitude radix inputs := by
  by_cases zero : scalar = 0
  · subst scalar
    simp only [macDigitWithSuffix, ↓reduceIte, List.length_append, Nat.mul_zero,
      Nat.zero_mul, Nat.add_zero, Nat.zero_le, true_and]
    refine ⟨?_, trivial⟩
    intro d member
    exact (List.mem_append.mp member).elim (prefixFit d) (suffixFit d)
  have inner := mac_digits_correct radix macStep macCorrect lowDest inputs scalar 0
    prefixLength prefixFit inputsFit scalarFit positive
  cases innerRun : macDigits macStep lowDest inputs scalar 0 with
  | mk low carry =>
    rw [innerRun] at inner
    obtain ⟨lowLength, lowFit, carryFit, innerEq⟩ := inner
    have carryDigits : Digits radix [carry] := by simpa [Digits] using carryFit
    have addProof := KlongSpec.BigintAdd.add_limbs_correct radix positive addStep addCorrect
      suffix [carry] 0 highRoom suffixFit carryDigits (by decide)
    cases highRun : KlongSpec.BigintAdd.addLimbs addStep suffix [carry] 0 with
    | mk high final =>
      have highFact := highRun ▸ addProof
      obtain ⟨highLength, highFit, finalFit, highEq⟩ := highFact
      simp only [macDigitWithSuffix, if_neg zero, innerRun, highRun]
      refine ⟨by simp [lowLength, highLength], ?_, finalFit, ?_⟩
      · intro digit member
        rcases List.mem_append.mp member with lowMember | highMember
        · exact lowFit digit lowMember
        · exact highFit digit highMember
      · rw [KlongSpec.BigintAdd.magnitude_append,
          KlongSpec.BigintAdd.magnitude_append, Nat.pow_add]
        rw [lowLength]
        exact compose_inner_and_high (radix ^ lowDest.length) (radix ^ suffix.length)
          (magnitude radix low) carry (magnitude radix lowDest)
          (scalar * magnitude radix inputs) (magnitude radix high) final
          (magnitude radix suffix) innerEq (by simpa using highEq)

/- This is the exact postcondition of the production assertion
`final_carry == 0`. Adequate grade-school output storage must establish the
assertion premise for each outer iteration. -/
theorem mac_digit_stored_value (radix : Nat) (positive : 0 < radix)
    (macStep : MacStep) (macCorrect : StepCorrect radix macStep)
    (addStep : KlongSpec.BigintAdd.LimbStep)
    (addCorrect : KlongSpec.BigintAdd.StepCorrect radix addStep)
    (lowDest suffix inputs : List Nat) (scalar : Nat)
    (prefixLength : lowDest.length = inputs.length) (highRoom : 1 ≤ suffix.length)
    (prefixFit : Digits radix lowDest) (suffixFit : Digits radix suffix)
    (inputsFit : Digits radix inputs) (scalarFit : scalar < radix)
    (noOverflow : (macDigitWithSuffix macStep addStep lowDest suffix inputs scalar).2 = 0) :
    magnitude radix (macDigitWithSuffix macStep addStep lowDest suffix inputs scalar).1 =
      magnitude radix (lowDest ++ suffix) + scalar * magnitude radix inputs := by
  have correct := mac_digit_with_suffix_correct radix positive macStep macCorrect addStep
    addCorrect lowDest suffix inputs scalar prefixLength highRoom prefixFit suffixFit inputsFit scalarFit
  cases run : macDigitWithSuffix macStep addStep lowDest suffix inputs scalar with
  | mk output final =>
    rw [run] at correct
    simp only [run] at noOverflow
    simp only at correct ⊢
    rw [noOverflow] at correct
    simpa using correct.2.2.2

/- The outer grade-school invariant needed by `mac3`: before a row, the
active destination magnitude is at most the multiplicand magnitude. Since a
scalar digit is below radix, the new value is below the (input.length + 1)-
limb capacity. Any active buffer with at least that many limbs therefore makes
the production final-carry assertion succeed. -/
theorem mac_digit_preserves_active_bound (radix : Nat) (positive : 0 < radix)
    (macStep : MacStep) (macCorrect : StepCorrect radix macStep)
    (addStep : KlongSpec.BigintAdd.LimbStep)
    (addCorrect : KlongSpec.BigintAdd.StepCorrect radix addStep)
    (lowDest suffix inputs : List Nat) (scalar : Nat)
    (prefixLength : lowDest.length = inputs.length) (highRoom : 1 ≤ suffix.length)
    (lowDestFit : Digits radix lowDest) (suffixFit : Digits radix suffix)
    (inputsFit : Digits radix inputs) (scalarFit : scalar < radix)
    (activeBound : magnitude radix (lowDest ++ suffix) ≤ magnitude radix inputs) :
    let (output, finalCarry) :=
      macDigitWithSuffix macStep addStep lowDest suffix inputs scalar
    finalCarry = 0 ∧
      magnitude radix output ≤ radix * magnitude radix inputs := by
  have correct := mac_digit_with_suffix_correct radix positive macStep macCorrect addStep
    addCorrect lowDest suffix inputs scalar prefixLength highRoom lowDestFit suffixFit
      inputsFit scalarFit
  cases run : macDigitWithSuffix macStep addStep lowDest suffix inputs scalar with
  | mk output final =>
    rw [run] at correct
    simp only
    simp only at correct
    have inputBound := KlongSpec.BigintAdd.magnitude_lt_power radix inputs inputsFit
    have scaledInput : radix * magnitude radix inputs < radix * radix ^ inputs.length :=
      (Nat.mul_lt_mul_left positive).2 inputBound
    have nextPower : radix * magnitude radix inputs < radix ^ (inputs.length + 1) := by
      rw [Nat.pow_succ, Nat.mul_comm (radix ^ inputs.length) radix]
      exact scaledInput
    have exponent : inputs.length + 1 ≤ lowDest.length + suffix.length := by
      rw [prefixLength]
      omega
    have powerRoom : radix ^ (inputs.length + 1) ≤
        radix ^ (lowDest.length + suffix.length) :=
      Nat.pow_le_pow_right positive exponent
    have scalarScale := Nat.mul_le_mul_right (magnitude radix inputs)
      (Nat.add_one_le_iff.mpr scalarFit)
    simp only [Nat.add_mul, Nat.one_mul] at scalarScale
    have rowBound : magnitude radix (lowDest ++ suffix) +
        scalar * magnitude radix inputs ≤ radix * magnitude radix inputs := by
      omega
    have belowCapacity : magnitude radix (lowDest ++ suffix) +
        scalar * magnitude radix inputs < radix ^ (lowDest.length + suffix.length) :=
      Nat.lt_of_le_of_lt rowBound (Nat.lt_of_lt_of_le nextPower powerRoom)
    have finalZero : final = 0 := by
      rcases Nat.eq_zero_or_pos final with zero | one
      · exact zero
      · have capacityAtMost : radix ^ (lowDest.length + suffix.length) ≤
            magnitude radix output + radix ^ (lowDest.length + suffix.length) * final := by
          have scaled := Nat.mul_le_mul_left (radix ^ (lowDest.length + suffix.length)) one
          omega
        rw [correct.2.2.2] at capacityAtMost
        omega
    refine ⟨finalZero, ?_⟩
    rw [finalZero] at correct
    have valueEq : magnitude radix output = magnitude radix (lowDest ++ suffix) +
        scalar * magnitude radix inputs := by simpa using correct.2.2.2
    rw [valueEq]
    exact rowBound

theorem drop_finalized_limb_restores_invariant (radix inputValue head : Nat)
    (positive : 0 < radix) (tail : List Nat)
    (rowBound : magnitude radix (head :: tail) ≤ radix * inputValue) :
    magnitude radix tail ≤ inputValue := by
  simp only [magnitude] at rowBound
  exact Nat.le_of_mul_le_mul_left (Nat.le_trans (Nat.le_add_left _ _) rowBound) positive

theorem grade_school_active_length (inputLength rowCount rowsDone : Nat)
    (processed : rowsDone ≤ rowCount) :
    inputLength + 1 ≤ inputLength + rowCount + 1 - rowsDone := by
  omega

theorem zero_buffer_magnitude (radix length : Nat) :
    magnitude radix (List.replicate length 0) = 0 := by
  induction length with
  | zero => simp [magnitude]
  | succ length ih =>
    rw [List.replicate_succ, magnitude, ih]
    simp

theorem zero_buffer_digits (radix length : Nat) (positive : 0 < radix) :
    Digits radix (List.replicate length 0) := by
  intro digit member
  rw [List.mem_replicate] at member
  exact member.2 ▸ positive

def schoolbook (macStep : MacStep) (addStep : KlongSpec.BigintAdd.LimbStep)
    (active inputs : List Nat) : List Nat → List Nat
  | [] => active
  | scalar :: scalars =>
      let lowDest := active.take inputs.length
      let suffix := active.drop inputs.length
      let output := (macDigitWithSuffix macStep addStep lowDest suffix inputs scalar).1
      match output with
      | [] => []
      | head :: tail => head :: schoolbook macStep addStep tail inputs scalars

theorem schoolbook_correct (radix : Nat) (positive : 0 < radix)
    (macStep : MacStep) (macCorrect : StepCorrect radix macStep)
    (addStep : KlongSpec.BigintAdd.LimbStep)
    (addCorrect : KlongSpec.BigintAdd.StepCorrect radix addStep)
    (inputs scalars active : List Nat)
    (inputsFit : Digits radix inputs) (scalarsFit : Digits radix scalars)
    (activeFit : Digits radix active)
    (activeLength : active.length = inputs.length + scalars.length + 1)
    (activeBound : magnitude radix active ≤ magnitude radix inputs) :
    let output := schoolbook macStep addStep active inputs scalars
    output.length = active.length ∧ Digits radix output ∧
      magnitude radix output = magnitude radix active +
        magnitude radix inputs * magnitude radix scalars := by
  induction scalars generalizing active with
  | nil => simp [schoolbook, magnitude, activeFit]
  | cons scalar scalars ih =>
    have scalarFit : scalar < radix := scalarsFit scalar (by simp)
    have scalarsTailFit : Digits radix scalars := fun digit member =>
      scalarsFit digit (List.mem_cons_of_mem scalar member)
    have inputExtent : inputs.length ≤ active.length := by
      rw [activeLength]
      omega
    let lowDest := active.take inputs.length
    let suffix := active.drop inputs.length
    have lowLength : lowDest.length = inputs.length := by
      simp [lowDest, List.length_take, Nat.min_eq_left inputExtent]
    have suffixLength : suffix.length = scalars.length + 2 := by
      simp [suffix, List.length_drop, activeLength]
      omega
    have highRoom : 1 ≤ suffix.length := by rw [suffixLength]; omega
    have lowFit : Digits radix lowDest := fun digit member =>
      activeFit digit (List.mem_of_mem_take member)
    have suffixFit : Digits radix suffix := fun digit member =>
      activeFit digit (List.mem_of_mem_drop member)
    have activeSplit : lowDest ++ suffix = active := by
      exact List.take_append_drop inputs.length active
    have rowInvariant := mac_digit_preserves_active_bound radix positive macStep macCorrect
      addStep addCorrect lowDest suffix inputs scalar lowLength highRoom lowFit suffixFit
      inputsFit scalarFit (by simpa [activeSplit] using activeBound)
    have rowCorrect := mac_digit_with_suffix_correct radix positive macStep macCorrect addStep
      addCorrect lowDest suffix inputs scalar lowLength highRoom lowFit suffixFit inputsFit scalarFit
    cases rowRun : macDigitWithSuffix macStep addStep lowDest suffix inputs scalar with
    | mk rowOutput final =>
      rw [rowRun] at rowInvariant rowCorrect
      simp only at rowInvariant rowCorrect
      obtain ⟨finalZero, rowBound⟩ := rowInvariant
      obtain ⟨rowLength, rowFit, _, rowEquation⟩ := rowCorrect
      have rowValue : magnitude radix rowOutput = magnitude radix active +
          scalar * magnitude radix inputs := by
        rw [finalZero] at rowEquation
        simpa [activeSplit] using rowEquation
      have rowLengthActive : rowOutput.length = active.length := by
        rw [rowLength, ← List.length_append, activeSplit]
      cases rowOutput with
      | nil =>
        have activeNonempty : 0 < active.length := by rw [activeLength]; omega
        exact False.elim (by simp at rowLengthActive; omega)
      | cons head tail =>
        have tailLength : tail.length = inputs.length + scalars.length + 1 := by
          simp only [List.length_cons] at rowLengthActive
          rw [activeLength] at rowLengthActive
          simp only [List.length_cons] at rowLengthActive
          omega
        have tailFit : Digits radix tail := fun digit member =>
          rowFit digit (List.mem_cons_of_mem head member)
        have tailBound : magnitude radix tail ≤ magnitude radix inputs :=
          drop_finalized_limb_restores_invariant radix (magnitude radix inputs) head positive
            tail rowBound
        have recurse := ih tail scalarsTailFit tailFit tailLength tailBound
        let recursive := schoolbook macStep addStep tail inputs scalars
        have recursiveFacts : recursive.length = tail.length ∧ Digits radix recursive ∧
            magnitude radix recursive = magnitude radix tail +
              magnitude radix inputs * magnitude radix scalars := by
          simpa [recursive] using recurse
        have schoolStep : schoolbook macStep addStep active inputs (scalar :: scalars) =
            head :: schoolbook macStep addStep tail inputs scalars := by
          simp [schoolbook, lowDest, suffix, rowRun]
        rw [schoolStep]
        refine ⟨by simp only [List.length_cons]; omega, ?_, ?_⟩
        · intro digit member
          rcases List.mem_cons.mp member with equal | member
          · exact rowFit digit (equal ▸ by simp)
          · exact recursiveFacts.2.1 digit member
        · simp only [magnitude]
          rw [recursiveFacts.2.2, Nat.mul_add]
          have scalarCommute : scalar * magnitude radix inputs =
              magnitude radix inputs * scalar := Nat.mul_comm _ _
          have tailCommute : radix * (magnitude radix inputs * magnitude radix scalars) =
              magnitude radix inputs * (radix * magnitude radix scalars) := by
            simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
          have rowValueExpanded : head + radix * magnitude radix tail =
              magnitude radix active + scalar * magnitude radix inputs := by
            simpa [magnitude] using rowValue
          rw [tailCommute, ← Nat.add_assoc, rowValueExpanded, Nat.mul_add, scalarCommute]
          omega

theorem schoolbook_from_zero (radix : Nat) (positive : 0 < radix)
    (macStep : MacStep) (macCorrect : StepCorrect radix macStep)
    (addStep : KlongSpec.BigintAdd.LimbStep)
    (addCorrect : KlongSpec.BigintAdd.StepCorrect radix addStep)
    (inputs scalars : List Nat) (inputsFit : Digits radix inputs)
    (scalarsFit : Digits radix scalars) :
    magnitude radix
        (schoolbook macStep addStep
          (List.replicate (inputs.length + scalars.length + 1) 0) inputs scalars) =
      magnitude radix inputs * magnitude radix scalars := by
  let zeroes := List.replicate (inputs.length + scalars.length + 1) 0
  have result := schoolbook_correct radix positive macStep macCorrect addStep addCorrect
    inputs scalars zeroes inputsFit scalarsFit (zero_buffer_digits radix _ positive)
      (by simp [zeroes]) (by simp [zeroes, zero_buffer_magnitude])
  simpa [zeroes, zero_buffer_magnitude] using result.2.2

end KlongSpec.BigintMac
