import BigintProduct
import BigintShift
import BigintSub

namespace KlongSpec.BigintSignedProduct

open KlongSpec.BigintAdd (magnitude Digits)
open KlongSpec.BigintSub (SignedLimbs signedValue CanonicalSignedLimbs)

def signMul : KlongSpec.BigintAdd.Signed.Sign → KlongSpec.BigintAdd.Signed.Sign →
    KlongSpec.BigintAdd.Signed.Sign
  | .zero, _ => .zero
  | _, .zero => .zero
  | .plus, .plus => .plus
  | .minus, .minus => .plus
  | .plus, .minus => .minus
  | .minus, .plus => .minus

theorem sign_mul_ne_zero (left right : KlongSpec.BigintAdd.Signed.Sign)
    (leftNonzero : left ≠ .zero) (rightNonzero : right ≠ .zero) :
    signMul left right ≠ .zero := by
  cases left <;> cases right <;> simp_all [signMul]

def signedShortProduct (radix : Nat) (left right : SignedLimbs) : SignedLimbs :=
  let limbs := KlongSpec.BigintProduct.productWrapper radix left.limbs right.limbs
  let sign := if magnitude radix limbs = 0 then .zero else signMul left.sign right.sign
  ⟨sign, limbs⟩

theorem signed_owned_short_product (radix : Nat) (positive : 0 < radix)
    (left right : SignedLimbs)
    (leftCanonical : CanonicalSignedLimbs radix left)
    (rightCanonical : CanonicalSignedLimbs radix right)
    (leftNonzero : magnitude radix left.limbs ≠ 0)
    (rightNonzero : magnitude radix right.limbs ≠ 0)
    (shortEnough : min (KlongSpec.BigintProduct.stripLow left.limbs).2.length
      (KlongSpec.BigintProduct.stripLow right.limbs).2.length ≤ 32) :
    CanonicalSignedLimbs radix (signedShortProduct radix left right) ∧
      signedValue radix (signedShortProduct radix left right) =
        signedValue radix left * signedValue radix right := by
  have unsigned := KlongSpec.BigintProduct.product_wrapper_short_exact radix positive
    left.limbs right.limbs leftCanonical.1 rightCanonical.1 shortEnough
  let product := KlongSpec.BigintProduct.productWrapper radix left.limbs right.limbs
  have productValue : magnitude radix product =
      magnitude radix left.limbs * magnitude radix right.limbs := by
    simpa [product] using unsigned.2.2
  have productNonzero : magnitude radix product ≠ 0 := by
    rw [productValue]
    exact Nat.mul_ne_zero leftNonzero rightNonzero
  have leftSign : left.sign ≠ .zero := by
    intro zero
    exact leftNonzero (leftCanonical.2.2.mp zero)
  have rightSign : right.sign ≠ .zero := by
    intro zero
    exact rightNonzero (rightCanonical.2.2.mp zero)
  constructor
  · refine ⟨by simpa [signedShortProduct, product] using unsigned.2.1,
      by simpa [signedShortProduct, product] using unsigned.1, ?_⟩
    simp only [signedShortProduct, product, productNonzero, if_false]
    constructor
    · exact sign_mul_ne_zero left.sign right.sign leftSign rightSign
    · intro impossible
      contradiction
  · rcases left with ⟨leftSignValue, leftLimbs⟩
    rcases right with ⟨rightSignValue, rightLimbs⟩
    cases leftSignValue <;> cases rightSignValue <;>
      simp_all [signedShortProduct, product, signedValue, KlongSpec.BigintAdd.Signed.value,
        signMul, productValue, Int.ofNat_mul]
      <;> simp [Int.neg_mul_neg, Int.neg_mul, Int.mul_neg]

/- The owned BigUint value/value dispatcher selects its one-limb arm before
`mul3`. For a nontrivial power-of-two digit this is the verified shift route;
the positive scalar leaves the BigInt sign unchanged. -/
theorem signed_power_of_two_scalar (wordBits k : Nat)
    (wordPositive : 0 < wordBits) (nontrivial : 0 < k) (withinWord : k < wordBits)
    (operand : SignedLimbs) (digitsFit : Digits (2 ^ wordBits) operand.limbs) :
    let limbs := KlongSpec.BigintShift.ownedScalarRoute
      (2 ^ wordBits) (2 ^ k) k operand.limbs
    signedValue (2 ^ wordBits) ⟨operand.sign, limbs⟩ =
      signedValue (2 ^ wordBits) operand * Int.ofNat (2 ^ k) := by
  have exact := KlongSpec.BigintShift.owned_nontrivial_power_of_two_exact
    wordBits k wordPositive nontrivial withinWord operand.limbs digitsFit
  cases operand with
  | mk sign limbs =>
    cases sign <;>
      simp_all [signedValue, KlongSpec.BigintAdd.Signed.value, Int.ofNat_mul,
        Int.neg_mul, Int.mul_neg, Int.mul_comm]

def ownedUnsignedProduct (radix : Nat) : List Nat → List Nat → List Nat
  | [], _ => []
  | _, [] => []
  | left, [scalar] => KlongSpec.BigintMul.scalarOutput radix scalar left
  | [scalar], right => KlongSpec.BigintMul.scalarOutput radix scalar right
  | left, right => KlongSpec.BigintProduct.productWrapper radix left right

theorem add_normal_to_order (digits : List Nat) (normal : KlongSpec.BigintAdd.Normal digits) :
    KlongSpec.BigintOrder.normal digits.reverse := by
  unfold KlongSpec.BigintAdd.Normal at normal
  rw [← List.head?_reverse] at normal
  cases reversed : digits.reverse with
  | nil => simp [KlongSpec.BigintOrder.normal]
  | cons head tail =>
    have nonzero : head ≠ 0 := by
      intro zero
      apply normal
      simp [reversed, zero]
    simpa [KlongSpec.BigintOrder.normal, reversed] using Nat.pos_of_ne_zero nonzero

theorem order_normal_to_add (digits : List Nat)
    (normal : KlongSpec.BigintOrder.normal digits.reverse) : KlongSpec.BigintAdd.Normal digits := by
  unfold KlongSpec.BigintAdd.Normal
  intro topZero
  rw [← List.head?_reverse] at topZero
  cases reversed : digits.reverse with
  | nil => simp [reversed] at topZero
  | cons head tail =>
    have positive : 0 < head := by
      simpa [KlongSpec.BigintOrder.normal, reversed] using normal
    simp [reversed] at topZero
    omega

theorem scalar_return (radix scalar : Nat) (positive : 0 < radix)
    (scalarPositive : 0 < scalar) (scalarFit : scalar < radix)
    (digits : List Nat) (digitsFit : Digits radix digits)
    (digitsNormal : KlongSpec.BigintOrder.normal digits.reverse) :
    Digits radix (KlongSpec.BigintMul.scalarOutput radix scalar digits) ∧
      KlongSpec.BigintOrder.normal
        (KlongSpec.BigintMul.scalarOutput radix scalar digits).reverse ∧
      magnitude radix (KlongSpec.BigintMul.scalarOutput radix scalar digits) =
        scalar * magnitude radix digits := by
  have exact := KlongSpec.BigintMul.scalar_output_exact radix scalar positive scalarFit digits digitsFit
  have normal := KlongSpec.BigintMul.scalar_output_normal radix scalar positive scalarPositive
    scalarFit digits digitsFit
      (order_normal_to_add digits digitsNormal)
  exact ⟨exact.1, add_normal_to_order _ normal, exact.2⟩

theorem owned_unsigned_dispatch (radix : Nat) (positive : 0 < radix)
    (left right : List Nat) (leftFit : Digits radix left) (rightFit : Digits radix right)
    (leftNormal : KlongSpec.BigintOrder.normal left.reverse)
    (rightNormal : KlongSpec.BigintOrder.normal right.reverse)
    (shortEnough : min (KlongSpec.BigintProduct.stripLow left).2.length
      (KlongSpec.BigintProduct.stripLow right).2.length ≤ 32) :
    let output := ownedUnsignedProduct radix left right
    Digits radix output ∧ KlongSpec.BigintOrder.normal output.reverse ∧
      magnitude radix output = magnitude radix left * magnitude radix right := by
  cases left with
  | nil => simp [ownedUnsignedProduct, Digits, KlongSpec.BigintOrder.normal, magnitude]
  | cons leftHead leftTail =>
    cases right with
    | nil => simp [ownedUnsignedProduct, Digits, KlongSpec.BigintOrder.normal, magnitude]
    | cons rightHead rightTail =>
      cases rightTail with
      | nil =>
        have scalarFit := rightFit rightHead (by simp)
        have scalarPositive : 0 < rightHead := by
          simpa [KlongSpec.BigintOrder.normal] using rightNormal
        have result := scalar_return radix rightHead positive scalarPositive scalarFit
          (leftHead :: leftTail) leftFit leftNormal
        simpa [ownedUnsignedProduct, magnitude, Nat.mul_comm] using result
      | cons rightSecond rightRest =>
        cases leftTail with
        | nil =>
          have scalarFit := leftFit leftHead (by simp)
          have scalarPositive : 0 < leftHead := by
            simpa [KlongSpec.BigintOrder.normal] using leftNormal
          have result := scalar_return radix leftHead positive scalarPositive scalarFit
            (rightHead :: rightSecond :: rightRest) rightFit rightNormal
          simpa [ownedUnsignedProduct, magnitude] using result
        | cons leftSecond leftRest =>
          have result := KlongSpec.BigintProduct.product_wrapper_short_exact radix positive
            (leftHead :: leftSecond :: leftRest) (rightHead :: rightSecond :: rightRest)
              leftFit rightFit shortEnough
          simpa [ownedUnsignedProduct] using ⟨result.2.1, result.1, result.2.2⟩

def ownedSignedProduct (radix : Nat) (left right : SignedLimbs) : SignedLimbs :=
  let limbs := ownedUnsignedProduct radix left.limbs right.limbs
  ⟨if magnitude radix limbs = 0 then .zero else signMul left.sign right.sign, limbs⟩

theorem owned_signed_dispatch (radix : Nat) (positive : 0 < radix)
    (left right : SignedLimbs) (leftCanonical : CanonicalSignedLimbs radix left)
    (rightCanonical : CanonicalSignedLimbs radix right)
    (shortEnough : min (KlongSpec.BigintProduct.stripLow left.limbs).2.length
      (KlongSpec.BigintProduct.stripLow right.limbs).2.length ≤ 32) :
    CanonicalSignedLimbs radix (ownedSignedProduct radix left right) ∧
      signedValue radix (ownedSignedProduct radix left right) =
        signedValue radix left * signedValue radix right := by
  have unsigned := owned_unsigned_dispatch radix positive left.limbs right.limbs
    leftCanonical.1 rightCanonical.1 leftCanonical.2.1 rightCanonical.2.1 shortEnough
  let limbs := ownedUnsignedProduct radix left.limbs right.limbs
  have value : magnitude radix limbs = magnitude radix left.limbs * magnitude radix right.limbs :=
    by simpa [limbs] using unsigned.2.2
  constructor
  · refine ⟨by simpa [ownedSignedProduct, limbs] using unsigned.1,
      by simpa [ownedSignedProduct, limbs] using unsigned.2.1, ?_⟩
    by_cases zero : magnitude radix limbs = 0
    · simp [ownedSignedProduct, limbs, zero]
    · have leftNZ : magnitude radix left.limbs ≠ 0 := by
        intro leftZero
        apply zero
        rw [value, leftZero]
        simp
      have rightNZ : magnitude radix right.limbs ≠ 0 := by
        intro rightZero
        apply zero
        rw [value, rightZero]
        simp
      have leftSign : left.sign ≠ .zero := fun h => leftNZ (leftCanonical.2.2.mp h)
      have rightSign : right.sign ≠ .zero := fun h => rightNZ (rightCanonical.2.2.mp h)
      simp [ownedSignedProduct, limbs, zero,
        sign_mul_ne_zero left.sign right.sign leftSign rightSign]
  · rcases left with ⟨leftSign, leftLimbs⟩
    rcases right with ⟨rightSign, rightLimbs⟩
    by_cases zero : magnitude radix leftLimbs * magnitude radix rightLimbs = 0
    · have castZero : Int.ofNat (magnitude radix leftLimbs) *
          Int.ofNat (magnitude radix rightLimbs) = 0 := by
        simpa [Int.ofNat_mul] using congrArg Int.ofNat zero
      cases leftSign <;> cases rightSign <;>
        simp_all [ownedSignedProduct, limbs, signedValue, KlongSpec.BigintAdd.Signed.value,
          signMul, value, Int.ofNat_mul, Int.neg_mul_neg, Int.neg_mul, Int.mul_neg]
    · cases leftSign <;> cases rightSign <;>
        simp_all [ownedSignedProduct, limbs, signedValue, KlongSpec.BigintAdd.Signed.value,
          signMul, value, Int.ofNat_mul, Int.neg_mul_neg, Int.neg_mul, Int.mul_neg,
          Int.neg_neg]

end KlongSpec.BigintSignedProduct
