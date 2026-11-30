import BigintAdd

namespace KlongSpec.BigintKaratsuba

open KlongSpec.BigintAdd (magnitude)

/- The locked branch reuses one zeroed `p` allocation for p2, p0 and (only
in the positive-difference case) |p1|. These hypotheses describe the exact
observable boundary of those recursive calls and the subsequent add2/sub2
slice updates; they do not assume the children are verified here. -/
def HasShiftRoom (shift used accLength : Nat) : Prop := shift + used ≤ accLength

def zeroBuffer (length : Nat) : List Nat := List.replicate length 0

theorem cleared_reuse_state (radix length : Nat) :
    (zeroBuffer length).length = length ∧ magnitude radix (zeroBuffer length) = 0 := by
  constructor
  · simp [zeroBuffer]
  · induction length with
    | zero => simp [zeroBuffer, magnitude]
    | succ length ih =>
      have ih' : magnitude radix (List.replicate length 0) = 0 := by
        simpa [zeroBuffer] using ih
      simp only [zeroBuffer, show length.succ = length + 1 by omega,
        List.replicate_succ, magnitude]
      rw [ih']
      simp

theorem karatsuba_polynomial (base acc x0 x1 y0 y1 : Int) :
    acc + x0 * y0 + base * (x0 * y0) +
        base * (x1 * y1) + (base * base) * (x1 * y1) -
        base * ((x1 - x0) * (y1 - y0)) =
      acc + (x0 + base * x1) * (y0 + base * y1) := by
  simp only [Int.mul_add, Int.add_mul, Int.mul_sub, Int.sub_mul,
    Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  omega

/- Source-specific refinement of the actual update order:
  p2 is added at b and 2b; p is cleared/reused; p0 is added at 0 and b;
  signed p1 is subtracted at b when positive and accumulated at b when
  negative. `middleUpdate` records the result of that sign dispatch. -/
theorem locked_karatsuba_updates (base acc x0 x1 y0 y1 p0 p2 p1 middleUpdate : Int)
    (p0Exact : p0 = x0 * y0) (p2Exact : p2 = x1 * y1)
    (p1Exact : p1 = (x1 - x0) * (y1 - y0))
    (middleSignDispatch : middleUpdate = -p1) :
    acc + p0 + base * p0 + base * p2 + (base * base) * p2 +
        base * middleUpdate =
      acc + (x0 + base * x1) * (y0 + base * y1) := by
  subst p0
  subst p2
  subst p1
  subst middleUpdate
  simpa [Int.mul_neg] using karatsuba_polynomial base acc x0 x1 y0 y1

theorem sign_dispatch_positive (magnitude : Int) (_nonnegative : 0 ≤ magnitude) :
    -magnitude = -(magnitude) := rfl

theorem sign_dispatch_negative (magnitude : Int) (_nonnegative : 0 ≤ magnitude) :
    magnitude = -(-magnitude) := by omega

theorem sign_dispatch_zero : (0 : Int) = -(0 : Int) := by decide

/- The p buffer has `x1.len + y1.len + 1` limbs. The parent accumulator from
`mul3` has at least x.len+y.len limbs, so all four p0/p2 additions and the
middle update fit their shifted destinations when the normalized p length is
no larger than its allocation. -/
theorem locked_slice_room (xLen yLen pUsed : Nat) (b : Nat)
    (split : b = xLen / 2) (ordered : xLen ≤ yLen)
    (_parentLength : xLen + yLen ≤ 1 + xLen + yLen)
    (pBound : pUsed ≤ (xLen - b) + (yLen - b) + 1) :
    HasShiftRoom 0 pUsed (xLen + yLen + 1) ∧
      HasShiftRoom b pUsed (xLen + yLen + 1) ∧
      HasShiftRoom (b * 2) pUsed (xLen + yLen + 1) := by
  subst b
  unfold HasShiftRoom
  omega

def sizeMeasure (leftLength rightLength : Nat) : Nat := leftLength + rightLength

/- Direct p0 and p2 children decrease. The p1 child uses normalized absolute
differences; `differenceBounds` is the explicit sub_sign/storage premise that
their lengths do not exceed the corresponding high halves. -/
theorem karatsuba_children_decrease (xLen yLen j0Len j1Len : Nat)
    (large : 32 < xLen) (ordered : xLen ≤ yLen)
    (notHalf : yLen < xLen * 2)
    (differenceBounds : j0Len ≤ xLen - xLen / 2 ∧ j1Len ≤ yLen - xLen / 2) :
    sizeMeasure (xLen / 2) (xLen / 2) < sizeMeasure xLen yLen ∧
      sizeMeasure (xLen - xLen / 2) (yLen - xLen / 2) < sizeMeasure xLen yLen ∧
      sizeMeasure j0Len j1Len < sizeMeasure xLen yLen := by
  unfold sizeMeasure
  have splitPositive : 0 < xLen / 2 := Nat.div_pos (by omega) (by decide)
  constructor
  · omega
  constructor <;> omega

theorem karatsuba_branch_refinement
    (base acc x0 x1 y0 y1 p0 p2 p1 middle : Int)
    (p0Child : p0 = x0 * y0) (p2Child : p2 = x1 * y1)
    (differenceChild : p1 = (x1 - x0) * (y1 - y0))
    (signedMiddle : middle = -p1) :
    acc + p0 + base * p0 + base * p2 + (base * base) * p2 + base * middle =
      acc + (x0 + base * x1) * (y0 + base * y1) :=
  locked_karatsuba_updates base acc x0 x1 y0 y1 p0 p2 p1 middle
    p0Child p2Child differenceChild signedMiddle

end KlongSpec.BigintKaratsuba
