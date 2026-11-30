import BigintAdd

namespace KlongSpec.BigintSplitProduct

open KlongSpec.BigintAdd (magnitude Digits magnitude_append)

/- Numeric boundary of a recursive `mac3(acc, left, right)` call. The storage
premise is kept explicit: the caller must supply enough limbs for the shifted
product and the callee must not overflow that slice. -/
def Accumulates (radix shift : Nat) (acc left right output : List Nat) : Prop :=
  magnitude radix output = magnitude radix acc +
    radix ^ shift * (magnitude radix left * magnitude radix right)

def HasRoom (shift : Nat) (acc left right : List Nat) : Prop :=
  shift + left.length + right.length ≤ acc.length

def FitsDestination (radix : Nat) (destination left right : List Nat) : Prop :=
  magnitude radix destination + magnitude radix left * magnitude radix right <
    radix ^ destination.length

/- A concrete recursive suffix call mutates only the slice passed to it. -/
def SuffixCall (radix : Nat) (_lowPrefix before left right after : List Nat) : Prop :=
  magnitude radix after = magnitude radix before + magnitude radix left * magnitude radix right

theorem split_magnitude (radix split : Nat) (long : List Nat) :
    magnitude radix long = magnitude radix (long.take split) +
      radix ^ split * magnitude radix (long.drop split) := by
  have shape := List.take_append_drop split long
  calc
    magnitude radix long = magnitude radix (long.take split ++ long.drop split) :=
      congrArg (magnitude radix) shape.symm
    _ = magnitude radix (long.take split) +
        radix ^ (long.take split).length * magnitude radix (long.drop split) :=
      magnitude_append radix _ _
    _ = magnitude radix (long.take split) +
        radix ^ split * magnitude radix (long.drop split) := by
      rw [List.length_take]
      by_cases within : split ≤ long.length
      · rw [Nat.min_eq_left within]
      · have all : long.drop split = [] :=
          List.drop_eq_nil_iff.mpr (Nat.le_of_not_ge within)
        simp [all, magnitude]

/- This is exactly the Half-Karatsuba branch's two statements:
`mac3(acc, x, low2)` and `mac3(&mut acc[m2..], x, high2)`. The second child
contract is expressed on the whole accumulator with its `m2` offset. -/
theorem half_karatsuba_accumulator (radix : Nat) (acc x y afterLow output : List Nat)
    (first : Accumulates radix 0 acc x (y.take (y.length / 2)) afterLow)
    (second : Accumulates radix (y.length / 2) afterLow x
      (y.drop (y.length / 2)) output) :
    magnitude radix output = magnitude radix acc +
      magnitude radix x * magnitude radix y := by
  unfold Accumulates at first second
  rw [second, first, split_magnitude radix (y.length / 2) y]
  simp only [Nat.pow_zero, Nat.one_mul]
  have commuteLow : magnitude radix x * magnitude radix (List.take (y.length / 2) y) =
      magnitude radix (List.take (y.length / 2) y) * magnitude radix x := Nat.mul_comm _ _
  simp only [Nat.mul_add, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  omega

theorem lift_suffix_call (radix : Nat) (lowPrefix before left right after : List Nat)
    (call : SuffixCall radix lowPrefix before left right after) :
    magnitude radix (lowPrefix ++ after) = magnitude radix (lowPrefix ++ before) +
      radix ^ lowPrefix.length * (magnitude radix left * magnitude radix right) := by
  unfold SuffixCall at call
  rw [magnitude_append, magnitude_append, call, Nat.mul_add]
  omega

/- Concrete source order: the first child mutates all of `acc`; the second is
passed `&mut acc[m2..]`, leaving exactly the first m2 limbs unchanged. -/
theorem concrete_two_call_order (radix : Nat)
    (acc x y afterLow lowPrefix beforeHigh afterHigh : List Nat)
    (midpoint : lowPrefix.length = y.length / 2)
    (afterSplit : afterLow = lowPrefix ++ beforeHigh)
    (first : magnitude radix afterLow = magnitude radix acc +
      magnitude radix x * magnitude radix (y.take (y.length / 2)))
    (second : SuffixCall radix lowPrefix beforeHigh x (y.drop (y.length / 2)) afterHigh) :
    magnitude radix (lowPrefix ++ afterHigh) = magnitude radix acc +
      magnitude radix x * magnitude radix y := by
  have lifted := lift_suffix_call radix lowPrefix beforeHigh x
    (y.drop (y.length / 2)) afterHigh second
  rw [← afterSplit, midpoint, first] at lifted
  rw [split_magnitude radix (y.length / 2) y]
  simp only [Nat.mul_add, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] at lifted ⊢
  omega

theorem half_room_from_parent (x y acc : List Nat)
    (parentRoom : x.length + y.length ≤ acc.length) :
    HasRoom 0 acc x (y.take (y.length / 2)) ∧
      HasRoom (y.length / 2) acc x (y.drop (y.length / 2)) := by
  unfold HasRoom
  constructor
  · rw [List.length_take]
    omega
  · rw [List.length_drop]
    omega

theorem mul3_half_slice_capacity (xLen yLen : Nat) :
    let accLen := xLen + yLen + 1
    let midpoint := yLen / 2
    xLen + midpoint ≤ accLen ∧
      xLen + (yLen - midpoint) ≤ accLen - midpoint := by
  dsimp only
  have midpointBound : yLen / 2 ≤ yLen := Nat.div_le_self _ _
  omega

/- These are precisely the no-final-carry obligations of the two recursive
calls. Capacity is derived above; arithmetic fit remains explicit because an
arbitrary pre-populated accumulator need not have room for another product. -/
theorem concrete_half_refinement (radix : Nat)
    (acc x y afterLow lowPrefix beforeHigh afterHigh : List Nat)
    (midpoint : lowPrefix.length = y.length / 2)
    (afterSplit : afterLow = lowPrefix ++ beforeHigh)
    (firstRoom : x.length + (y.take (y.length/2)).length ≤ acc.length)
    (secondRoom : x.length + (y.drop (y.length/2)).length ≤ beforeHigh.length)
    (firstFits : FitsDestination radix acc x (y.take (y.length/2)))
    (secondFits : FitsDestination radix beforeHigh x (y.drop (y.length/2)))
    (first : magnitude radix afterLow = magnitude radix acc +
      magnitude radix x * magnitude radix (y.take (y.length/2)))
    (second : SuffixCall radix lowPrefix beforeHigh x (y.drop (y.length/2)) afterHigh) :
    magnitude radix (lowPrefix ++ afterHigh) = magnitude radix acc +
      magnitude radix x * magnitude radix y ∧
      x.length + (y.take (y.length/2)).length ≤ acc.length ∧
      x.length + (y.drop (y.length/2)).length ≤ beforeHigh.length ∧
      FitsDestination radix acc x (y.take (y.length/2)) ∧
      FitsDestination radix beforeHigh x (y.drop (y.length/2)) := by
  exact ⟨concrete_two_call_order radix acc x y afterLow lowPrefix beforeHigh afterHigh
    midpoint afterSplit first second, firstRoom, secondRoom, firstFits, secondFits⟩

def sizeMeasure (left right : List Nat) : Nat := left.length + right.length

/- `mac3` reaches this branch after choosing x as the shorter operand. The
guards here are the exact branch facts: x has more than 32 limbs and y has at
least twice as many limbs. -/
theorem half_children_decrease (x y : List Nat)
    (nonemptyShort : 32 < x.length) (disparity : x.length * 2 ≤ y.length) :
    sizeMeasure x (y.take (y.length / 2)) < sizeMeasure x y ∧
      sizeMeasure x (y.drop (y.length / 2)) < sizeMeasure x y := by
  unfold sizeMeasure
  have yLarge : 2 ≤ y.length := by omega
  constructor
  · rw [List.length_take, Nat.min_eq_left (Nat.div_le_self _ _)]
    have halfSmall : y.length / 2 < y.length := Nat.div_lt_self (by omega) (by decide)
    omega
  · rw [List.length_drop]
    have halfPositive : 0 < y.length / 2 := Nat.div_pos yLarge (by decide)
    omega

theorem half_branch_refinement (radix : Nat) (acc x y afterLow output : List Nat)
    (_shorter : x.length ≤ y.length) (large : 32 < x.length)
    (disparity : x.length * 2 ≤ y.length)
    (parentRoom : x.length + y.length ≤ acc.length)
    (first : Accumulates radix 0 acc x (y.take (y.length / 2)) afterLow)
    (second : Accumulates radix (y.length / 2) afterLow x
      (y.drop (y.length / 2)) output) :
    magnitude radix output = magnitude radix acc + magnitude radix x * magnitude radix y ∧
      HasRoom 0 acc x (y.take (y.length / 2)) ∧
      HasRoom (y.length / 2) acc x (y.drop (y.length / 2)) ∧
      sizeMeasure x (y.take (y.length / 2)) < sizeMeasure x y ∧
      sizeMeasure x (y.drop (y.length / 2)) < sizeMeasure x y := by
  have room := half_room_from_parent x y acc parentRoom
  have decreases := half_children_decrease x y large disparity
  exact ⟨half_karatsuba_accumulator radix acc x y afterLow output first second,
    room.1, room.2, decreases.1, decreases.2⟩

end KlongSpec.BigintSplitProduct
