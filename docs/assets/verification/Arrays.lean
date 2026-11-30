import Init

namespace KlongSpec.Arrays

-- A single axis of atomic pairing. none denotes a shape error.
-- Scalar extension is List.map (f scalar) or List.map (fun x => f x scalar).
def pair (f : α → β → γ) : List α → List β → Option (List γ)
  | [], [] => some []
  | a :: as, b :: bs => (pair f as bs).map (f a b :: ·)
  | _, _ => none

theorem pair_spec (f : α → β → γ) (as : List α) (bs : List β) :
    pair f as bs =
      if as.length = bs.length then some (List.zipWith f as bs) else none := by
  induction as generalizing bs with
  | nil => cases bs <;> simp [pair]
  | cons a as ih =>
    cases bs with
    | nil => simp [pair]
    | cons b bs =>
      by_cases h : as.length = bs.length <;> simp [pair, ih, h]

namespace Mixed

-- The index bounds nesting. Atoms and empty lists can appear at any suitable
-- bound, so an axis can contain children of different actual depths.
inductive Layer (α β : Type) where
  | atom : α → Layer α β
  | list : List β → Layer α β

def Tree (α : Type) : Nat → Type
  | 0 => α
  | depth + 1 => Layer α (Tree α depth)

def Tree.atom {depth : Nat} (value : α) : Tree α depth :=
  match depth with
  | 0 => value
  | _ + 1 => Layer.atom value

def Tree.list (values : List (Tree α depth)) : Tree α (depth + 1) :=
  Layer.list values

inductive Failure (ε : Type) where
  | scalar (path : List Nat) (reason : ε)
  | shape (path : List Nat) (leftLength rightLength : Nat)

def Failure.atChild (index : Nat) : Failure ε → Failure ε
  | .scalar path error => .scalar (index :: path) error
  | .shape path left right => .shape (index :: path) left right

def applyAtom (op : α → β → Except ε γ) (left : α) (right : β) :
    Except (Failure ε) (Tree γ depth) :=
  match op left right with
  | .ok value => .ok (Tree.atom value)
  | .error reason => .error (.scalar [] reason)

def evaluateChildren (step : α → Except (Failure ε) β) :
    Nat → List α → Except (Failure ε) (List β)
  | _, [] => .ok []
  | index, job :: later =>
    match step job with
    | .error error => .error (error.atChild index)
    | .ok result => (evaluateChildren step (index + 1) later).map (result :: ·)

def atomic (op : α → β → Except ε γ) : (depth : Nat) →
    Tree α depth → Tree β depth → Except (Failure ε) (Tree γ depth)
  | 0, left, right => applyAtom op left right
  | _ + 1, Layer.atom left, Layer.atom right => applyAtom op left right
  | d + 1, Layer.list left, Layer.atom right =>
    (evaluateChildren (fun x => atomic op d x (.atom right)) 0 left).map Tree.list
  | d + 1, Layer.atom left, Layer.list right =>
    (evaluateChildren (fun y => atomic op d (.atom left) y) 0 right).map Tree.list
  | d + 1, Layer.list left, Layer.list right =>
    if left.length = right.length then
      (evaluateChildren (fun (x, y) => atomic op d x y) 0 (left.zip right)).map Tree.list
    else .error (.shape [] left.length right.length)

-- An independent relational specification describes successful positions
-- and characterizes an error by a successful prefix and one failed child.
inductive InOrder (rel : α → β → Prop) : List α → List β → Prop where
  | nil : InOrder rel [] []
  | cons : rel x y → InOrder rel xs ys → InOrder rel (x :: xs) (y :: ys)

theorem InOrder.length_eq (paired : InOrder rel xs ys) : xs.length = ys.length := by
  induction paired with
  | nil => rfl
  | cons _ _ ih => simp [ih]

theorem InOrder.indexed (paired : InOrder rel xs ys) (i : Nat) (bound : i < xs.length) :
    ∃ x y, xs[i]? = some x ∧ ys[i]? = some y ∧ rel x y := by
  induction paired generalizing i with
  | nil => simp at bound
  | @cons x y xs ys head _ ih =>
    cases i with
    | zero => exact ⟨x, y, rfl, rfl, head⟩
    | succ i => simpa using ih i (Nat.lt_of_succ_lt_succ bound)

def ChildrenContract (rel : α → Except (Failure ε) β → Prop) (base : Nat) (jobs : List α) :
    Except (Failure ε) (List β) → Prop
  | .ok values => InOrder (fun job value => rel job (.ok value)) jobs values
  | .error failure => ∃ earlier job later values error,
      jobs = earlier ++ job :: later ∧
      InOrder (fun job value => rel job (.ok value)) earlier values ∧
      rel job (.error error) ∧ failure = error.atChild (base + earlier.length)

theorem evaluate_children_satisfies (step : α → Except (Failure ε) β)
    (rel : α → Except (Failure ε) β → Prop) (refines : ∀ job, rel job (step job))
    (base : Nat) (jobs : List α) :
    ChildrenContract rel base jobs (evaluateChildren step base jobs) := by
  induction jobs generalizing base with
  | nil => exact .nil
  | cons job later ih =>
    have here := refines job
    cases h : step job with
    | error error =>
      rw [h] at here
      simp only [evaluateChildren, h, ChildrenContract]
      exact ⟨[], job, later, [], error, rfl, .nil, here, rfl⟩
    | ok value =>
      rw [h] at here
      have tail := ih (base + 1)
      cases rest : evaluateChildren step (base + 1) later with
      | ok values =>
        rw [rest] at tail
        simp only [evaluateChildren, h, rest, Except.map, ChildrenContract]
        exact .cons here tail
      | error failure =>
        rw [rest] at tail
        obtain ⟨earlier, failed, remaining, values, error, split, before, failedAt, index⟩ := tail
        simp only [evaluateChildren, h, rest, Except.map, ChildrenContract]
        exact ⟨job :: earlier, failed, remaining, value :: values, error, by simp [split],
          .cons here before, failedAt, by simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using index⟩

-- The branch contract observes the child's successful list, never a scalar
-- substituted in its place.
def BranchContract (rel : α → Except (Failure ε) (Tree γ depth) → Prop) (jobs : List α) :
    Except (Failure ε) (Tree γ (depth + 1)) → Prop
  | .ok (Layer.atom _) => False
  | .ok (Layer.list values) => ChildrenContract rel 0 jobs (.ok values)
  | .error failure => ChildrenContract rel 0 jobs (.error failure)

theorem branch_of_children {rel : α → Except (Failure ε) (Tree γ depth) → Prop} {jobs : List α}
    {out : Except (Failure ε) (List (Tree γ depth))} (h : ChildrenContract rel 0 jobs out) :
    BranchContract rel jobs (out.map Tree.list) := by
  cases out <;> exact h

def AtomContract (op : α → β → Except ε γ) (left : α) (right : β) :
    Except (Failure ε) (Tree γ depth) → Prop
  | .ok atom => ∃ value, op left right = .ok value ∧ atom = Tree.atom value
  | .error failure => ∃ reason, op left right = .error reason ∧ failure = .scalar [] reason

private theorem apply_atom_satisfies (op : α → β → Except ε γ) (left : α) (right : β) (depth : Nat) :
    AtomContract op left right (applyAtom (depth := depth) op left right) := by
  cases h : op left right with
  | ok value =>
    simp only [applyAtom, h, AtomContract]
    exact ⟨value, rfl, rfl⟩
  | error reason =>
    simp only [applyAtom, h, AtomContract]
    exact ⟨reason, rfl, rfl⟩

def AtomicContract (op : α → β → Except ε γ) : (depth : Nat) →
    Tree α depth → Tree β depth → Except (Failure ε) (Tree γ depth) → Prop
  | 0, left, right, out => AtomContract op left right out
  | _ + 1, Layer.atom left, Layer.atom right, out => AtomContract op left right out
  | d + 1, Layer.list left, Layer.atom right, out =>
    BranchContract (fun x => AtomicContract op d x (.atom right)) left out
  | d + 1, Layer.atom left, Layer.list right, out =>
    BranchContract (fun y => AtomicContract op d (.atom left) y) right out
  | d + 1, Layer.list left, Layer.list right, out =>
    if left.length = right.length then
      ∃ jobs : List (Tree α d × Tree β d), jobs.map Prod.fst = left ∧ jobs.map Prod.snd = right ∧
        BranchContract (fun (x, y) => AtomicContract op d x y) jobs out
    else out = .error (.shape [] left.length right.length)

private theorem aligned_zip (left : List α) (right : List β) (same : left.length = right.length) :
    (left.zip right).map Prod.fst = left ∧ (left.zip right).map Prod.snd = right := by
  induction left generalizing right with
  | nil => cases right <;> simp_all
  | cons x left ih =>
    cases right with
    | nil => simp at same
    | cons y right =>
      obtain ⟨l, r⟩ := ih right (by simpa using same)
      simp [l, r]

theorem atomic_satisfies (op : α → β → Except ε γ) (depth : Nat)
    (left : Tree α depth) (right : Tree β depth) :
    AtomicContract op depth left right (atomic op depth left right) := by
  induction depth with
  | zero => exact apply_atom_satisfies op left right 0
  | succ d ih =>
    cases left with
    | atom x =>
      cases right with
      | atom y => exact apply_atom_satisfies op x y (d + 1)
      | list ys =>
        exact branch_of_children (evaluate_children_satisfies _ _ (fun y => ih (.atom x) y) 0 ys)
    | list xs =>
      cases right with
      | atom y =>
        exact branch_of_children (evaluate_children_satisfies _ _ (fun x => ih x (.atom y)) 0 xs)
      | list ys =>
        by_cases equal : xs.length = ys.length
        · simp only [atomic, AtomicContract, if_pos equal]
          have aligned := aligned_zip xs ys equal
          exact ⟨xs.zip ys, aligned.1, aligned.2,
            branch_of_children (evaluate_children_satisfies _ _ (fun (p : Tree α d × Tree β d) => ih p.1 p.2) 0 _)⟩
        · simp [atomic, AtomicContract, equal]

private def subtract (x y : Int) : Except Unit Int := .ok (x - y)

private def ragged : Tree Int 2 :=
  Tree.list [Tree.atom 3, Tree.list ([7, 9] : List Int), Tree.list []]

theorem scalar_sides_on_ragged_tree :
    atomic subtract 2 (Tree.atom 10) ragged =
        .ok (Tree.list [Tree.atom 7, Tree.list ([3, 1] : List Int), Tree.list []]) ∧
    atomic subtract 2 ragged (Tree.atom 10) =
        .ok (Tree.list [Tree.atom (-7), Tree.list ([-3, -1] : List Int), Tree.list []]) :=
  ⟨rfl, rfl⟩

theorem swapped_scalar_operands_rejected :
    atomic subtract 2 (Tree.atom 10) ragged ≠ atomic subtract 2 ragged (Tree.atom 10) := by
  rw [scalar_sides_on_ragged_tree.1, scalar_sides_on_ragged_tree.2]
  intro equality
  have trees := Except.ok.inj equality
  have children := Layer.list.inj trees
  have first := (List.cons.inj children).1
  have operands := Layer.atom.inj first
  omega

private def failOn (x y : Nat) : Except Nat Nat :=
  if x = 2 ∨ x = 3 then .error x else .ok (x + y)

private def twoFailures : Tree Nat 2 :=
  Tree.list [Tree.atom 1, Tree.list ([1, 2] : List Nat), Tree.atom 3]

theorem first_scalar_failure_on_ragged_tree :
    atomic failOn 2 twoFailures (Tree.atom 0) = .error (.scalar [1, 1] 2) := rfl

theorem later_scalar_failure_rejected :
    atomic failOn 2 twoFailures (Tree.atom 0) ≠ .error (.scalar [2] 3) := by
  rw [first_scalar_failure_on_ragged_tree]
  simp

theorem shape_failure_precedes_child_failure :
    atomic failOn 1 (Tree.list ([2, 1] : List Nat)) (Tree.list ([0] : List Nat)) = .error (.shape [] 2 1) := rfl

end Mixed

-- A grouped key owns precisely its original zero-based row positions.
def positions [DecidableEq α] (k : α) : List α → List Nat
  | [] => []
  | a :: rest =>
    let later := (positions k rest).map Nat.succ
    if a = k then 0 :: later else later

theorem membership [DecidableEq α] (k : α) (xs : List α) (i : Nat) :
    i ∈ positions k xs ↔ xs[i]? = some k := by
  induction xs generalizing i with
  | nil => simp [positions]
  | cons a xs ih =>
    cases i with
    | zero =>
      by_cases h : a = k <;> simp [positions, h]
    | succ i =>
      by_cases h : a = k <;> simp [positions, h, ih]

-- Input positions give a partition. Every in-bounds row belongs to its own
-- key, two distinct keys cannot share a position, and each group's order is stable.
theorem own_position [DecidableEq α] (xs : List α) (i : Nat) (h : i < xs.length) :
    i ∈ positions xs[i] xs := by
  rw [membership, List.getElem?_eq_getElem h]

theorem disjoint_positions [DecidableEq α] {k l : α} {xs : List α} {i : Nat}
    (hk : i ∈ positions k xs) (hl : i ∈ positions l xs) : k = l := by
  have a := (membership k xs i).mp hk
  have b := (membership l xs i).mp hl
  exact Option.some.inj (a.symm.trans b)

theorem positions_in_order [DecidableEq α] (k : α) (xs : List α) :
    (positions k xs).Pairwise (· < ·) := by
  induction xs with
  | nil => simp [positions]
  | cons a xs ih =>
    have sorted : ((positions k xs).map Nat.succ).Pairwise (· < ·) := by
      simpa [List.pairwise_map] using ih
    by_cases same : a = k
    · simp [positions, same, List.pairwise_cons, sorted]
    · simpa [positions, same] using sorted

theorem positions_append [DecidableEq α] (key : α) (before after : List α) :
    positions key (before ++ after) =
      positions key before ++ (positions key after).map (before.length + ·) := by
  induction before with
  | nil => simp [positions]
  | cons head tail ih =>
    by_cases same : head = key <;>
      simp [positions, ih, same, List.map_append, List.map_map, Function.comp_def,
        Nat.succ_eq_add_one, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

theorem positions_append_one [DecidableEq α] (key row : α) (before : List α) :
    positions key (before ++ [row]) =
      if row = key then positions key before ++ [before.length] else positions key before := by
  rw [positions_append]
  by_cases same : row = key <;> simp [positions, same]

theorem positions_run [DecidableEq α] (key row : α) (count : Nat) :
    positions key (List.replicate count row) =
      if row = key then List.range count else [] := by
  induction count with
  | zero => simp [positions]
  | succ count ih =>
    by_cases same : row = key
    · subst row
      simpa [positions, List.replicate_succ, ih] using
        (List.range_succ_eq_map (n := count)).symm
    · simp [positions, List.replicate_succ, same, ih]

theorem group_count_append_run [DecidableEq α] (key row : α) (before : List α) (count : Nat) :
    (positions key (before ++ List.replicate count row)).length =
      (positions key before).length + (if row = key then count else 0) := by
  by_cases same : row = key <;> simp [positions_append, positions_run, same]

theorem unseen_iff_zero_count [DecidableEq α] (key : α) (before : List α) :
    (positions key before).length = 0 ↔ key ∉ before := by
  induction before with
  | nil => simp [positions]
  | cons row before ih =>
    by_cases same : row = key
    · simp [positions, same]
    · simp [positions, same, ih, Ne.symm same]

def recordFirst [DecidableEq α] (seen : List α) (key : α) : List α :=
  if key ∈ seen then seen else seen ++ [key]

theorem record_first_membership [DecidableEq α] (seen : List α) (key value : α) :
    value ∈ recordFirst seen key ↔ value ∈ seen ∨ value = key := by
  by_cases present : key ∈ seen
  · simp [recordFirst, present, or_iff_left_iff_imp]
    intro equal
    simpa [equal] using present
  · simp [recordFirst, present]

theorem record_first_keeps_distinct_keys [DecidableEq α] (seen : List α) (key : α)
    (unique : seen.Nodup) : (recordFirst seen key).Nodup := by
  by_cases present : key ∈ seen
  · simp [recordFirst, present, unique]
  · simp only [recordFirst, present, if_false, List.Nodup, List.pairwise_append]
    refine ⟨unique, by simp, ?_⟩
    intro earlier existsEarlier candidate isKey equal
    simp only [List.mem_singleton] at isKey
    subst candidate
    subst earlier
    exact present existsEarlier

theorem record_same_run_once [DecidableEq α] (seen : List α) (key : α) (n : Nat) :
    (List.replicate (n + 1) key).foldl recordFirst seen = recordFirst seen key := by
  induction n generalizing seen with
  | zero => simp
  | succ n ih =>
    have present : key ∈ recordFirst seen key := (record_first_membership seen key key).mpr (Or.inr rfl)
    rw [List.replicate_succ, List.foldl_cons]
    rw [ih]
    change (if key ∈ recordFirst seen key then recordFirst seen key else recordFirst seen key ++ [key]) =
      recordFirst seen key
    rw [if_pos present]

theorem order_and_count_agree [DecidableEq α] (before : List α) (key : α) :
    (positions key before).length = 0 ↔ key ∉ before.foldl recordFirst [] := by
  have member (keys seen : List α) : key ∈ keys.foldl recordFirst seen ↔ key ∈ seen ∨ key ∈ keys := by
    induction keys generalizing seen with
    | nil => simp
    | cons row keys ih =>
      rw [List.foldl_cons, ih, record_first_membership]
      simp [or_assoc]
  rw [unseen_iff_zero_count]
  simp [member]

theorem scan_preserves_first_seen_prefix [DecidableEq α] (keys seen : List α) :
    ∃ newer, keys.foldl recordFirst seen = seen ++ newer := by
  induction keys generalizing seen with
  | nil => exact ⟨[], by simp⟩
  | cons row keys ih =>
    rw [List.foldl_cons]
    obtain ⟨newer, step⟩ := ih (recordFirst seen row)
    by_cases present : row ∈ seen
    · exact ⟨newer, by simpa [recordFirst, present] using step⟩
    · exact ⟨row :: newer, by simpa [recordFirst, present, List.append_assoc] using step⟩

theorem scan_preserves_distinct_keys [DecidableEq α] (keys seen : List α) (unique : seen.Nodup) :
    (keys.foldl recordFirst seen).Nodup := by
  induction keys generalizing seen with
  | nil => simpa using unique
  | cons row keys ih =>
    exact ih (recordFirst seen row) (record_first_keeps_distinct_keys seen row unique)

def expandedRuns (runs : List (α × Nat)) : List α :=
  runs.flatMap (fun run => List.replicate run.2 run.1)

theorem run_count_matches_partition [DecidableEq α] (key : α) (runs : List (α × Nat)) (carry : Nat) :
    runs.foldl (fun count run => count + if run.1 = key then run.2 else 0) carry =
      carry + (positions key (expandedRuns runs)).length := by
  induction runs generalizing carry with
  | nil => simp [expandedRuns, positions]
  | cons run runs ih =>
    rcases run with ⟨row, len⟩
    simp only [List.foldl_cons, expandedRuns, List.flatMap_cons] at ih ⊢
    rw [ih]
    by_cases same : row = key <;>
      simp [positions_append, positions_run, same, Nat.add_assoc]

theorem run_order_matches_first_seen_scan [DecidableEq α] (runs : List (α × Nat)) (seen : List α) :
    runs.foldl (fun order run => if run.2 = 0 then order else recordFirst order run.1) seen =
      (expandedRuns runs).foldl recordFirst seen := by
  induction runs generalizing seen with
  | nil => rfl
  | cons run runs ih =>
    rcases run with ⟨row, len⟩
    simp only [List.foldl_cons, expandedRuns, List.flatMap_cons, List.foldl_append] at ih ⊢
    rw [ih]
    cases len <;> simp [record_same_run_once]

-- Each rectangular group owns a separate half-open interval. The next
-- write can fill its remaining slot and advance to the same interval's end.
theorem rectangular_write_in_bounds (group width filled groups : Nat)
    (validGroup : group < groups) (freeSlot : filled < width) :
    group * width + filled < groups * width ∧
      group * width + filled + 1 ≤ (group + 1) * width := by
  have endBound : (group + 1) * width ≤ groups * width :=
    Nat.mul_le_mul_right width (Nat.succ_le_of_lt validGroup)
  have nextBound : group * width + filled + 1 ≤ (group + 1) * width := by
    rw [Nat.add_mul]
    omega
  omega

theorem rectangular_group_intervals_disjoint (left right width a b : Nat)
    (before : left < right) (aValid : a < width) :
    left * width + a < right * width + b := by
  have endBound : (left + 1) * width ≤ right * width :=
    Nat.mul_le_mul_right width (Nat.succ_le_of_lt before)
  have aBound : left * width + a < (left + 1) * width := by
    rw [Nat.add_mul]
    omega
  omega

-- An index compares actual keys within each run of equal sorted fingerprints.
-- Fingerprints need not be injective, even across every key in the table.
namespace IndexedKeys

def uniqueWithinRuns (hash : α → Nat) : List α → Prop
  | [] => True
  | x :: xs => x ∉ xs.takeWhile (fun y => hash y == hash x) ∧ uniqueWithinRuns hash xs

theorem equal_key_in_run (hash : α → Nat) (x : α) (xs : List α)
    (sorted : (x :: xs).Pairwise (fun a b => hash a ≤ hash b)) :
    x ∈ xs.takeWhile (fun y => hash y == hash x) ↔ x ∈ xs := by
  induction xs with
  | nil => simp
  | cons y ys ih =>
    obtain ⟨first, rest⟩ := List.pairwise_cons.mp sorted
    obtain ⟨afterY, tailOrder⟩ := List.pairwise_cons.mp rest
    by_cases same : hash y = hash x
    · have smaller : (x :: ys).Pairwise (fun a b => hash a ≤ hash b) :=
        List.pairwise_cons.mpr ⟨fun z hz => first z (List.mem_cons_of_mem y hz), tailOrder⟩
      simp [same, ih smaller]
    · have xy : x ≠ y := fun h => same (congrArg hash h.symm)
      have absent : x ∉ ys := by
        intro member
        exact same (Nat.le_antisymm (afterY x member) (first y List.mem_cons_self))
      simp [same, xy, absent]

theorem sorted_run_check_iff_nodup (hash : α → Nat) (xs : List α)
    (sorted : xs.Pairwise (fun a b => hash a ≤ hash b)) :
    uniqueWithinRuns hash xs ↔ xs.Nodup := by
  induction xs with
  | nil => simp [uniqueWithinRuns]
  | cons x xs ih =>
    rw [uniqueWithinRuns, List.nodup_cons, equal_key_in_run hash x xs sorted,
      ih (List.pairwise_cons.mp sorted).2]

theorem index_check_after_sort (hash : α → Nat) (source sorted : List α)
    (perm : sorted.Perm source) (order : sorted.Pairwise (fun a b => hash a ≤ hash b)) :
    uniqueWithinRuns hash sorted ↔ source.Nodup :=
  (sorted_run_check_iff_nodup hash sorted order).trans perm.nodup_iff

end IndexedKeys

end KlongSpec.Arrays
