import Init

namespace KlongSpec.Reduction

-- Tree shape fixes the order of all combinations, including rounding points.
inductive Tree (α : Type) where
  | leaf (x : α)
  | node (left right : Tree α)

def eval (combine : α → α → α) : Tree α → α
  | .leaf x => x
  | .node l r => combine (eval combine l) (eval combine r)

-- Collapse each worker's assigned subtree to a single result. The caller
-- then evaluates the remaining tree; the cut may differ at every node.
def partition (combine : α → α → α) (localWork : Tree α → Bool) :
    Tree α → Tree α
  | .leaf x => .leaf x
  | .node l r =>
    if localWork (.node l r) then .leaf (eval combine (.node l r))
    else .node (partition combine localWork l) (partition combine localWork r)

theorem same_result (combine : α → α → α) (localWork : Tree α → Bool) (tree : Tree α) :
    eval combine (partition combine localWork tree) = eval combine tree := by
  induction tree with
  | leaf => rfl
  | node l r hl hr =>
    by_cases h : localWork (.node l r) = true <;> simp [partition, eval, h, hl, hr]

-- Reassociation is an additional premise, even for trees over the same leaves.
theorem reassociation_changes_subtraction : eval Int.sub (.node (.node (.leaf 5) (.leaf 3)) (.leaf 2)) ≠
          eval Int.sub (.node (.leaf 5) (.node (.leaf 3) (.leaf 2))) := by decide

-- Rust splits intervals above 128 at a multiple of eight below their midpoint.
-- Dot addresses its tail from zero; the materialized sum addresses it from one.
def reduceRange (combine : α → α → α) (leaf : Nat → Nat → α) (start len : Nat) : α :=
  if len > 128 then
    let left := len / 2 / 8 * 8
    combine (reduceRange combine leaf start left)
      (reduceRange combine leaf (start + left) (len - left))
  else leaf start len
termination_by len
decreasing_by all_goals omega

theorem shifted_ranges (combine : α → α → α) (leaf : Nat → Nat → α)
    (shift start len : Nat) :
    reduceRange combine (fun pos n => leaf (shift + pos) n) start len =
      reduceRange combine leaf (shift + start) len := by
  induction len using Nat.strongRecOn generalizing start with
  | ind len ih =>
    rw [reduceRange, reduceRange]
    split
    · simp only [Nat.add_assoc]
      rw [ih (len / 2 / 8 * 8) (by omega), ih (len - len / 2 / 8 * 8) (by omega)]
    · rfl

-- Rayon may evaluate either worker first. Its join returns their results
-- in argument order, and the scheduler combines that ordered pair.
def desktopPartial (combine : α → α → α) (leaf : Nat → Nat → α)
    (start len tasks : Nat) : α :=
  if tasks ≤ 1 then reduceRange combine leaf start len
  else if len > 128 then
    let left := len / 2 / 8 * 8
    let leftWorkers := tasks / 2
    combine (desktopPartial combine leaf start left leftWorkers)
      (desktopPartial combine leaf (start + left) (len - left) (tasks - leftWorkers))
  else reduceRange combine leaf start len
termination_by len
decreasing_by all_goals omega

theorem worker_split_preserves_budget (tasks : Nat) (parallel : 1 < tasks) :
    let left := tasks / 2
    let right := tasks - left
    0 < left ∧ left < tasks ∧ 0 < right ∧ right < tasks ∧ left + right = tasks := by
  dsimp
  omega

theorem desktop_partial_matches_serial (combine : α → α → α) (leaf : Nat → Nat → α)
    (start len tasks : Nat) :
    desktopPartial combine leaf start len tasks = reduceRange combine leaf start len := by
  induction len using Nat.strongRecOn generalizing start tasks with
  | ind len ih =>
    rw [desktopPartial]
    split
    · rfl
    · split
      next grows =>
        dsimp
        rw [ih (len / 2 / 8 * 8) (by omega), ih (len - len / 2 / 8 * 8) (by omega)]
        conv => rhs; rw [reduceRange]
        simp only [if_pos grows]
      · rfl

theorem swapped_worker_results_change_reduction :
    desktopPartial Int.sub (fun start _ => (start : Int)) 0 129 3 ≠
      Int.sub (reduceRange Int.sub (fun start _ => (start : Int)) 64 65)
        (reduceRange Int.sub (fun start _ => (start : Int)) 0 64) := by
  rw [desktop_partial_matches_serial]
  simp [reduceRange]
  decide

-- The native update takes an entire block and combines corresponding lanes.
def accumulateBlock (add : α → α → α) (lanes block : Fin 8 → α) (lane : Fin 8) : α :=
  add (lanes lane) (block lane)

-- A whole-array fold implements eight independent and ordered scalar folds.
theorem block_updates_preserve_lane_history (add : α → α → α) (first : Fin 8 → α)
    (remaining : List (Fin 8 → α)) (lane : Fin 8) :
    (remaining.foldl (accumulateBlock add) first) lane =
      remaining.foldl (fun acc block => add acc (block lane)) (first lane) := by
  induction remaining generalizing first with
  | nil => rfl
  | cons block remaining ih =>
    simpa only [List.foldl_cons, accumulateBlock] using ih (accumulateBlock add first block)

-- Chunking a leaf into its full blocks makes the native recurrence agree
-- with the per-lane reads in `sumLeaf` at every block count.
theorem indexed_blocks_refine_lane_schedule (add : α → α → α) (read : Nat → α)
    (start blocks : Nat) (lane : Fin 8) :
    ((List.range (blocks - 1)).foldl
      (fun lanes j => accumulateBlock add lanes (fun i => read (start + 8 * (j + 1) + i)))
      (fun i => read (start + i))) lane =
    (List.range (blocks - 1)).foldl
      (fun acc j => add acc (read (start + 8 * (j + 1) + lane))) (read (start + lane)) := by
  simpa only [List.foldl_map] using
    block_updates_preserve_lane_history add (fun i => read (start + i))
      ((List.range (blocks - 1)).map (fun j i => read (start + 8 * (j + 1) + i))) lane

-- Each full block contributes its ith item to lane i, in block order.
-- The first block initializes the lanes. Only a leaf without a full block
-- starts with the seed (negative zero in the Rust floating reduction).
def sumLeaf (add : α → α → α) (seed : α) (read : Nat → α) (start len : Nat) : α :=
  let blocks := len / 8
  let blockSum := if blocks = 0 then seed else
    let lane := fun i => (List.range (blocks - 1)).foldl
      (fun acc j => add acc (read (start + 8 * (j + 1) + i))) (read (start + i))
    add (add (add (lane 0) (lane 1)) (add (lane 2) (lane 3)))
      (add (add (lane 4) (lane 5)) (add (lane 6) (lane 7)))
  (List.range (len % 8)).foldl
    (fun acc i => add acc (read (start + 8 * blocks + i))) blockSum

theorem shifted_leaf (add : α → α → α) (seed : α) (read : Nat → α)
    (shift start len : Nat) :
    sumLeaf add seed (fun i => read (shift + i)) start len =
      sumLeaf add seed read (shift + start) len := by
  simp [sumLeaf, Nat.add_assoc]

-- Multiply supplies the rounded product. Reads outside the list are totalized
-- with seed for the model. The reduction indexes only the requested interval.
def storedSum (add : α → α → α) (seed : α) (products : List α) : α :=
  let read := fun i => products[i]?.getD seed
  if products.length = 1 then read 0
  else add (read 0) (reduceRange add (sumLeaf add seed read) 1 (products.length - 1))

def productAt (mul : α → α → α) (seed : α) (xs ys : List α) (i : Nat) : α :=
  ((xs[i]?).bind fun x => ys[i]?.map (mul x)).getD seed

def fusedDot (add mul : α → α → α) (seed : α) (xs ys : List α) : α :=
  let read := productAt mul seed xs ys
  if xs.length = 1 then read 0
  else add (read 0) (reduceRange add (sumLeaf add seed (fun i => read (1 + i))) 0 (xs.length - 1))

-- Only nonempty lists are part of the runtime dot contract.
theorem materialized_products_and_fused_dot_agree (add mul : α → α → α) (seed : α)
    (xs ys : List α) (_nonempty : 0 < xs.length) (sameLength : xs.length = ys.length) :
    storedSum add seed (List.zipWith mul xs ys) = fusedDot add mul seed xs ys := by
  have hl : (List.zipWith mul xs ys).length = xs.length := by
    simp [List.length_zipWith, ← sameLength]
  have hr : (fun i => (List.zipWith mul xs ys)[i]?.getD seed) = productAt mul seed xs ys := by
    funext i
    rw [productAt, List.getElem?_zipWith']
    cases xs[i]? <;> rfl
  unfold storedSum fusedDot
  rw [hl, hr]
  split
  · rfl
  · let read := productAt mul seed xs ys
    have hLeaf : sumLeaf add seed (fun i => read (1 + i)) =
        fun start len => sumLeaf add seed read (1 + start) len := by
      funext start len
      exact shifted_leaf add seed read 1 start len
    have hTail : reduceRange add (sumLeaf add seed read) 1 (xs.length - 1) =
        reduceRange add (sumLeaf add seed (fun i => read (1 + i))) 0 (xs.length - 1) := by
      rw [hLeaf, shifted_ranges]
    exact congrArg (add (read 0)) hTail

-- Order-sensitive operations make the lane, tail, and singleton checks observable.
theorem lane_positions_are_observable :
    sumLeaf Int.sub 0 (fun i => (i : Int) + 1) 0 8 = 0 := by decide

theorem tail_order_is_observable :
    sumLeaf (fun a b : Int => 2 * a + b) 0 (fun i => (i : Int) + 1) 0 10 = 388 := by decide

theorem each_lane_folds_its_blocks_in_order :
    sumLeaf Int.sub 0 (fun i => (i : Int) + 1) 0 18 = -35 := by decide

theorem singleton_uses_the_product_without_a_seed :
    fusedDot Int.sub Int.mul 1 [5] [3] = 15 := by decide

end KlongSpec.Reduction
