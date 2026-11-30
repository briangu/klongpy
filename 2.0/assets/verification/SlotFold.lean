import OrderedFold

namespace KlongSpec.SlotFold
open OrderedFold

-- The untouched prefix can contain named bindings, missing values, functions,
-- or a containing row. Only the two positional integers are decoded.
inductive Cell (Other : Type) where
  | integer (n : Int)
  | other (payload : Other)

abbrev Slot (Other : Type) := Nat × Option (Cell Other)
abbrev Slots (Other : Type) := List (Slot Other)

inductive Result where
  | value (n : Int)
  | range (where_ : Stage)
  | malformed

def observable : Except Stage Int → Result
  | .ok n => .value n
  | .error s => .range s

private def argument (index : Nat) (n : Int) : Slot Other :=
  (index, some (.integer n))

private def positional (s : Slot Other) : Option (Cell Other) :=
  if s.1 < 3 then s.2 else none

-- The native collector looks only at slots above the saved prefix. Its
-- enclosing call releases both positional slots on return or range error.
def invoke (op : Int → Int → Except Stage Int) (stack : Slots Other) :
    Result × Slots Other :=
  let start := stack.length - 2
  let args := (stack.drop start).filterMap positional
  let result := match args with
    | [.integer x, .integer y] => observable (op x y)
    | _ => .malformed
  (result, stack.take start)

private theorem invoke_bound (op : Int → Int → Except Stage Int)
    (stack : Slots Other) (x y : Int) :
    invoke op (stack ++ [argument 0 x, argument 1 y]) = (observable (op x y), stack) := by
  simp [invoke, argument, positional]

-- eval_call binds x before evaluating y. A failure while computing y has
-- to release x, even when a nested call has already released its own slots.
private def dyad (op : Int → Int → Except Stage Int)
    (left right : Slots Other → Result × Slots Other) (stack : Slots Other) :
    Result × Slots Other :=
  match left stack with
  | (.value x, s) =>
    match right (s ++ [argument 0 x]) with
    | (.value y, t) => invoke op (t ++ [argument 1 y])
    | (failure, t) => (failure, t.take (t.length - 1))
  | other => other

private theorem dyad_refines (op : Int → Int → Except Stage Int)
    (left right : Slots Other → Result × Slots Other) (x y : Except Stage Int)
    (hl : ∀ s, left s = (observable x, s)) (hr : ∀ s, right s = (observable y, s))
    (stack : Slots Other) :
    dyad op left right stack = (observable (do let a ← x; let b ← y; op a b), stack) := by
  unfold dyad
  rw [hl]
  cases x with
  | error e => rfl
  | ok a =>
    simp only [observable]
    rw [hr]
    cases y with
    | error e =>
      change (Result.range e, _) = (Result.range e, stack)
      simp
    | ok b =>
      simpa [observable, List.append_assoc] using invoke_bound op stack a b

def eval (p : Bounds) (total : Int) (row : Row) : Expr → Slots Other → Result × Slots Other
  | .total, stack => (.value total, stack)
  | .price, stack => (.value row.1, stack)
  | .quantity, stack => (.value row.2, stack)
  | .add l r, stack =>
    dyad (fun a b => checkedValue p .sum (a+b)) (eval p total row l) (eval p total row r) stack
  | .mul l r, stack =>
    dyad (fun a b => checkedValue p .product (a*b)) (eval p total row l) (eval p total row r) stack

theorem expression_preserves_prefix (expr : Expr) (p : Bounds) (total : Int) (row : Row)
    (stack : Slots Other) :
    eval p total row expr stack = (observable (expr.eval p total row), stack) := by
  induction expr generalizing stack with
  | total | price | quantity => rfl
  | add l r hl hr => exact dyad_refines _ _ _ _ _ hl hr stack
  | mul l r hl hr => exact dyad_refines _ _ _ _ _ hl hr stack

def batch (expr : Expr) (p : Bounds) (i : Nat) (total : Int) (stack : Slots Other) :
    List Row → Option Outcome × Slots Other
  | [] => (some (.value total), stack)
  | row :: rest =>
    match eval p total row expr stack with
    | (.value n, next) => batch expr p (i+1) n next rest
    | (.range stage, next) => (some (.range i stage), next)
    | (.malformed, next) => (none, next)

theorem batch_preserves_prefix (expr : Expr) (p : Bounds) (i : Nat) (total : Int)
    (stack : Slots Other) (rows : List Row) :
    batch expr p i total stack rows = (some (run expr p i total rows), stack) := by
  induction rows generalizing i total with
  | nil => rfl
  | cons row rows ih =>
    rw [batch, expression_preserves_prefix, run]
    cases h : expr.eval p total row with
    | error stage => rfl
    | ok n => exact ih (i+1) n

theorem public_batch_contract (p : Bounds) (stack : Slots Other) (rows : List Row) :
    ∃ out, batch source.step p 0 source.seed stack rows = (some out, stack) ∧
      Contract p 0 source.seed rows out :=
  ⟨_, batch_preserves_prefix _ _ _ _ _ _, sound _ _ _ _⟩

-- Compositional contract over a single concrete interpreter state `State`.
-- Each obligation corresponds to a checked native boundary (lookup, row read,
-- field binding, slot collection, checked arithmetic, and frame cleanup).
structure ConcreteInterp (State Cursor EncodedRow Val Error Other : Type) where
  inv : State → Prop
  slots : State → Slots Other
  integer : Val → Int
  fields : EncodedRow → Row
  isRange : Error → Bool
  advance : Cursor → Option (Nat × Cursor)
  read : Nat → EncodedRow
  -- Evaluate one installed `step(total; row)` call in `State`: lookup `.exactmul`
  -- and `.exactadd`, bind row fields, collect positional arguments, invoke the
  -- registered primitives, and restore the caller's frame on return or error.
  stepCall : State → Val → EncodedRow → Except Error Val × State

def runConcrete (ci : ConcreteInterp State Cursor EncodedRow Val Error Other)
    (fuel : Nat) (cursor : Cursor) (acc : Val) (s : State) :
    Observation Val Error × State :=
  match fuel with
  | 0 =>
    match ci.advance cursor with
    | none => (⟨[], .value acc⟩, s)
    | some _ => (⟨[], .excess⟩, s)
  | n + 1 =>
    match ci.advance cursor with
    | none => (⟨[], .value acc⟩, s)
    | some (i, next) =>
      let row := ci.read i
      match ci.stepCall s acc row with
      | (.error e, s') => (⟨[i], .failed i e⟩, s')
      | (.ok acc', s') =>
        let (rest, s'') := runConcrete ci n next acc' s'
        (⟨i :: rest.reads, rest.stop⟩, s'')

theorem concrete_step_and_fold_refine_contract
    (p : Bounds)
    (ci : ConcreteInterp State Cursor EncodedRow Val Error Other)
    (f : StepPrimitives Val EncodedRow Error)
    (rows : List Row)
    (position : Cursor → Nat → Prop) (cursor : Cursor) (seed : Val) (s : State)
    (hInv : ci.inv s)
    (start : position cursor 0) (zero : ci.integer seed = 0)
    (iterator : CursorRefines ci.advance position rows.length)
    (readRow : ∀ i row, rows[i]? = some row → ci.fields (ci.read i) = row)
    (price : ∀ row, ci.integer (f.price row) = (ci.fields row).1)
    (quantity : ∀ row, ci.integer (f.quantity row) = (ci.fields row).2)
    (multiply : ∀ a b, scalarObservation ci.integer ci.isRange .product (f.multiply a b) =
      some (checkedValue p .product (ci.integer a * ci.integer b)))
    (add : ∀ a b, scalarObservation ci.integer ci.isRange .sum (f.add a b) =
      some (checkedValue p .sum (ci.integer a + ci.integer b)))
    -- Shared single-step postcondition on the concrete interpreter state:
    -- `stepCall` computes the composed primitive result, preserves `inv`, and
    -- restores the caller's outer slot prefix on both success and range error.
    (hStep : ∀ st acc row, ci.inv st →
      let (res, st') := ci.stepCall st acc row
      res = (f.multiply (f.price row) (f.quantity row) >>= f.add acc) ∧
        ci.inv st' ∧ ci.slots st' = ci.slots st) :
    let (actual, sFinal) := runConcrete ci rows.length cursor seed s
    let specified := run source.step p 0 0 rows
    agreesWithPublicResult ci.integer ci.isRange actual.stop specified ∧
      actual.reads = List.range (readCount 0 rows.length specified) ∧
      ci.inv sFinal ∧ ci.slots sFinal = ci.slots s := by
  have hObs : ∀ (fuel : Nat) (cur : Cursor) (acc : Val) (st : State),
      ci.inv st →
      let ops : SeededOps Cursor EncodedRow Val Error := ⟨ci.advance, ci.read,
        fun total row => f.multiply (f.price row) (f.quantity row) >>= f.add total⟩
      let (obs, st') := runConcrete ci fuel cur acc st
      obs = observe ops fuel cur acc ∧ ci.inv st' ∧ ci.slots st' = ci.slots st := by
    intro fuel
    induction fuel with
    | zero =>
      intro cur acc st hst
      simp only [runConcrete, observe]
      cases ci.advance cur <;> exact ⟨rfl, hst, rfl⟩
    | succ n ih =>
      intro cur acc st hst
      simp only [runConcrete, observe]
      cases hAdv : ci.advance cur with
      | none => exact ⟨rfl, hst, rfl⟩
      | some pair =>
        rcases pair with ⟨i, next⟩
        have hs := hStep st acc (ci.read i) hst
        cases hCall : ci.stepCall st acc (ci.read i) with
        | mk res st' =>
          simp only [hCall] at hs
          rcases hs with ⟨hRes, hInv', hSlots'⟩
          simp only [hCall, hRes]
          cases hResVal : (f.multiply (f.price (ci.read i)) (f.quantity (ci.read i)) >>= f.add acc) with
          | error e =>
            exact ⟨rfl, hInv', hSlots'⟩
          | ok acc' =>
            have hRest := ih next acc' st' hInv'
            cases hRec : runConcrete ci n next acc' st' with
            | mk rest st'' =>
              simp only [hRec] at hRest
              rcases hRest with ⟨hObsRest, hInv'', hSlots''⟩
              simp [hRec, hObsRest, hInv'', hSlots''.trans hSlots']
  have hRun := hObs rows.length cursor seed s hInv
  have hPlain := plain_fold_refines_contract p f ci.integer ci.fields ci.isRange rows
    ci.advance ci.read position cursor seed start zero iterator readRow price quantity multiply add
  cases hC : runConcrete ci rows.length cursor seed s with
  | mk actual sFinal =>
    simp only [hC] at hRun
    rcases hRun with ⟨hEq, hInvF, hSlotsF⟩
    rw [hEq]
    exact ⟨hPlain.1, hPlain.2, hInvF, hSlotsF⟩

end KlongSpec.SlotFold
