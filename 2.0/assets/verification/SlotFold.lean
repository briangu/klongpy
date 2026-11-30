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

end KlongSpec.SlotFold
