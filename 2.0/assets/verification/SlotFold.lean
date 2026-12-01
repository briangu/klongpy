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

inductive InterpVal where
  | int (n : Int)
  deriving DecidableEq, Repr

inductive InterpError where
  | range (op : Stage)
  | typ
  | name
  deriving DecidableEq

inductive EncodedRow where
  | packed (px qty : Int)
  | list (px qty : Int)
  deriving DecidableEq, Repr

def EncodedRow.fields : EncodedRow → Row
  | .packed px qty => (px, qty)
  | .list px qty => (px, qty)

def InterpVal.asInt : InterpVal → Int
  | .int n => n

def InterpError.isRange : InterpError → Bool
  | .range _ => true
  | _ => false

structure RustFrame where
  start : Nat
  len : Nat
  lexBase : Nat
  deriving DecidableEq, Repr

structure RustInterpState (Other : Type) where
  slots : Slots Other
  frames : List RustFrame
  lexBase : Nat
  curMod : Nat
  depth : Nat

def RustInterpState.wf (s : RustInterpState Other) : Prop :=
  s.lexBase ≤ s.frames.length ∧ ∀ fr ∈ s.frames, fr.start + fr.len ≤ s.slots.length

def i64Bounds : Bounds := ⟨-(2 ^ 63), 2 ^ 63 - 1⟩
def i32Bounds : Bounds := ⟨-(2 ^ 31), 2 ^ 31 - 1⟩

def rustStepPrimitives (p : Bounds) : StepPrimitives InterpVal EncodedRow InterpError where
  price row := .int row.fields.1
  quantity row := .int row.fields.2
  multiply a b := match a, b with
    | .int x, .int y =>
      match checkedValue p .product (x * y) with
      | .ok n => .ok (.int n)
      | .error s => .error (.range s)
  add a b := match a, b with
    | .int x, .int y =>
      match checkedValue p .sum (x + y) with
      | .ok n => .ok (.int n)
      | .error s => .error (.range s)

def pushNamedFrame (rowOther : EncodedRow → Other) (fnOther : Other)
    (s : RustInterpState Other) (accVal : Int) (r : EncodedRow) : RustInterpState Other :=
  let start := s.slots.length
  { slots := s.slots ++ [(0, some (.integer accVal)), (1, some (.other (rowOther r))), (2, some (.other fnOther))]
    frames := ⟨start, 3, s.lexBase⟩ :: s.frames
    lexBase := s.frames.length
    curMod := s.curMod
    depth := s.depth + 1 }

def popNamedFrame (s : RustInterpState Other) : RustInterpState Other :=
  match s.frames with
  | [] => s
  | fr :: rest =>
    { slots := s.slots.take fr.start
      frames := rest
      lexBase := fr.lexBase
      curMod := s.curMod
      depth := s.depth - 1 }

private theorem take_append_left (xs ys : List α) : (xs ++ ys).take xs.length = xs :=
  List.take_left

private theorem pop_push_named_frame (rowOther : EncodedRow → Other) (fnOther : Other)
    (s : RustInterpState Other) (accVal : Int) (r : EncodedRow) :
    popNamedFrame (pushNamedFrame rowOther fnOther s accVal r) = s := by
  cases s with
  | mk slots frames lexBase curMod depth =>
    simp only [pushNamedFrame, popNamedFrame, Nat.add_sub_cancel]
    congr 1
    exact take_append_left slots _

def rustStepCall (rowOther : EncodedRow → Other) (fnOther : Other) (p : Bounds)
    (s : RustInterpState Other) (acc : InterpVal) (r : EncodedRow) :
    Except InterpError InterpVal × RustInterpState Other :=
  match acc with
  | .int accVal =>
    let sOpen := pushNamedFrame rowOther fnOther s accVal r
    let rowFields := r.fields
    let outer0 := sOpen.slots ++ [argument 0 accVal]
    let inner0 := outer0 ++ [argument 0 rowFields.1]
    let inner1 := inner0 ++ [argument 1 rowFields.2]
    let (mulRes, afterMul) := invoke (fun a b => checkedValue p .product (a * b)) inner1
    match mulRes with
    | .range st =>
      let afterArgsOr := afterMul.take (afterMul.length - 1)
      let sClosed := popNamedFrame { sOpen with slots := afterArgsOr }
      (.error (.range st), sClosed)
    | .malformed =>
      let afterArgsOr := afterMul.take (afterMul.length - 1)
      let sClosed := popNamedFrame { sOpen with slots := afterArgsOr }
      (.error .typ, sClosed)
    | .value prod =>
      let outer1 := afterMul ++ [argument 1 prod]
      let (addRes, afterAdd) := invoke (fun a b => checkedValue p .sum (a + b)) outer1
      let sClosed := popNamedFrame { sOpen with slots := afterAdd }
      match addRes with
      | .value total => (.ok (.int total), sClosed)
      | .range st => (.error (.range st), sClosed)
      | .malformed => (.error .typ, sClosed)

def rustConcreteInterp (rowOther : EncodedRow → Other) (fnOther : Other)
    (p : Bounds) (rows : List EncodedRow) :
    ConcreteInterp (RustInterpState Other) Nat EncodedRow InterpVal InterpError Other where
  inv := RustInterpState.wf
  slots := RustInterpState.slots
  integer := InterpVal.asInt
  fields := EncodedRow.fields
  isRange := InterpError.isRange
  advance i := if i < rows.length then some (i, i + 1) else none
  read i := rows[i]?.getD (.packed 0 0)
  stepCall := rustStepCall rowOther fnOther p

theorem rustStepCall_refines_step (rowOther : EncodedRow → Other) (fnOther : Other)
    (p : Bounds) (s : RustInterpState Other) (acc : InterpVal) (r : EncodedRow) :
    let (res, s') := rustStepCall rowOther fnOther p s acc r
    res = ((rustStepPrimitives p).multiply ((rustStepPrimitives p).price r) ((rustStepPrimitives p).quantity r) >>=
      (rustStepPrimitives p).add acc) ∧
    s' = s := by
  cases acc with
  | int accVal =>
    dsimp only [rustStepCall, rustStepPrimitives]
    have hMul : invoke (fun a b => checkedValue p .product (a * b))
        (((pushNamedFrame rowOther fnOther s accVal r).slots ++ [argument 0 accVal]) ++
          [argument 0 r.fields.1] ++ [argument 1 r.fields.2]) =
        (observable (checkedValue p .product (r.fields.1 * r.fields.2)),
          (pushNamedFrame rowOther fnOther s accVal r).slots ++ [argument 0 accVal]) := by
      have hArg : (((pushNamedFrame rowOther fnOther s accVal r).slots ++ [argument 0 accVal]) ++
          [argument 0 r.fields.1] ++ [argument 1 r.fields.2]) =
          ((pushNamedFrame rowOther fnOther s accVal r).slots ++ [argument 0 accVal]) ++
            [argument 0 r.fields.1, argument 1 r.fields.2] := by
        simp [List.append_assoc]
      rw [hArg]
      exact invoke_bound (fun a b => checkedValue p .product (a * b))
        ((pushNamedFrame rowOther fnOther s accVal r).slots ++ [argument 0 accVal]) r.fields.1 r.fields.2
    rw [hMul]
    cases hProd : checkedValue p .product (r.fields.1 * r.fields.2) with
    | error st =>
      dsimp only [observable]
      have hTake : ((pushNamedFrame rowOther fnOther s accVal r).slots ++ [argument 0 accVal]).take
          (((pushNamedFrame rowOther fnOther s accVal r).slots ++ [argument 0 accVal]).length - 1) =
          (pushNamedFrame rowOther fnOther s accVal r).slots := by
        simp only [List.length_append, List.length_singleton, Nat.add_sub_cancel]
        exact take_append_left _ _
      rw [hTake]
      exact ⟨rfl, pop_push_named_frame rowOther fnOther s accVal r⟩
    | ok prod =>
      dsimp only [observable]
      have hAdd : invoke (fun a b => checkedValue p .sum (a + b))
          ((pushNamedFrame rowOther fnOther s accVal r).slots ++ [argument 0 accVal] ++ [argument 1 prod]) =
          (observable (checkedValue p .sum (accVal + prod)),
            (pushNamedFrame rowOther fnOther s accVal r).slots) := by
        have hArg : ((pushNamedFrame rowOther fnOther s accVal r).slots ++ [argument 0 accVal] ++ [argument 1 prod]) =
            (pushNamedFrame rowOther fnOther s accVal r).slots ++ [argument 0 accVal, argument 1 prod] := by
          simp [List.append_assoc]
        rw [hArg]
        exact invoke_bound (fun a b => checkedValue p .sum (a + b))
          (pushNamedFrame rowOther fnOther s accVal r).slots accVal prod
      rw [hAdd]
      cases hSum : checkedValue p .sum (accVal + prod) with
      | error st =>
        simp only [observable, Bind.bind, Except.bind, hSum]
        exact ⟨trivial, pop_push_named_frame rowOther fnOther s accVal r⟩
      | ok total =>
        simp only [observable, Bind.bind, Except.bind, hSum]
        exact ⟨trivial, pop_push_named_frame rowOther fnOther s accVal r⟩

theorem rust_interp_step_and_fold_refine_contract
    (rowOther : EncodedRow → Other) (fnOther : Other)
    (p : Bounds) (rawRows : List EncodedRow)
    (s : RustInterpState Other) (hInv : s.wf) :
    let ci := rustConcreteInterp rowOther fnOther p rawRows
    let rows := rawRows.map EncodedRow.fields
    let (actual, sFinal) := runConcrete ci rows.length 0 (.int 0) s
    let specified := run source.step p 0 0 rows
    agreesWithPublicResult InterpVal.asInt InterpError.isRange actual.stop specified ∧
      actual.reads = List.range (readCount 0 rows.length specified) ∧
      sFinal.wf ∧ sFinal.slots = s.slots := by
  have hIter : CursorRefines (rustConcreteInterp rowOther fnOther p rawRows).advance (· = ·) (rawRows.map EncodedRow.fields).length := by
    constructor
    · intro cursor i hpos hi
      subst hpos
      have hi' : cursor < rawRows.length := by simpa using hi
      exact ⟨cursor + 1, by simp [rustConcreteInterp, hi'], rfl⟩
    · intro cursor hpos
      subst hpos
      have hnot : ¬ (rawRows.map EncodedRow.fields).length < rawRows.length := by simp
      simp [rustConcreteInterp, hnot]
  have hRead : ∀ i row, (rawRows.map EncodedRow.fields)[i]? = some row →
      ((rustConcreteInterp rowOther fnOther p rawRows).read i).fields = row := by
    intro i row hget
    simp only [List.getElem?_map] at hget
    cases hRaw : rawRows[i]? with
    | none => simp [hRaw] at hget
    | some er =>
      simp [hRaw] at hget
      subst hget
      simp [rustConcreteInterp, hRaw]
  have hMul : ∀ a b : InterpVal,
      scalarObservation InterpVal.asInt InterpError.isRange .product ((rustStepPrimitives p).multiply a b) =
        some (checkedValue p .product (a.asInt * b.asInt)) := by
    intro a b
    cases a with | int x =>
    cases b with | int y =>
    simp only [rustStepPrimitives, InterpVal.asInt, checkedValue]
    cases Exact.checked { lo := p.lo, hi := p.hi, bigint := false } (x * y) <;>
      simp [scalarObservation, InterpError.isRange, InterpVal.asInt]
  have hAdd : ∀ a b : InterpVal,
      scalarObservation InterpVal.asInt InterpError.isRange .sum ((rustStepPrimitives p).add a b) =
        some (checkedValue p .sum (a.asInt + b.asInt)) := by
    intro a b
    cases a with | int x =>
    cases b with | int y =>
    simp only [rustStepPrimitives, InterpVal.asInt, checkedValue]
    cases Exact.checked { lo := p.lo, hi := p.hi, bigint := false } (x + y) <;>
      simp [scalarObservation, InterpError.isRange, InterpVal.asInt]
  have hStep : ∀ st acc row, (rustConcreteInterp rowOther fnOther p rawRows).inv st →
      let (res, st') := (rustConcreteInterp rowOther fnOther p rawRows).stepCall st acc row
      res = ((rustStepPrimitives p).multiply ((rustStepPrimitives p).price row) ((rustStepPrimitives p).quantity row) >>=
        (rustStepPrimitives p).add acc) ∧
      (rustConcreteInterp rowOther fnOther p rawRows).inv st' ∧
      (rustConcreteInterp rowOther fnOther p rawRows).slots st' = (rustConcreteInterp rowOther fnOther p rawRows).slots st := by
    intro st acc row hst
    have hr := rustStepCall_refines_step rowOther fnOther p st acc row
    dsimp only [rustConcreteInterp]
    cases hcall : rustStepCall rowOther fnOther p st acc row with
    | mk res st' =>
      simp only [hcall] at hr
      rcases hr with ⟨hres, rfl⟩
      exact ⟨hres, hst, rfl⟩
  exact concrete_step_and_fold_refine_contract p
    (rustConcreteInterp rowOther fnOther p rawRows) (rustStepPrimitives p)
    (rawRows.map EncodedRow.fields) (· = ·) 0 (.int 0) s hInv rfl rfl
    hIter hRead (fun _ => rfl) (fun _ => rfl) hMul hAdd hStep

private def cellBeq : Cell Unit → Cell Unit → Bool
  | .integer a, .integer b => a == b
  | .other (), .other () => true
  | _, _ => false

private def slotsBeq : Slots Unit → Slots Unit → Bool
  | [], [] => true
  | (i1, c1) :: r1, (i2, c2) :: r2 =>
    let cellOptEq := match c1, c2 with
      | none, none => true
      | some a, some b => cellBeq a b
      | _, _ => false
    i1 == i2 && cellOptEq && slotsBeq r1 r2
  | _, _ => false

private def stateBeq (a b : RustInterpState Unit) : Bool :=
  slotsBeq a.slots b.slots && a.frames == b.frames && a.lexBase == b.lexBase &&
    a.curMod == b.curMod && a.depth == b.depth

private def certificateBatches (lo hi : Int) : List (List Row) :=
  [ [],
    [(10, 5), (20, 3), (100, -1)],
    [(hi, 1), (lo, 1), (7, 3)],
    [(hi, 2), (1, 1)],
    [(-hi, 1), (hi, 2), (1, 1)],
    [(hi, 1), (1, 1), (-1, 1)] ]

def certificateBatches64 : List (List Row) := certificateBatches (-(2 ^ 63)) (2 ^ 63 - 1)
def certificateBatches32 : List (List Row) := certificateBatches (-(2 ^ 31)) (2 ^ 31 - 1)

private def renderOutcome : Stop InterpVal InterpError → String
  | .value (.int n) => s!"ok {n}"
  | .failed _ (.range .product) => "range product"
  | .failed _ (.range .sum) => "range sum"
  | _ => "unexpected"

private def renderBatchModes (p : Bounds) (idx : Nat) (batch : List Row) : String :=
  let modes : List (String × (Int → Int → EncodedRow)) :=
    [("packed", EncodedRow.packed), ("list", EncodedRow.list)]
  let initState : RustInterpState Unit := ⟨[(0, some (.integer 42))], [⟨0, 1, 0⟩], 0, 0, 1⟩
  String.join <| modes.map fun (label, mkRow) =>
    let encoded := batch.map (fun (px, qty) => mkRow px qty)
    let ci := rustConcreteInterp (fun _ => ()) () p encoded
    let (actual, sFinal) := runConcrete ci encoded.length 0 (.int 0) initState
    s!"batch {idx} {label} {renderOutcome actual.stop} slots_ok={stateBeq sFinal initState}\n"

private def renderTraceAux (p : Bounds) (idx : Nat) : List (List Row) → String
  | [] => ""
  | batch :: rest => renderBatchModes p idx batch ++ renderTraceAux p (idx + 1) rest

def renderTraceCertificate (p : Bounds) (batches : List (List Row)) : String :=
  renderTraceAux p 0 batches

end KlongSpec.SlotFold
