import Exact
import Notional

namespace KlongSpec.OrderedFold

abbrev Row := Int × Int
structure Bounds where
  lo : Int
  hi : Int

inductive Stage where
  | product | sum
  deriving DecidableEq

-- This fragment represents only the operations in the two checked definitions.
inductive Expr where
  | total | price | quantity
  | add (left right : Expr) | mul (left right : Expr)

def Expr.dump : Expr → String
  | .total => "(sym total)"
  | .price => "(d \"@\" (sym row) (num 0))"
  | .quantity => "(d \"@\" (sym row) (num 1))"
  | .add l r => s!"(call (sym .exactadd) {l.dump} {r.dump})"
  | .mul l r => s!"(call (sym .exactmul) {l.dump} {r.dump})"

def checkedValue (p : Bounds) (stage : Stage) (value : Int) : Except Stage Int :=
  match Exact.checked ⟨p.lo, p.hi, false⟩ value with
  | some n => .ok n
  | none => .error stage

def Expr.eval (p : Bounds) (a : Int) (row : Row) : Expr → Except Stage Int
  | .total => .ok a
  | .price => .ok row.1
  | .quantity => .ok row.2
  | .add l r => do
    let x ← l.eval p a row
    let y ← r.eval p a row
    checkedValue p .sum (x + y)
  | .mul l r => do
    let x ← l.eval p a row
    let y ← r.eval p a row
    checkedValue p .product (x * y)

structure Program where
  seed : Int
  step : Expr

def source : Program := ⟨0, .add .total (.mul .price .quantity)⟩

def Program.dump (prog : Program) : String :=
  s!"(def (sym step) (fn 2 (params total row) {prog.step.dump}))\n" ++
  s!"(def (sym foldNotional) (fn 1 (params rows) (adv2 (verb (sym step)) (adverbs \"/\") (num {prog.seed}) (sym rows))))\n"

-- The Rust test independently asserts this snapshot equals the strict parser's output.
set_option maxRecDepth 4096 in
theorem source_matches_snapshot : source.dump = include_str "OrderedFold.ast" := by decide

-- Certificate fields come from the typed Rust nodes, including the function
-- and adverb flags that the surface dump omits. Arena indices are replaced by
-- the names or child nodes obtained through those indices.
def Expr.typed : Expr → String
  | .total => "(sym total)"
  | .price => "(dyad @ false (sym row) (int 0))"
  | .quantity => "(dyad @ false (sym row) (int 1))"
  | .add l r => s!"(fn true 2 true false (sym .exactadd) [{l.typed} {r.typed}])"
  | .mul l r => s!"(fn true 2 true false (sym .exactmul) [{l.typed} {r.typed}])"

-- Native calls in operand-evaluation order for the installed step.
def Expr.nativeBindings : Expr → String
  | .total | .price | .quantity => ""
  | .add l r => l.nativeBindings ++ r.nativeBindings ++ ".exactadd/2\n"
  | .mul l r => l.nativeBindings ++ r.nativeBindings ++ ".exactmul/2\n"

private def Program.typedStep (prog : Program) : String :=
  s!"(fn false 2 false false (body true [total row] [] [{prog.step.typed}]) [])"

private def Program.typedFold (prog : Program) : String :=
  s!"(fn false 1 false false (body true [rows] [] [(adv 2 2 true (sym step) [/] (int {prog.seed}) (sym rows))]) [])"

def Program.typed (prog : Program) : String :=
  "(context 2 0)\n" ++
  s!"(dyad :: false (sym step) {prog.typedStep})\n" ++
  s!"(dyad :: false (sym foldNotional) {prog.typedFold})\n"

def Program.installed (prog : Program) : String :=
  "(installed-context 2)\n" ++
  s!"(code step 0 no-callback {prog.typedStep})\n" ++
  s!"(code foldNotional 0 no-callback {prog.typedFold})\n"

set_option maxRecDepth 4096 in
theorem source_matches_typed_certificate : source.typed = include_str "OrderedFold.typed" := by
  decide

inductive Outcome where
  | value (n : Int)
  | range (rowIndex : Nat) (stage : Stage)
  deriving DecidableEq

def run (step : Expr) (p : Bounds) (i : Nat) (acc : Int) : List Row → Outcome
  | [] => .value acc
  | row :: rest =>
    match step.eval p acc row with
    | .error stage => .range i stage
    | .ok next => run step p (i + 1) next rest

-- A caller may divide a batch at any row. Once a prefix fails, the failure
-- retains its original ordinal and stage, irrespective of later trades.
theorem run_append (step : Expr) (p : Bounds) (prefixRows suffixRows : List Row)
    (i : Nat) (acc : Int) :
    run step p i acc (prefixRows ++ suffixRows) =
      match run step p i acc prefixRows with
      | .range index stage => .range index stage
      | .value subtotal => run step p (i + prefixRows.length) subtotal suffixRows := by
  induction prefixRows generalizing i acc with
  | nil => simp [run]
  | cons row rows ih =>
    simp only [List.cons_append, List.length_cons, run]
    cases h : step.eval p acc row with
    | error => rfl
    | ok subtotal =>
      simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using ih (i + 1) subtotal

abbrev fits (p : Bounds) (n : Int) : Prop := p.lo ≤ n ∧ n ≤ p.hi

-- A mathematical specification independent of the expression tree and its evaluator.
-- The only transition to a later row requires both intermediates to fit at this row.
inductive Contract (p : Bounds) : Nat → Int → List Row → Outcome → Prop where
  | done : Contract p i acc [] (.value acc)
  | product (bad : ¬ fits p (px * qty)) :
      Contract p i acc ((px, qty) :: rest) (.range i .product)
  | sum (ok : fits p (px * qty)) (bad : ¬ fits p (acc + px * qty)) :
      Contract p i acc ((px, qty) :: rest) (.range i .sum)
  | next (ok : fits p (px * qty)) (okSum : fits p (acc + px * qty))
      (tailRun : Contract p (i + 1) (acc + px * qty) rest result) :
      Contract p i acc ((px, qty) :: rest) result

private theorem one_row (p : Bounds) (acc px qty : Int) :
    source.step.eval p acc (px, qty) =
      if fits p (px * qty) then
        if fits p (acc + px * qty) then .ok (acc + px * qty)
        else .error .sum
      else .error .product := by
  by_cases h : p.lo ≤ px * qty ∧ px * qty ≤ p.hi <;>
    by_cases k : p.lo ≤ acc + px * qty ∧ acc + px * qty ≤ p.hi <;>
    simp [fits, source, Expr.eval, checkedValue, Exact.checked, h, k, bind, Except.bind, pure, Except.pure]

theorem sound (p : Bounds) (i : Nat) (acc : Int) (rows : List Row) :
    Contract p i acc rows (run source.step p i acc rows) := by
  induction rows generalizing i acc with
  | nil => exact .done
  | cons row rest ih =>
    obtain ⟨px, qty⟩ := row
    rw [run, one_row]
    by_cases hp : fits p (px * qty)
    · by_cases hs : fits p (acc + px * qty)
      · simp only [if_pos hp, if_pos hs]
        exact .next hp hs (ih _ _)
      · simp only [if_pos hp, if_neg hs]
        exact .sum hp hs
    · simp only [if_neg hp]
      exact .product hp

theorem complete (h : Contract p i acc rows result) :
    run source.step p i acc rows = result := by
  induction h with
  | done => rfl
  | product hp => simp only [run, one_row, if_neg hp]
  | sum hp hs => simp only [run, one_row, if_pos hp, if_neg hs]
  | next hp hs _ ih => simp only [run, one_row, if_pos hp, if_pos hs]; exact ih

theorem program_correct (p : Bounds) (rows : List Row) (out : Outcome) :
    run source.step p 0 source.seed rows = out ↔ Contract p 0 0 rows out := by
  constructor
  · rintro rfl
    exact sound p 0 0 rows
  · exact complete

theorem contract_value (h : Contract p i acc rows result) :
    ∀ n, result = .value n → n = acc + notional rows := by
  induction h with
  | done => intro n h; cases h; simp [notional]
  | product | sum => intro n h; cases h
  | next _ _ _ ih =>
    intro n h
    rw [ih n h]
    simp [notional, Int.add_assoc]

theorem successful_total (h : run source.step p 0 source.seed rows = .value n) :
    n = notional rows := by
  simpa using contract_value ((program_correct _ _ _).mp h) n rfl

-- A sufficient financial admission bound in integer ticks times lots. The
-- absolute exposure is accumulated mathematically, without machine overflow.
def grossNotional : List Row → Nat
  | [] => 0
  | (price, quantity) :: rest => (price * quantity).natAbs + grossNotional rest

theorem gross_bounded_by_row_limits (rows : List Row) (priceCap quantityCap : Nat)
    (admitted : ∀ row ∈ rows, row.1.natAbs ≤ priceCap ∧ row.2.natAbs ≤ quantityCap) :
    grossNotional rows ≤ rows.length * (priceCap * quantityCap) := by
  induction rows with
  | nil => simp [grossNotional]
  | cons row rest ih =>
    obtain ⟨px, qty⟩ := row
    obtain ⟨hp, hq⟩ := admitted (px,qty) List.mem_cons_self
    have head := Nat.mul_le_mul hp hq
    have tail := ih (fun row h => admitted row (List.mem_cons_of_mem _ h))
    simpa only [grossNotional, Int.natAbs_mul, List.length_cons, Nat.succ_mul, Nat.add_comm]
      using Nat.add_le_add head tail

private theorem fits_absolute (p : Bounds) (limit : Nat) (n : Int)
    (lo : p.lo ≤ -(limit : Int)) (hi : (limit : Int) ≤ p.hi)
    (bound : n.natAbs ≤ limit) : fits p n := by
  cases n <;> simp [Int.natAbs, fits] at * <;> omega

theorem gross_limit_ensures_exact_total (p : Bounds) (limit i : Nat) (acc : Int)
    (rows : List Row) (lo : p.lo ≤ -(limit : Int)) (hi : (limit : Int) ≤ p.hi)
    (within : acc.natAbs + grossNotional rows ≤ limit) :
    run source.step p i acc rows = .value (acc + notional rows) := by
  induction rows generalizing i acc with
  | nil => simp [run, notional]
  | cons row rest ih =>
    obtain ⟨px, qty⟩ := row
    simp only [grossNotional] at within
    have triangle := Int.natAbs_add_le acc (px*qty)
    have prod := fits_absolute p limit (px*qty) lo hi (by omega)
    have sum := fits_absolute p limit (acc + px*qty) lo hi (by omega)
    simp only [run, one_row, if_pos prod, if_pos sum]
    rw [ih (i+1) (acc+px*qty) (by omega)]
    simp [notional, Int.add_assoc]

-- An encoded accumulator, an encoded row, and an observed error can use
-- different representations from the mathematical values. The error observer
-- may record which exact primitive failed, in addition to its public kind.
structure SeededOps (Cursor EncodedRow EncodedTotal Error : Type) where
  advance : Cursor → Option (Nat × Cursor)
  read : Nat → EncodedRow
  step : EncodedTotal → EncodedRow → Except Error EncodedTotal

inductive Stop (EncodedTotal Error : Type) where
  | value (total : EncodedTotal)
  | failed (ordinal : Nat) (error : Error)
  | excess
  deriving DecidableEq

structure Observation (EncodedTotal Error : Type) where
  reads : List Nat
  stop : Stop EncodedTotal Error
  deriving DecidableEq

-- Fuel bounds the model on a malformed iterator. A valid iterator attempts
-- one final advance after all rows succeed. A failed step never advances it.
def observe (ops : SeededOps Cursor EncodedRow EncodedTotal Error) :
    Nat → Cursor → EncodedTotal → Observation EncodedTotal Error
  | 0, cursor, acc =>
    match ops.advance cursor with
    | none => ⟨[], .value acc⟩
    | some _ => ⟨[], .excess⟩
  | fuel + 1, cursor, acc =>
    match ops.advance cursor with
    | none => ⟨[], .value acc⟩
    | some (ordinal, next) =>
      match ops.step acc (ops.read ordinal) with
      | .error e => ⟨[ordinal], .failed ordinal e⟩
      | .ok total =>
        let tail := observe ops fuel next total
        ⟨ordinal :: tail.reads, tail.stop⟩

structure Decode (EncodedRow EncodedTotal Error : Type) where
  row : EncodedRow → Row
  total : EncodedTotal → Int
  rangeStage : Error → Option Stage

def Decode.stepResult (decode : Decode EncodedRow EncodedTotal Error) :
    Except Error EncodedTotal → Option (Except Stage Int)
  | .ok acc => some (.ok (decode.total acc))
  | .error err => (decode.rangeStage err).map Except.error

def Decode.outcome (decode : Decode EncodedRow EncodedTotal Error) : Stop EncodedTotal Error → Option Outcome
  | .value acc => some (.value (decode.total acc))
  | .failed i err => (decode.rangeStage err).map (Outcome.range i)
  | .excess => none

-- `position` relates an implementation cursor to the next logical ordinal.
-- The premises constrain just one advance at a time.
structure CursorRefines (advance : Cursor → Option (Nat × Cursor))
    (position : Cursor → Nat → Prop) (limit : Nat) : Prop where
  next : ∀ cursor i, position cursor i → i < limit →
    ∃ next, advance cursor = some (i, next) ∧ position next (i + 1)
  done : ∀ cursor, position cursor limit → advance cursor = none

def readCount (i len : Nat) : Outcome → Nat
  | .value _ => len
  | .range ordinal _ => ordinal + 1 - i

theorem range_in_batch (h : Contract p i acc rows (.range ordinal stage)) :
    i ≤ ordinal ∧ ordinal < i + rows.length := by
  generalize hresult : Outcome.range ordinal stage = result at h
  induction h with
  | done => cases hresult
  | product | sum => cases hresult; simp
  | next _ _ _ ih =>
    have hh := ih hresult
    simp only [List.length_cons]
    omega

theorem observes_contract
    (p : Bounds) (ops : SeededOps Cursor EncodedRow EncodedTotal Error)
    (decode : Decode EncodedRow EncodedTotal Error) (position : Cursor → Nat → Prop)
    (limit : Nat) (iterator : CursorRefines ops.advance position limit)
    (stepCorrect : ∀ acc row, decode.stepResult (ops.step acc row) =
      some (source.step.eval p (decode.total acc) (decode.row row)))
    (rows : List Row) (i : Nat) (cursor : Cursor) (acc : EncodedTotal)
    (pos : position cursor i) (extent : i + rows.length = limit)
    (readCorrect : ∀ offset row, rows[offset]? = some row →
      decode.row (ops.read (i + offset)) = row) :
    ∃ result,
      decode.outcome (observe ops rows.length cursor acc).stop = some result ∧
      Contract p i (decode.total acc) rows result ∧
      (observe ops rows.length cursor acc).reads = List.range' i (readCount i rows.length result) := by
  induction rows generalizing i cursor acc with
  | nil =>
    have hi : i = limit := by simpa using extent
    subst limit
    refine ⟨.value (decode.total acc), ?_, .done, ?_⟩ <;>
      simp [observe, iterator.done cursor pos, Decode.outcome, readCount]
  | cons row rows ih =>
    have hi : i < limit := by simp at extent; omega
    obtain ⟨next, advance, nextPos⟩ := iterator.next cursor i pos hi
    have readHead : decode.row (ops.read i) = row := by simpa using readCorrect 0 row rfl
    have step := stepCorrect acc (ops.read i)
    rw [readHead] at step
    cases eval : ops.step acc (ops.read i) with
    | error err =>
      cases he : decode.rangeStage err with
      | none => simp [eval, Decode.stepResult, he] at step
      | some stage =>
        have hs : source.step.eval p (decode.total acc) row = .error stage := by
          simpa [eval, Decode.stepResult, he] using step.symm
        refine ⟨.range i stage, ?_, ?_, ?_⟩
        · simp [observe, advance, eval, Decode.outcome, he]
        · simpa [run, hs] using sound p i (decode.total acc) (row :: rows)
        · have hcount : i + 1 - i = 1 := by omega
          simp [observe, advance, eval, readCount, hcount, List.range'_succ]
    | ok total =>
      have hs : source.step.eval p (decode.total acc) row = .ok (decode.total total) := by
        simpa [eval, Decode.stepResult] using step.symm
      have nextExtent : (i + 1) + rows.length = limit := by simp at extent; omega
      have readTail : ∀ offset r, rows[offset]? = some r →
          decode.row (ops.read ((i + 1) + offset)) = r := by
        intro offset r hr
        have addr : (i + 1) + offset = i + (offset + 1) := by omega
        simpa [addr] using readCorrect (offset + 1) r (by simpa using hr)
      obtain ⟨result, outcome, contract, reads⟩ := ih (i + 1) next total nextPos nextExtent readTail
      refine ⟨result, ?_, ?_, ?_⟩
      · simpa [observe, advance, eval] using outcome
      · simpa [run, hs, complete contract] using sound p i (decode.total acc) (row :: rows)
      · have hc : readCount i (row :: rows).length result =
            readCount (i + 1) rows.length result + 1 := by
          cases result with
          | value => rfl
          | range ordinal stage =>
            have hbound := (range_in_batch contract).1
            simp only [readCount]
            omega
        simp only [List.length_cons] at hc
        simp [observe, advance, eval, reads, hc, List.range'_succ]

theorem seeded_notional_refines_contract
    (p : Bounds) (ops : SeededOps Cursor EncodedRow EncodedTotal Error)
    (decode : Decode EncodedRow EncodedTotal Error) (rows : List Row)
    (position : Cursor → Nat → Prop) (cursor : Cursor) (seed : EncodedTotal)
    (start : position cursor 0) (seedCorrect : decode.total seed = 0)
    (iterator : CursorRefines ops.advance position rows.length)
    (readCorrect : ∀ index row, rows[index]? = some row → decode.row (ops.read index) = row)
    (stepCorrect : ∀ acc row, decode.stepResult (ops.step acc row) =
      some (source.step.eval p (decode.total acc) (decode.row row))) :
    ∃ result,
      decode.outcome (observe ops rows.length cursor seed).stop = some result ∧
      Contract p 0 0 rows result ∧
      (observe ops rows.length cursor seed).reads = List.range (readCount 0 rows.length result) := by
  obtain ⟨result, outcome, contract, reads⟩ := observes_contract p ops decode position rows.length
    iterator stepCorrect rows 0 cursor seed start (by simp) (by simpa using readCorrect)
  refine ⟨result, outcome, ?_, ?_⟩
  · simpa [seedCorrect] using contract
  · simpa [List.range_eq_range'] using reads

-- Rank-two, width-two row-major storage with price before quantity.
def packRows : List Row → List Int
  | [] => []
  | (price, quantity) :: rest => price :: quantity :: packRows rest

theorem packed_row_count (rows : List Row) : (packRows rows).length = 2 * rows.length := by
  induction rows with
  | nil => rfl
  | cons row rest ih =>
    cases row
    simp only [packRows, List.length_cons, ih]
    omega

theorem packed_slice {rows : List Row} {ordinal : Nat} {row : Row}
    (found : rows[ordinal]? = some row) :
    ((packRows rows).drop (2 * ordinal)).take 2 = [row.1, row.2] := by
  induction rows generalizing ordinal with
  | nil => simp at found
  | cons head rows ih =>
    obtain ⟨price, quantity⟩ := head
    cases ordinal with
    | zero =>
      have same : (price, quantity) = row := Option.some.inj found
      subst row
      rfl
    | succ i =>
      have cells := ih (ordinal := i) (by simpa using found)
      have start : 2 * (i + 1) = 2 * i + 2 := by omega
      rw [start]
      exact cells

-- The projection selects the parent slice. The copy/lookup property needs
-- only the two contents of that slice and is independent of its origin.
theorem packed_reader_refines (rows : List Row) (storage : List Int) (read : Nat → EncodedRow)
    (copy : List Int → EncodedRow) (decodeRow : EncodedRow → Row)
    (rowMajor : storage = packRows rows)
    (projects : ∀ i, i < rows.length → read i = copy ((storage.drop (2 * i)).take 2))
    (copied : ∀ price quantity, decodeRow (copy [price, quantity]) = (price, quantity)) :
    ∀ i row, rows[i]? = some row → decodeRow (read i) = row := by
  intro i row found
  have bound : i < rows.length := List.getElem?_eq_some_iff.mp found |>.choose
  rw [projects i bound, rowMajor, packed_slice found]
  exact copied row.1 row.2

theorem neighboring_row_start_rejected :
    (packRows [(2, 3), (5, 7)])[2 * (0 + 1)]? ≠ some 2 := by decide

-- A generic list contains an owned representation per row. Projection and
-- retaining that row each have a local premise independent of list length.
theorem list_reader_refines (rows : List Row) (entries : List EncodedRow)
    (encode : Row → EncodedRow) (retain : EncodedRow → EncodedRow)
    (read : Nat → EncodedRow) (decodeRow : EncodedRow → Row)
    (stored : entries = rows.map encode)
    (projects : ∀ i entry, entries[i]? = some entry → read i = retain entry)
    (retained : ∀ row, decodeRow (retain (encode row)) = row) :
    ∀ i row, rows[i]? = some row → decodeRow (read i) = row := by
  intro i row found
  have slot : entries[i]? = some (encode row) := by
    simp [stored, found]
  rw [projects i (encode row) slot]
  exact retained row

-- Observe which registered call failed without requiring the runtime error
-- object to contain a row number or to distinguish the two range errors.
structure StepPrimitives (Cell EncodedRow Error : Type) where
  price : EncodedRow → Cell
  quantity : EncodedRow → Cell
  multiply : Cell → Cell → Except Error Cell
  add : Cell → Cell → Except Error Cell

def StepPrimitives.traced (f : StepPrimitives Cell EncodedRow Error)
    (acc : Cell) (row : EncodedRow) : Except (Stage × Error) Cell :=
  match f.multiply (f.price row) (f.quantity row) with
  | .error e => .error (.product, e)
  | .ok product =>
    match f.add acc product with
    | .error e => .error (.sum, e)
    | .ok result => .ok result

def eraseStage : Except (Stage × Error) Cell → Except Error Cell
  | .error (_, error) => .error error
  | .ok cell => .ok cell

theorem call_trace_preserves_original_result (f : StepPrimitives Cell EncodedRow Error)
    (acc : Cell) (row : EncodedRow) :
    eraseStage (f.traced acc row) =
      (f.multiply (f.price row) (f.quantity row) >>= f.add acc) := by
  cases h : f.multiply (f.price row) (f.quantity row) with
  | error => simp [StepPrimitives.traced, h, eraseStage, Bind.bind, Except.bind]
  | ok product =>
    cases h' : f.add acc product <;> simp [StepPrimitives.traced, h, h', eraseStage, Bind.bind, Except.bind]

-- Removing the diagnostic stage from a complete observation keeps the
-- callback's original error payload, failing ordinal, and entire read prefix.
def eraseObservedStage (o : Observation Cell (Stage × Error)) : Observation Cell Error :=
  ⟨o.reads, match o.stop with
    | .value n => .value n
    | .failed i e => .failed i e.2
    | .excess => .excess⟩

theorem fold_preserves_original_error_and_reads (f : StepPrimitives Cell EncodedRow Error)
    (advance : Cursor → Option (Nat × Cursor)) (read : Nat → EncodedRow)
    (fuel : Nat) (cursor : Cursor) (acc : Cell) :
    let traced : SeededOps Cursor EncodedRow Cell (Stage × Error) := ⟨advance, read, f.traced⟩
    let plain : SeededOps Cursor EncodedRow Cell Error := ⟨advance, read,
      fun total row => f.multiply (f.price row) (f.quantity row) >>= f.add total⟩
    eraseObservedStage (observe traced fuel cursor acc) = observe plain fuel cursor acc := by
  induction fuel generalizing cursor acc with
  | zero => cases h : advance cursor <;> simp [observe, h, eraseObservedStage]
  | succ fuel ih =>
    cases h : advance cursor with
    | none => simp [observe, h, eraseObservedStage]
    | some pair =>
      obtain ⟨i, next⟩ := pair
      have step := call_trace_preserves_original_result f acc (read i)
      cases hs : f.traced acc (read i) with
      | error e =>
        obtain ⟨stage, original⟩ := e
        simp [observe, h, hs, ← step, eraseStage, eraseObservedStage]
      | ok total =>
        simp only [observe, h, hs, ← step, eraseStage]
        have tail := ih next total
        exact congrArg (fun o : Observation Cell Error => { o with reads := i :: o.reads }) tail

def scalarObservation (integer : Cell → Int) (isRange : Error → Bool) (s : Stage) :
    Except Error Cell → Option (Except Stage Int)
  | .ok v => some (.ok (integer v))
  | .error e => if isRange e then some (.error s) else none

def tracedDecode (integer : Cell → Int) (fields : EncodedRow → Row)
    (isRange : Error → Bool) : Decode EncodedRow Cell (Stage × Error) :=
  ⟨fields, integer, fun (s,e) => if isRange e then some s else none⟩

-- Derive the callback premise of seeded_notional_refines_contract from
-- observations at the two field reads and each individual primitive call.
theorem step_from_registered_primitives (p : Bounds) (f : StepPrimitives Cell EncodedRow Error)
    (integer : Cell → Int) (fields : EncodedRow → Row) (isRange : Error → Bool)
    (price : ∀ row, integer (f.price row) = (fields row).1)
    (quantity : ∀ row, integer (f.quantity row) = (fields row).2)
    (multiply : ∀ a b, scalarObservation integer isRange .product (f.multiply a b) =
      some (checkedValue p .product (integer a * integer b)))
    (add : ∀ a b, scalarObservation integer isRange .sum (f.add a b) =
      some (checkedValue p .sum (integer a + integer b)))
    (acc : Cell) (row : EncodedRow) :
    (tracedDecode integer fields isRange).stepResult (f.traced acc row) =
      some (source.step.eval p (integer acc) (fields row)) := by
  have hm := multiply (f.price row) (f.quantity row)
  rw [price, quantity] at hm
  cases h : f.multiply (f.price row) (f.quantity row) with
  | error e =>
    cases he : isRange e <;> simp [scalarObservation, h, he] at hm
    simp [Decode.stepResult, StepPrimitives.traced, tracedDecode, source,
      Expr.eval, h, he, ← hm, Bind.bind, Except.bind]
  | ok product =>
    simp [scalarObservation, h] at hm
    have ha := add acc product
    cases hs : f.add acc product with
    | error e =>
      cases he : isRange e <;> simp [scalarObservation, hs, he] at ha
      simp [Decode.stepResult, StepPrimitives.traced, tracedDecode, source,
        Expr.eval, h, hs, he, ← hm, ← ha, Bind.bind, Except.bind]
    | ok result =>
      simp [scalarObservation, hs] at ha
      simp [Decode.stepResult, StepPrimitives.traced, tracedDecode, source,
        Expr.eval, h, hs, ← hm, ← ha, Bind.bind, Except.bind]

-- The packed-row and scalar-call lemmas instantiate the whole-batch theorem
-- together. No hypothesis states the result of an entire row evaluation.
theorem packed_notional_from_calls
    (p : Bounds) (f : StepPrimitives Cell EncodedRow Error)
    (integer : Cell → Int) (fields : EncodedRow → Row) (isRange : Error → Bool)
    (rows : List Row) (storage : List Int) (rowMajor : storage = packRows rows)
    (advance : Cursor → Option (Nat × Cursor)) (read : Nat → EncodedRow)
    (position : Cursor → Nat → Prop) (cursor : Cursor) (seed : Cell)
    (start : position cursor 0) (zero : integer seed = 0)
    (iterator : CursorRefines advance position rows.length)
    (copy : List Int → EncodedRow)
    (projects : ∀ i, i < rows.length → read i = copy ((storage.drop (2*i)).take 2))
    (copied : ∀ px qty, fields (copy [px, qty]) = (px, qty))
    (price : ∀ row, integer (f.price row) = (fields row).1)
    (quantity : ∀ row, integer (f.quantity row) = (fields row).2)
    (multiply : ∀ a b, scalarObservation integer isRange .product (f.multiply a b) =
      some (checkedValue p .product (integer a * integer b)))
    (add : ∀ a b, scalarObservation integer isRange .sum (f.add a b) =
      some (checkedValue p .sum (integer a + integer b))) :
    let ops : SeededOps Cursor EncodedRow Cell (Stage × Error) := ⟨advance, read, f.traced⟩
    let observed := observe ops rows.length cursor seed
    ∃ result, (tracedDecode integer fields isRange).outcome observed.stop = some result ∧
      Contract p 0 0 rows result ∧ observed.reads = List.range (readCount 0 rows.length result) := by
  exact seeded_notional_refines_contract p ⟨advance, read, f.traced⟩
    (tracedDecode integer fields isRange) rows position cursor seed start zero iterator
    (packed_reader_refines rows storage read copy fields rowMajor projects copied)
    (step_from_registered_primitives p f integer fields isRange price quantity multiply add)

-- The caller receives the ordinary primitive error. The row ordinal is an
-- observation of the traversal; no stage annotation is needed in that error.
def agreesWithPublicResult (integer : Cell → Int) (isRange : Error → Bool) :
    Stop Cell Error → Outcome → Prop
  | .value total, .value n => integer total = n
  | .failed ordinal error, .range i _ => ordinal = i ∧ isRange error = true
  | _, _ => False

theorem plain_fold_refines_contract (p : Bounds) (f : StepPrimitives Cell EncodedRow Error)
    (integer : Cell → Int) (fields : EncodedRow → Row) (isRange : Error → Bool)
    (rows : List Row) (advance : Cursor → Option (Nat × Cursor)) (read : Nat → EncodedRow)
    (position : Cursor → Nat → Prop) (cursor : Cursor) (seed : Cell)
    (start : position cursor 0) (zero : integer seed = 0)
    (iterator : CursorRefines advance position rows.length)
    (readRow : ∀ i row, rows[i]? = some row → fields (read i) = row)
    (price : ∀ row, integer (f.price row) = (fields row).1)
    (quantity : ∀ row, integer (f.quantity row) = (fields row).2)
    (multiply : ∀ a b, scalarObservation integer isRange .product (f.multiply a b) =
      some (checkedValue p .product (integer a * integer b)))
    (add : ∀ a b, scalarObservation integer isRange .sum (f.add a b) =
      some (checkedValue p .sum (integer a + integer b))) :
    let ops : SeededOps Cursor EncodedRow Cell Error := ⟨advance, read,
      fun total row => f.multiply (f.price row) (f.quantity row) >>= f.add total⟩
    let actual := observe ops rows.length cursor seed
    let specified := run source.step p 0 0 rows
    agreesWithPublicResult integer isRange actual.stop specified ∧
      actual.reads = List.range (readCount 0 rows.length specified) := by
  let tr : SeededOps Cursor EncodedRow Cell (Stage × Error) := ⟨advance, read, f.traced⟩
  obtain ⟨result, decoded, contract, reads⟩ := seeded_notional_refines_contract p tr
    (tracedDecode integer fields isRange) rows position cursor seed start zero iterator readRow
    (step_from_registered_primitives p f integer fields isRange price quantity multiply add)
  dsimp only
  rw [← fold_preserves_original_error_and_reads, complete contract]
  refine ⟨?_, reads⟩
  change agreesWithPublicResult integer isRange
    (eraseObservedStage (observe tr rows.length cursor seed)).stop result
  cases h : (observe tr rows.length cursor seed).stop with
  | value v => simp [Decode.outcome, h] at decoded; simp [← decoded, eraseObservedStage, h, agreesWithPublicResult, tracedDecode]
  | excess => simp [Decode.outcome, h] at decoded
  | failed ordinal e =>
    obtain ⟨stage, error⟩ := e
    cases hr : isRange error <;> simp [Decode.outcome, tracedDecode, h, hr] at decoded
    simp [← decoded, eraseObservedStage, h, agreesWithPublicResult, hr]

-- This reader stores quantity before price. The next row would be safe, but
-- the overflowing product in row one must preserve its stage and stop reads.
private def exampleOps : SeededOps Nat (Int × Int) Int Stage where
  advance i := if i < 3 then some (i, i + 1) else none
  read i := match i with
    | 0 => (2, 1)
    | 1 => (4, 2)
    | _ => (1, 1)
  step a row := source.step.eval ⟨-8, 7⟩ a (row.2, row.1)

theorem first_bad_product_stops_observation :
    observe exampleOps 3 0 0 = ⟨[0, 1], .failed 1 .product⟩ := by decide

end KlongSpec.OrderedFold
