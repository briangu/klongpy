import Arrays

namespace KlongSpec

-- Each row contains a price in integer ticks and a signed quantity in lots.
def notional : List (Int × Int) → Int
  | [] => 0
  | (price, qty) :: rest => price * qty + notional rest

theorem notional_append (xs ys : List (Int × Int)) :
    notional (xs ++ ys) = notional xs + notional ys := by
  induction xs with
  | nil => simp [notional]
  | cons row xs ih =>
    obtain ⟨p, q⟩ := row
    simp [notional, ih, Int.add_assoc]

-- A wrapping machine fold computes the residue of the exact total at any width.
def machineNotional (width : Nat) : List (Int × Int) → BitVec width
  | [] => 0
  | (price, qty) :: rest =>
    BitVec.ofInt width price * BitVec.ofInt width qty + machineNotional width rest

theorem machine_residue (width : Nat) (rows : List (Int × Int)) :
    machineNotional width rows = BitVec.ofInt width (notional rows) := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
    obtain ⟨p, q⟩ := row
    simp only [machineNotional, notional, BitVec.ofInt_add, BitVec.ofInt_mul, ih]

theorem signed_max_succ_wraps : ((BitVec.ofInt 64 (2^63 - 1)) + 1).toInt = -(2^63) := by decide

namespace GroupVWAP

structure Trade (Key Price Quantity : Type) where
  key : Key
  price : Price
  quantity : Quantity

-- Grouped Klong computes one index vector and gathers each column with it.
def gather (column : List α) (indices : List Nat) : List α :=
  indices.filterMap (fun i => column[i]?)

private theorem gather_later (x : α) (xs : List α) (indices : List Nat) :
    gather (x :: xs) (indices.map Nat.succ) = gather xs indices := by
  simp [gather, List.filterMap_map, Function.comp_def]

-- The contiguous fast path can copy the slice once every index agrees with
-- its offset. The gather model silently omits out-of-bounds positions, so the
-- native path also checks the slice exists before using this equality.
theorem gather_range (column : List α) (start count : Nat) :
    gather column (List.range' start count) = (column.drop start).take count := by
  induction column generalizing start count with
  | nil => simp [gather]
  | cons x xs ih =>
    cases start with
    | zero =>
      cases count with
      | zero => rfl
      | succ count =>
        rw [List.range'_succ]
        change x :: gather (x :: xs) (List.range' (0+1) count) = x :: xs.take count
        rw [List.range'_succ_left, gather_later, ih, List.drop_zero]
    | succ start =>
      rw [List.range'_succ_left, gather_later, ih, List.drop_succ_cons]

theorem copy_checked_contiguous (column : List α) (indices : List Nat) (start : Nat)
    (continuous : ∀ (i : Nat) (h : i < indices.length), indices[i] = start + i) :
    gather column indices = (column.drop start).take indices.length := by
  have same : indices = List.range' start indices.length := by
    apply List.ext_getElem (by simp)
    intro i hi hj
    simpa [List.getElem_range'] using continuous i hi
  conv => lhs; rw [same]
  exact gather_range column start indices.length

theorem gather_column [DecidableEq Key] (key : Key) (rows : List (Trade Key Price Quantity))
    (field : Trade Key Price Quantity → α) :
    gather (rows.map field) (Arrays.positions key (rows.map Trade.key)) =
      (rows.filter (fun t => decide (t.key = key))).map field := by
  induction rows with
  | nil => rfl
  | cons t rest ih =>
    by_cases h : t.key = key
    · simp only [List.map_cons, Arrays.positions, h, if_pos, decide_true, List.filter_cons,
        Bool.true_eq, List.map_cons]
      change field t :: gather (field t :: rest.map field) _ = field t :: _
      rw [gather_later, ih]
    · simp [List.map_cons, Arrays.positions, h, gather_later, ih]

-- This equality does not assume associative arithmetic. The same deterministic
-- bucket evaluator receives exactly the same prices and quantities in order.
theorem bucket_matches_scan [DecidableEq Key] (key : Key)
    (rows : List (Trade Key Price Quantity)) (bucket : List Price → List Quantity → Result) :
    let indices := Arrays.positions key (rows.map Trade.key)
    let selected := rows.filter (fun t => decide (t.key = key))
    bucket (gather (rows.map Trade.price) indices) (gather (rows.map Trade.quantity) indices) =
      bucket (selected.map Trade.price) (selected.map Trade.quantity) := by
  dsimp only
  rw [gather_column, gather_column]

end GroupVWAP

end KlongSpec
