namespace KlongSpec.RollingWindow

/-!
Rolling window primitives (`.msum`, `.mavg`, `.mstd`) causality and isolation proofs.

Models Klong's causal rolling window of width `w > 0`: at index `i`, the window is the
exact partial-prefix slice `xs[i + 1 - min w (i + 1) .. i + 1]` (never peeking past `i`).

Key guarantees proven here:
1. `windowAt_causal` — zero future leakage: appending any future ticks `future` to `xs`
   leaves `windowAt w (xs ++ future) i` identical for every `i < xs.length`.
2. `rollingSum_prefix_causal` — prefix invariance for `.msum` across future appends.
3. `windowAt_length` — exact window length `min w (i + 1)` at every index `i < xs.length`.
4. `bad_tick_isolated` — strict `w`-window contamination bound: modifying or corrupting a
   single tick at index `k` has ZERO effect on `windowAt w xs i` for any `i < k` or `i ≥ k + w`
   (unlike naive running-sum subtraction where a single `NaN`/`Inf` poisons the entire tail).
-/

/-- The causal rolling window of width `w` ending at index `i` (inclusive). -/
def windowAt {α : Type} (w : Nat) (xs : List α) (i : Nat) : List α :=
  let start := (i + 1) - w
  (xs.take (i + 1)).drop start

def listSum : List Int → Int
  | [] => 0
  | x :: xs => x + listSum xs

/-- Rolling exact integer sum (`.msum`) over `xs` with window width `w`. -/
def rollingSum (w : Nat) (xs : List Int) : List Int :=
  (List.range xs.length).map fun i => listSum (windowAt w xs i)

/-- Zero future leakage: appending future ticks never changes any historical window. -/
theorem windowAt_causal {α : Type} (w : Nat) (xs future : List α) (i : Nat) (hLt : i < xs.length) :
    windowAt w (xs ++ future) i = windowAt w xs i := by
  unfold windowAt
  have hLe : i + 1 ≤ xs.length := hLt
  rw [List.take_append_of_le_length hLe]

/-- Prefix causality for `.msum`: appending future ticks never alters any prior rolling sum. -/
theorem rollingSum_prefix_causal (w : Nat) (xs future : List Int) :
    (rollingSum w (xs ++ future)).take xs.length = rollingSum w xs := by
  unfold rollingSum
  rw [List.length_append, ← List.map_take]
  have hTakeRange : (List.range (xs.length + future.length)).take xs.length = List.range xs.length := by
    apply List.ext_getElem
    · simp
    · intro n hn1 hn2
      simp [List.getElem_take, List.getElem_range]
  rw [hTakeRange]
  apply List.map_congr_left
  intro i hi
  rw [List.mem_range] at hi
  rw [windowAt_causal w xs future i hi]

/-- Exact window length at index `i < xs.length`: `min w (i + 1)`. -/
theorem windowAt_length {α : Type} (w : Nat) (xs : List α) (i : Nat) (hLt : i < xs.length) :
    (windowAt w xs i).length = min w (i + 1) := by
  unfold windowAt
  simp [List.length_drop, List.length_take]
  omega

/-- Strict `w`-window bad-tick isolation: replacing element `k` with `bad` leaves `windowAt w xs i`
    bit-for-bit identical for every `i < k` and every `i ≥ k + w`. -/
theorem bad_tick_isolated {α : Type} (w : Nat) (xs : List α) (k : Nat) (bad : α) (i : Nat)
    (hOut : i < k ∨ k + w ≤ i) :
    windowAt w (xs.set k bad) i = windowAt w xs i := by
  unfold windowAt
  apply List.ext_getElem
  · simp [List.length_drop, List.length_take, List.length_set]
  · intro j hj1 hj2
    rw [List.getElem_drop, List.getElem_take, List.getElem_drop, List.getElem_take]
    simp only [List.length_drop, List.length_take] at hj2
    have hNe : k ≠ (i + 1 - w) + j := by omega
    exact List.getElem_set_ne hNe _

end KlongSpec.RollingWindow
