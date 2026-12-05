namespace KlongSpec.WindowJoin

/-!
Point-in-time Window Join (`.wj`) bounds, causality, and empty-window proofs.

Models Klong's `.wj(left; right; [lo hi]; [key time]; agg)`: for each left row `l`,
collects all right rows `r` with `key r = key l` and `time l + lo ≤ time r ≤ time l + hi`,
returning `0` on empty windows for `:count` and `none` (`:undefined`) for value aggregates.
-/

section
variable {Key Left Right : Type} [DecidableEq Key]

def windowSlice (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (lo hi : Int) (l : Left) (rightRows : List Right) : List Right :=
  rightRows.filter fun r =>
    decide (rKey r = lKey l ∧ lTime l + lo ≤ rTime r ∧ rTime r ≤ lTime l + hi)

def windowCount (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (lo hi : Int) (l : Left) (rightRows : List Right) : Nat :=
  (windowSlice lKey lTime rKey rTime lo hi l rightRows).length

def windowAgg {Val : Type} (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (lo hi : Int) (agg : List Right → Val) (l : Left) (rightRows : List Right) : Option Val :=
  let ws := windowSlice lKey lTime rKey rTime lo hi l rightRows
  if ws.isEmpty then none else some (agg ws)

def windowJoin {Val : Type} (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (lo hi : Int) (agg : List Right → Val)
    (leftRows : List Left) (rightRows : List Right) : List (Left × Option Val) :=
  leftRows.map fun l => (l, windowAgg lKey lTime rKey rTime lo hi agg l rightRows)

/-- Every right row included in a `.wj` window satisfies the exact key and inclusive time bounds. -/
theorem windowSlice_mem_bounds (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (lo hi : Int) (l : Left) (rightRows : List Right) (r : Right)
    (hMem : r ∈ windowSlice lKey lTime rKey rTime lo hi l rightRows) :
    rKey r = lKey l ∧ lTime l + lo ≤ rTime r ∧ rTime r ≤ lTime l + hi := by
  unfold windowSlice at hMem
  rw [List.mem_filter] at hMem
  exact of_decide_eq_true hMem.2

/-- When `hi ≤ 0` (backward-looking window), `.wj` is strictly causal (zero lookahead). -/
theorem windowSlice_causal_when_hi_nonpos (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (lo hi : Int) (hHi : hi ≤ 0) (l : Left) (rightRows : List Right) (r : Right)
    (hMem : r ∈ windowSlice lKey lTime rKey rTime lo hi l rightRows) :
    rTime r ≤ lTime l := by
  have ⟨_, _, hUpper⟩ := windowSlice_mem_bounds lKey lTime rKey rTime lo hi l rightRows r hMem
  omega

/-- Appending future ticks past `lTime l + hi` leaves the `.wj` window slice bit-for-bit identical. -/
theorem windowSlice_future_append_invariant (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (lo hi : Int) (l : Left) (rightRows future : List Right)
    (hFuture : ∀ r ∈ future, lTime l + hi < rTime r) :
    windowSlice lKey lTime rKey rTime lo hi l (rightRows ++ future) =
      windowSlice lKey lTime rKey rTime lo hi l rightRows := by
  unfold windowSlice
  rw [List.filter_append]
  have hEmpty :
      future.filter (fun r => decide (rKey r = lKey l ∧ lTime l + lo ≤ rTime r ∧ rTime r ≤ lTime l + hi)) = [] := by
    rw [List.filter_eq_nil_iff]
    intro r hr
    have hGt := hFuture r hr
    simp only [decide_eq_true_eq]
    intro h
    omega
  rw [hEmpty, List.append_nil]

/-- Full-table future-append invariance for backward-looking `.wj` (`hi ≤ 0`): appending ticks `> T`
    leaves every joined row at or before `T` unchanged. -/
theorem windowJoin_future_append_invariant {Val : Type}
    (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (lo hi cutoff : Int) (hHi : hi ≤ 0) (agg : List Right → Val)
    (leftRows : List Left) (rightRows future : List Right)
    (hLeft : ∀ l ∈ leftRows, lTime l ≤ cutoff)
    (hFuture : ∀ r ∈ future, cutoff < rTime r) :
    windowJoin lKey lTime rKey rTime lo hi agg leftRows (rightRows ++ future) =
      windowJoin lKey lTime rKey rTime lo hi agg leftRows rightRows := by
  unfold windowJoin windowAgg
  apply List.map_congr_left
  intro l hl
  have hLe := hLeft l hl
  have hFutL : ∀ r ∈ future, lTime l + hi < rTime r := fun r hr => by
    have hGt := hFuture r hr
    omega
  rw [windowSlice_future_append_invariant lKey lTime rKey rTime lo hi l rightRows future hFutL]

/-- Empty windows return `0` for `:count`. -/
theorem windowCount_empty_zero (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (lo hi : Int) (l : Left) (rightRows : List Right)
    (hEmpty : windowSlice lKey lTime rKey rTime lo hi l rightRows = []) :
    windowCount lKey lTime rKey rTime lo hi l rightRows = 0 := by
  simp [windowCount, hEmpty]

/-- Empty windows return `none` (`:undefined`) for value aggregates. -/
theorem windowAgg_empty_none {Val : Type} (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (lo hi : Int) (agg : List Right → Val) (l : Left) (rightRows : List Right)
    (hEmpty : windowSlice lKey lTime rKey rTime lo hi l rightRows = []) :
    windowAgg lKey lTime rKey rTime lo hi agg l rightRows = none := by
  simp [windowAgg, hEmpty]

end
end KlongSpec.WindowJoin
