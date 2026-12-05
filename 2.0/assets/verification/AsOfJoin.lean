namespace KlongSpec.AsOfJoin

/-!
Point-in-time As-Of Join (`.aj`) causality and optimality proofs.

Models Klong's `.aj(left; right; [key time])`: for each left row `l`, selects the
latest right row `r` with `key r = key l` and `time r ≤ time l`, breaking equal-timestamp
ties in favor of the last matching row in table order.

Key guarantees proven here:
1. `matchRow_is_causal` — zero lookahead: any matched right row satisfies `time r ≤ time l`.
2. `matchRow_is_maximal` — optimal recency: no earlier-or-equal right row for the same key
   has a strictly greater timestamp than the matched row.
3. `matchRow_none_iff` — completeness: a miss (`:undefined`) occurs iff no right row exists
   for the same key at or before `time l`.
4. `asOfJoin_future_append_invariant` — backtest future-append invariance: appending any
   future ticks with timestamps `> T` to the right table produces a bit-for-bit identical
   join for every left table whose timestamps are `≤ T`.
-/

section
variable {Key Left Right : Type} [DecidableEq Key]

/-- Fold over `rightRows`, keeping the matching row with maximal timestamp `≤ targetTime`
    (on equal timestamps, the later row in `rightRows` wins, matching `.aj`). -/
def stepMatch (rKey : Right → Key) (rTime : Right → Int) (targetKey : Key) (targetTime : Int)
    (best : Option Right) (r : Right) : Option Right :=
  if rKey r = targetKey ∧ rTime r ≤ targetTime then
    match best with
    | none => some r
    | some b => if rTime b ≤ rTime r then some r else some b
  else
    best

def matchRow (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (l : Left) (rightRows : List Right) : Option Right :=
  rightRows.foldl (stepMatch rKey rTime (lKey l) (lTime l)) none

def asOfJoin (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (leftRows : List Left) (rightRows : List Right) : List (Left × Option Right) :=
  leftRows.map fun l => (l, matchRow lKey lTime rKey rTime l rightRows)

private theorem stepMatch_causal (rKey : Right → Key) (rTime : Right → Int)
    (k : Key) (t : Int) (best : Option Right) (r : Right)
    (hBest : ∀ b, best = some b → rKey b = k ∧ rTime b ≤ t) :
    ∀ b, stepMatch rKey rTime k t best r = some b → rKey b = k ∧ rTime b ≤ t := by
  intro b hb
  unfold stepMatch at hb
  by_cases hMatch : rKey r = k ∧ rTime r ≤ t
  · simp only [hMatch, ↓reduceIte] at hb
    cases best with
    | none =>
      injection hb with hEq
      subst hEq
      exact hMatch
    | some prev =>
      by_cases hLe : rTime prev ≤ rTime r
      · simp only [hLe, ↓reduceIte] at hb
        injection hb with hEq
        subst hEq
        exact hMatch
      · simp only [hLe, ↓reduceIte] at hb
        injection hb with hEq
        subst hEq
        exact hBest prev rfl
  · simp only [hMatch, ↓reduceIte] at hb
    exact hBest b hb

private theorem foldl_stepMatch_causal (rKey : Right → Key) (rTime : Right → Int)
    (k : Key) (t : Int) (rows : List Right) (best : Option Right)
    (hBest : ∀ b, best = some b → rKey b = k ∧ rTime b ≤ t) :
    ∀ b, rows.foldl (stepMatch rKey rTime k t) best = some b → rKey b = k ∧ rTime b ≤ t := by
  induction rows generalizing best with
  | nil => exact hBest
  | cons r rs ih =>
    exact ih (stepMatch rKey rTime k t best r) (stepMatch_causal rKey rTime k t best r hBest)

/-- Zero-lookahead theorem: any row matched by `.aj` has the same key and timestamp `≤ lTime l`. -/
theorem matchRow_is_causal (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (l : Left) (rightRows : List Right) (r : Right)
    (h : matchRow lKey lTime rKey rTime l rightRows = some r) :
    rKey r = lKey l ∧ rTime r ≤ lTime l :=
  foldl_stepMatch_causal rKey rTime (lKey l) (lTime l) rightRows none (fun _ h => by cases h) r h

private theorem foldl_stepMatch_mem (rKey : Right → Key) (rTime : Right → Int)
    (k : Key) (t : Int) (rows : List Right) (best : Option Right)
    (b : Right) (hb : rows.foldl (stepMatch rKey rTime k t) best = some b) :
    (best = some b) ∨ b ∈ rows := by
  induction rows generalizing best with
  | nil => exact Or.inl hb
  | cons r rs ih =>
    have hStep := ih (stepMatch rKey rTime k t best r) hb
    cases hStep with
    | inr hMem => exact Or.inr (List.mem_cons_of_mem r hMem)
    | inl hEq =>
      unfold stepMatch at hEq
      by_cases hMatch : rKey r = k ∧ rTime r ≤ t
      · simp only [hMatch, ↓reduceIte] at hEq
        cases best with
        | none =>
          injection hEq with hB
          subst hB
          exact Or.inr List.mem_cons_self
        | some prev =>
          by_cases hLe : rTime prev ≤ rTime r
          · simp only [hLe, ↓reduceIte] at hEq
            injection hEq with hB
            subst hB
            exact Or.inr List.mem_cons_self
          · simp only [hLe, ↓reduceIte] at hEq
            exact Or.inl hEq
      · simp only [hMatch, ↓reduceIte] at hEq
        exact Or.inl hEq

/-- Every matched row comes from `rightRows`. -/
theorem matchRow_mem (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (l : Left) (rightRows : List Right) (r : Right)
    (h : matchRow lKey lTime rKey rTime l rightRows = some r) :
    r ∈ rightRows := by
  cases foldl_stepMatch_mem rKey rTime (lKey l) (lTime l) rightRows none r h with
  | inl hNone => cases hNone
  | inr hMem => exact hMem

private theorem stepMatch_monotone_some (rKey : Right → Key) (rTime : Right → Int)
    (k : Key) (t : Int) (b0 r : Right) :
    ∃ b1, stepMatch rKey rTime k t (some b0) r = some b1 ∧ rTime b0 ≤ rTime b1 := by
  unfold stepMatch
  by_cases hMatch : rKey r = k ∧ rTime r ≤ t
  · simp only [hMatch, ↓reduceIte]
    by_cases hLe : rTime b0 ≤ rTime r
    · exact ⟨r, by simp [hLe], hLe⟩
    · exact ⟨b0, by simp [hLe], Int.le_refl _⟩
  · exact ⟨b0, by simp [hMatch], Int.le_refl _⟩

private theorem foldl_stepMatch_monotone_some (rKey : Right → Key) (rTime : Right → Int)
    (k : Key) (t : Int) (rows : List Right) (b0 : Right) :
    ∃ b1, rows.foldl (stepMatch rKey rTime k t) (some b0) = some b1 ∧ rTime b0 ≤ rTime b1 := by
  induction rows generalizing b0 with
  | nil => exact ⟨b0, rfl, Int.le_refl _⟩
  | cons r rs ih =>
    obtain ⟨bMid, hStep, hLe1⟩ := stepMatch_monotone_some rKey rTime k t b0 r
    obtain ⟨bEnd, hFold, hLe2⟩ := ih bMid
    exact ⟨bEnd, by simpa [List.foldl_cons, hStep] using hFold, Int.le_trans hLe1 hLe2⟩

private theorem foldl_stepMatch_beats_all (rKey : Right → Key) (rTime : Right → Int)
    (k : Key) (t : Int) (rows : List Right) (best : Option Right) :
    ∀ r ∈ rows, rKey r = k → rTime r ≤ t →
      ∃ b, rows.foldl (stepMatch rKey rTime k t) best = some b ∧ rTime r ≤ rTime b := by
  induction rows generalizing best with
  | nil => intro _ hMem; cases hMem
  | cons x xs ih =>
    intro r hMem hKey hTime
    cases hMem with
    | head =>
      have hMatch : rKey x = k ∧ rTime x ≤ t := ⟨hKey, hTime⟩
      have hStep : ∃ bMid, stepMatch rKey rTime k t best x = some bMid ∧ rTime x ≤ rTime bMid := by
        unfold stepMatch
        simp only [hMatch, ↓reduceIte]
        cases best with
        | none => exact ⟨x, rfl, Int.le_refl _⟩
        | some prev =>
          by_cases hLe : rTime prev ≤ rTime x
          · exact ⟨x, by simp [hLe], Int.le_refl _⟩
          · exact ⟨prev, by simp [hLe], by omega⟩
      obtain ⟨bMid, hEq, hLe1⟩ := hStep
      obtain ⟨bEnd, hFold, hLe2⟩ := foldl_stepMatch_monotone_some rKey rTime k t xs bMid
      exact ⟨bEnd, by simpa [List.foldl_cons, hEq] using hFold, Int.le_trans hLe1 hLe2⟩
    | tail _ hTail =>
      exact ih (stepMatch rKey rTime k t best x) r hTail hKey hTime

/-- Optimality theorem: any matched row has timestamp `≥` every other qualifying right row. -/
theorem matchRow_is_maximal (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (l : Left) (rightRows : List Right) (r : Right)
    (h : matchRow lKey lTime rKey rTime l rightRows = some r) :
    ∀ r' ∈ rightRows, rKey r' = lKey l → rTime r' ≤ lTime l → rTime r' ≤ rTime r := by
  intro r' hMem hKey hTime
  obtain ⟨b, hFold, hLe⟩ :=
    foldl_stepMatch_beats_all rKey rTime (lKey l) (lTime l) rightRows none r' hMem hKey hTime
  rw [matchRow] at h
  rw [h] at hFold
  injection hFold with hEq
  subst hEq
  exact hLe

/-- Completeness theorem: `.aj` returns `none` (`:undefined`) iff no qualifying right row exists. -/
theorem matchRow_none_iff (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (l : Left) (rightRows : List Right) :
    matchRow lKey lTime rKey rTime l rightRows = none ↔
      ∀ r ∈ rightRows, rKey r = lKey l → lTime l < rTime r := by
  constructor
  · intro hNone r hMem hKey
    by_cases hLe : rTime r ≤ lTime l
    · obtain ⟨b, hFold, _⟩ :=
        foldl_stepMatch_beats_all rKey rTime (lKey l) (lTime l) rightRows none r hMem hKey hLe
      rw [matchRow] at hNone
      rw [hNone] at hFold
      cases hFold
    · omega
  · intro hAll
    cases hRes : matchRow lKey lTime rKey rTime l rightRows with
    | none => rfl
    | some r =>
      have hMem := matchRow_mem lKey lTime rKey rTime l rightRows r hRes
      have ⟨hKey, hTime⟩ := matchRow_is_causal lKey lTime rKey rTime l rightRows r hRes
      have hGt := hAll r hMem hKey
      omega

private theorem foldl_stepMatch_ignore_future (rKey : Right → Key) (rTime : Right → Int)
    (k : Key) (t : Int) (future : List Right) (best : Option Right)
    (hFuture : ∀ r ∈ future, t < rTime r) :
    future.foldl (stepMatch rKey rTime k t) best = best := by
  induction future generalizing best with
  | nil => rfl
  | cons r rs ih =>
    have hGt : t < rTime r := hFuture r List.mem_cons_self
    have hNot : ¬ (rKey r = k ∧ rTime r ≤ t) := fun h => by have := h.2; omega
    have hStep : stepMatch rKey rTime k t best r = best := by simp [stepMatch, hNot]
    rw [List.foldl_cons, hStep]
    exact ih best (fun x hx => hFuture x (List.mem_cons_of_mem r hx))

/-- Single-row future-append invariance: appending future ticks (`> lTime l`) cannot change `.aj`. -/
theorem matchRow_future_append_invariant (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (l : Left) (rightRows future : List Right)
    (hFuture : ∀ r ∈ future, lTime l < rTime r) :
    matchRow lKey lTime rKey rTime l (rightRows ++ future) =
      matchRow lKey lTime rKey rTime l rightRows := by
  unfold matchRow
  rw [List.foldl_append]
  exact foldl_stepMatch_ignore_future rKey rTime (lKey l) (lTime l) future _ hFuture

/-- Backtest future-append invariance: appending any future market data (`> T`) to the right table
    leaves the entire `.aj` result bit-for-bit identical for all forecasts at or before `T`. -/
theorem asOfJoin_future_append_invariant (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (cutoff : Int) (leftRows : List Left) (rightRows future : List Right)
    (hLeft : ∀ l ∈ leftRows, lTime l ≤ cutoff)
    (hFuture : ∀ r ∈ future, cutoff < rTime r) :
    asOfJoin lKey lTime rKey rTime leftRows (rightRows ++ future) =
      asOfJoin lKey lTime rKey rTime leftRows rightRows := by
  unfold asOfJoin
  apply List.map_congr_left
  intro l hl
  have hLe : lTime l ≤ cutoff := hLeft l hl
  have hFutL : ∀ r ∈ future, lTime l < rTime r := fun r hr =>
    Int.lt_of_le_of_lt hLe (hFuture r hr)
  rw [matchRow_future_append_invariant lKey lTime rKey rTime l rightRows future hFutL]

/-- `.aj` always preserves the left table's row count. -/
theorem asOfJoin_preserves_length (lKey : Left → Key) (lTime : Left → Int)
    (rKey : Right → Key) (rTime : Right → Int)
    (leftRows : List Left) (rightRows : List Right) :
    (asOfJoin lKey lTime rKey rTime leftRows rightRows).length = leftRows.length := by
  simp [asOfJoin]

end
end KlongSpec.AsOfJoin
