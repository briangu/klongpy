import Arrays

namespace KlongSpec.KeyedUpdates

-- One row can represent an entire composite key and any number of payload columns.
variable {Key Row : Type} [DecidableEq Key]

def put (key : Row → Key) (incoming : Row) : List Row → List Row
  | [] => [incoming]
  | row :: rows =>
      if key row = key incoming then incoming :: rows else row :: put key incoming rows

def lookup (key : Row → Key) (wanted : Key) : List Row → Option Row
  | [] => none
  | row :: rows => if key row = wanted then some row else lookup key wanted rows

theorem lookup_put (key : Row → Key) (wanted : Key) (incoming : Row) (rows : List Row) :
    lookup key wanted (put key incoming rows) =
      if key incoming = wanted then some incoming else lookup key wanted rows := by
  induction rows with
  | nil => simp [lookup, put]
  | cons row rows ih =>
    by_cases hit : key row = key incoming <;> by_cases wantedRow : key row = wanted <;>
      by_cases wantedNew : key incoming = wanted <;> simp_all [put, lookup]

theorem keys_put (key : Row → Key) (incoming : Row) (rows : List Row) :
    (put key incoming rows).map key =
      if key incoming ∈ rows.map key then rows.map key else rows.map key ++ [key incoming] := by
  induction rows with
  | nil => simp [put]
  | cons row rows ih =>
    by_cases hit : key row = key incoming
    · simp [put, hit]
    · by_cases later : key incoming ∈ rows.map key <;> simp [put, hit, Ne.symm hit, ih, later]

theorem put_preserves_unique_keys (key : Row → Key) (incoming : Row) (rows : List Row)
    (valid : (rows.map key).Nodup) : ((put key incoming rows).map key).Nodup := by
  rw [keys_put]
  exact Arrays.record_first_keeps_distinct_keys _ _ valid

def applyBatch (key : Row → Key) (rows batch : List Row) : List Row :=
  batch.foldl (fun current row => put key row current) rows

theorem batch_preserves_unique_keys (key : Row → Key) (rows batch : List Row)
    (valid : (rows.map key).Nodup) : ((applyBatch key rows batch).map key).Nodup := by
  induction batch generalizing rows with
  | nil => exact valid
  | cons incoming later ih => exact ih _ (put_preserves_unique_keys _ _ _ valid)

-- Lookup after a batch is determined independently for each identity. A later
-- matching row replaces the complete earlier row, even within the same batch.
theorem lookup_batch (key : Row → Key) (wanted : Key) (rows batch : List Row) :
    lookup key wanted (applyBatch key rows batch) =
      batch.foldl (fun prior row => if key row = wanted then some row else prior)
        (lookup key wanted rows) := by
  induction batch generalizing rows with
  | nil => rfl
  | cons row batch ih =>
    simpa only [applyBatch, List.foldl_cons, lookup_put] using ih (put key row rows)

end KlongSpec.KeyedUpdates
