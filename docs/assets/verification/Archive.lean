import Init

namespace KlongSpec.Archive

private theorem perm_of_distinct_subset [DecidableEq α] {xs ys : List α}
    (unique : xs.Nodup) (inside : ∀ x ∈ xs, x ∈ ys) (size : xs.length = ys.length) :
    xs.Perm ys := by
  induction xs generalizing ys with
  | nil =>
    cases ys <;> simp_all
  | cons a rest ih =>
    have distinct := List.nodup_cons.mp unique
    have member : a ∈ ys := inside a List.mem_cons_self
    apply List.Perm.trans _ (List.perm_cons_erase member).symm
    apply List.Perm.cons
    apply ih distinct.2
    · intro x hx
      have ne : x ≠ a := by rintro rfl; exact distinct.1 hx
      exact (List.mem_erase_of_ne ne).mpr (inside x (List.mem_cons_of_mem a hx))
    · simp [List.length_erase_of_mem member]
      simp at size
      omega

-- Interpret count(*) and count(distinct seq) both equal to n as length n
-- and no duplicates, and the observed min/max as bounds on all sequences.
-- A permutation allows the database to store the rows in any physical order.
theorem complete_interval {first n : Nat} {rows : List Nat}
    (count : rows.length = n) (unique : rows.Nodup)
    (bounds : ∀ x ∈ rows, first ≤ x ∧ x < first + n) :
    rows.Perm (List.range' first n) :=
  perm_of_distinct_subset unique (fun x hx => List.mem_range'_1.mpr (bounds x hx))
    (by simpa using count)

theorem duplicate_and_gap : [100,101,101,103].length = 4 ∧
    100 ∈ [100,101,101,103] ∧ 103 ∈ [100,101,101,103] ∧
    102 ∉ [100,101,101,103] := by decide

abbrev fitsSigned64 (n : Int) : Prop := -(2 ^ 63) ≤ n ∧ n < 2 ^ 63
abbrev permits (day first stop : Int) : Prop :=
  fitsSigned64 day ∧ fitsSigned64 first ∧ fitsSigned64 stop ∧
    0 ≤ day ∧ 0 ≤ first ∧ first < stop

def archiveCount (day first stop : Int) : Option Int :=
  if permits day first stop then some (stop - first) else none

theorem reversed_or_empty_rejected (day first stop : Int) (reversed : stop ≤ first) :
    archiveCount day first stop = none := by
  have disallowed : ¬ permits day first stop := by
    intro valid
    omega
  simp [archiveCount, disallowed]

def wrapSigned64 (n : Int) : Int := (n + 2 ^ 63) % 2 ^ 64 - 2 ^ 63

private theorem wrap_fitting (n : Int) (fits : fitsSigned64 n) : wrapSigned64 n = n := by
  unfold wrapSigned64
  rw [Int.emod_eq_of_lt (by omega : 0 ≤ n + 2 ^ 63) (by omega : n + 2 ^ 63 < 2 ^ 64)]
  omega

theorem archive_subtractions_are_exact (day first stop count : Int)
    (admitted : archiveCount day first stop = some count) :
    0 < count ∧ wrapSigned64 (stop - first) = count ∧
      first ≤ stop - 1 ∧ wrapSigned64 (stop - 1) = stop - 1 := by
  by_cases valid : permits day first stop
  · simp [archiveCount, valid] at admitted
    have sizeFits : fitsSigned64 (stop - first) := by omega
    have lastFits : fitsSigned64 (stop - 1) := by omega
    rw [wrap_fitting _ sizeFits, wrap_fitting _ lastFits]
    omega
  · simp [archiveCount, valid] at admitted

structure Trade where
  seq : Option Int
  ts : Option Int
  sym : Option Int
  px : Option Int
  qty : Option Int

def Trade.missingPayload (row : Trade) : Bool :=
  row.ts.isNone || row.sym.isNone || row.px.isNone || row.qty.isNone

structure Observation where
  count : Nat
  distinct : Nat
  low : Option Int
  high : Option Int
  missing : Nat

def expected (first stop : Nat) : Observation :=
  ⟨stop - first, stop - first, some first, some (stop - 1 : Nat), 0⟩

-- Trust the SQL observations for one day in the same transaction. A sublist
-- of nonnull keys represents the distinct set in first-occurrence order.
-- The proof needs only the sound bounds of the min and max observations.
structure QueryAgreement (rows : List Trade) (distinct : List Int) (out : Observation) : Prop where
  count : out.count = rows.length
  distinctCount : out.distinct = distinct.length
  distinctSubset : distinct.Sublist (rows.filterMap Trade.seq)
  distinctKeys : distinct.Nodup
  lowSound : ∀ low, out.low = some low → ∀ key ∈ distinct, low ≤ key
  highSound : ∀ high, out.high = some high → ∀ key ∈ distinct, key ≤ high
  missingCount : out.missing = rows.countP Trade.missingPayload

private theorem full_key_count_is_nonnull (rows : List Trade)
    (full : (rows.filterMap Trade.seq).length = rows.length) :
    ∀ row ∈ rows, row.seq.isSome = true := by
  induction rows with
  | nil => simp
  | cons row tail ih =>
    cases key : row.seq with
    | none =>
      have atMost := List.length_filterMap_le Trade.seq tail
      simp [key] at full
      omega
    | some keyValue =>
      have tailFull : (tail.filterMap Trade.seq).length = tail.length := by simpa [key] using full
      intro got member
      rcases List.mem_cons.mp member with rfl | inside
      · simp [key]
      · exact ih tailFull got inside

theorem matching_sql_observation_has_complete_interval (first stop : Nat)
    (nonempty : first < stop) (rows : List Trade) (distinct : List Int)
    (observes : QueryAgreement rows distinct (expected first stop)) :
    (rows.filterMap Trade.seq).Perm ((List.range' first (stop - first)).map Int.ofNat) ∧
      (∀ row ∈ rows, row.seq.isSome = true ∧ row.missingPayload = false) := by
  have rowCount : rows.length = stop - first := observes.count.symm
  have distinctCount : distinct.length = stop - first := observes.distinctCount.symm
  have more := observes.distinctSubset.length_le
  have less := List.length_filterMap_le Trade.seq rows
  have keyCount : (rows.filterMap Trade.seq).length = rows.length := by omega
  have same := observes.distinctSubset.eq_of_length (by omega : distinct.length = (rows.filterMap Trade.seq).length)
  constructor
  · rw [← same]
    apply perm_of_distinct_subset observes.distinctKeys
    · intro key member
      have lower := observes.lowSound first rfl key member
      have upper := observes.highSound (Int.ofNat (stop - 1)) rfl key member
      rw [Int.ofNat_eq_coe, Int.ofNat_sub (by omega : 1 ≤ stop)] at upper
      have included : key.toNat ∈ List.range' first (stop - first) :=
        List.mem_range'_1.mpr (by omega)
      have castIncluded := List.mem_map_of_mem (f := Int.ofNat) included
      have uncast : Int.ofNat key.toNat = key := Int.toNat_of_nonneg (by omega)
      rw [uncast] at castIncluded
      exact castIncluded
    · simpa using distinctCount
  · intro row member
    have noMissing : rows.countP Trade.missingPayload = 0 := observes.missingCount.symm
    have present := (List.countP_eq_zero.mp noMissing) row member
    exact ⟨full_key_count_is_nonnull rows keyCount row member, Bool.eq_false_iff.mpr present⟩

def expectedFor (day first stop : Int) : Option Observation :=
  (archiveCount day first stop).map fun count =>
    ⟨count.toNat, count.toNat, some first, some (stop - 1), 0⟩

theorem admitted_sql_observation_has_complete_interval (day first stop : Int)
    (rows : List Trade) (distinct : List Int) (out : Observation)
    (admitted : expectedFor day first stop = some out)
    (observes : QueryAgreement rows distinct out) :
    (rows.filterMap Trade.seq).Perm
      ((List.range' first.toNat (stop.toNat - first.toNat)).map Int.ofNat) ∧
      (∀ row ∈ rows, row.seq.isSome = true ∧ row.missingPayload = false) := by
  by_cases valid : permits day first stop
  · simp only [expectedFor, archiveCount, if_pos valid, Option.map_some, Option.some.injEq] at admitted
    have count : (stop - first).toNat = stop.toNat - first.toNat := by omega
    have low : (first.toNat : Int) = first := Int.toNat_of_nonneg (by omega)
    have high : ((stop.toNat - 1 : Nat) : Int) = stop - 1 := by
      rw [Int.ofNat_sub (by omega : 1 ≤ stop.toNat), Int.toNat_of_nonneg (by omega : 0 ≤ stop)]
      rfl
    have observation : expected first.toNat stop.toNat = out := by
      simpa [expected, count, low, high] using admitted
    rw [← observation] at observes
    exact matching_sql_observation_has_complete_interval _ _ (by omega) rows distinct observes
  · simp [expectedFor, archiveCount, valid] at admitted

def integerTypes : List String :=
  ["TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
    "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT"]

inductive Field where
  | seq | ts | sym | px | qty
  deriving DecidableEq

def Field.sqlName : Field → String
  | .seq => "seq"
  | .ts => "ts"
  | .sym => "sym"
  | .px => "px"
  | .qty => "qty"

def transferFields : List Field := [.seq, .ts, .sym, .px, .qty]

structure SourceWord where
  storageType : String
  value : Option Int

-- Model the SQL macro under DuckDB's exact integer cast and type-tag contract.
-- An admitted typed NULL remains NULL and the aggregate verifier rejects it.
def castBigint (word : SourceWord) : Option (Option Int) :=
  if word.storageType ∈ integerTypes then
    match word.value with
    | none => some none
    | some value => if fitsSigned64 value then some (some value) else none
  else none

theorem cast_preserves_source_value (word : SourceWord) (value : Option Int)
    (accepted : castBigint word = some value) : value = word.value := by
  by_cases typed : word.storageType ∈ integerTypes
  · cases present : word.value with
    | none => simpa [castBigint, typed, present] using accepted.symm
    | some n =>
      by_cases fits : fitsSigned64 n
      · simpa only [castBigint, if_pos typed, present, if_pos fits, Option.some.injEq] using accepted.symm
      · simp only [castBigint, if_pos typed, present, if_neg fits, reduceCtorEq] at accepted
  · simp [castBigint, typed] at accepted

def projectFields (sourceRow : Field → SourceWord) : List Field → Option (List (Field × Option Int))
  | [] => some []
  | field :: rest => do
    let word ← castBigint (sourceRow field)
    let remaining ← projectFields sourceRow rest
    pure ((field, word) :: remaining)

theorem projected_fields_equal_source (sourceRow : Field → SourceWord) (fields : List Field)
    (out : List (Field × Option Int)) (accepted : projectFields sourceRow fields = some out) :
    out = fields.map (fun field => (field, (sourceRow field).value)) := by
  induction fields generalizing out with
  | nil => simpa [projectFields] using accepted.symm
  | cons field fields ih =>
    cases cast : castBigint (sourceRow field) with
    | none => simp [projectFields, cast] at accepted
    | some value =>
      cases next : projectFields sourceRow fields with
      | none => simp [projectFields, cast, next] at accepted
      | some remaining =>
        have same := cast_preserves_source_value (sourceRow field) value cast
        simp [projectFields, cast, next] at accepted
        simp [← accepted, same, ih remaining next]

-- A database may lay out columns in any physical order. Because the named
-- association survives, it transports all five values of an admitted row.
theorem transfer_preserves_each_named_field (sourceRow : Field → SourceWord) (layout : List Field)
    (out : List (Field × Option Int)) (order : layout.Perm transferFields)
    (accepted : projectFields sourceRow layout = some out) :
    ∀ field, (field, (sourceRow field).value) ∈ out := by
  intro field
  rw [projected_fields_equal_source sourceRow layout out accepted]
  have member : field ∈ transferFields := by cases field <;> simp [transferFields]
  exact List.mem_map_of_mem (order.mem_iff.mpr member)

def sqlTypeMacro : String :=
  "CREATE TEMP MACRO archive_integer(v) AS CASE WHEN typeof(v) IN (" ++
    String.intercalate "," (integerTypes.map (fun t => "'" ++ t ++ "'")) ++
    ") THEN CAST(v AS BIGINT) ELSE error('archive requires integer trade columns') END"

def sqlQuery : String :=
  "SELECT count(*),count(DISTINCT seq),min(seq),max(seq)," ++
    "count(*) FILTER (WHERE ts IS NULL OR sym IS NULL OR px IS NULL OR qty IS NULL) FROM trades WHERE dayno="

def destinationNames : List String := "dayno" :: transferFields.map Field.sqlName

theorem destination_count_covers_each_name (bigintNames : List String)
    (unique : bigintNames.Nodup)
    (requested : ∀ name ∈ bigintNames, name ∈ destinationNames)
    (count : bigintNames.length = destinationNames.length) :
    ∀ name ∈ destinationNames, name ∈ bigintNames := by
  intro name present
  exact (perm_of_distinct_subset unique requested count).mem_iff.mpr present

def sqlStorageCheck : String :=
  "SELECT count(*) FROM pragma_table_info('trades') WHERE lower(name) IN (" ++
    String.intercalate "," (destinationNames.map (fun field => "'" ++ field ++ "'")) ++
    ") AND type='BIGINT'"

def sqlInsert : String :=
  "INSERT INTO trades (" ++ String.intercalate "," destinationNames ++ ") SELECT "

def sqlTransferFields : String :=
  "," ++ String.intercalate "," (transferFields.map (fun f => "archive_integer(" ++ f.sqlName ++ ")")) ++ " FROM "

-- The native strict parser checks these statements and fragments in hdb.kg.
def source : String :=
  "(call (sym history) (str \"" ++ sqlTypeMacro ++ "\"))\n" ++
  r#"(def (sym archiveCount) (fn 3 (params day first stop) (call (sym .bpack) (num 8) (elist (sym day) (sym first) (sym stop))) (cond (d "&" (d ">" (sym day) (m "-" (num 1))) (d "&" (d ">" (sym first) (m "-" (num 1))) (d ">" (sym stop) (sym first)))) (d "-" (sym stop) (sym first)) (call (sym .err) (str "range") (str "invalid closing interval")))))"# ++ "\n" ++
  r#"(def (sym verifyArchive) (fn 3 (params day first stop) (locals n observed) (def (sym n) (call (sym archiveCount) (sym day) (sym first) (sym stop))) (call (sym requireArchiveStorage)) (def (sym observed) (call (sym history) (d "," (str "# ++
  "\"" ++ sqlQuery ++ "\"" ++
  r#") (call (sym num) (sym day))))) (cond (d "~" (elist (sym n) (sym n) (sym first) (d "-" (sym stop) (num 1)) (num 0)) (sym observed)) (sym stop) (call (sym .err) (str "range") (str "invalid archived sequence or payload")))))"# ++ "\n"

def transferSource : String :=
  "(def (sym requireArchiveStorage) (fn 0 (params) (cond (d \"=\" (num " ++ toString destinationNames.length ++
  ") (call (sym history) (str \"" ++ sqlStorageCheck ++ "\"))) " ++
  r#"(num 1) (call (sym .err) (str "type") (str "archive requires BIGINT destination columns")))))"# ++ "\n" ++
  "(str \"" ++ sqlInsert ++ "\")\n(str \"" ++ sqlTransferFields ++ "\")\n"

set_option maxRecDepth 4096 in
theorem source_matches_snapshot : source = include_str "ArchiveAdmission.ast" := by decide

set_option maxRecDepth 4096 in
theorem transfer_source_matches_snapshot :
    transferSource = include_str "ArchiveTransfer.ast" := by decide

end KlongSpec.Archive
