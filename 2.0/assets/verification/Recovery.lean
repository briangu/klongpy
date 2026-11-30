import JournalFrames
import Postings

namespace KlongSpec.Recovery

-- Abstract one serial writer, atomic successful sync of a complete batch, and
-- persistent close intent, HDB commit and WAL checkpoint updates. A crash may
-- drop the unsynced tail or retain an ordered row prefix. The row-level
-- invariant permits any such prefix. The byte-cut theorem below restricts
-- a valid pending frame to all or none of its rows. Lost replies preserve
-- the receipt. Storage API behavior is an external assumption.
structure State (Row : Type) where
  history : List Row
  wal : List Row
  tail : List Row
  live : Option (List Row)
  receipt : Nat
  closing : Bool
  committed : Option (List Row)

-- Until the checkpoint advances, replay still uses the closing WAL. An HDB
-- commit records a copy that can be promoted to history at the checkpoint.
def replay (s : State Row) : List Row :=
  s.history ++ s.wal

inductive Step {Row : Type} : State Row → State Row → Prop where
  | write (s) (rows : List Row) : s.closing = false → s.live = some s.wal →
      Step s { s with tail := s.tail ++ rows }
  | sync (s) : s.closing = false → s.live = some s.wal →
      Step s { s with wal := s.wal ++ s.tail, tail := [] }
  | apply (s) (rows : List Row) : s.live = some rows →
      Step s { s with live := some s.wal }
  | ack (s) : s.live = some s.wal → s.tail = [] →
      Step s { s with receipt := (replay s).length }
  | loseReply (s) : Step s s
  | crash (s) : Step s { s with tail := [], live := none }
  | crashRetain (s) (kept lost : List Row) : s.tail = kept ++ lost →
      Step s { s with wal := s.wal ++ kept, tail := [], live := none }
  | restart (s) : s.live = none → Step s { s with live := some s.wal }
  | beginClose (s) : s.closing = false → s.tail = [] → s.live = some s.wal →
      Step s { s with closing := true }
  | commit (s) : s.closing = true →
      Step s { s with committed := some s.wal }
  | advance (s) (rows : List Row) : s.closing = true →
      s.committed = some rows → rows = s.wal → s.live = some s.wal →
      Step s { s with
        history := s.history ++ rows
        wal := []
        live := some []
        closing := false
        committed := none }

inductive Steps {Row : Type} : State Row → State Row → Prop where
  | refl (s) : Steps s s
  | next {s t u} : Steps s t → Step t u → Steps s u

theorem replay_extends_one {Row : Type} {s t : State Row} (h : Step s t) :
    ∃ suffix, replay t = replay s ++ suffix := by
  cases h with
  | sync _ _ =>
    exact ⟨s.tail, by simp [replay, List.append_assoc]⟩
  | crashRetain kept _ _ => exact ⟨kept, by simp [replay, List.append_assoc]⟩
  | advance _ _ _ same _ => exact ⟨[], by simp [replay, same]⟩
  | _ => exact ⟨[], by simp [replay]⟩

theorem replay_extends {Row : Type} {s t : State Row} (h : Steps s t) :
    ∃ suffix, replay t = replay s ++ suffix := by
  induction h with
  | refl => exact ⟨[], by simp⟩
  | next _ one ih =>
    obtain ⟨before, hb⟩ := ih
    obtain ⟨after, ha⟩ := replay_extends_one one
    exact ⟨before ++ after, by rw [ha, hb, List.append_assoc]⟩

theorem receipt_within_disk {Row : Type} {s t : State Row}
    (h : Steps s t) (initial : s.receipt ≤ (replay s).length) :
    t.receipt ≤ (replay t).length := by
  induction h with
  | refl => exact initial
  | next _ one ih =>
    cases one <;> simp_all [replay, List.length_append] <;> omega

theorem receipt_growth_requires_synced_and_applied {Row : Type} {s t : State Row}
    (h : Step s t) (grew : s.receipt < t.receipt) :
    s.tail = [] ∧ s.live = some s.wal ∧ t.receipt = (replay s).length := by
  cases h <;> simp_all

theorem unsynced_write_then_crash {Row : Type} (s : State Row) (rows : List Row)
    (openDay : s.closing = false) (applied : s.live = some s.wal) :
    let restarted := { s with tail := [], live := some s.wal }
    Steps s restarted ∧ replay restarted = replay s ∧ restarted.receipt = s.receipt := by
  let pending := { s with tail := s.tail ++ rows }
  let stopped := { pending with tail := [], live := none }
  have write : Steps s pending := .next (.refl s) (.write s rows openDay applied)
  have crash : Steps s stopped := .next write (.crash pending)
  exact ⟨.next crash (.restart stopped rfl), rfl, rfl⟩

def Recovers (s t : State Row) : Prop :=
  s.receipt ≤ (replay t).length ∧
  (replay t).take s.receipt = (replay s).take s.receipt

theorem acknowledged_rows_survive {Row : Type} {s t : State Row}
    (h : Steps s t) (initial : s.receipt ≤ (replay s).length) : Recovers s t := by
  obtain ⟨suffix, hs⟩ := replay_extends h
  exact ⟨by rw [hs, List.length_append]; omega,
    by rw [hs, List.take_append_of_le_length initial]⟩

-- Interpret durable rows as posting requests. A receipt is a row count, so
-- replay may discover additional requests even when a client lost its reply.
theorem acknowledged_posting_survives {s t : State Postings.Request}
    (steps : Steps s t) (validReceipt : s.receipt ≤ (replay s).length)
    (book : Postings.Book) (key : Nat) (legs : List Postings.Leg)
    (posted : Postings.replay book ((replay s).take s.receipt) key = some legs) :
    Postings.replay book (replay t) key = some legs := by
  have retained := (acknowledged_rows_survive steps validReceipt).2
  have stored : Postings.replay book ((replay t).take s.receipt) key = some legs := by
    rwa [retained]
  have extended := Postings.immutable_across_replay stored ((replay t).drop s.receipt)
  rwa [← Postings.replay_append, List.take_append_drop] at extended

theorem retry_after_recovery {s t : State Postings.Request}
    (steps : Steps s t) (validReceipt : s.receipt ≤ (replay s).length)
    (book : Postings.Book) (key : Nat) (legs retry : List Postings.Leg)
    (posted : Postings.replay book ((replay s).take s.receipt) key = some legs) :
    let recovered := Postings.replay book (replay t)
    Postings.submit recovered key retry true =
      (if legs = retry then .receipt key else .conflict, recovered) := by
  simp [Postings.submit, acknowledged_posting_survives steps validReceipt book key legs posted]

-- Connect byte cuts on one pending frame to the row-level recovery transition.
-- The disk model supplies an intact durable prefix and the specified retained
-- byte count. The abstract scanner selects entire batches from that history.
theorem restart_after_failed_sync_cut {Row : Type} (s : State Row)
    (durable : List (List Row)) (pending : List Row) (retained : Nat)
    (wal : s.wal = durable.flatten) (tail : s.tail = pending)
    (fits : retained ≤ JournalFrames.frameBytes pending.length) :
    let batches := durable ++ [pending]
    let report := JournalFrames.scanCut (batches.map List.length)
      (JournalFrames.encodedBytes (durable.map List.length) + retained)
    let rows := (batches.take report.1.length).flatten
    ∃ t, Steps s t ∧ t.live = some rows ∧ t.receipt = s.receipt ∧
      replay t = s.history ++ rows := by
  dsimp only
  rw [(JournalFrames.failed_sync_retained_rows durable pending retained fits).1]
  by_cases full : retained = JournalFrames.frameBytes pending.length
  · simp only [full, if_true, List.flatten_append, List.flatten_cons, List.flatten_nil,
      List.append_nil]
    let stopped := { s with wal := s.wal ++ pending, tail := [], live := none }
    have cut : Step s stopped := .crashRetain s pending [] (by simp [tail])
    exact ⟨_, .next (.next (.refl s) cut) (.restart stopped rfl),
      by simp [stopped, wal], rfl, by simp [replay, stopped, wal]⟩
  · simp only [full, if_false]
    let stopped := { s with tail := [], live := none }
    exact ⟨_, .next (.next (.refl s) (.crash s)) (.restart stopped rfl),
      by simp [stopped, wal], rfl, by simp [replay, stopped, wal]⟩

private def empty : State Nat := ⟨[], [], [], some [], 0, false, none⟩
private def written : State Nat := { empty with tail := [7, 3] }
private def synced : State Nat := { written with wal := [7, 3], tail := [] }
private def offline : State Nat := { synced with live := none }
private def restored : State Nat := { offline with live := some [7, 3] }
private def closing : State Nat := { restored with closing := true }
private def committed : State Nat := { closing with committed := some [7, 3] }
private def committedOffline : State Nat := { committed with live := none }
private def advanced : State Nat :=
  { committed with
    history := [7, 3]
    wal := []
    live := some []
    closing := false
    committed := none }
private def advancedOffline : State Nat := { advanced with live := none }

theorem synced_batch_survives_lost_reply_and_rollover :
    Steps empty committed ∧ replay committed = [7, 3] ∧
    Steps committed advancedOffline ∧ replay advancedOffline = [7, 3] ∧
    advancedOffline.receipt = 0 := by
  have w : Steps empty written := .next (.refl empty) (.write empty [7, 3] rfl rfl)
  have s : Steps empty synced := .next w (.sync written rfl rfl)
  have lost : Steps empty synced := .next s (.loseReply synced)
  have stopped : Steps empty offline := .next lost (.crash synced)
  have up : Steps empty restored := .next stopped (.restart offline rfl)
  have b : Steps empty closing := .next up (.beginClose restored rfl rfl rfl)
  have c : Steps empty committed := .next b (.commit closing rfl)
  have lostSeal : Steps committed committed := .next (.refl _) (.loseReply committed)
  have stoppedSeal : Steps committed committedOffline := .next lostSeal (.crash committed)
  have upSeal : Steps committed committed := .next stoppedSeal (.restart committedOffline rfl)
  have a : Steps committed advanced := .next upSeal (.advance committed [7, 3] rfl rfl rfl rfl)
  exact ⟨c, rfl, .next a (.crash advanced), rfl, rfl⟩

-- Test the same recovery predicate with an alternative acknowledgment rule.
-- Reach an unsynced batch using a normal write, then let the faulty rule
-- promise the tail and take a normal crash.
inductive FaultyAck {Row : Type} : State Row → State Row → Prop where
  | ack (s) : FaultyAck s { s with receipt := (replay s).length + s.tail.length }

private def premature : State Nat := { written with receipt := 2 }
private def crashed : State Nat := { premature with tail := [], live := none }

theorem reachable_premature_ack_fails_recovery :
    Steps empty written ∧ FaultyAck written premature ∧
    Step premature crashed ∧ ¬ Recovers premature crashed := by
  exact ⟨.next (.refl empty) (.write empty [7, 3] rfl rfl),
    .ack written, .crash premature, by simp [Recovers, replay, premature, crashed, written, empty]⟩

-- Each enumerated edge carries a witness to the same relation used above.
private structure Edge (s : State Nat) where
  action : String
  dest : State Nat
  valid : Step s dest ∨ FaultyAck s dest

private def normal (action : String) (h : Step s t) : Edge s :=
  ⟨action, t, .inl h⟩

private def edges (s : State Nat) (fault : Bool) : List (Edge s) := Id.run do
  let mut result := []
  if h : s.live = none then
    return [normal "restart" (.restart s h)]
  result := [normal "crash" (.crash s)]
  if openDay : s.closing = false then
    if applied : s.live = some s.wal then
      for rows in [[7], [3], [7, 3], [3, 7]] do
        let used := replay s ++ s.tail
        if rows.all (fun r => !used.contains r) then
          result := result ++ [normal s!"write {rows}" (.write s rows openDay applied)]
      if drained : s.tail = [] then
        if !s.wal.isEmpty then
          result := result ++ [normal "begin close" (.beginClose s openDay drained applied)]
        if s.receipt < (replay s).length then
          result := result ++ [normal "ack" (.ack s applied drained)]
      else
        result := result ++ [normal "sync" (.sync s openDay applied)]
        if fault then
          result := result ++ [⟨"premature ack", _, .inr (.ack s)⟩]
    else
      if h : s.live = some (s.live.getD []) then
        result := result ++ [normal "apply" (.apply s _ h)]
      result := result ++ [normal "lose publish reply" (.loseReply s)]
  else if closed : s.closing = true then
    if copy : s.committed = some s.wal then
      result := result ++ [normal "lose HDB reply" (.loseReply s)]
      if applied : s.live = some s.wal then
        result := result ++ [normal "advance" (.advance s s.wal closed copy rfl applied)]
    else
      result := result ++ [normal "commit HDB" (.commit s closed)]
  return result

private structure Counts where
  histories : Nat := 0
  crashes : Nat := 0
  syncedBeforeApply : Nat := 0
  appliedBeforeAck : Nat := 0
  lostPublishReply : Nat := 0
  beforeHdbCommit : Nat := 0
  afterHdbCommit : Nat := 0
  lostHdbReply : Nat := 0
  afterAdvance : Nat := 0
  shortestFailure : Option (List String) := none
  deriving Repr

private def holds (s t : State Nat) : Bool :=
  letI : Decidable (Recovers s t) := by unfold Recovers; infer_instance
  decide (Recovers s t)

private def recordCrash (counts : Counts) (s t : State Nat) (trace : List String) :
    Counts :=
  { counts with
    crashes := counts.crashes + 1
    syncedBeforeApply := counts.syncedBeforeApply + (if s.live != some s.wal then 1 else 0)
    appliedBeforeAck := counts.appliedBeforeAck +
      (if s.live == some s.wal && s.tail.isEmpty && s.receipt < (replay s).length then 1 else 0)
    lostPublishReply := counts.lostPublishReply +
      (if trace[1]? == some "lose publish reply" then 1 else 0)
    beforeHdbCommit := counts.beforeHdbCommit + (if s.closing && s.committed.isNone then 1 else 0)
    afterHdbCommit := counts.afterHdbCommit + (if s.committed.isSome then 1 else 0)
    lostHdbReply := counts.lostHdbReply + (if trace[1]? == some "lose HDB reply" then 1 else 0)
    afterAdvance := counts.afterAdvance + (if trace[1]? == some "advance" then 1 else 0)
    shortestFailure := if !(holds s t) && (counts.shortestFailure.all (trace.length < ·.length))
      then some trace.reverse else counts.shortestFailure }

private def explore (fault : Bool) (s : State Nat) (trace : List String) :
    Nat → Counts → Counts
  | 0, counts => counts
  | fuel + 1, counts =>
    (edges s fault).foldl (fun acc e =>
      let trace := e.action :: trace
      let acc := { acc with histories := acc.histories + 1 }
      let acc := if e.action == "crash" then recordCrash acc s e.dest trace else acc
      explore fault e.dest trace fuel acc) counts

-- Two distinguishable rows, at most once each in the retained history or
-- outstanding writes. Count nonempty histories of length at most nine,
-- including permitted repeat loss/restart paths. Skip empty sync, empty close,
-- duplicate receipts/commits, and writes while recovering.
#eval do
  let good := explore false empty [] 9 {}
  let bad := explore true empty [] 3 {}
  if good.shortestFailure.isSome ||
      [good.syncedBeforeApply, good.appliedBeforeAck, good.lostPublishReply,
        good.beforeHdbCommit, good.afterHdbCommit, good.lostHdbReply, good.afterAdvance].contains 0 ||
      bad.shortestFailure != some ["write [7]", "premature ack", "crash"] then
    throw (IO.userError s!"recovery exploration failed\n{repr good}\n{repr bad}")
  IO.println s!"normal model {repr good}"
  IO.println s!"faulty model {repr bad}"

end KlongSpec.Recovery
