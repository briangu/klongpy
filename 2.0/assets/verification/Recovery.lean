import JournalFrames
import Postings
import Kgt2Header
import Archive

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

structure SessionCheckpoint where
  day : Int
  firstSeq : Int
  closingEnd : Option Int
  synchronousFull : Bool
  exclusiveLock : Bool
  deriving DecidableEq, Repr

inductive RecoveryRejection where
  | corrupt (reason : Kgt2Header.CorruptReason)
  | incompleteClosingJournal
  | shortClosingWatermark (expected actual : Int)
  deriving DecidableEq, Repr

inductive RecoveryResult where
  | ready (truncatedBytes : List Nat) (batches : List (Int × List Nat)) (nextSeq : Int) (truncated : Bool)
  | rejected (err : RecoveryRejection) (preservedBytes : List Nat)
  deriving DecidableEq, Repr

def recoverWal (cp : SessionCheckpoint) (diskBytes : List Nat) : RecoveryResult :=
  let report := Kgt2Header.scanBytes cp.day cp.firstSeq diskBytes
  match report.status with
  | .corrupt reason => .rejected (.corrupt reason) diskBytes
  | .torn =>
    match cp.closingEnd with
    | some _ => .rejected .incompleteClosingJournal diskBytes
    | none => .ready (diskBytes.take report.validBytes) report.batches report.nextSeq true
  | .clean =>
    match cp.closingEnd with
    | some closeSeq =>
      if report.nextSeq = closeSeq then
        .ready diskBytes report.batches report.nextSeq false
      else
        .rejected (.shortClosingWatermark closeSeq report.nextSeq) diskBytes
    | none =>
      .ready diskBytes report.batches report.nextSeq false

structure PhysicalState (Row : Type) where
  history : List Row
  durableBatches : List (List Row)
  pendingBatches : List (List Row)
  live : Option (List Row)
  receipt : Nat
  checkpoint : SessionCheckpoint
  hdbCommitted : Option (List Row)
  walBytes : List Nat
  pendingBytes : List Nat
  synced : Bool

def PhysicalState.walRows (p : PhysicalState Row) : List Row :=
  p.durableBatches.flatten

def PhysicalState.tailRows (p : PhysicalState Row) : List Row :=
  p.pendingBatches.flatten

def abs (p : PhysicalState Row) : State Row :=
  { history := p.history
    wal := p.walRows
    tail := p.tailRows
    live := p.live
    receipt := p.receipt
    closing := p.checkpoint.closingEnd.isSome
    committed := p.hdbCommitted }

inductive PhysicalStep {Row : Type} : PhysicalState Row → PhysicalState Row → Prop where
  | writeUnflushed (p) (rows : List Row) (bytes : List Nat) :
      p.checkpoint.closingEnd = none → p.live = some p.walRows →
      PhysicalStep p
        { p with
          pendingBatches := p.pendingBatches ++ [rows]
          pendingBytes := p.pendingBytes ++ bytes
          synced := false }
  | fdatasync (p) :
      p.checkpoint.closingEnd = none → p.live = some p.walRows →
      PhysicalStep p
        { p with
          durableBatches := p.durableBatches ++ p.pendingBatches
          pendingBatches := []
          walBytes := p.walBytes ++ p.pendingBytes
          pendingBytes := []
          synced := true }
  | applyAndAck (p) (rows : List Row) :
      p.live = some rows → p.pendingBatches = [] → p.synced = true →
      PhysicalStep p
        { p with
          live := some p.walRows
          receipt := (replay (abs p)).length }
  | loseReply (p) : PhysicalStep p p
  | crashDuringWrite (p) :
      PhysicalStep p
        { p with
          pendingBatches := []
          pendingBytes := []
          live := none
          synced := true }
  | crashRetainBatch (p) (kept lost : List (List Row)) :
      p.pendingBatches = kept ++ lost →
      PhysicalStep p
        { p with
          durableBatches := p.durableBatches ++ kept
          pendingBatches := []
          pendingBytes := []
          live := none
          synced := true }
  | recover (p) (truncatedBytes : List Nat) :
      p.live = none →
      PhysicalStep p
        { p with
          live := some p.walRows
          walBytes := truncatedBytes
          synced := true }
  | beginClose (p) (closeSeq : Int) :
      p.checkpoint.closingEnd = none → p.pendingBatches = [] → p.live = some p.walRows →
      PhysicalStep p
        { p with checkpoint := { p.checkpoint with closingEnd := some closeSeq } }
  | hdbSeal (p) :
      p.checkpoint.closingEnd.isSome = true →
      PhysicalStep p { p with hdbCommitted := some p.walRows }
  | finishClose (p) (rows : List Row) (nextDay nextFirst : Int) :
      p.checkpoint.closingEnd.isSome = true →
      p.hdbCommitted = some rows → rows = p.walRows → p.live = some p.walRows →
      PhysicalStep p
        { p with
          history := p.history ++ rows
          durableBatches := []
          walBytes := []
          live := some []
          checkpoint := { p.checkpoint with day := nextDay, firstSeq := nextFirst, closingEnd := none }
          hdbCommitted := none
          synced := true }

inductive PhysicalSteps {Row : Type} : PhysicalState Row → PhysicalState Row → Prop where
  | refl (p) : PhysicalSteps p p
  | next {p q r} : PhysicalSteps p q → PhysicalStep q r → PhysicalSteps p r

theorem physical_step_refines_one {Row : Type} {p q : PhysicalState Row} (h : PhysicalStep p q) :
    Steps (abs p) (abs q) := by
  cases h with
  | writeUnflushed rows bs hOpen hLive =>
    have hStep : Step (abs p) { abs p with tail := (abs p).tail ++ rows } :=
      .write (abs p) rows (by simp [abs, hOpen]) hLive
    have hEq : abs { p with
        pendingBatches := p.pendingBatches ++ [rows]
        pendingBytes := p.pendingBytes ++ bs
        synced := false } =
        { abs p with tail := (abs p).tail ++ rows } := by
      simp [abs, PhysicalState.walRows, PhysicalState.tailRows, List.flatten_append, List.flatten_cons, List.flatten_nil]
    rw [hEq]
    exact .next (.refl _) hStep
  | fdatasync hOpen hLive =>
    have hStep : Step (abs p) { abs p with wal := (abs p).wal ++ (abs p).tail, tail := [] } :=
      .sync (abs p) (by simp [abs, hOpen]) hLive
    have hEq : abs { p with
        durableBatches := p.durableBatches ++ p.pendingBatches
        pendingBatches := []
        walBytes := p.walBytes ++ p.pendingBytes
        pendingBytes := []
        synced := true } =
        { abs p with wal := (abs p).wal ++ (abs p).tail, tail := [] } := by
      simp [abs, PhysicalState.walRows, PhysicalState.tailRows, List.flatten_append]
    rw [hEq]
    exact .next (.refl _) hStep
  | applyAndAck rows hLive hEmpty _ =>
    let mid : State Row := { abs p with live := some (abs p).wal }
    have hApply : Step (abs p) mid := .apply (abs p) rows hLive
    have hAck : Step mid { mid with receipt := (replay mid).length } :=
      .ack mid rfl (by simp [mid, abs, PhysicalState.tailRows, hEmpty])
    have hEq : abs { p with live := some p.walRows, receipt := (replay (abs p)).length } =
        { mid with receipt := (replay mid).length } := by
      simp [mid, abs, replay, PhysicalState.walRows, PhysicalState.tailRows]
    rw [hEq]
    exact .next (.next (.refl _) hApply) hAck
  | loseReply => exact .refl _
  | crashDuringWrite =>
    exact .next (.refl _) (.crash (abs p))
  | crashRetainBatch kept lost hPart =>
    have hTail : (abs p).tail = kept.flatten ++ lost.flatten := by
      simp [abs, PhysicalState.tailRows, hPart, List.flatten_append]
    have hStep : Step (abs p)
        { abs p with wal := (abs p).wal ++ kept.flatten, tail := [], live := none } :=
      .crashRetain (abs p) kept.flatten lost.flatten hTail
    have hEq : abs { p with
        durableBatches := p.durableBatches ++ kept
        pendingBatches := []
        pendingBytes := []
        live := none
        synced := true } =
        { abs p with wal := (abs p).wal ++ kept.flatten, tail := [], live := none } := by
      simp [abs, PhysicalState.walRows, PhysicalState.tailRows, List.flatten_append]
    rw [hEq]
    exact .next (.refl _) hStep
  | recover _ hNone =>
    exact .next (.refl _) (.restart (abs p) hNone)
  | beginClose closeSeq hOpen hEmpty hLive =>
    have hStep : Step (abs p) { abs p with closing := true } :=
      .beginClose (abs p) (by simp [abs, hOpen])
        (by simp [abs, PhysicalState.tailRows, hEmpty]) hLive
    have hEq : abs { p with checkpoint := { p.checkpoint with closingEnd := some closeSeq } } =
        { abs p with closing := true } := by
      simp [abs, PhysicalState.walRows, PhysicalState.tailRows]
    rw [hEq]
    exact .next (.refl _) hStep
  | hdbSeal hClose =>
    exact .next (.refl _) (.commit (abs p) (by simp [abs, hClose]))
  | finishClose rows nextDay nextFirst hClose hComm hSame hLive =>
    exact .next (.refl _) (.advance (abs p) rows (by simp [abs, hClose]) hComm hSame hLive)

private theorem steps_trans {Row : Type} {a b c : State Row}
    (h1 : Steps a b) (h2 : Steps b c) : Steps a c := by
  induction h2 with
  | refl => exact h1
  | next _ step ih => exact .next ih step

theorem physical_step_refines_recovery {Row : Type} {p q : PhysicalState Row}
    (h : PhysicalSteps p q) : Steps (abs p) (abs q) := by
  induction h with
  | refl => exact .refl _
  | next _ one ih => exact steps_trans ih (physical_step_refines_one one)

theorem physical_acknowledged_rows_survive {Row : Type} {p q : PhysicalState Row}
    (h : PhysicalSteps p q) (validReceipt : p.receipt ≤ (replay (abs p)).length) :
    Recovers (abs p) (abs q) :=
  acknowledged_rows_survive (physical_step_refines_recovery h) validReceipt

theorem torn_closing_journal_rejected_and_preserved
    (cp : SessionCheckpoint) (closeSeq : Int) (diskBytes : List Nat)
    (hClose : cp.closingEnd = some closeSeq)
    (hTorn : (Kgt2Header.scanBytes cp.day cp.firstSeq diskBytes).status = .torn) :
    recoverWal cp diskBytes = .rejected .incompleteClosingJournal diskBytes := by
  simp [recoverWal, hClose, hTorn]

theorem short_clean_closing_journal_rejected_and_preserved
    (cp : SessionCheckpoint) (closeSeq : Int) (diskBytes : List Nat)
    (hClose : cp.closingEnd = some closeSeq)
    (hClean : (Kgt2Header.scanBytes cp.day cp.firstSeq diskBytes).status = .clean)
    (hShort : (Kgt2Header.scanBytes cp.day cp.firstSeq diskBytes).nextSeq ≠ closeSeq) :
    recoverWal cp diskBytes =
      .rejected (.shortClosingWatermark closeSeq (Kgt2Header.scanBytes cp.day cp.firstSeq diskBytes).nextSeq)
        diskBytes := by
  simp [recoverWal, hClose, hClean, hShort]

theorem corrupt_journal_rejected_and_preserved
    (cp : SessionCheckpoint) (reason : Kgt2Header.CorruptReason) (diskBytes : List Nat)
    (hCorrupt : (Kgt2Header.scanBytes cp.day cp.firstSeq diskBytes).status = .corrupt reason) :
    recoverWal cp diskBytes = .rejected (.corrupt reason) diskBytes := by
  simp [recoverWal, hCorrupt]

theorem open_day_torn_tail_truncates_only_pending
    (cp : SessionCheckpoint) (durable : List Kgt2Header.EncodedBatch)
    (pending : Kgt2Header.EncodedBatch) (partialBytes : Nat)
    (hOpen : cp.closingEnd = none)
    (hDay : Kgt2Header.fitsWord 8 cp.day)
    (hStream : Kgt2Header.ValidStream cp.day cp.firstSeq (durable ++ [pending]))
    (hDurStream : Kgt2Header.ValidStream cp.day cp.firstSeq durable)
    (hPos : 0 < partialBytes)
    (hShort : partialBytes < JournalFrames.frameBytes pending.rows) :
    let durableBytes := Kgt2Header.encodedStream cp.day cp.firstSeq durable
    let fullBytes := Kgt2Header.encodedStream cp.day cp.firstSeq (durable ++ [pending])
    let diskBytes := fullBytes.take (durableBytes.length + partialBytes)
    recoverWal cp diskBytes =
      .ready durableBytes (Kgt2Header.expectedBatches cp.firstSeq durable)
        (cp.firstSeq + Int.ofNat (Kgt2Header.streamRows durable)) true := by
  dsimp only
  let durableBytes := Kgt2Header.encodedStream cp.day cp.firstSeq durable
  let fullBytes := Kgt2Header.encodedStream cp.day cp.firstSeq (durable ++ [pending])
  let cut := durableBytes.length + partialBytes
  have hAppend : fullBytes = durableBytes ++
      Kgt2Header.fullFrame cp.day (cp.firstSeq + Int.ofNat (Kgt2Header.streamRows durable)) pending.rows pending.payload := by
    simp [fullBytes, durableBytes, Kgt2Header.encodedStream_append, Kgt2Header.encodedStream]
  have hPendingLen : (Kgt2Header.fullFrame cp.day (cp.firstSeq + Int.ofNat (Kgt2Header.streamRows durable))
      pending.rows pending.payload).length ≥ JournalFrames.frameBytes pending.rows := by
    rw [Kgt2Header.full_frame_length]
    have hNeed : Kgt2Header.ValidBatch pending := by
      have hMem : ∀ (first : Int) (xs : List Kgt2Header.EncodedBatch),
          Kgt2Header.ValidStream cp.day first (xs ++ [pending]) →
          Kgt2Header.ValidBatch pending := by
        intro first xs hS
        induction xs generalizing first with
        | nil => exact hS.1
        | cons b _ ih => exact ih (first + b.rows) hS.2.2.2
      exact hMem cp.firstSeq durable hStream
    rw [hNeed.2.2, JournalFrames.frameBytes]
    exact Nat.le_refl _
  have hCutLe : cut ≤ fullBytes.length := by
    rw [hAppend, List.length_append]
    omega
  have hScan := Kgt2Header.scanBytes_encodedStream_cut cp.day cp.firstSeq (durable ++ [pending]) cut hDay hStream hCutLe
  have hCutEval := Kgt2Header.streamCut_append_pending cp.day cp.firstSeq durable pending partialBytes 0 []
    hDurStream hShort hPos
  rw [hCutEval] at hScan
  have hTakeBack : (fullBytes.take cut).take durableBytes.length = durableBytes := by
    rw [hAppend]
    have hMin : min cut durableBytes.length = durableBytes.length := Nat.min_eq_right (by omega)
    have hTakeTake : ∀ (xs : List Nat) (m n : Nat), (xs.take m).take n = xs.take (min m n) := by
      intro xs m n
      induction xs generalizing m n with
      | nil => simp
      | cons _ _ ih =>
        cases m with
        | zero => simp
        | succ m =>
          cases n with
          | zero => simp
          | succ n => simp [List.take, ih, Nat.succ_min_succ]
    rw [hTakeTake, hMin, List.take_left]
  dsimp only [cut, durableBytes, fullBytes] at hScan hTakeBack
  simp only [recoverWal, hOpen, hScan, Nat.zero_add, List.reverse_nil, List.nil_append, hTakeBack]

theorem hdb_seal_refines_commit
    (p : PhysicalState Archive.Trade) (closeSeq : Int)
    (rows : List Archive.Trade) (distinct : List Int) (out : Archive.Observation)
    (hClose : p.checkpoint.closingEnd = some closeSeq)
    (hAdmitted : Archive.expectedFor p.checkpoint.day p.checkpoint.firstSeq closeSeq = some out)
    (hObs : Archive.QueryAgreement rows distinct out) :
    PhysicalStep p { p with hdbCommitted := some p.walRows } ∧
      Step (abs p) { abs p with committed := some (abs p).wal } ∧
      (rows.filterMap Archive.Trade.seq).Perm
        ((List.range' p.checkpoint.firstSeq.toNat (closeSeq.toNat - p.checkpoint.firstSeq.toNat)).map Int.ofNat) := by
  have hCloseSome : p.checkpoint.closingEnd.isSome = true := by simp [hClose]
  have hPhys : PhysicalStep p { p with hdbCommitted := some p.walRows } := .hdbSeal p hCloseSome
  have hAbs : Step (abs p) { abs p with committed := some (abs p).wal } :=
    .commit (abs p) (by simp [abs, hCloseSome])
  have hPerm := (Archive.admitted_sql_observation_has_complete_interval
    p.checkpoint.day p.checkpoint.firstSeq closeSeq rows distinct out hAdmitted hObs).1
  exact ⟨hPhys, hAbs, hPerm⟩

def journalControlSource : String :=
  r#"(def (sym rewindLog) (fn 1 (params s) (locals f) (def (sym f) (sym s.file)) (def (sym s.phase) (str "closed")) (call (sym f) (elist (qsym seek) (num 0))) (def (sym s.next) (sym s.first)) (def (sym s.phase) (str "replay")) (elist (sym s.day) (sym s.first) (d ">" (sym s.closing) (m "-" (num 1))))))
(def (sym readBatch) (fn 2 (params s cursor) (locals f offset r) (call (sym require) (d "&" (d "~" (sym s.phase) (str "replay")) (call (sym sameCoordinate) (sym cursor) (sym s.next))) (str "unexpected replay cursor")) (def (sym s.phase) (str "closed")) (def (sym f) (sym s.file)) (def (sym offset) (call (sym f) (qsym pos))) (def (sym r) (call (sym frame) (sym f) (sym s.day) (sym cursor))) (cond (d "~" (str "batch") (d "@" (sym r) (num 0))) (call (fn 0 (def (sym s.next) (d "@" (sym r) (num 1))) (def (sym s.phase) (str "replay")) (d "@" (sym r) (num 2)))) (cond (d "~" (str "corrupt") (d "@" (sym r) (num 0))) (call (sym .err) (str "system") (d "@" (sym r) (num 1))) (call (fn 0 (cond (d "~" (str "torn") (d "@" (sym r) (num 0))) (call (fn 0 (call (sym require) (d "<" (sym s.closing) (num 0)) (str "incomplete closing journal")) (call (sym f) (elist (qsym truncate) (sym offset))) (call (sym f) (elist (qsym seek) (sym offset))))) (num 0)) (call (sym require) (d "|" (d "<" (sym s.closing) (num 0)) (d "~" (sym s.closing) (sym s.next))) (str "journal does not reach the closing watermark")) (call (sym f) (qsym sync)) (def (sym s.phase) (str "ready")) (list)))))))
(def (sym writeRecord) (fn 5 (params s first cols n end) (locals f header crc encoded checksummed written synced started) (def (sym started) (cond (sym s.profile) (call (sym .pc)) (num 0))) (def (sym header) (d "," (sym magic2) (d "," (call (sym .bpack) (num 8) (elist (sym s.day) (sym first))) (call (sym .bpack) (num 4) (m "," (sym n)))))) (def (sym encoded) (cond (sym s.profile) (call (sym .pc)) (num 0))) (def (sym crc) (call (sym .try) (fn 0 (call (sym .crc32) (num 8) (sym cols))) (list))) (cond (m "~" (d "@" (sym crc) (num 0))) (m "-" (num 1)) (call (fn 0 (def (sym header) (d "," (sym header) (call (sym .bpack) (num 4) (m "," (d "@" (sym crc) (num 1)))))) (def (sym header) (d "," (sym header) (call (sym .bpack) (num 4) (m "," (call (sym .crc32) (num 1) (sym header)))))) (def (sym checksummed) (cond (sym s.profile) (call (sym .pc)) (num 0))) (def (sym s.phase) (str "closed")) (def (sym f) (sym s.file)) (call (sym f) (elist (qsym write) (num 1) (sym header))) (call (sym f) (elist (qsym write) (num 8) (sym cols))) (def (sym written) (cond (sym s.profile) (call (sym .pc)) (num 0))) (call (sym f) (qsym sync)) (def (sym s.next) (sym end)) (def (sym s.phase) (str "ready")) (cond (sym s.profile) (call (fn 0 (def (sym synced) (call (sym .pc))) (call (sym .try) (fn 0 (call (sym .p) (call (sym .json) (elist (str "wal_us") (sym s.day) (sym first) (d "+" (num 32) (d "*" (num 32) (sym n))) (d "*" (num 1000000) (d "-" (sym encoded) (sym started))) (d "*" (num 1000000) (d "-" (sym checksummed) (sym encoded))) (d "*" (num 1000000) (d "-" (sym written) (sym checksummed))) (d "*" (num 1000000) (d "-" (sym synced) (sym written))))))) (list)))) (num 0)) (sym end))))))
(def (sym rollLog) (fn 4 (params s op day end) (locals db f newDay) (call (sym require) (d "&" (d "~" (sym s.phase) (str "ready")) (d "&" (call (sym sameCoordinate) (sym day) (sym s.day)) (d "&" (call (sym sameCoordinate) (sym end) (sym s.next)) (d ">" (sym end) (sym s.first))))) (str "unexpected rollover watermark")) (def (sym newDay) (call (sym .exactadd) (sym day) (num 1))) (call (sym .bpack) (num 8) (m "," (sym newDay))) (def (sym s.phase) (str "closed")) (def (sym db) (sym s.db)) (cond (d "~" (sym op) (qsym beginClose)) (call (fn 0 (call (sym db) (d "," (str "UPDATE session SET closing_end=") (m "$" (sym end)))) (def (sym s.closing) (sym end)))) (call (fn 0 (call (sym require) (call (sym sameCoordinate) (sym end) (sym s.closing)) (str "no matching close intent")) (def (sym f) (call (sym .bfile) (call (sym pathFor) (sym s.dir) (sym newDay)) (qsym create))) (call (sym require) (d "=" (num 0) (call (sym f) (qsym size))) (str "next day already contains trades")) (call (sym db) (d "," (str "UPDATE session SET closing_end=NULL,day=") (d "," (m "$" (sym newDay)) (d "," (str ",first_seq=") (m "$" (sym end)))))) (def (sym s.file) (sym f)) (def (sym s.day) (sym newDay)) (def (sym s.first) (sym end)) (def (sym s.closing) (m "-" (num 1)))))) (def (sym s.phase) (str "ready")) (sym end)))
"#

def hdbSealSource : String :=
  r#"(call (sym history) (str "CREATE TABLE IF NOT EXISTS trades(dayno BIGINT,seq BIGINT,ts BIGINT,sym BIGINT,px BIGINT,qty BIGINT)"))
(call (sym history) (str "CREATE TABLE IF NOT EXISTS closed_days(dayno BIGINT PRIMARY KEY,n BIGINT,first_seq BIGINT,last_seq BIGINT)"))
(call (sym history) (str "CREATE TABLE IF NOT EXISTS closing_quotes(dayno BIGINT,sym BIGINT,seq BIGINT,px BIGINT,PRIMARY KEY(dayno,sym))"))
(def (sym seal) (fn 3 (params day first stop) (locals n span found src reply problem) (def (sym n) (call (sym archiveCount) (sym day) (sym first) (sym stop))) (def (sym span) (elist (sym n) (sym first) (d "-" (sym stop) (num 1)))) (def (sym found) (call (sym archived) (sym day))) (cond (d "~" (sym span) (sym found)) (call (sym verifyArchive) (sym day) (sym first) (sym stop)) (call (fn 0 (cond (d "=" (num 0) (m "*" (sym found))) (num 1) (call (sym .err) (str "range") (str "conflicting archived session"))) (def (sym src) (d "," (str "read_parquet('transfer/day-") (d "," (call (sym num) (sym day)) (str ".parquet')")))) (call (sym history) (str "BEGIN")) (def (sym reply) (call (sym .try) (fn 0 (call (sym history) (d "," (str "INSERT INTO trades (dayno,seq,ts,sym,px,qty) SELECT ") (d "," (call (sym num) (sym day)) (d "," (str ",archive_integer(seq),archive_integer(ts),archive_integer(sym),archive_integer(px),archive_integer(qty) FROM ") (sym src))))) (call (sym verifyArchive) (sym day) (sym first) (sym stop)) (call (sym history) (d "," (str "INSERT INTO closing_quotes SELECT dayno,sym,max(seq),arg_max_null(px,seq) FROM trades WHERE dayno=") (d "," (call (sym num) (sym day)) (str " GROUP BY dayno,sym")))) (call (sym history) (d "," (str "INSERT INTO closed_days VALUES (") (d "," (call (sym num) (sym day)) (d "," (str ",") (d "," (call (sym num) (sym n)) (d "," (str ",") (d "," (call (sym num) (sym first)) (d "," (str ",") (d "," (call (sym num) (d "-" (sym stop) (num 1))) (str ")")))))))))) (call (sym history) (str "COMMIT")) (sym stop)) (list))) (cond (d "@" (sym reply) (num 0)) (sym stop) (call (fn 0 (def (sym problem) (d "@" (sym reply) (num 1))) (call (sym history) (str "ROLLBACK")) (call (sym .err) (d "@" (sym problem) (str "kind")) (d "@" (sym problem) (str "message")))))))))))
"#

theorem journal_control_matches_snapshot :
    journalControlSource = include_str "RecoveryJournalControl.ast" := rfl

theorem hdb_seal_matches_snapshot :
    hdbSealSource = include_str "HdbSealControl.ast" := rfl

end KlongSpec.Recovery
