import Init

namespace KlongSpec.Postings

structure Leg where
  account : Nat
  currency : Nat
  units : Int
  deriving DecidableEq

def net (currency : Nat) : List Leg → Int
  | [] => 0
  | leg :: rest =>
    (if leg.currency = currency then leg.units else 0) + net currency rest

def Balanced (legs : List Leg) : Prop := ∀ currency, net currency legs = 0

-- Only currencies present in this finite posting need to be checked.
def balancesByCurrency (legs : List Leg) : Bool :=
  legs.all (fun leg => decide (net leg.currency legs = 0))

private theorem absent_currency (currency : Nat) (legs : List Leg)
    (absent : ∀ leg ∈ legs, leg.currency ≠ currency) : net currency legs = 0 := by
  induction legs with
  | nil => rfl
  | cons head tail ih =>
    have h := absent head List.mem_cons_self
    have t := ih (fun leg hm => absent leg (List.mem_cons_of_mem head hm))
    simp [net, h, t]

theorem balancesByCurrency_iff (legs : List Leg) :
    balancesByCurrency legs = true ↔ Balanced legs := by
  simp only [balancesByCurrency, List.all_eq_true, decide_eq_true_eq]
  constructor
  · intro checks currency
    by_cases present : ∃ leg ∈ legs, leg.currency = currency
    · obtain ⟨leg, hm, rfl⟩ := present
      exact checks leg hm
    · exact absent_currency currency legs (fun leg hm h => present ⟨leg, hm, h⟩)
  · intro balanced leg _
    exact balanced leg.currency

instance (legs : List Leg) : Decidable (Balanced legs) :=
  decidable_of_iff (balancesByCurrency legs = true) (balancesByCurrency_iff legs)

-- The identity is also the receipt. Each accepted identity stores its original legs.
abbrev Book := Nat → Option (List Leg)

inductive Reply where
  | receipt (id : Nat)
  | conflict
  | rejected
  deriving DecidableEq

-- Authorization is an input. Currency balance is decided by the verified finite check.
def submit (book : Book) (id : Nat) (legs : List Leg) (authorized : Bool) :
    Reply × Book :=
  if authorized then
    match book id with
    | some prior =>
      (if prior = legs then .receipt id else .conflict, book)
    | none =>
      if Balanced legs then
        (.receipt id, fun key => if key = id then some legs else book key)
      else (.rejected, book)
  else (.rejected, book)

theorem insert_once (book : Book) (id : Nat) (legs : List Leg)
    (fresh : book id = none) (balanced : Balanced legs) :
    let (reply, next) := submit book id legs true
    reply = .receipt id ∧ next id = some legs ∧
      (∀ key, key ≠ id → next key = book key) ∧
      submit next id legs true = (.receipt id, next) := by
  simp +contextual [submit, fresh, balanced]

theorem reject_reuse (book : Book) (id : Nat) (prior legs : List Leg)
    (used : book id = some prior) (different : prior ≠ legs) :
    submit book id legs true = (.conflict, book) := by
  simp [submit, used, different]

theorem reject_unbalanced (book : Book) (id : Nat) (legs : List Leg)
    (fresh : book id = none) (bad : ¬ Balanced legs) :
    submit book id legs true = (.rejected, book) := by
  simp [submit, fresh, bad]

theorem reject_unauthorized (book : Book) (id : Nat) (legs : List Leg) :
    submit book id legs false = (.rejected, book) := by
  simp [submit]

structure Request where
  id : Nat
  legs : List Leg
  authorized : Bool

-- An independent reading of the transaction history for one identity.
def eligible (key : Nat) (r : Request) : Option (List Leg) :=
  if key = r.id ∧ r.authorized = true ∧ Balanced r.legs then some r.legs else none

def firstEligible (key : Nat) : List Request → Option (List Leg)
  | [] => none
  | r :: rest => (eligible key r).orElse (fun _ => firstEligible key rest)

def replay (book : Book) : List Request → Book
  | [] => book
  | r :: rest => replay (submit book r.id r.legs r.authorized).2 rest

private theorem submit_lookup (book : Book) (key : Nat) (r : Request) :
    (submit book r.id r.legs r.authorized).2 key =
      (book key).orElse (fun _ => eligible key r) := by
  classical
  obtain ⟨id, legs, auth⟩ := r
  by_cases same : key = id
  · subst key
    cases auth <;> cases h : book id <;> by_cases bal : Balanced legs <;>
      simp [submit, eligible, h, bal, Option.orElse]
  · cases auth <;> cases h : book id <;> cases k : book key <;> by_cases bal : Balanced legs <;>
      simp [submit, eligible, h, k, same, bal, Option.orElse]

-- Existing identities are immutable. An absent one contains exactly the first
-- authorized, balanced payload for that identity in the entire ordered history.
theorem replay_lookup (book : Book) (key : Nat) (history : List Request) :
    replay book history key = (book key).orElse (fun _ => firstEligible key history) := by
  induction history generalizing book with
  | nil => cases h : book key <;> simp [replay, h, firstEligible, Option.orElse]
  | cons r rest ih =>
    rw [replay, ih, submit_lookup, firstEligible]
    cases book key <;> cases eligible key r <;> rfl

theorem immutable_across_replay (stored : book key = some legs) (history : List Request) :
    replay book history key = some legs := by
  simp [replay_lookup, stored, Option.orElse]

theorem empty_replay_reconciles (key : Nat) (history : List Request) :
    replay (fun _ => none) history key = firstEligible key history := by
  simp [replay_lookup, Option.orElse]

theorem first_has_authorized_source (found : firstEligible key history = some legs) :
    ∃ r ∈ history, key = r.id ∧ r.authorized = true ∧ Balanced r.legs ∧ r.legs = legs := by
  classical
  induction history with
  | nil => simp [firstEligible] at found
  | cons r rest ih =>
    by_cases ok : key = r.id ∧ r.authorized = true ∧ Balanced r.legs
    · simp [firstEligible, eligible, ok, Option.orElse] at found
      exact ⟨r, List.mem_cons_self, ok.1, ok.2.1, ok.2.2, found⟩
    · simp [firstEligible, eligible, ok, Option.orElse] at found
      obtain ⟨s, member, authorized⟩ := ih found
      exact ⟨s, List.mem_cons_of_mem r member, authorized⟩

theorem replay_append (book : Book) (first second : List Request) :
    replay book (first ++ second) = replay (replay book first) second := by
  induction first generalizing book with
  | nil => rfl
  | cons r rest ih => exact ih _

-- Retrying an entire input stream after losing acknowledgments preserves the
-- book, including when that stream contains unauthorised or conflicting requests.
theorem replay_idempotent (book : Book) (history : List Request) :
    replay book (history ++ history) = replay book history := by
  rw [replay_append]
  funext key
  rw [replay_lookup, replay_lookup]
  cases book key <;> cases firstEligible key history <;> rfl

-- Submissions on distinct identities can exchange places in a serial history.
-- Same-identity submissions remain ordered by first eligibility.
theorem distinct_id_commute (book : Book) (a b : Request) (distinct : a.id ≠ b.id) :
    replay book [a, b] = replay book [b, a] := by
  funext key
  rw [replay_lookup, replay_lookup]
  by_cases ha : key = a.id
  · have hb : key ≠ b.id := fun h => distinct (ha.symm.trans h)
    have ineligible : eligible key b = none := by simp [eligible, hb]
    simp [firstEligible, ineligible, Option.orElse]
  · have ineligible : eligible key a = none := by simp [eligible, ha]
    simp [firstEligible, ineligible, Option.orElse]

theorem swap_in_history (book : Book) (before after : List Request)
    (a b : Request) (distinct : a.id ≠ b.id) :
    replay book ((before ++ [a,b]) ++ after) = replay book ((before ++ [b,a]) ++ after) := by
  simp only [replay_append]
  rw [distinct_id_commute _ a b distinct]

-- A scheduler may interleave different identities. Reconciliation preserves
-- the order of requests within each identity, including conflicting retries.
def forIdentity (key : Nat) (history : List Request) : List Request :=
  history.filter (fun r => decide (r.id = key))

theorem firstEligible_project (key : Nat) (history : List Request) :
    firstEligible key (forIdentity key history) = firstEligible key history := by
  induction history with
  | nil => rfl
  | cons r rest ih =>
    by_cases h : r.id = key
    · simp [forIdentity, h, firstEligible] at ih ⊢
      rw [ih]
    · have missed : eligible key r = none := by simp [eligible, Ne.symm h]
      simpa [forIdentity, h, firstEligible, missed, Option.orElse] using ih

theorem replay_same_serialization (book : Book) (left right : List Request)
    (same : ∀ key, forIdentity key left = forIdentity key right) :
    replay book left = replay book right := by
  funext key
  rw [replay_lookup, replay_lookup, ← firstEligible_project key left,
    same, firstEligible_project]

-- The reply to this particular invocation only depends on earlier requests
-- for its own identity. This covers rejected, conflicting and identical retries.
theorem reply_same_prefix (book : Book) (left right : List Request) (r : Request)
    (same : forIdentity r.id left = forIdentity r.id right) :
    (submit (replay book left) r.id r.legs r.authorized).1 =
      (submit (replay book right) r.id r.legs r.authorized).1 := by
  have stored : replay book left r.id = replay book right r.id := by
    rw [replay_lookup, replay_lookup, ← firstEligible_project r.id left, same,
      firstEligible_project]
  cases auth : r.authorized <;> cases entry : replay book right r.id <;>
    by_cases bal : Balanced r.legs <;> simp [submit, stored, entry, bal]

-- Reading any accepted identity from an initially empty book gives legs that
-- balance in every currency, including after conflict, rejection and retry.
theorem recovered_currency_balance (history : List Request) (key currency : Nat)
    (stored : replay (fun _ => none) history key = some legs) :
    net currency legs = 0 := by
  rw [empty_replay_reconciles] at stored
  obtain ⟨r, _, _, _, balance, rfl⟩ := first_has_authorized_source stored
  exact balance currency

-- A fee-free, same-currency transfer already denominated in the booking unit.
def transfer (source destination currency amount : Nat) : List Leg :=
  [⟨source, currency, -(amount : Int)⟩, ⟨destination, currency, amount⟩]

def accountNet (account currency : Nat) : List Leg → Int
  | [] => 0
  | leg :: rest =>
    (if leg.account = account ∧ leg.currency = currency then leg.units else 0) +
      accountNet account currency rest

-- The portfolio view names each posting identity once. A missing entry
-- contributes zero; each stored leg contributes in its own booking unit.
def contribution (book : Book) (account currency key : Nat) : Int :=
  ((book key).map (accountNet account currency)).getD 0

def accountBalance (book : Book) (account currency : Nat) (keys : List Nat) : Int :=
  (keys.map (contribution book account currency)).sum

private theorem single_identity_change (before after : Nat → Int) (id : Nat)
    (others : ∀ key, key ≠ id → after key = before key)
    (keys : List Nat) (distinct : keys.Nodup) :
    (keys.map after).sum = (keys.map before).sum +
      (if id ∈ keys then after id - before id else 0) := by
  induction keys with
  | nil => simp
  | cons key keys ih =>
    obtain ⟨absent, rest⟩ := List.nodup_cons.mp distinct
    simp only [List.map_cons, List.sum_cons, List.mem_cons]
    rw [ih rest]
    by_cases hit : key = id
    · subst key
      simp [absent]
      omega
    · rw [others key hit]
      simp [Ne.symm hit, Int.add_assoc]

-- An authorized retry may produce a second receipt for the same identity.
-- Its contribution to the account total changes only on the first admission.
theorem submit_account_balance (book : Book) (r : Request) (account currency : Nat)
    (keys : List Nat) (distinct : keys.Nodup) :
    let next := (submit book r.id r.legs r.authorized).2
    accountBalance next account currency keys = accountBalance book account currency keys +
      (if r.id ∈ keys ∧ book r.id = none ∧ r.authorized = true ∧ Balanced r.legs
       then accountNet account currency r.legs else 0) := by
  let next := (submit book r.id r.legs r.authorized).2
  have same : ∀ key, key ≠ r.id →
      contribution next account currency key = contribution book account currency key := by
    intro key other
    cases prior : book key <;> simp [contribution, next, submit_lookup, eligible, other, prior, Option.orElse]
  have change := single_identity_change (contribution book account currency)
    (contribution next account currency) r.id same keys distinct
  change (keys.map (contribution next account currency)).sum = _
  rw [change]
  unfold accountBalance
  congr 1
  by_cases present : r.id ∈ keys
  · cases old : book r.id <;> cases auth : r.authorized <;> by_cases bal : Balanced r.legs <;>
      simp [contribution, next, submit, old, auth, bal, present]
  · simp [present]

theorem transfer_balances (source destination currency amount : Nat) :
    Balanced (transfer source destination currency amount) := by
  intro c
  by_cases h : currency = c <;> simp [transfer, net, h] <;> omega

-- Check the debit and credit against the originating instruction. Swapping
-- accounts would satisfy currency balance alone and would fail this theorem.
theorem transfer_effect (source destination currency amount account c : Nat)
    (distinct : source ≠ destination) :
    accountNet account c (transfer source destination currency amount) =
      if c ≠ currency then 0 else
        if account = source then -(amount : Int) else
          if account = destination then amount else 0 := by
  by_cases hc : c = currency <;> by_cases hs : account = source <;>
    by_cases hd : account = destination <;> simp_all [transfer, accountNet, eq_comm]

-- A successful fresh submission stores exactly the approved instruction's
-- legs. Later requests leave its projected account effects intact.
theorem stored_transfer_effect (book : Book) (id source destination currency amount : Nat)
    (fresh : book id = none) (distinct : source ≠ destination)
    (later : List Request) (account c : Nat) :
    let legs := transfer source destination currency amount
    let (reply, next) := submit book id legs true
    reply = .receipt id ∧
      ((replay next later id).map (accountNet account c)) =
        some (if c ≠ currency then 0 else
          if account = source then -(amount : Int) else
            if account = destination then amount else 0) := by
  obtain ⟨receipt, stored, _, _⟩ := insert_once book id _
    fresh (transfer_balances source destination currency amount)
  exact ⟨receipt, by rw [immutable_across_replay stored later]; simp [transfer_effect, distinct]⟩

-- A scheduler must retain same-identity order. Both transfers balance, yet
-- committing the other payload first changes the receipt on retry into a conflict.
example :
    let a : Request := ⟨7, transfer 1 2 0 10, true⟩
    let b : Request := ⟨7, transfer 1 3 0 10, true⟩
    (submit (replay (fun _ => none) [a,b]) 7 a.legs true).1 = .receipt 7 ∧
    (submit (replay (fun _ => none) [b,a]) 7 a.legs true).1 = .conflict := by decide

-- Two receipts for the original transfer and a distinct return of 50 cents.
example :
    let posted : Request := ⟨7, transfer 1 2 0 1250, true⟩
    let returned : Request := ⟨8, transfer 2 1 0 50, true⟩
    let book := replay (fun _ => none) [posted, posted, returned]
    accountBalance book 1 0 [7, 8] = -1200 ∧ accountBalance book 2 0 [7, 8] = 1200 := by decide

-- Opposite amounts in different currencies must never offset each other.
example : (submit (fun _ => none) 7 [⟨1, 0, 10⟩, ⟨2, 1, -10⟩] true).1 = .rejected := by decide
example : (submit (fun _ => none) 7
    [⟨1, 0, 9223372036854775808⟩, ⟨2, 0, -9223372036854775808⟩] true).1 = .receipt 7 := by decide

private theorem sum_zero_accounts (accounts : List Nat) :
    (accounts.map (fun _ => (0 : Int))).sum = 0 := by
  induction accounts with
  | nil => rfl
  | cons a rest ih => simp [ih]

private theorem sum_projections (xs : List Nat) (f g : Nat → Int) :
    (xs.map (fun x => f x + g x)).sum = (xs.map f).sum + (xs.map g).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; omega

private theorem one_account (accounts : List Nat) (id : Nat) (units : Int)
    (once : accounts.Nodup) :
    (accounts.map (fun a => if id = a then units else 0)).sum =
      if id ∈ accounts then units else 0 := by
  induction accounts with
  | nil => simp
  | cons a rest ih =>
    obtain ⟨absent, uniq⟩ := List.nodup_cons.mp once
    simp only [List.map_cons, List.sum_cons, List.mem_cons, ih uniq]
    by_cases h : id = a <;> simp_all

-- Reconcile the sums taken by individual accounts to the independent
-- per-currency net, even when a posting has several legs on the same account.
theorem sum_account_legs (accounts : List Nat) (currency : Nat) (legs : List Leg)
    (once : accounts.Nodup) (covers : ∀ l ∈ legs, l.account ∈ accounts) :
    (accounts.map (fun a => accountNet a currency legs)).sum = net currency legs := by
  induction legs with
  | nil => simp [accountNet, net, sum_zero_accounts]
  | cons leg rest ih =>
    have inAccounts := covers leg List.mem_cons_self
    have tail := ih (fun l hl => covers l (List.mem_cons_of_mem leg hl))
    simp only [accountNet, net, sum_projections, tail]
    by_cases hc : leg.currency = currency
    · simp [hc, one_account accounts leg.account leg.units once, inAccounts]
    · simp [hc, sum_zero_accounts]

-- A portfolio listing all participating accounts reconciles to zero in
-- each currency for the selected posting identities. Only admitted legs
-- need to be covered by the account list.
theorem replay_balances_reconcile (history : List Request) (currency : Nat)
    (accounts keys : List Nat) (accountsOnce : accounts.Nodup)
    (covers : ∀ key ∈ keys, ∀ legs, replay (fun _ => none) history key = some legs →
      ∀ leg ∈ legs, leg.account ∈ accounts) :
    (accounts.map (fun a => accountBalance (replay (fun _ => none) history) a currency keys)).sum = 0 := by
  induction keys with
  | nil => simp [accountBalance, sum_zero_accounts]
  | cons key keys ih =>
    let book := replay (fun _ => none) history
    change (accounts.map (fun a => contribution book a currency key + accountBalance book a currency keys)).sum = 0
    rw [sum_projections]
    change _ + (accounts.map (fun a => accountBalance (replay (fun _ => none) history) a currency keys)).sum = 0
    rw [ih (fun k hk => covers k (List.mem_cons_of_mem key hk)), Int.add_zero]
    cases h : book key with
    | none => simp [contribution, h, sum_zero_accounts]
    | some legs =>
      have first : firstEligible key history = some legs := by
        rw [← empty_replay_reconciles]; exact h
      obtain ⟨r, _, _, _, bal, same⟩ := first_has_authorized_source first
      subst legs
      simpa [contribution, h] using
        (sum_account_legs accounts currency r.legs accountsOnce (covers key List.mem_cons_self r.legs h)).trans (bal currency)

-- Omitting the credited account leaves the debit visible in isolation.
example :
    let book := replay (fun _ => none) [⟨7, transfer 1 2 0 1250, true⟩]
    accountBalance book 1 0 [7] = -1250 := by decide

end KlongSpec.Postings
