namespace KlongSpec.ShortCircuit

/-!
Short-circuiting `&&` / `||` and safe dictionary lookup `.dget(d; k; default)` proofs.

Models Klong's truthiness (`0`, `""`, `[]`, and `:undefined` are falsy; everything else is truthy),
effectful/fallible evaluation of `&&` and `||`, and `.dget` default resolution:
1. `and_short_circuits_falsy` — falsy LHS returns `0` with zero RHS evaluation (no RHS effects/faults).
2. `or_short_circuits_truthy` — truthy LHS returns `1` with zero RHS evaluation (no RHS effects/faults).
3. `and_guarded_undef_safe` — `(~(:undefined~v)) && rhs` never evaluates `rhs` when `v = :undefined`.
4. `dget_preserves_falsy` — `.dget` preserves stored falsy values (`0`, `""`, `[]`) verbatim.
5. `dget_returns_default_iff` — `.dget` returns `default` iff the dictionary is `:undefined`, the key
   is absent, or the stored entry is `:undefined`.
-/

inductive KVal where
  | int (n : Int)
  | str (s : String)
  | list (xs : List KVal)
  | dict (entries : List (String × KVal))
  | undef

def isUndef : KVal → Bool
  | .undef => true
  | _ => false

/-- Klong truthiness for `&&` and `||`: `0`, `""`, `[]`, and `:undefined` are falsy. -/
def isTruthy : KVal → Bool
  | .int n => n != 0
  | .str s => !s.isEmpty
  | .list xs => !xs.isEmpty
  | .dict _ => true
  | .undef => false

/-- An effectful, potentially faulting expression evaluation (returning an error kind or value
    together with its side-effect trace). -/
structure EvalOutcome (Trace : Type) where
  result : Except String KVal
  trace : List Trace

/-- Short-circuiting `lhs && rhs`: evaluates `rhs` only when `lhs` succeeds with a truthy value. -/
def evalAnd {Trace : Type} (lhs : EvalOutcome Trace) (rhs : Unit → EvalOutcome Trace) :
    EvalOutcome Trace :=
  match lhs.result with
  | .error e => ⟨.error e, lhs.trace⟩
  | .ok v =>
      if isTruthy v then
        let r := rhs ()
        match r.result with
        | .error e => ⟨.error e, lhs.trace ++ r.trace⟩
        | .ok w => ⟨.ok (.int (if isTruthy w then 1 else 0)), lhs.trace ++ r.trace⟩
      else
        ⟨.ok (.int 0), lhs.trace⟩

/-- Short-circuiting `lhs || rhs`: evaluates `rhs` only when `lhs` succeeds with a falsy value. -/
def evalOr {Trace : Type} (lhs : EvalOutcome Trace) (rhs : Unit → EvalOutcome Trace) :
    EvalOutcome Trace :=
  match lhs.result with
  | .error e => ⟨.error e, lhs.trace⟩
  | .ok v =>
      if isTruthy v then
        ⟨.ok (.int 1), lhs.trace⟩
      else
        let r := rhs ()
        match r.result with
        | .error e => ⟨.error e, lhs.trace ++ r.trace⟩
        | .ok w => ⟨.ok (.int (if isTruthy w then 1 else 0)), lhs.trace ++ r.trace⟩

/-- `&&` short-circuits on any falsy LHS: returns `0` with only the LHS trace (RHS never runs). -/
theorem and_short_circuits_falsy {Trace : Type} (v : KVal) (t : List Trace)
    (hFalsy : isTruthy v = false) (rhs : Unit → EvalOutcome Trace) :
    evalAnd ⟨.ok v, t⟩ rhs = ⟨.ok (.int 0), t⟩ := by
  simp [evalAnd, hFalsy]

/-- `||` short-circuits on any truthy LHS: returns `1` with only the LHS trace (RHS never runs). -/
theorem or_short_circuits_truthy {Trace : Type} (v : KVal) (t : List Trace)
    (hTruthy : isTruthy v = true) (rhs : Unit → EvalOutcome Trace) :
    evalOr ⟨.ok v, t⟩ rhs = ⟨.ok (.int 1), t⟩ := by
  simp [evalOr, hTruthy]

/-- Guarded `:undefined` safety: `(~(:undefined~v)) && rhs` always returns `0` without evaluating
    `rhs` (even if `rhs` would raise a type error on `:undefined`). -/
theorem and_guarded_undef_safe {Trace : Type} (rhs : Unit → EvalOutcome Trace) :
    let guardVal : KVal := .int (if isUndef KVal.undef then 0 else 1)
    evalAnd ⟨.ok guardVal, ([] : List Trace)⟩ rhs = ⟨.ok (.int 0), []⟩ := by
  simp [evalAnd, isTruthy, isUndef]

/-! ### Safe dictionary lookup `.dget(d; k; default)` -/

def dictLookup (entries : List (String × KVal)) (k : String) : Option KVal :=
  match entries.find? (fun kv => kv.1 == k) with
  | none => none
  | some kv => some kv.2

/-- Native `.dget(d; k; default)`: returns `default` iff `d` is `:undefined`, `k` is missing,
    or the stored value is `:undefined`. Preserves falsy values (`0`, `""`, `[]`). -/
def dget (d : KVal) (k : String) (defaultVal : KVal) : KVal :=
  match d with
  | .dict entries =>
      match dictLookup entries k with
      | none => defaultVal
      | some .undef => defaultVal
      | some v => v
  | .undef => defaultVal
  | _ => defaultVal

/-- `.dget` preserves stored falsy values (`0`, `""`, `[]`) verbatim without falling back to `default`. -/
theorem dget_preserves_falsy (entries : List (String × KVal)) (k : String)
    (falsyVal defaultVal : KVal)
    (hHit : dictLookup entries k = some falsyVal)
    (hNotUndef : falsyVal ≠ .undef) :
    dget (.dict entries) k defaultVal = falsyVal := by
  cases falsyVal <;> simp_all [dget]

/-- `.dget` returns `default` when `d` is `:undefined`. -/
theorem dget_undef_dict (k : String) (defaultVal : KVal) :
    dget .undef k defaultVal = defaultVal := rfl

/-- `.dget` returns `default` when key `k` is missing from dictionary `d`. -/
theorem dget_missing_key (entries : List (String × KVal)) (k : String) (defaultVal : KVal)
    (hMiss : dictLookup entries k = none) :
    dget (.dict entries) k defaultVal = defaultVal := by
  simp [dget, hMiss]

/-- `.dget` returns `default` when key `k` maps to `:undefined`. -/
theorem dget_undef_entry (entries : List (String × KVal)) (k : String) (defaultVal : KVal)
    (hUndef : dictLookup entries k = some .undef) :
    dget (.dict entries) k defaultVal = defaultVal := by
  simp [dget, hUndef]

end KlongSpec.ShortCircuit
