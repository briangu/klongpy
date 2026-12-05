namespace KlongSpec.LocalScope

/-!
Block-local binding (`:<`) non-interference and rollback proofs.

Models Klong's runtime scope stack (`globals` plus a list of active function call `frames`,
innermost first) and compares `:<` (Define-Local, which binds strictly in the innermost active
frame) against `::` (Define, which writes to globals when no local exists).

Key guarantees proven here:
1. `defineLocal_preserves_globals` — `name:<val` inside any function frame never mutates globals.
2. `defineLocal_preserves_outer_frames` — `name:<val` never mutates any enclosing caller frame.
3. `defineLocal_lookup_hits_local` — immediately after `name:<val`, `lookup name` returns `some val`.
4. `defineLocal_pop_restores_caller` — popping the callee frame after any sequence of `:<` bindings
   restores the exact caller environment (zero leakage across calls).
5. `destructureLocal_transactional` — multi-name `[a b ...]:<vals` leaves `globals` and all outer
   frames untouched on both success and length-mismatch failure (and leaves the current frame
   completely untouched on failure).
-/

section
variable {Name Val : Type} [DecidableEq Name]

abbrev Env (Name Val : Type) := Name → Option Val

def envSet (e : Env Name Val) (k : Name) (v : Val) : Env Name Val :=
  fun n => if n = k then some v else e n

structure State (Name Val : Type) where
  globals : Env Name Val
  frames : List (Env Name Val)

def lookupFrames : List (Env Name Val) → Name → Option Val
  | [], _ => none
  | f :: fs, k =>
      match f k with
      | some v => some v
      | none => lookupFrames fs k

def lookup (st : State Name Val) (k : Name) : Option Val :=
  match lookupFrames st.frames k with
  | some v => some v
  | none => st.globals k

/-- Push a fresh empty function call frame onto the stack. -/
def pushFrame (st : State Name Val) : State Name Val :=
  { st with frames := (fun _ => none) :: st.frames }

/-- Pop the innermost function call frame when returning to the caller. -/
def popFrame (st : State Name Val) : State Name Val :=
  match st.frames with
  | [] => st
  | _ :: outer => { st with frames := outer }

/-- Block-local binding `k:<v`: binds strictly in the top active frame (or globals at top level). -/
def defineLocal (st : State Name Val) (k : Name) (v : Val) : State Name Val :=
  match st.frames with
  | [] => { st with globals := envSet st.globals k v }
  | top :: outer => { st with frames := envSet top k v :: outer }

/-- Execute a sequence of block-local bindings inside a function body. -/
def defineLocalMany (st : State Name Val) (bindings : List (Name × Val)) : State Name Val :=
  bindings.foldl (fun s kv => defineLocal s kv.1 kv.2) st

/-- Transactional multi-name local destructuring `[k1 k2 ...]:<vals`.
    Fails cleanly (`none`) without modifying any frame if lengths disagree. -/
def destructureLocal (st : State Name Val) (names : List Name) (vals : List Val) :
    Option (State Name Val) :=
  if names.length = vals.length then
    some (defineLocalMany st (names.zip vals))
  else
    none

/-- `k:<v` inside any active function frame leaves `globals` untouched. -/
theorem defineLocal_preserves_globals (st : State Name Val) (top : Env Name Val)
    (outer : List (Env Name Val)) (hFrames : st.frames = top :: outer) (k : Name) (v : Val) :
    (defineLocal st k v).globals = st.globals := by
  simp [defineLocal, hFrames]

/-- `k:<v` inside any active function frame leaves all enclosing caller frames untouched. -/
theorem defineLocal_preserves_outer_frames (st : State Name Val) (top : Env Name Val)
    (outer : List (Env Name Val)) (hFrames : st.frames = top :: outer) (k : Name) (v : Val) :
    (defineLocal st k v).frames.tail = outer := by
  simp [defineLocal, hFrames]

/-- Immediately after `k:<v` in an active frame, `lookup` resolves `k` to `some v`. -/
theorem defineLocal_lookup_hits_local (st : State Name Val) (top : Env Name Val)
    (outer : List (Env Name Val)) (hFrames : st.frames = top :: outer) (k : Name) (v : Val) :
    lookup (defineLocal st k v) k = some v := by
  simp [defineLocal, hFrames, lookup, lookupFrames, envSet]

/-- `k:<v` does not affect lookups of any other name `other ≠ k`. -/
theorem defineLocal_lookup_other (st : State Name Val) (top : Env Name Val)
    (outer : List (Env Name Val)) (hFrames : st.frames = top :: outer)
    (k other : Name) (hNe : other ≠ k) (v : Val) :
    lookup (defineLocal st k v) other = lookup st other := by
  simp [defineLocal, hFrames, lookup, lookupFrames, envSet, hNe]

private theorem defineLocalMany_preserves_shape (st : State Name Val) (top : Env Name Val)
    (outer : List (Env Name Val)) (hFrames : st.frames = top :: outer)
    (bindings : List (Name × Val)) :
    (defineLocalMany st bindings).globals = st.globals ∧
    ∃ top', (defineLocalMany st bindings).frames = top' :: outer := by
  induction bindings generalizing st top with
  | nil => exact ⟨rfl, top, hFrames⟩
  | cons kv rest ih =>
    have hNext : (defineLocal st kv.1 kv.2).frames = envSet top kv.1 kv.2 :: outer := by
      simp [defineLocal, hFrames]
    have hGlob : (defineLocal st kv.1 kv.2).globals = st.globals := by
      simp [defineLocal, hFrames]
    obtain ⟨hG, top', hF⟩ := ih (defineLocal st kv.1 kv.2) (envSet top kv.1 kv.2) hNext
    exact ⟨by rw [defineLocalMany, List.foldl_cons, ← defineLocalMany, hG, hGlob],
           top', by simpa [defineLocalMany] using hF⟩

/-- Non-interference across function calls: pushing a frame, running any sequence of `:<` bindings,
    and popping the frame restores the exact caller state (globals + all outer frames). -/
theorem defineLocalMany_pop_restores_caller (caller : State Name Val)
    (bindings : List (Name × Val)) :
    popFrame (defineLocalMany (pushFrame caller) bindings) = caller := by
  obtain ⟨hG, top', hF⟩ :=
    defineLocalMany_preserves_shape (pushFrame caller) (fun _ => none) caller.frames rfl bindings
  cases caller with
  | mk g fs =>
    simp only [popFrame, hF]
    simp only [pushFrame] at hG
    exact congrArg (fun g' => State.mk g' fs) hG

/-- Transactional local destructuring: on success, globals and outer frames are unchanged;
    on length mismatch, `destructureLocal` returns `none` (no partial writes). -/
theorem destructureLocal_preserves_globals_and_outer (st : State Name Val) (top : Env Name Val)
    (outer : List (Env Name Val)) (hFrames : st.frames = top :: outer)
    (names : List Name) (vals : List Val) :
    match destructureLocal st names vals with
    | none => names.length ≠ vals.length
    | some st' => st'.globals = st.globals ∧ st'.frames.tail = outer := by
  unfold destructureLocal
  by_cases hLen : names.length = vals.length
  · simp only [hLen, ↓reduceIte]
    obtain ⟨hG, top', hF⟩ := defineLocalMany_preserves_shape st top outer hFrames (names.zip vals)
    exact ⟨hG, by simp [hF]⟩
  · simp [hLen]

end
end KlongSpec.LocalScope
