//! Interned symbols. Names and operator glyphs share one table.
#[cfg(feature = "diag")]
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct SymId(pub u32);

/// Reserved by the module link cache to represent no symbol.
pub(crate) const NO_SYMBOL: u32 = u32::MAX;

impl SymId {
    fn for_new_name(index: usize) -> Option<Self> {
        let id = u32::try_from(index).ok()?;
        (id != NO_SYMBOL).then_some(Self(id))
    }
}

pub const X: SymId = SymId(0);
pub const Y: SymId = SymId(1);
pub const Z: SymId = SymId(2);
pub const DOT_F: SymId = SymId(3);
/// Symbols 0..RESERVED are x, y, z and .f; the operator glyphs of `ops::OPS` follow, in order.
pub const FIRST_OP: u32 = 4;

#[cfg(feature = "diag")]
/// What the parser accepted at strict level 0 that it should not have (KlongPy's `KlongSyntaxWarning`): the input still means what it
/// always meant. At level 1 and above the same condition is a syntax error with the same message and hint.
pub struct Warning {
    /// The condition: `trailing-input`, `stray-closer`, `missing-operand`, `unterminated-string`, `unterminated-list`,
    /// `unterminated-dict`, `unterminated-comment` or `not-a-destructuring`.
    pub code: &'static str,
    pub message: String,
    /// What happens to the input (it is part of the warning text, after a `; `).
    pub note: Option<String>,
    pub hint: Option<String>,
    pub span: crate::error::Span,
    pub source: Option<Rc<crate::error::Source>>,
}

/// The most warnings kept from one program unless the embedder says otherwise (`Interner::max_warnings`).
#[cfg(feature = "diag")]
pub const MAX_WARNINGS: usize = 64;

pub struct Interner {
    /// The warnings of the parses since they were last taken (`Interp::take_warnings`).
    #[cfg(feature = "diag")]
    pub warnings: Vec<Warning>,
    /// How many warnings `warn` keeps before it drops the rest (`MAX_WARNINGS`: an interpreter must not grow without bound on a program
    /// that warns at every token; a tool that reports them all, such as the linter, raises it).
    #[cfg(feature = "diag")]
    pub max_warnings: usize,
    /// Keep, in each tree, where the operands of its nodes were written (`tree::Aux`): for the tools that point at them.
    #[cfg(feature = "diag")]
    pub record_spans: bool,
    /// Contiguous UTF-8 storage for all interned symbol names.
    arena: String,
    /// `(start_byte_offset, byte_len)` slices into `arena`.
    spans: Vec<(u32, u16)>,
    /// The qualified names the parser has read and the symbol of the first segment of each (empty in a program that has none).
    quals: Vec<QualifiedName>,
    /// Open-addressed hash table of indices + 1 into `spans` (0 = empty).
    buckets: Vec<u32>,
    /// A name could not be stored (no memory); `x` was returned in its place. The parser
    /// reports it as a `memory` error.
    pub oom: bool,
    /// A name longer than `MAX_NAME` was refused (`x` was returned in its place).
    pub long: bool,
}

struct QualifiedName {
    name: SymId,
    base: SymId,
    keys: u8,
}

/// The longest plain name, in bytes: a plain name is at most `MAX_NAME` bytes and a
/// module-qualified name (`sym` + `` ` `` + `mod`) is at most `2 * MAX_NAME + 1` bytes.
/// Symbol text lives in a fallible UTF-8 byte arena (`Interner::arena`) so even maximal
/// qualified names never perform an unchecked heap allocation.
pub const MAX_NAME: usize = 255;

impl Interner {
    pub fn new() -> Interner {
        let mut t = Self::empty();
        for n in ["x", "y", "z", ".f"] {
            t.intern(n);
        }
        for op in crate::ops::OPS.iter() {
            t.intern(op.glyph);
        }
        t
    }

    pub fn try_new() -> crate::error::Result<Interner> {
        let mut t = Self::empty();
        let total = 4 + crate::ops::OPS.len();
        let arena_bytes: usize = 5 + crate::ops::OPS.iter().map(|op| op.glyph.len()).sum::<usize>();
        {
            let _tag = crate::htag::Scope::new(crate::htag::SYMBOLS);
            t.spans.try_reserve_exact(total).map_err(|_| crate::error::Error::memory())?;
            t.arena.try_reserve_exact(arena_bytes).map_err(|_| crate::error::Error::memory())?;
            let cap = (total * 2).next_power_of_two();
            let mut buckets: Vec<u32> = Vec::new();
            buckets.try_reserve_exact(cap).map_err(|_| crate::error::Error::memory())?;
            buckets.resize(cap, 0);
            t.buckets = buckets;
        }
        for n in ["x", "y", "z", ".f"] {
            t.intern(n);
        }
        for op in crate::ops::OPS.iter() {
            t.intern(op.glyph);
        }
        if let Some(e) = t.failure() {
            return Err(e);
        }
        Ok(t)
    }

    fn empty() -> Self {
        Interner {
            #[cfg(feature = "diag")]
            warnings: Vec::new(),
            #[cfg(feature = "diag")]
            max_warnings: MAX_WARNINGS,
            #[cfg(feature = "diag")]
            record_spans: false,
            arena: String::new(),
            spans: Vec::new(),
            quals: Vec::new(),
            buckets: Vec::new(),
            oom: false,
            long: false,
        }
    }

    #[inline]
    fn span_str(arena: &str, (start, len): (u32, u16)) -> &str {
        let start = start as usize;
        &arena[start..start + len as usize]
    }

    /// Empty storage for cross-crate witnesses that do not use symbol lookup.
    #[cfg(kani)]
    pub fn empty_for_verification() -> Self {
        Self::empty()
    }

    /// Record a warning (dropped when there is no room: a warning is not worth a failure).
    #[cfg(feature = "diag")]
    pub fn warn(&mut self, w: Warning) {
        if self.warnings.len() < self.max_warnings && self.warnings.try_reserve(1).is_ok() {
            self.warnings.push(w);
        }
    }

    fn bucket_slot(buckets: &[u32], arena: &str, spans: &[(u32, u16)], s: &str, hash: u32) -> Result<usize, usize> {
        let mask = buckets.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let entry = buckets[idx];
            if entry == 0 {
                return Err(idx);
            }
            let id = (entry - 1) as usize;
            if Self::span_str(arena, spans[id]) == s {
                return Ok(idx);
            }
            idx = (idx + 1) & mask;
        }
    }

    fn ensure_bucket_room(&mut self) -> Result<(), ()> {
        if (self.spans.len() + 1) * 2 <= self.buckets.len() {
            return Ok(());
        }
        let new_cap = if self.buckets.is_empty() {
            64
        } else {
            self.buckets.len().checked_mul(2).ok_or(())?
        };
        let _tag = crate::htag::Scope::new(crate::htag::SYMBOLS);
        let mut new_buckets: Vec<u32> = Vec::new();
        new_buckets.try_reserve_exact(new_cap).map_err(|_| ())?;
        new_buckets.resize(new_cap, 0);
        let mask = new_cap - 1;
        for (id, &span) in self.spans.iter().enumerate() {
            let name = Self::span_str(&self.arena, span);
            let mut idx = (crate::value::hash_bytes(name.as_bytes()) as usize) & mask;
            while new_buckets[idx] != 0 {
                idx = (idx + 1) & mask;
            }
            new_buckets[idx] = (id as u32) + 1;
        }
        self.buckets = new_buckets;
        Ok(())
    }

    pub fn intern(&mut self, s: &str) -> SymId {
        if let Some(id) = self.lookup(s) {
            return id;
        }
        // (a module-qualified name is two names and a backquote)
        if s.len() > 2 * MAX_NAME + 1 || (s.len() > MAX_NAME && !s.contains('`')) {
            self.long = true;
            return X;
        }
        let Some(id) = SymId::for_new_name(self.spans.len()) else {
            self.oom = true;
            return X;
        };
        let Ok(start) = u32::try_from(self.arena.len()) else {
            self.oom = true;
            return X;
        };
        let Ok(len) = u16::try_from(s.len()) else {
            self.oom = true;
            return X;
        };
        let Some(end) = self.arena.len().checked_add(s.len()) else {
            self.oom = true;
            return X;
        };
        if u32::try_from(end).is_err() {
            self.oom = true;
            return X;
        }
        let _tag = crate::htag::Scope::new(crate::htag::SYMBOLS);
        if self.spans.try_reserve(1).is_err()
            || self.arena.try_reserve(s.len()).is_err()
            || self.ensure_bucket_room().is_err()
        {
            self.oom = true;
            return X;
        }
        let hash = crate::value::hash_bytes(s.as_bytes());
        let slot = match Self::bucket_slot(&self.buckets, &self.arena, &self.spans, s, hash) {
            Ok(slot) => return SymId(self.buckets[slot] - 1),
            Err(slot) => slot,
        };
        self.arena.push_str(s);
        self.spans.push((start, len));
        self.buckets[slot] = id.0 + 1;
        id
    }

    /// Record that `s` is a qualified name whose first segment is the symbol `base` and that has `keys` keys after it.
    pub fn set_qual(&mut self, s: SymId, base: SymId, keys: usize) {
        // An interning failure leaves a placeholder ID, which must keep its original meaning.
        if self.oom || self.long {
            return;
        }
        let _tag = crate::htag::Scope::new(crate::htag::SYMBOLS);
        if let Err(i) = self.quals.binary_search_by_key(&s, |entry| entry.name) {
            if self.quals.try_reserve(1).is_err() {
                self.oom = true;
                return;
            }
            // A source name of at most MAX_NAME bytes has at most 127 keys.
            self.quals.insert(i, QualifiedName {
                name: s,
                base,
                keys: keys.min(u8::MAX as usize) as u8,
            });
        }
    }

    pub fn has_quals(&self) -> bool {
        !self.quals.is_empty()
    }

    /// The symbol of the first segment of `s` when it is a qualified name.
    pub fn qual_base(&self, s: SymId) -> Option<SymId> {
        self.qual_entry(s).map(|entry| entry.base)
    }

    /// How many keys the qualified name `s` has after its base (0 for a name that is not qualified).
    pub fn qual_keys(&self, s: SymId) -> usize {
        self.qual_entry(s).map_or(0, |entry| usize::from(entry.keys))
    }

    fn qual_entry(&self, s: SymId) -> Option<&QualifiedName> {
        if self.quals.is_empty() {
            return None;
        }
        self.quals.binary_search_by_key(&s, |entry| entry.name).ok().map(|i| &self.quals[i])
    }

    /// The failure of the interning since the last call, if any.
    pub fn failure(&mut self) -> Option<crate::error::Error> {
        if core::mem::take(&mut self.long) {
            self.oom = false;
            return Some(crate::error::Error::range("a name is longer than 255 bytes"));
        }
        if core::mem::take(&mut self.oom) {
            return Some(crate::error::Error::memory());
        }
        None
    }

    pub fn lookup(&self, s: &str) -> Option<SymId> {
        if self.buckets.is_empty() {
            return None;
        }
        let hash = crate::value::hash_bytes(s.as_bytes());
        match Self::bucket_slot(&self.buckets, &self.arena, &self.spans, s, hash) {
            Ok(slot) => Some(SymId(self.buckets[slot] - 1)),
            Err(_) => None,
        }
    }

    pub fn name(&self, s: SymId) -> &str {
        self.spans
            .get(s.0 as usize)
            .map(|&span| Self::span_str(&self.arena, span))
            .unwrap_or("?")
    }

    pub fn len(&self) -> usize {
        self.spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Give back the room the table of names has beyond its names.
    pub fn shrink(&mut self) {
        let _tag = crate::htag::Scope::new(crate::htag::SYMBOLS);
        if self.spans.len() < self.spans.capacity() {
            self.spans.shrink_to_fit();
        }
        if self.arena.capacity() > self.arena.len().saturating_add(512) {
            self.arena.shrink_to(self.arena.len().saturating_add(256));
        }
    }
}

impl Default for Interner {
    fn default() -> Self {
        Self::new()
    }
}

/// x, y or z.
pub fn is_arg(s: SymId) -> bool {
    s.0 < 3
}

/// The segments of a qualified name (`a.b.c`): `None` for a name that is not qualified (no dot, or one that starts with a dot: `.p`,
/// `.srv.o` are one whole name); an error text when a segment is not a name (it starts with a digit, or is empty).
pub fn try_qual_segments(v: &str) -> crate::error::Result<Option<Result<Vec<&str>, &'static str>>> {
    if v.starts_with('.') || !v.contains('.') {
        return Ok(None);
    }
    let mut out = Vec::new();
    for seg in v.split('.') {
        let mut cs = seg.chars();
        match cs.next() {
            None => return Ok(Some(Err("a qualified name has an empty segment (a trailing or a doubled dot)"))),
            Some(c) if c.is_alphabetic() => {}
            Some(_) => return Ok(Some(Err("a segment of a qualified name cannot start with a digit: write a@5 for the entry 5"))),
        }
        crate::value::try_push(&mut out, seg)?;
    }
    Ok(Some(Ok(out)))
}

pub fn qual_segments(v: &str) -> Option<Result<Vec<&str>, &'static str>> {
    try_qual_segments(v).ok().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_symbol_ids_exclude_reserved_sentinel_and_overflow() {
        assert_eq!(SymId::for_new_name(0), Some(X));
        assert_eq!(SymId::for_new_name(0x0100_0000), Some(SymId(0x0100_0000)));
        assert_eq!(SymId::for_new_name(u32::MAX as usize - 1), Some(SymId(u32::MAX - 1)));
        assert_eq!(SymId::for_new_name(u32::MAX as usize), None);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(SymId::for_new_name(u32::MAX as usize + 1), None);
    }

    #[test]
    fn qualified_names_keep_full_base_ids() {
        let mut table = Interner::new();
        let one = table.intern("base.one");
        let two = table.intern("base.two.inner");
        let three = table.intern("base.three.inner.key");
        let entries = [
            (three, SymId(u32::MAX - 1), 3),
            (one, SymId(0x0100_0000), 1),
            (two, SymId(0x00ff_ffff), 2),
        ];
        for (name, base, keys) in entries {
            // Install metadata at the ID boundary without populating millions of names.
            table.set_qual(name, base, keys);
        }
        for (name, base, keys) in entries {
            assert_eq!(table.qual_base(name), Some(base));
            assert_eq!(table.qual_keys(name), keys);
        }
        assert_eq!(table.qual_base(X), None);
        assert_eq!(table.qual_keys(X), 0);
        assert!(table.failure().is_none());
    }

    fn check_exact_names(table: &mut Interner, add_first: bool) {
        let start = table.len() as u32;
        assert_eq!(table.lookup(".exactsub"), None);
        let unrelated = table.intern(".exactsub");
        let (first, second) = if add_first {
            (".exactadd", ".exactmul")
        } else {
            (".exactmul", ".exactadd")
        };
        assert_eq!(table.lookup(first), None);
        let first_id = table.intern(first);
        assert_eq!(table.lookup(second), None);
        let second_id = table.intern(second);
        assert!(!table.oom && !table.long);
        assert_eq!(
            (unrelated, first_id, second_id),
            (SymId(start), SymId(start + 1), SymId(start + 2))
        );
        assert_eq!(table.lookup(first), Some(first_id));
        assert_eq!(table.lookup(second), Some(second_id));
        assert_eq!(table.lookup(".exactsub"), Some(unrelated));
        assert_eq!(table.name(first_id), first);
        assert_eq!(table.name(second_id), second);
        assert_eq!(table.name(unrelated), ".exactsub");
        assert_eq!(table.intern(second), second_id);
        assert_eq!(table.intern(first), first_id);
        assert_eq!(table.lookup(first), Some(first_id));
        assert_eq!(table.lookup(second), Some(second_id));
        assert_eq!(table.lookup(".exact"), None);
        assert_eq!(table.len(), start as usize + 3);
    }

    #[test]
    fn exact_names_intern_stably_after_reserved_symbols() {
        for add_first in [false, true] {
            let mut table = Interner::new();
            check_exact_names(&mut table, add_first);
            let count = table.len();
            for name in [".exactadd", ".exactmul", ".exactsub"] {
                // The parser and registrar need not borrow the same allocation.
                let separate = alloc::string::String::from(name);
                let id = table.lookup(name).expect("interned exact name");
                assert_eq!(table.lookup(&separate), Some(id));
                assert_eq!(table.intern(&separate), id);
            }
            assert_eq!(table.len(), count);
            assert_eq!(table.lookup("x"), Some(X));
            assert_eq!(
                table.lookup("@").and_then(crate::ops::by_id).map(|op| op.glyph),
                Some("@")
            );
        }
    }

    #[test]
    fn maximal_511_qualified_symbols_intern_and_overlong_names_fail() {
        let mut table = Interner::try_new().expect("try_new failed");
        let qual511 = alloc::format!("{}`{}", "s".repeat(MAX_NAME), "m".repeat(MAX_NAME));
        assert_eq!(qual511.len(), 2 * MAX_NAME + 1);
        assert_eq!(table.lookup(&qual511), None);

        let id = table.intern(&qual511);
        assert!(table.failure().is_none());
        assert_ne!(id, X);
        assert_eq!(table.lookup(&qual511), Some(id));
        assert_eq!(table.name(id), qual511);
        assert_eq!(table.intern(&qual511), id);

        let plain256 = "p".repeat(MAX_NAME + 1);
        assert_eq!(table.intern(&plain256), X);
        assert_eq!(
            table.failure().map(|e| e.kind),
            Some(crate::error::Kind::Range)
        );

        let qual512 = alloc::format!("{}`{}", "s".repeat(MAX_NAME + 1), "m".repeat(MAX_NAME));
        assert_eq!(qual512.len(), 2 * MAX_NAME + 2);
        assert_eq!(table.intern(&qual512), X);
        assert_eq!(
            table.failure().map(|e| e.kind),
            Some(crate::error::Kind::Range)
        );
    }
}

#[cfg(kani)]
mod id_width_proofs {
    use super::*;

    #[kani::proof]
    fn symbol_id_matches_index_below_link_sentinel() {
        let index: usize = kani::any();
        let id = SymId::for_new_name(index);
        if index < u32::MAX as usize {
            assert_eq!(id.unwrap().0 as usize, index);
        } else {
            assert!(id.is_none());
        }
    }

    #[kani::proof]
    fn qualified_name_metadata_round_trips() {
        let s = SymId(kani::any());
        let base = SymId(kani::any());
        let keys: u8 = kani::any();
        let mut table = Interner::empty();
        table.set_qual(s, base, usize::from(keys));
        let stored = table.failure().is_none();
        kani::cover!(stored);
        if stored {
            assert!(table.qual_base(s) == Some(base), "qualified base ID changed");
            assert!(table.qual_keys(s) == usize::from(keys), "qualified key count changed");
        }
    }
}

