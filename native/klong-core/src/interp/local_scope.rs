use super::SymId;

/// The bindings of one running function (its arguments, `.f`, its locals, what it assigns): `len` entries of `Interp::slots` from `start`.
/// A frame is the last one registered while it runs, so it grows at the end of the array.
#[derive(Clone, Copy)]
pub(super) struct FrameRef {
    pub(super) start: u32,
    pub(super) len: u32,
    pub(super) stamp: u64,
}

impl FrameRef {
    /// Account for the prepared argument slots after the caller has reserved space.
    #[inline]
    pub(super) fn enter<T>(slots: &[(SymId, T)], shadow: &mut [u32], n: usize, stamp: u64) -> Self {
        let start = slots.len() - n;
        for (symbol, _) in &slots[start..] {
            shadow[symbol.0 as usize] += 1;
        }
        Self { start: start as u32, len: n as u32, stamp }
    }

    #[inline(always)]
    pub(super) fn include_slot(frame: Option<&mut Self>, shadow: &mut [u32], symbol: SymId) {
        shadow[symbol.0 as usize] += 1;
        if let Some(frame) = frame {
            frame.len += 1;
        }
    }

    #[inline]
    pub(super) fn range(self) -> core::ops::Range<usize> {
        self.start as usize..(self.start + self.len) as usize
    }

    /// Release shadow counts and return where the owner should truncate the slots.
    #[inline]
    pub(super) fn release<T>(self, slots: &[(SymId, T)], shadow: &mut [u32]) -> usize {
        let start = self.start as usize;
        debug_assert_eq!(slots.len(), start + self.len as usize, "a frame is released from the top");
        for (symbol, _) in &slots[start..] {
            if let Some(count) = shadow.get_mut(symbol.0 as usize) {
                *count = count.saturating_sub(1);
            }
        }
        start
    }
}

/// The first matching slot in the innermost visible frame.
#[inline]
pub(super) fn find<T>(
    frames: &[FrameRef],
    slots: &[(SymId, T)],
    shadow: &[u32],
    lex_base: usize,
    module_tags: Option<(&[u16], u16)>,
    symbol: SymId,
) -> Option<usize> {
    if shadow.get(symbol.0 as usize).copied().unwrap_or(0) > 0 {
        for i in (lex_base..frames.len()).rev() {
            if module_tags.is_some_and(|(tags, active)| tags[i] != active) {
                continue;
            }
            let range = frames[i].range();
            let start = range.start;
            if let Some(index) = slots[range].iter().position(|(name, _)| *name == symbol) {
                return Some(start + index);
            }
        }
    }
    None
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn frame_range_preserves_all_fitting_bounds() {
        let (start, len, offset): (u32, u32, u32) = kani::any();
        let end = u64::from(start) + u64::from(len);
        kani::assume(end <= u64::from(u32::MAX));
        let range = FrameRef { start, len, stamp: 0 }.range();
        assert!(range.start as u64 == u64::from(start) && range.end as u64 == end);
        if offset < len {
            assert!(range.contains(&(range.start + offset as usize)));
        }
    }

    #[kani::proof]
    fn two_frame_local_lookup_matches_visibility() {
        let (outer_len, inner_len, lex_base): (usize, usize, usize) = kani::any();
        kani::assume(outer_len <= 3 && inner_len <= 3 && lex_base <= 3);
        let symbols: [u32; 7] = kani::any();
        let payloads: [Option<u8>; 7] = kani::any();
        let mut slots = [(SymId(0), None); 7];
        for (i, slot) in slots.iter_mut().enumerate() {
            kani::assume(symbols[i] < 4);
            *slot = (SymId(symbols[i]), payloads[i]);
        }

        let frames = [
            FrameRef { start: 0, len: outer_len as u32, stamp: 0 },
            FrameRef { start: outer_len as u32, len: inner_len as u32, stamp: 1 },
        ];
        let past_frames = outer_len + inner_len;
        let mut shadow = [0; 4];
        for &(name, _) in &slots[..past_frames] {
            shadow[name.0 as usize] += 1;
        }
        let name = SymId(kani::any());
        let tagged: bool = kani::any();
        let tags: [u16; 2] = kani::any();
        let active: u16 = kani::any();
        let module_tags = tagged.then_some((tags.as_slice(), active));

        // Scan from low slot indexes and record the first match for each frame.
        // The last slot is always pending and cannot be selected.
        let mut outer = None;
        let mut inner = None;
        for (i, &(slot_name, _)) in slots[..past_frames].iter().enumerate() {
            if slot_name == name {
                if i < outer_len {
                    outer = outer.or(Some(i));
                } else {
                    inner = inner.or(Some(i));
                }
            }
        }
        let outer_visible = lex_base == 0 && (!tagged || tags[0] == active);
        let inner_visible = lex_base <= 1 && (!tagged || tags[1] == active);
        let expected = if inner_visible && inner.is_some() {
            inner
        } else if outer_visible {
            outer
        } else {
            None
        };

        let slot = find(&frames, &slots, &shadow, lex_base, module_tags, name);
        assert!(slot == expected);
        // The production evaluator uses this same index to select its value;
        // None here represents an uninitialized binding, not a missing slot.
        assert!(slot.map(|i| slots[i].1) == expected.map(|i| payloads[i]));
    }
}
