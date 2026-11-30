//! Shared routing for evaluated adverb operands and the native seeded fold.
// The macros keep operand evaluation and dispatch in their caller's stack frame.
use super::{Interp, Result, Value};

#[inline(always)]
pub(crate) fn last_arity(levels: usize, first_arity: u8) -> u8 {
    if levels == 1 {
        first_arity
    } else {
        1
    }
}

macro_rules! eval_adverb_operands {
    (
        arity $arity:expr,
        monadic $monadic:block,
        left $left:ident = $eval_left:expr,
        right $right:ident = $eval_right:expr,
        dyadic $dyadic:expr $(,)?
    ) => {{
        if $arity == 1 {
            $monadic
        } else {
            let $left = $eval_left?;
            let $right = $eval_right?;
            $dyadic
        }
    }};
}
pub(crate) use eval_adverb_operands;

macro_rules! call_adverb_at_level {
    ($interp:ident, $chain:ident, $level:ident, $left:ident, $right:ident) => {{
        let glyph = SymId($chain.advs[$level - 1]);
        let arity = if $level == 1 { $chain.first_arity } else { 1 };
        match (arity, $right) {
            (1, None) => $interp.adverb1($chain, $level, glyph, $left),
            (2, Some(right)) => $interp.adverb2($chain, $level, glyph, $left, right),
            _ => Err(Error::typ(
                "an adverb was given the wrong number of operands",
            )),
        }
    }};
}
pub(crate) use call_adverb_at_level;

macro_rules! dispatch_dyadic_adverb {
    (
        $interp:ident, $chain:ident, $level:ident, $glyph:ident, $left:ident, $right:ident,
        $name:ident => { $($other:tt)* }
    ) => {{
        #[cfg(feature = "host")]
        if matches!($left, Value::Ext(_)) || matches!($right, Value::Ext(_)) {
            let glyph_name = alloc::string::String::from($interp.syms.name($glyph));
            if let Some(result) = $interp.host_adverb($chain, $level, &glyph_name, &$left, Some(&$right)) {
                return result;
            }
        }
        let $name = $interp.syms.name($glyph);
        let ($left, $right) = (Self::unhost($left, $name)?, Self::unhost($right, $name)?);
        match $name {
            "/" => $interp.fold_seeded($chain, $level, $left, $right),
            $($other)*
        }
    }};
}
pub(super) use dispatch_dyadic_adverb;

impl Interp {
    /// A host operand not handled by the embedder becomes a native value.
    #[cfg(feature = "host")]
    pub(super) fn unhost(value: Value, operator: &str) -> Result<Value> {
        if let Value::Ext(external) = &value {
            if let Some(result) = external.0.host_native(operator) {
                return result;
            }
        }
        Ok(value)
    }

    #[cfg(not(feature = "host"))]
    #[inline(always)]
    pub(super) fn unhost(value: Value, _operator: &str) -> Result<Value> {
        Ok(value)
    }
}
