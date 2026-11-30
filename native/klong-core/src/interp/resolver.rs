//! Advance the callee and argument layers of a pending call.

use super::{sym, try_push, try_vec, Error, Func, Interp, Kind, Layer, Node, Rc, Result, Slot, Value, Vec, NONE};

impl Interp {
    /// One pass of KlongPy's `_resolve_fn`: a name becomes the function it names; a function
    /// node becomes its callee, and the arguments a projection holds join the layers.
    #[inline(never)]
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_resolve")]
    pub(super) fn resolve(&mut self, f: &mut Value, layers: &mut Vec<Layer>, arity: &mut u8, node: &mut bool, calling: bool) -> Result<()> {
        if let Value::Sym(s) = *f {
            // (`x.a` as the body of a function names an entry of its argument, which is bound only when the body runs: like `x`)
            let found = match self.lookup(s) {
                Err(e) if e.kind == Kind::Name && self.syms.qual_base(s).is_some_and(sym::is_arg) => None,
                r => r?,
            };
            match found {
                Some(v) => {
                    // a call of a name whose value is not a function (KlongPy `_resolve_fn`)
                    if calling && !*node && s != sym::DOT_F && !Self::is_callable(&v) && !self.names_function(&v, s)? {
                        return Err(self.not_a_function(s, &v));
                    }
                    if Self::is_fn_value(&v) || !sym::is_arg(s) {
                        *f = v;
                        *node = false;
                    } else {
                        // x, y or z holds a value that is not a function. If it is a symbol
                        // naming a function, call the function it names.
                        let mut g = None;
                        if let Value::Sym(t) = v {
                            if !sym::is_arg(t) {
                                if let Ok(Some(w)) = self.lookup(t) {
                                    if Self::is_fn_value(&w) {
                                        g = Some(w);
                                    }
                                }
                            }
                        }
                        match g {
                            Some(w) => {
                                *f = w;
                                *node = false;
                            }
                            None => {
                                if calling && !*node && !Self::is_callable(&v) {
                                    return Err(self.not_a_function(s, &v));
                                }
                                return Ok(());
                            }
                        }
                    }
                }
                None => {
                    if !sym::is_arg(s) && !self.syms.qual_base(s).is_some_and(sym::is_arg) {
                        let name = self.syms.name(s);
                        #[cfg(feature = "kgpy-only")]
                        if let Some(e) = self.needs_kgpy(s) {
                            return Err(e);
                        }
                        let e = Error::name(crate::msg!("undefined function: {}", name));
                        // a system function this build does not have (docs/native/index.md)
                        return Err(if name.starts_with('.') && cfg!(not(feature = "host")) { e.with_hint(crate::msg!("{} is not available on this build", name)) } else { e });
                    }
                }
            }
        }
        if *arity > 0 {
            let mut next = None;
            if let Value::Fn(func) = &*f {
                match &**func {
                    Func::Code { tree, node: id, callback } => {
                        resolve_resident_code!(self, tree, id, callback, layers, next);
                    }
                    Func::Lazy(l) => next = self.lazy_next(l)?,
                    Func::Proj { f: callee, args, .. } => {
                        if args.iter().any(|q| matches!(q, Slot::Hole)) {
                            let mut held = try_vec(args.len())?;
                            held.extend(args.iter().cloned());
                            try_push(layers, Layer::Slots(held))?;
                            next = Some((callee.clone(), args.len().min(255) as u8));
                        }
                    }
                    Func::Native { .. } => {}
                }
            }
            if let Some((g, fa)) = next {
                *f = g;
                *arity = fa;
                *node = true;
            }
        }
        Ok(())
    }

    /// Whether a pass of `resolve` could change `f`: a name, a function literal or projection or a function kept as text. Native functions and
    /// code whose node is not a call node are what it leaves as they are.
    #[cfg(feature = "speed")]
    #[inline(always)]
    pub(super) fn resolves_further(f: &Value) -> bool {
        match f {
            Value::Sym(_) => true,
            Value::Fn(func) => match &**func {
                Func::Code { tree, node, .. } => matches!(tree.node(*node), Node::Fn { .. }),
                Func::Native { .. } => false,
                _ => true,
            },
            _ => false,
        }
    }
}
