use super::{sym, try_push, Interp, NativeFn, Result, SymId, Value, Vec, WILDCARD};

impl Interp {
    /// Visit the positional values of the top `n` pending slots in callback order.
    fn visit_native_args(
        slots: &[(SymId, Option<Value>)],
        n: usize,
        mut visit: impl FnMut(&Value) -> Result<()>,
    ) -> Result<()> {
        let start = slots.len() - n;
        for (k, v) in slots[start..].iter() {
            if sym::is_arg(*k) {
                if let Some(v) = v {
                    visit(v)?;
                }
            }
        }
        Ok(())
    }

    #[cfg(kani)]
    pub fn kani_visit_native_args(
        slots: &[(SymId, Option<Value>)],
        n: usize,
        visit: impl FnMut(&Value) -> Result<()>,
    ) -> Result<()> {
        Self::visit_native_args(slots, n, visit)
    }

    /// Give back the `k` arguments on top of the slots (a call that fails before it runs).
    #[cold]
    pub(super) fn drop_args(&mut self, k: usize) {
        let n = self.slots.len().saturating_sub(k);
        self.slots.truncate(n);
        // A wide native call can be interrupted before argument collection.
        #[cfg(feature = "wide-args")]
        self.extra_args.clear();
    }

    /// A native function called with the `n` arguments on top of the slots (which are given back when it returns).
    #[inline(never)]
    pub(super) fn run_native(&mut self, n: usize, arity: u8, native: NativeFn, name: SymId) -> Result<Value> {
        let r = self.run_native_in(n, arity, native, name);
        self.drop_args(n);
        r
    }

    fn run_native_in(&mut self, n: usize, arity: u8, native: NativeFn, name: SymId) -> Result<Value> {
        #[allow(unused_mut)]
        let mut args = Self::native_args(&self.slots, n)?;
        #[cfg(feature = "wide-args")]
        if !self.extra_args.is_empty() {
            args.try_reserve(self.extra_args.len()).map_err(|_| super::Error::memory())?;
            args.append(&mut self.extra_args);
        }
        if self.cfg.strict == 2 && arity != WILDCARD && args.len() > arity as usize {
            return Err(self.too_many(&Value::Sym(name), arity as usize, args.len()));
        }
        native(self, &args)
    }

    /// Gather the native callback's positional arguments from the top of the frame.
    pub(super) fn native_args(slots: &[(SymId, Option<Value>)], n: usize) -> Result<Vec<Value>> {
        let mut args: Vec<Value> = Vec::new();
        Self::visit_native_args(slots, n, |v| try_push(&mut args, v.clone()))?;
        Ok(args)
    }
}

#[cfg(all(test, feature = "wide-args"))]
mod tests {
    use super::*;
    use crate::{Config, Kind, NoHooks};
    use alloc::{boxed::Box, rc::Rc};

    #[test]
    fn an_interrupted_wide_call_cannot_change_the_next_calls_arguments() {
        let mut ip = Interp::new(Config { tick_mask: 0, step_limit: Some(0), ..Config::default() }, Box::new(NoHooks));
        ip.register(".countargs", WILDCARD, Rc::new(|_, args| Ok(Value::Int(args.len() as crate::Int))));
        let f = ip.global(".countargs").unwrap();
        let first = ip.apply(&f, alloc::vec![Value::Int(7); 4], None);
        assert!(matches!(first, Err(e) if e.kind == Kind::Interrupt));
        ip.cfg.step_limit = None;
        let second = ip.apply(&f, alloc::vec![Value::Int(1)], None);
        assert!(matches!(second, Ok(Value::Int(1))));
    }
}
