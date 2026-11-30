//! Dispatch a resolved function with already bound arguments.

use super::{Func, Interp, Node, Result, Value};

impl Interp {
    /// Run a resolved function with its arguments bound in `frame` (KlongPy `_run_fn`): declare
    /// its locals, set `.f`, evaluate the body in a new frame.
    #[inline(never)]
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_run_fn")]
    pub(super) fn run_fn(&mut self, f: Value, n: usize) -> Result<Value> {
        // (the `n` arguments are on top of the slots: every way out gives them back or makes them the frame, which `pop_frame` gives back)
        if let Err(e) = self.tick() {
            self.drop_args(n);
            return Err(e);
        }
        let func = match &f {
            Value::Fn(func) => func.clone(),
            Value::Sym(s) => {
                let s = *s;
                return self.run_name(f, s, n);
            }
            _ => {
                self.drop_args(n);
                return Ok(f);
            }
        };
        match &*func {
            Func::Code { tree, node, callback } => match tree.node(*node) {
                Node::Body { stmts, locals, has_params, .. } => {
                    run_code_body!(self, tree, f, n, stmts, locals, has_params, callback)
                }
                _ => {
                    let saved = core::mem::replace(&mut self.cur_mod, tree.module.get());
                    if let Err(e) = self.open_fn_frame(n, f, &[]) {
                        self.cur_mod = saved;
                        return Err(e);
                    }
                    let base = self.lex_base;
                    self.lex_base = self.callback_base(*callback);
                    #[cfg(feature = "host")]
                    let r = if self.forward_ipc_float(tree, *node) {
                        self.eval_value(tree, *node, true, true)
                    } else {
                        self.eval(tree, *node, true)
                    };
                    #[cfg(not(feature = "host"))]
                    let r = self.eval(tree, *node, true);
                    self.lex_base = base;
                    self.pop_frame();
                    self.cur_mod = saved;
                    r
                }
            },
            Func::Lazy(l) => self.run_lazy(l, &f, n),
            Func::Native { arity, f: native, name, .. } => {
                let (arity, native, name) = (*arity, native.clone(), *name);
                self.run_native(n, arity, native, name)
            }
            // a projection that was given nothing more is the value it is
            Func::Proj { .. } => {
                self.drop_args(n);
                Ok(f)
            }
        }
    }
}
