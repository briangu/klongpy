//! Argument layers and dispatch for a call already decoded from the typed tree.

#[cfg(feature = "speed")]
use super::{sym, Func};

#[cfg(feature = "wide-args")]
use super::try_vec;
use super::{try_push, Error, Interp, Layer, Node, NodeId, Rc, Result, SymId, Tree, Value, Vec, NONE};

impl Interp {
    /// The call `f(a;b)` of a name that holds a function literal, with as many arguments as the function takes: the same call as `eval_call_in`
    /// makes, without the layers and the passes of `resolve` (what they would do here is to find the body of the literal). `None`, with
    /// nothing evaluated, for every other call, and for a short or long one, which `eval_call_in` answers.
    #[cfg(feature = "speed")]
    #[inline(never)]
    fn call_named(&mut self, tree: &Rc<Tree>, id: NodeId) -> Option<Result<Value>> {
        let (a, args) = match tree.node(id) {
            Node::Fn { a, args, has_args: true, arity, literal: false, .. } if *arity > 0 => (*a, *args),
            _ => return None,
        };
        let s = match tree.node(a) {
            Node::Sym(s) if !sym::is_arg(*s) && self.syms.qual_base(*s).is_none() => *s,
            _ => return None,
        };
        let f = match self.lookup(s) {
            Ok(Some(f @ Value::Fn(_))) => f,
            _ => return None,
        };
        let Value::Fn(func) = &f else { return None };
        let Func::Code { tree: ft, node: fnode, callback } = &**func else { return None };
        if self.callback_base(*callback) != self.lex_base {
            return None;
        }
        let (body, fa) = match ft.node(*fnode) {
            // (a body that is a name, a constant or a function literal is resolved further: not here)
            Node::Fn { a: body, has_args: false, arity: fa, .. }
                if Tree::is_real(*body) && !matches!(ft.node(*body), Node::Lit(_) | Node::Sym(_) | Node::QSym(_) | Node::OpVal { .. } | Node::Fn { .. }) =>
            {
                (*body, *fa)
            }
            _ => return None,
        };
        let ids = tree.ids(args);
        let n = ids.len();
        if ids.contains(&NONE.0) {
            return None;
        }
        let g = self.node_value(ft, body);
        if let Some((ptree, params)) = Self::params_of(&g) {
            if n != params.len as usize {
                return None;
            }
            for (k, &q) in ids.iter().enumerate() {
                let v = self.eval_op(tree, NodeId(q), true);
                let v = match self.args_or(k, v) {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                };
                if let Err(e) = self.arg(k, SymId(ptree.ids(params)[k]), v) {
                    return Some(Err(e));
                }
            }
            return Some(self.run_fn(g, n));
        }
        #[cfg(feature = "wide-args")]
        if n > 3 {
            return None;
        }
        if n != fa as usize {
            return None;
        }
        for (k, &q) in ids.iter().take(3).enumerate() {
            let v = self.eval_op(tree, NodeId(q), true);
            let v = match self.args_or(k, v) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            if let Err(e) = self.arg(k, SymId(k as u32), v) {
                return Some(Err(e));
            }
        }
        Some(self.run_fn(g, n.min(3)))
    }

    /// Evaluate a call node (KlongPy `_eval_fn`). The arguments are expressions; they are
    /// evaluated here, once, after projections are merged.
    #[inline(never)]
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_eval_call")]
    pub(super) fn eval_call(&mut self, tree: &Rc<Tree>, id: NodeId) -> Result<Value> {
        #[cfg(feature = "speed")]
        if let Some(r) = self.call_named(tree, id) {
            return r;
        }
        let mut layers = self.layer_pool.pop().unwrap_or_default();
        let r = self.eval_call_in(tree, id, &mut layers);
        layers.clear();
        if self.layer_pool.len() < 16 && layers.capacity() <= 8 {
            let _ = try_push(&mut self.layer_pool, layers);
        }
        r
    }

    #[inline(never)]
    #[cfg_attr(feature = "ram-hot", allow(unsafe_code), link_section = ".time_critical.klong_eval_call_in")]
    pub(super) fn eval_call_in(&mut self, tree: &Rc<Tree>, id: NodeId, layers: &mut Vec<Layer>) -> Result<Value> {
        let (a, args, has_args, arity0, calling, literal) = match tree.node(id) {
            // (a written call, not the evaluation of a body that is a bare name, and not the call of a literal)
            Node::Fn { a, args, has_args, arity, literal, .. } => (*a, *args, *has_args, *arity, *has_args && !*literal, *literal),
            _ => return Err(Error::internal("not a call")),
        };
        if !has_args && self.cfg.strict == 2 {
            if let Node::QSym(s) = tree.node(a) {
                // {:foo}: the body is a quoted symbol, and this is its evaluation
                return Ok(Value::Sym(*s));
            }
        }
        if literal && self.cfg.strict == 2 {
            if let Node::QSym(s) = tree.node(a) {
                // {:x}(1): a function whose body is the quoted symbol; it gives the symbol (the arguments are not read)
                return Ok(Value::Sym(*s));
            }
        }
        let mut f = self.node_value(tree, a);
        let mut arity = arity0;
        let mut node = false;
        try_push(layers, if has_args { Layer::Tree(tree.clone(), args) } else { Layer::None })?;
        // three passes as there are at most three arguments: x, y and z
        self.resolve(&mut f, layers, &mut arity, &mut node, calling)?;
        // (a pass over a function that is its own callee changes nothing: a native function, or code that is not a call node)
        #[cfg(feature = "speed")]
        for _ in 0..2 {
            if !Self::resolves_further(&f) {
                break;
            }
            self.resolve(&mut f, layers, &mut arity, &mut node, calling)?;
        }
        #[cfg(not(feature = "speed"))]
        {
            self.resolve(&mut f, layers, &mut arity, &mut node, calling)?;
            self.resolve(&mut f, layers, &mut arity, &mut node, calling)?;
        }

        if layers.len() == 1 {
            // the common case: no projection involved
            let ids = if has_args { tree.ids(args) } else { &[] };
            let n = ids.len();
            if let Some((ptree, params)) = Self::params_of(&f) {
                let m = params.len as usize;
                let given = ids.iter().filter(|&&q| q != NONE.0).count();
                if n != m {
                    if n > m || !node {
                        return Err(self.too_many(&self.node_value(tree, a), m, given));
                    }
                    return self.projection(tree, id, None, m);
                }
                if ids.contains(&NONE.0) {
                    return self.projection(tree, id, None, m);
                }
                for (k, &q) in ids.iter().enumerate() {
                    let v = self.eval_op(tree, NodeId(q), true);
                    let v = self.args_or(k, v)?;
                    self.arg(k, SymId(ptree.ids(params)[k]), v)?;
                }
                return self.run_fn(f, n);
            }
            // `f()`: written with no argument, a function of one to three arguments is called short, which is a projection
            let arity = if n == 0 && calling { arity.max(Self::literal_arity(&f)) } else { arity };
            if n < arity as usize || ids.contains(&NONE.0) {
                // a short call (fewer arguments than the function takes, or an argument left
                // empty): a projection, at every strict level
                return self.projection(tree, id, None, arity as usize);
            }
            if n > arity as usize && self.cfg.strict == 2 && !Self::is_native(&f) {
                return Err(self.too_many(&self.node_value(tree, a), arity as usize, n));
            }
            Self::check_wild_width(&f, n)?;
            eval_positional_arguments!(
                ids.iter().take(3),
                (k, q) => {
                    let v = self.eval_op(tree, NodeId(q), !self.is_function_slot(tree, &f, k, q));
                    self.args_or(k, v)
                },
                v => self.arg(k, SymId(k as u32), v),
            );
            #[cfg(feature = "wide-args")]
            if n > 3 && Self::is_wild(&f) {
                // HOST: a system function of any arity is given every argument written
                let mut extra = self.args_or(3, try_vec(n - 3))?;
                for &q in &ids[3..] {
                    let v = self.eval(tree, NodeId(q), true);
                    let v = self.args_or(3, v)?;
                    self.args_or(3, try_push(&mut extra, v))?;
                }
                self.extra_args = extra;
            }
            return self.run_fn(f, n.min(3));
        }

        let callee = self.node_value(tree, a);
        self.eval_call_slow(tree, id, layers, callee, f, arity, node)
    }
}
