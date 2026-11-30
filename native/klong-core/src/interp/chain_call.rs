use super::{adverb_dispatch, ops, Chain, Error, Interp, Node, Result, SymId, Value};

impl Interp {
    /// Call level `level` of a chain. Level zero is the verb and level i applies the first i adverbs.
    pub(crate) fn chain_call(&mut self, ch: &Chain, level: usize, x: Value, y: Option<Value>) -> Result<Value> {
        // a chain of adverbs recurses once per adverb without a nested evaluation
        self.check_stack()?;
        if (level as u64) + (self.depth as u64) > self.cfg.max_depth as u64 {
            return Err(Error::range("expression nested too deeply").with_hint("the evaluation depth limit was reached"));
        }
        if level == 0 {
            return match ch.tree.node(ch.verb) {
                Node::OpVal { op, .. } if ops::by_id(*op).is_some() || self.syms.name(*op) == ops::TRACK => match (ch.verb_arity, y) {
                    (1, None) => self.monad(*op, x),
                    (2, Some(y)) => {
                        let def = self.op_def(*op)?;
                        #[cfg(feature = "host")]
                        if let Some(r) = self.ext_dyad(def.glyph, &x, &y) {
                            return r;
                        }
                        match def.atomic {
                            Some(a) => ops::atomic(&self.syms, a, &x, &y),
                            None => self.dyad(*op, x, y),
                        }
                    }
                    _ => Err(Error::typ("the verb of an adverb was given the wrong number of operands")),
                },
                Node::OpVal { op, .. } => Err(self.unknown_op(*op)),
                _ => match (ch.verb_arity, y) {
                    #[cfg(feature = "speed")]
                    (1, None) if ch.body.is_some() => self.run_body(ch.body.clone().unwrap_or(Value::Undefined), x, None),
                    #[cfg(feature = "speed")]
                    (2, Some(y)) if ch.body.is_some() => self.run_body(ch.body.clone().unwrap_or(Value::Undefined), x, Some(y)),
                    (1, None) => self.apply_fast(&ch.verb_val, x, None),
                    (2, Some(y)) => self.apply_fast(&ch.verb_val, x, Some(y)),
                    _ => Err(Error::typ("the verb of an adverb was given the wrong number of operands")),
                },
            };
        }
        adverb_dispatch::call_adverb_at_level!(self, ch, level, x, y)
    }
}
