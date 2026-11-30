use super::{Chain, Interp, Result, Value};

impl Interp {
    pub(super) fn fold_seeded(&mut self, ch: &Chain, level: usize, a: Value, b: Value) -> Result<Value> {
        if b.is_empty() {
            return Ok(a);
        }
        if b.is_atom() {
            return self.f2(ch, level, a, b);
        }
        let mut acc = a;
        #[cfg_attr(klong_verify_fold, kani::loop_invariant(self.prefix(kani::index, &acc)))]
        #[cfg_attr(klong_verify_fold, kani::loop_modifies(&self.visits, &acc))]
        for i in 0..b.len().unwrap_or(0) {
            acc = self.f2(ch, level, acc, b.item(i))?;
        }
        Ok(acc)
    }
}
