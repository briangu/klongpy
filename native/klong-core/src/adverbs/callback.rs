use super::{Chain, Interp, Result, Value};

impl Interp {
    pub(super) fn f2(&mut self, ch: &Chain, level: usize, x: Value, y: Value) -> Result<Value> {
        self.tick()?;
        self.chain_call(ch, level - 1, x, Some(y))
    }
}
