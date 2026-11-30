//! Fast operand guard and result dispatch shared with the verification harness.
macro_rules! eval_operand_leaf {
    ($self:expr, $tree:expr, $id:expr, $call:expr) => {{
        #[cfg(feature = "host")]
        let plain = !$self.post;
        #[cfg(not(feature = "host"))]
        let plain = true;
        // (only where `eval` would record nothing: no new deepest evaluation, no new deepest stack; the statistics and the place where a
        // limit is met are what they are without this)
        if plain
            && $self.depth < $self.cfg.max_depth
            && $self.depth < $self.max_depth_seen
            && $self.stack_base.abs_diff(stack_here()) <= $self.checked_stack_window()
            && Tree::is_real($id)
        {
            match $tree.node($id) {
                Node::Lit(v) => return Ok(v.dup()),
                Node::Sym(s) => {
                    if let Ok(Some(v)) = $self.lookup(*s) {
                        return Ok(v);
                    }
                }
                Node::Dyad { op, l, r, missing: false } => {
                    if let Some(v) = $self.leaf_dyad($tree, *op, *l, *r) {
                        return Ok(v);
                    }
                }
                _ => {}
            }
        }
        $self.eval($tree, $id, $call)
    }};
}
