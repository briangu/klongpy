//! Operand and argument sequencing shared by the evaluator and its verification harness.
//! Expansion keeps the original evaluator locals and returns on its stack.

macro_rules! eval_dyad_operands {
    (
        right $right:ident = $eval_right:expr,
        missing $missing:expr => $undefined:expr,
        after_right $after_right:block,
        left $left:ident = $eval_left:expr,
        apply $apply:block $(,)?
    ) => {{
        let $right = if $missing { $undefined } else { $eval_right? };
        $after_right
        let $left = $eval_left?;
        $apply
    }};
}

macro_rules! eval_positional_arguments {
    ($nodes:expr, ($slot:ident, $node:ident) => $eval:block, $value:ident => $bind:expr $(,)?) => {
        for ($slot, &$node) in ($nodes).enumerate() {
            let $value = $eval?;
            $bind?;
        }
    };
}
