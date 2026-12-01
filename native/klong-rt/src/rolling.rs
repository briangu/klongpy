//! Rolling window system functions (`.mavg`, `.msum`, `.mstd`).
use alloc::rc::Rc;

use klong_core::error::Result;
use klong_core::rolling::{eval_rolling, RollingOp};
use klong_core::{Error, Interp, Value};

fn two<'a>(args: &'a [Value], name: &str) -> Result<(&'a Value, &'a Value)> {
    match args {
        [x, y] => Ok((x, y)),
        _ => Err(Error::arity(klong_core::msg!("{} takes 2 arguments, got {}", name, args.len()))),
    }
}

pub(crate) fn register(interp: &mut Interp) {
    for (name, op) in [
        (".mavg", RollingOp::Avg),
        (".msum", RollingOp::Sum),
        (".mstd", RollingOp::Std),
    ] {
        interp.register(
            name,
            2,
            Rc::new(move |_: &mut Interp, a: &[Value]| {
                let (n, x) = two(a, name)?;
                eval_rolling(name, op, n, x)
            }),
        );
    }
}
