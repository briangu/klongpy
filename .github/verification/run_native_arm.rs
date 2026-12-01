//! Check the production function runner at the boundary of a resolved native dyad.
use std::{cell::Cell, rc::Rc, vec::Vec};

#[macro_use]
#[path = "../../native/klong-core/src/interp/body_call.rs"]
mod body_call;

#[path = "../../native/klong-core/src/interp/function_runner.rs"]
mod production;

type SymId = u32;
type NodeId = u32;
type Range = u32;
type CallbackScope = u32;
struct Error(Rc<u8>);

type Result<T> = std::result::Result<T, Error>;
type NativeFn = Rc<dyn Fn(&mut Interp, &[Value]) -> Result<Value>>;

#[derive(Clone)]
enum Value {
    Fn(Rc<Func>),
    Int(i64),
    #[allow(dead_code)]
    Sym(SymId),
}

#[allow(dead_code)]
enum Func {
    Code {
        tree: Rc<Tree>,
        node: NodeId,
        callback: Option<CallbackScope>,
    },
    Lazy(()),
    Native {
        arity: u8,
        f: NativeFn,
        name: SymId,
    },
    Proj {},
}

#[allow(dead_code)]
enum Node {
    Body {
        stmts: Range,
        locals: Range,
        has_params: bool,
    },
    Other,
}

struct Tree {
    module: Cell<u16>,
}

impl Tree {
    fn node(&self, _: NodeId) -> &Node {
        panic!("not a code function")
    }
    fn ids(&self, _: Range) -> &[u32] {
        panic!("not a code function")
    }
}

#[derive(PartialEq, Eq)]
enum Stage {
    Ready,
    Ticked,
    Invoked,
}

struct Interp {
    tick_failure: Option<Rc<u8>>,
    callback_failure: Option<Rc<u8>>,
    original: NativeFn,
    name: SymId,
    slots: [i64; 3],
    slot_count: usize,
    args: [i64; 2],
    stage: Stage,
    answer: i64,
    cur_mod: u16,
    lex_base: usize,
    frames: Vec<()>,
}

impl Interp {
    // Only the code/host path uses these. Any erroneous entry fails a check.
    fn open_fn_frame(&mut self, _: usize, _: Value, _: &[u32]) -> Result<()> {
        panic!("not a code function")
    }
    fn run_name(&mut self, _: Value, _: SymId, _: usize) -> Result<Value> {
        panic!("not a symbol")
    }
    fn run_lazy(&mut self, _: &(), _: &Value, _: usize) -> Result<Value> {
        panic!("not lazy")
    }
    fn callback_base(&self, _: Option<CallbackScope>) -> usize {
        panic!("not a code function")
    }
    fn pop_frame(&mut self) {
        panic!("no code frame")
    }
    fn eval(&mut self, _: &Rc<Tree>, _: NodeId, _: bool) -> Result<Value> {
        panic!("no code node")
    }
    fn eval_seq(&mut self, _: &Rc<Tree>, _: Range) -> Result<Value> {
        panic!("no code body")
    }
    #[cfg(feature = "host")]
    fn forward_ipc_float(&self, _: &Rc<Tree>, _: NodeId) -> bool {
        panic!("no code node")
    }
    #[cfg(feature = "host")]
    fn eval_value(&mut self, _: &Rc<Tree>, _: NodeId, _: bool, _: bool) -> Result<Value> {
        panic!("no code node")
    }

    fn enter_mod(&mut self, new_mod: u16) -> u16 {
        core::mem::replace(&mut self.cur_mod, new_mod)
    }
    fn leave_mod(&mut self, saved: u16) {
        self.cur_mod = saved;
    }

    fn tick(&mut self) -> Result<()> {
        assert!(self.stage == Stage::Ready && self.slot_count == 3);
        self.stage = Stage::Ticked;
        match &self.tick_failure {
            Some(error) => Err(Error(Rc::clone(error))),
            None => Ok(()),
        }
    }

    // The slot observer models release of two arguments above one enclosing slot.
    fn drop_args(&mut self, n: usize) {
        assert_eq!(n, 2);
        assert_eq!(self.slot_count, 3);
        self.slot_count -= n;
    }

    fn run_native(&mut self, n: usize, arity: u8, native: NativeFn, name: SymId) -> Result<Value> {
        assert!(
            self.stage == Stage::Ticked,
            "native invocation follows a successful tick"
        );
        assert!(
            n == 2 && arity == 2 && name == self.name,
            "the native call receives its original metadata"
        );
        assert!(
            Rc::ptr_eq(&native, &self.original),
            "the native call receives the original Rc"
        );
        let args = [Value::Int(self.slots[1]), Value::Int(self.slots[2])];
        let result = native(self, &args);
        self.drop_args(n);
        result
    }
}

fn callback(ip: &mut Interp, args: &[Value]) -> Result<Value> {
    assert!(ip.stage == Stage::Ticked && ip.slot_count == 3);
    assert!(matches!(args, [Value::Int(a), Value::Int(b)] if *a == ip.args[0] && *b == ip.args[1]));
    ip.stage = Stage::Invoked;
    match &ip.callback_failure {
        Some(error) => Err(Error(Rc::clone(error))),
        None => Ok(Value::Int(ip.answer)),
    }
}

#[kani::proof]
fn run_fn_observes_native_dyad_handoff() {
    let (outer, left, right, answer) = kani::any();
    let tick_failure = kani::any::<bool>().then(|| Rc::new(kani::any()));
    let callback_failure = kani::any::<bool>().then(|| Rc::new(kani::any()));
    let native: NativeFn = Rc::new(callback);
    let name = kani::any();
    let mut ip = Interp {
        tick_failure: tick_failure.clone(),
        callback_failure: callback_failure.clone(),
        original: Rc::clone(&native),
        name,
        slots: [outer, left, right],
        slot_count: 3,
        args: [left, right],
        stage: Stage::Ready,
        answer,
        cur_mod: 0,
        lex_base: 0,
        frames: Vec::new(),
    };
    let actual = ip.run_fn(
        Value::Fn(Rc::new(Func::Native {
            arity: 2,
            f: native,
            name,
        })),
        2,
    );
    assert!(ip.slot_count == 1 && ip.slots[0] == outer);
    assert!(
        ip.stage
            == if tick_failure.is_some() {
                Stage::Ticked
            } else {
                Stage::Invoked
            }
    );
    assert_eq!(Rc::strong_count(&ip.original), 1);
    match tick_failure.or(callback_failure) {
        Some(expected) => {
            assert!(matches!(actual, Err(Error(error)) if Rc::ptr_eq(&error, &expected)));
        }
        None => {
            assert!(matches!(actual, Ok(Value::Int(x)) if x == answer));
        }
    };
}
