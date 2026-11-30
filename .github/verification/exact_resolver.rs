//! Verify production resolution of an installed exact dyad.
use std::rc::Rc;

#[macro_use]
#[path = "../../native/klong-core/src/interp/resident_resolve.rs"]
mod resident;
#[path = "../../native/klong-core/src/interp/resolver.rs"]
mod production;

macro_rules! resolve_message {
    ($($token:tt)*) => {
        ()
    };
}
pub(crate) use resolve_message as msg;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SymId(u32);
mod sym {
    use super::SymId;
    pub fn is_arg(s: SymId) -> bool {
        s.0 < 3
    }
    pub const DOT_F: SymId = SymId(3);
}
#[derive(Clone, Copy)]
struct NodeId(u32);
const NONE: NodeId = NodeId(u32::MAX);
#[derive(Clone, Copy, PartialEq, Eq)]
struct Range {
    start: u32,
    len: u32,
}
#[derive(PartialEq, Eq)]
enum Kind {
    Name,
}
struct Error {
    kind: Kind,
}
impl Error {
    fn name(_: ()) -> Self {
        panic!("the exact call has an installed binding")
    }
    fn with_hint(self, _: ()) -> Self {
        panic!("the exact call has an installed binding")
    }
}
type Result<T> = std::result::Result<T, Error>;

#[allow(dead_code)]
enum Node {
    Fn {
        a: NodeId,
        args: Range,
        has_args: bool,
        arity: u8,
    },
    QSym(SymId),
    Other,
}

struct Tree([u32; 2]);
impl Tree {
    fn node(&self, _: NodeId) -> &Node {
        panic!("a native value has no tree body")
    }
    fn ids(&self, _: Range) -> &[u32] {
        &self.0
    }
}
type Native = Rc<dyn Fn() -> i64>;
#[allow(dead_code)]
enum Func {
    Native {
        name: SymId,
        arity: u8,
        native: Native,
    },
    Code {
        tree: Rc<Tree>,
        node: NodeId,
        callback: Option<usize>,
    },
    Lazy(()),
    Proj {
        f: ProjectedCallee,
        args: [Slot; 1],
    },
}
struct ProjectedCallee;
impl ProjectedCallee {
    fn clone(&self) -> Value {
        panic!("native functions have no projected callee")
    }
}

#[derive(Clone)]
enum Value {
    Sym(SymId),
    Fn(Rc<Func>),
}
#[derive(Clone)]
#[allow(dead_code)]
enum Slot {
    Hole,
    Bound,
}
#[allow(dead_code)]
enum Layer {
    Tree(Rc<Tree>, Range),
    Slots(Vec<Slot>),
    None,
}

// A single original argument layer. Projection inserts are forbidden and
// checked at the boundary before the model acquires any projection storage.
struct Vec<T>(Option<T>);

impl<T> Vec<T> {
    fn extend(&mut self, _: impl IntoIterator<Item = T>) {
        panic!("no projection storage for a native call")
    }
}

struct Config {
    strict: u8,
}
struct Interner;
impl Interner {
    fn qual_base(&self, _: SymId) -> Option<SymId> {
        panic!("the installed names are unqualified")
    }
    fn name(&self, _: SymId) -> &str {
        panic!("the exact call has an installed binding")
    }
}
struct Interp {
    cfg: Config,
    syms: Interner,
    lex_base: usize,
    globals: [Rc<Func>; 2],
    requested: SymId,
    lookups: usize,
}

impl Interp {
    fn lookup(&mut self, s: SymId) -> Result<Option<Value>> {
        assert!(
            s == self.requested && self.lookups == 0,
            "the original exact name is resolved once"
        );
        self.lookups += 1;
        let index = match s.0 {
            7 => 0,
            8 => 1,
            _ => panic!("expected an installed exact name"),
        };
        Ok(Some(Value::Fn(Rc::clone(&self.globals[index]))))
    }
    fn is_callable(value: &Value) -> bool {
        matches!(value, Value::Fn(_))
    }
    fn is_fn_value(value: &Value) -> bool {
        matches!(value, Value::Fn(_))
    }
    fn names_function(&mut self, _: &Value, _: SymId) -> Result<bool> {
        panic!("the binding is directly callable")
    }
    fn not_a_function(&self, _: SymId, _: &Value) -> Error {
        panic!("the binding is directly callable")
    }
    fn node_value(&self, _: &Rc<Tree>, _: NodeId) -> Value {
        panic!("native functions have no body")
    }
    fn callback_base(&self, _: Option<usize>) -> usize {
        panic!("native functions have no body")
    }
    fn lazy_next(&mut self, _: &()) -> Result<Option<(Value, u8)>> {
        panic!("native functions have no lazy body")
    }
}

fn try_push<T>(_: &mut Vec<T>, _: T) -> Result<()> {
    panic!("native functions add no layers")
}
fn try_vec<T>(_: usize) -> Result<Vec<T>> {
    panic!("native functions have no projection")
}

#[kani::proof]
fn exact_resolver_keeps_callback_and_argument_layer() {
    let add: Native = Rc::new(|| 1);
    let mul: Native = Rc::new(|| 2);
    let add_value = Rc::new(Func::Native {
        name: SymId(7),
        arity: 2,
        native: Rc::clone(&add),
    });
    let mul_value = Rc::new(Func::Native {
        name: SymId(8),
        arity: 2,
        native: Rc::clone(&mul),
    });
    let multiply: bool = kani::any();
    let sid = if multiply { SymId(8) } else { SymId(7) };
    let (expected_value, expected_native) = if multiply {
        (&mul_value, &mul)
    } else {
        (&add_value, &add)
    };
    let mut ip = Interp {
        cfg: Config { strict: 2 },
        syms: Interner,
        lex_base: 0,
        globals: [Rc::clone(&add_value), Rc::clone(&mul_value)],
        requested: sid,
        lookups: 0,
    };
    let tree = Rc::new(Tree(kani::any()));
    let args = Range {
        start: kani::any(),
        len: 2,
    };
    let mut layers = Vec(Some(Layer::Tree(Rc::clone(&tree), args)));
    let mut value = Value::Sym(sid);
    let mut arity = 2;
    let mut node = false;
    assert!(ip
        .resolve(&mut value, &mut layers, &mut arity, &mut node, true)
        .is_ok());
    #[cfg(feature = "speed")]
    assert!(!Interp::resolves_further(&value));
    #[cfg(not(feature = "speed"))]
    {
        assert!(ip
            .resolve(&mut value, &mut layers, &mut arity, &mut node, true)
            .is_ok());
        assert!(ip
            .resolve(&mut value, &mut layers, &mut arity, &mut node, true)
            .is_ok());
    }
    assert!(ip.lookups == 1 && arity == 2 && !node);
    assert!(
        matches!(&layers.0, Some(Layer::Tree(actual, range)) if Rc::ptr_eq(actual, &tree) && *range == args)
    );
    let Value::Fn(func) = value else {
        panic!("resolved function expected");
    };
    assert!(Rc::ptr_eq(&func, expected_value));
    let Func::Native {
        name,
        arity,
        native,
    } = &*func
    else {
        panic!("native binding expected");
    };
    assert!(Rc::ptr_eq(native, expected_native) && *name == sid && *arity == 2);
}
