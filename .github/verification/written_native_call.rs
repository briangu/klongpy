//! Bounded observer for the two positional native calls in the strict step body.

#[macro_use]
#[path = "../../native/klong-core/src/interp/expression.rs"]
mod expression;

use std::{rc::Rc, vec::Vec};

/// Keep the written-call routing and feature gates identical to production.
#[path = "../../native/klong-core/src/interp/written_call.rs"]
mod production;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NodeId(u32);
const NONE: NodeId = NodeId(u32::MAX);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SymId(u32);

#[cfg(feature = "speed")]
mod sym {
    pub(super) fn is_arg(sym: super::SymId) -> bool {
        sym.0 < 3
    }
}

#[cfg(feature = "speed")]
struct Interner;

#[cfg(feature = "speed")]
impl Interner {
    fn qual_base(&self, _: SymId) -> Option<SymId> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    start: u32,
    len: u32,
}

#[derive(Debug)]
enum Node {
    Fn {
        a: NodeId,
        args: Range,
        has_args: bool,
        arity: u8,
        literal: bool,
    },
    Sym(SymId),
    #[allow(dead_code)]
    QSym(SymId),
    #[cfg(feature = "speed")]
    #[allow(dead_code)]
    Lit(i64),
    #[cfg(feature = "speed")]
    #[allow(dead_code)]
    OpVal {
        glyph: char,
    },
}

#[derive(Debug)]
struct Tree {
    nodes: [Node; 4],
    actual_range: Range,
    arguments: [u32; 2],
}

impl Tree {
    #[cfg(feature = "speed")]
    fn is_real(_: NodeId) -> bool {
        panic!("the native target cannot have a code body")
    }

    fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0 as usize]
    }
    fn ids(&self, args: Range) -> &[u32] {
        assert!(args == self.actual_range);
        &self.arguments
    }
}

#[derive(Debug)]
#[allow(dead_code)]
enum Func {
    Native(u32),
    #[cfg(feature = "speed")]
    Code {
        tree: &'static Rc<Tree>,
        node: NodeId,
        callback: Option<usize>,
    },
}

#[derive(Clone, Copy, Debug)]
struct Function(&'static Func);

impl std::ops::Deref for Function {
    type Target = Func;
    fn deref(&self) -> &Func {
        self.0
    }
}

impl PartialEq for Function {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for Function {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Sym(SymId),
    Fn(Function),
    Int(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Error(u8);
impl Error {
    fn internal(_: &str) -> Self {
        panic!("expected the installed call's typed node")
    }
}
type Result<T> = core::result::Result<T, Error>;

enum Layer {
    None,
    Tree(Rc<Tree>, Range),
}

trait PushSlot<T> {
    fn push_slot(&mut self, item: T);
}

impl<T> PushSlot<T> for Vec<T> {
    fn push_slot(&mut self, item: T) {
        self.push(item);
    }
}

impl PushSlot<Vec<Layer>> for LayerPool {
    fn push_slot(&mut self, item: Vec<Layer>) {
        self.push(item);
    }
}

fn try_push<S: PushSlot<T>, T>(values: &mut S, item: T) -> Result<()> {
    values.push_slot(item);
    Ok(())
}

#[allow(dead_code)]
fn try_vec<T>(cap: usize) -> Result<Vec<T>> {
    Ok(Vec::with_capacity(cap))
}

struct Config {
    strict: u8,
}

#[derive(Default)]
struct LayerPool(Option<Vec<Layer>>);

impl LayerPool {
    fn pop(&mut self) -> Option<Vec<Layer>> {
        self.0.take()
    }

    fn len(&self) -> usize {
        usize::from(self.0.is_some())
    }

    // The fixture models a cold pool or one recyclable buffer.
    fn push(&mut self, buffer: Vec<Layer>) {
        assert!(self.0.is_none());
        self.0 = Some(buffer);
    }
}

struct Interp {
    cfg: Config,
    layer_pool: LayerPool,
    recycled: Option<*const Layer>,
    fallback_calls: usize,
    #[cfg(feature = "speed")]
    syms: Interner,
    #[cfg(feature = "speed")]
    lex_base: usize,
    #[cfg(feature = "speed")]
    lookups: usize,
    tree: Rc<Tree>,
    callee: SymId,
    native: Value,
    result: Result<Value>,
    resolve_error: Option<Error>,
    operand_error: Option<(usize, Error)>,
    resolves: usize,
    reads: usize,
    bound: Vec<Value>,
    values: [i64; 2],
    invoked: bool,
    #[cfg(feature = "wide-args")]
    extra_args: Vec<Value>,
}

// The certificate fixes these calls' node shape. Model resolution, evaluation
// and invocation at their call boundaries while checking every value passed
// between them by the production dispatcher.
impl Interp {
    #[cfg(feature = "speed")]
    fn lookup(&mut self, callee: SymId) -> Result<Option<Value>> {
        assert!(callee == self.callee && self.lookups == 0);
        assert!(self.resolves == 0 && self.reads == 0 && self.bound.is_empty());
        self.lookups += 1;
        Ok(Some(self.native))
    }

    #[cfg(feature = "speed")]
    fn callback_base(&self, _: Option<usize>) -> usize {
        panic!("the native target cannot have a code body")
    }

    fn node_value(&self, tree: &Rc<Tree>, id: NodeId) -> Value {
        assert!(Rc::ptr_eq(tree, &self.tree) && id == NodeId(1));
        let Node::Sym(s) = tree.node(id) else {
            panic!("expected a callee name")
        };
        Value::Sym(*s)
    }

    fn resolve(
        &mut self,
        f: &mut Value,
        layers: &mut Vec<Layer>,
        arity: &mut u8,
        node: &mut bool,
        calling: bool,
    ) -> Result<()> {
        assert!(calling && *arity == 2 && !*node && self.reads == 0);
        assert!(matches!(layers.as_slice(), [Layer::Tree(tree, range)]
            if Rc::ptr_eq(tree, &self.tree) && *range == self.tree.actual_range));
        self.resolves += 1;
        if self.resolves == 1 {
            assert!(*f == Value::Sym(self.callee));
            if let Some(error) = self.resolve_error {
                return Err(error);
            }
            *f = self.native;
        } else {
            assert!(*f == self.native && self.resolves <= 3);
        }
        Ok(())
    }

    #[cfg(feature = "speed")]
    fn resolves_further(f: &Value) -> bool {
        assert!(Self::is_native(f));
        false
    }

    fn params_of(f: &Value) -> Option<(Rc<Tree>, Range)> {
        assert!(Self::is_native(f));
        None
    }

    fn literal_arity(_: &Value) -> u8 {
        panic!("the exact calls have two operands")
    }

    fn too_many(&self, _: &Value, _: usize, _: usize) -> Error {
        panic!("both exact calls pass their declared arity")
    }

    fn projection(&mut self, _: &Rc<Tree>, _: NodeId, _: Option<usize>, _: usize) -> Result<Value> {
        panic!("both exact calls have no placeholders")
    }

    fn is_native(f: &Value) -> bool {
        matches!(f, Value::Fn(func) if matches!(&**func, Func::Native(_)))
    }

    fn check_wild_width(f: &Value, n: usize) -> Result<()> {
        assert!(Self::is_native(f) && n == 2);
        Ok(())
    }

    fn is_function_slot(&self, tree: &Tree, f: &Value, k: usize, q: u32) -> bool {
        assert!(std::ptr::eq(tree, &*self.tree) && *f == self.native);
        assert!(k == self.reads && q == self.tree.arguments[k]);
        false
    }

    fn eval_op(&mut self, tree: &Rc<Tree>, id: NodeId, call: bool) -> Result<Value> {
        assert!(Rc::ptr_eq(tree, &self.tree) && call && self.reads < 2);
        assert_eq!(id.0, self.tree.arguments[self.reads]);
        assert_eq!(self.resolves, if cfg!(feature = "speed") { 1 } else { 3 });
        let k = self.reads;
        self.reads += 1;
        if let Some((failed, error)) = self.operand_error {
            if failed == k {
                return Err(error);
            }
        }
        Ok(Value::Int(self.values[k]))
    }

    fn args_or<T>(&mut self, k: usize, value: Result<T>) -> Result<T> {
        assert_eq!(k, self.bound.len());
        if value.is_err() {
            self.bound.clear();
        }
        value
    }

    fn arg(&mut self, k: usize, symbol: SymId, value: Value) -> Result<()> {
        assert!(k == self.bound.len() && symbol == SymId(k as u32) && self.reads == k + 1);
        assert!(value == Value::Int(self.values[k]));
        self.bound.push(value);
        Ok(())
    }

    #[cfg(feature = "wide-args")]
    fn is_wild(_: &Value) -> bool {
        panic!("a two-argument call cannot need its wide argument path")
    }

    #[cfg(feature = "wide-args")]
    fn eval(&mut self, _: &Rc<Tree>, _: NodeId, _: bool) -> Result<Value> {
        panic!("a two-argument call cannot have extra operands")
    }

    fn eval_call_slow(
        &mut self,
        _: &Rc<Tree>,
        _: NodeId,
        _: &mut Vec<Layer>,
        _: Value,
        _: Value,
        _: u8,
        _: bool,
    ) -> Result<Value> {
        panic!("resolving a native dyad must leave one argument layer")
    }

    fn run_fn(&mut self, f: Value, n: usize) -> Result<Value> {
        assert!(f == self.native && n == 2 && self.reads == 2 && !self.invoked);
        assert!(
            matches!(self.bound.as_slice(), [Value::Int(x), Value::Int(y)] if [*x, *y] == self.values)
        );
        self.invoked = true;
        self.bound.clear();
        self.result
    }
}

fn exact_call_observer() -> Interp {
    let callee = if kani::any() { SymId(7) } else { SymId(8) };
    let allocation = Box::leak(Box::new(Func::Native(kani::any())));
    let native = Value::Fn(Function(allocation));
    let args = Range {
        start: kani::any(),
        len: 2,
    };
    let reversed: bool = kani::any();
    let tree = Rc::new(Tree {
        nodes: [
            Node::Fn {
                a: NodeId(1),
                args,
                has_args: true,
                arity: 2,
                literal: false,
            },
            Node::Sym(callee),
            Node::Sym(SymId(4)),
            Node::Sym(SymId(5)),
        ],
        actual_range: args,
        arguments: if reversed { [3, 2] } else { [2, 3] },
    });
    let resolve_error = kani::any::<bool>().then(|| Error(kani::any()));
    let operand_error =
        kani::any::<bool>().then(|| (usize::from(kani::any::<bool>()), Error(kani::any())));
    let result = if kani::any() {
        Ok(Value::Int(kani::any()))
    } else {
        Err(Error(kani::any()))
    };
    Interp {
        cfg: Config { strict: 2 },
        layer_pool: LayerPool::default(),
        recycled: None,
        fallback_calls: 0,
        #[cfg(feature = "speed")]
        syms: Interner,
        #[cfg(feature = "speed")]
        lex_base: 0,
        #[cfg(feature = "speed")]
        lookups: 0,
        tree: Rc::clone(&tree),
        callee,
        native,
        result,
        resolve_error,
        operand_error,
        resolves: 0,
        reads: 0,
        bound: Vec::new(),
        values: kani::any(),
        invoked: false,
        #[cfg(feature = "wide-args")]
        extra_args: Vec::new(),
    }
}

#[kani::proof]
fn written_exact_call_routes_the_resolved_dyad_and_arguments() {
    let mut ip = exact_call_observer();
    let tree = Rc::clone(&ip.tree);
    let (resolve_error, operand_error, result) = (ip.resolve_error, ip.operand_error, ip.result);
    let actual = ip.eval_call_in(&tree, NodeId(0), &mut Vec::new());
    assert!(ip.bound.is_empty());
    #[cfg(feature = "wide-args")]
    assert!(ip.extra_args.is_empty());
    match (resolve_error, operand_error) {
        (Some(e), _) => {
            assert!(actual == Err(e) && ip.reads == 0 && !ip.invoked);
        }
        (_, Some((k, e))) => {
            assert!(actual == Err(e) && ip.reads == k + 1 && !ip.invoked);
        }
        _ => {
            assert!(actual == result && ip.invoked);
        }
    }
}

fn observe_fallback(
    ip: &mut Interp,
    tree: &Rc<Tree>,
    id: NodeId,
    layers: &mut Vec<Layer>,
) -> Result<Value> {
    assert!(
        Rc::ptr_eq(tree, &ip.tree) && id == NodeId(0),
        "the original call reaches the fallback"
    );
    assert!(layers.is_empty() && ip.layer_pool.len() == 0);
    if let Some(recycled) = ip.recycled {
        assert_eq!(
            layers.as_ptr(),
            recycled,
            "the existing layer buffer is reused"
        );
    } else {
        assert_eq!(layers.capacity(), 0);
    }
    #[cfg(feature = "speed")]
    assert_eq!(
        ip.lookups, 1,
        "the named shortcut must check the native binding"
    );
    assert!(
        ip.fallback_calls == 0
            && ip.resolves == 0
            && ip.reads == 0
            && ip.bound.is_empty()
            && !ip.invoked
    );
    ip.fallback_calls += 1;
    layers.push(Layer::Tree(Rc::clone(tree), tree.actual_range));
    ip.result
}

#[kani::proof]
#[kani::stub(Interp::eval_call_in, observe_fallback)]
fn written_exact_call_rejects_named_shortcut_and_recycles_layers() {
    let mut ip = exact_call_observer();
    let tree = Rc::clone(&ip.tree);
    if kani::any() {
        let buffer = Vec::with_capacity(4);
        ip.recycled = Some(buffer.as_ptr());
        ip.layer_pool.push(buffer);
    }
    let actual = ip.eval_call(&tree, NodeId(0));
    assert_eq!(
        ip.fallback_calls, 1,
        "the written call must reach the general dispatcher"
    );
    assert_eq!(actual, ip.result);
    assert!(ip.reads == 0 && ip.bound.is_empty() && !ip.invoked);
    let Some(buffer) = &ip.layer_pool.0 else {
        panic!("the used buffer is returned to the pool");
    };
    assert!(buffer.is_empty(), "returned layer buffers are cleared");
    if let Some(recycled) = ip.recycled {
        assert_eq!(
            buffer.as_ptr(),
            recycled,
            "the same layer buffer is returned to the pool"
        );
    }
}
