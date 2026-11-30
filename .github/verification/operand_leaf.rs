//! Check the production operand-selection control flow on modeled leaf values.
#[macro_use]
#[path = "../../native/klong-core/src/interp/operand_leaf.rs"]
mod operand_leaf;

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

static CURRENT_STACK: AtomicUsize = AtomicUsize::new(0);

fn stack_here() -> usize {
    CURRENT_STACK.load(Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NodeId(u32);

const NONE: NodeId = NodeId(u32::MAX);
const SEMI: NodeId = NodeId(u32::MAX - 1);

#[derive(Clone, Copy, Debug, PartialEq, Eq, kani::Arbitrary)]
enum Value {
    Int(i64),
    Row { identity: u32, fields: [i64; 2] },
}

impl Value {
    fn dup(&self) -> Self {
        *self
    }
}

enum Node {
    Lit(Value),
    Sym(u32),
    Dyad {
        op: u32,
        l: NodeId,
        r: NodeId,
        missing: bool,
    },
}

struct Tree([Node; 7]);

impl Tree {
    fn is_real(id: NodeId) -> bool {
        id != NONE && id != SEMI
    }

    fn node(&self, id: NodeId) -> &Node {
        &self.0[id.0 as usize]
    }
}

struct Config {
    max_depth: u32,
    stack_limit: Option<usize>,
}

struct Evaluator {
    #[cfg(feature = "host")]
    post: bool,
    cfg: Config,
    depth: u32,
    max_depth_seen: u32,
    stack_base: usize,
    max_stack_seen: usize,
    tree: *const Tree,
    id: NodeId,
    call: bool,
    total: i64,
    row: Option<Value>,
    fallback: Result<Value, u32>,
    lookup_count: u8,
    eval_count: u8,
}

impl Evaluator {
    fn checked_stack_window(&self) -> usize {
        self.max_stack_seen
            .min(self.cfg.stack_limit.unwrap_or(usize::MAX))
    }

    fn lookup(&mut self, symbol: u32) -> Result<Option<Value>, u32> {
        self.lookup_count += 1;
        match self.id.0 {
            3 => {
                assert!(symbol == 18);
                Ok(Some(Value::Int(self.total)))
            }
            4 | 5 => {
                assert!(symbol == 27);
                self.row.map(Some).ok_or(0)
            }
            _ => panic!("unexpected lookup"),
        }
    }

    fn leaf_dyad(
        &mut self,
        _tree: &Tree,
        _op: u32,
        _left: NodeId,
        _right: NodeId,
    ) -> Option<Value> {
        panic!("a malformed dyad or leaf reached the arithmetic fast path")
    }

    fn eval(&mut self, tree: &Tree, id: NodeId, call: bool) -> Result<Value, u32> {
        self.eval_count += 1;
        assert!(core::ptr::eq(tree, self.tree));
        assert!(id == self.id && call == self.call);
        self.fallback
    }

    fn eval_op(&mut self, tree: &Tree, id: NodeId, call: bool) -> Result<Value, u32> {
        eval_operand_leaf!(self, tree, id, call)
    }
}

#[kani::proof]
fn exact_operand_leaf_dispatch_preserves_values_from_known_frame() {
    let tree = Tree([
        Node::Lit(Value::Int(0)),
        Node::Lit(Value::Int(0)),
        Node::Lit(Value::Int(1)),
        Node::Sym(18),
        Node::Sym(27),
        Node::Sym(27),
        Node::Dyad {
            op: 9,
            l: NodeId(4),
            r: NodeId(1),
            missing: true,
        },
    ]);
    let selector: usize = kani::any();
    kani::assume(selector < 9);
    let id = [
        NodeId(0),
        NodeId(1),
        NodeId(2),
        NodeId(3),
        NodeId(4),
        NodeId(5),
        NodeId(6),
        NONE,
        SEMI,
    ][selector];
    let call = kani::any();
    let total = kani::any();
    let row = kani::any::<bool>().then(|| Value::Row {
        identity: kani::any(),
        fields: kani::any(),
    });
    let fallback = if kani::any() {
        Ok(kani::any())
    } else {
        Err(kani::any())
    };
    #[cfg(feature = "host")]
    let post = kani::any();
    #[cfg(not(feature = "host"))]
    let post = false;
    let mut interp = Evaluator {
        #[cfg(feature = "host")]
        post,
        cfg: Config {
            max_depth: kani::any(),
            stack_limit: kani::any(),
        },
        depth: kani::any(),
        max_depth_seen: kani::any(),
        stack_base: kani::any(),
        max_stack_seen: kani::any(),
        tree: core::ptr::from_ref(&tree),
        id,
        call,
        total,
        row,
        fallback,
        lookup_count: 0,
        eval_count: 0,
    };
    let address: usize = kani::any();
    CURRENT_STACK.store(address, Relaxed);
    let next_depth = u64::from(interp.depth) + 1;
    let stack_used = (address as u128).abs_diff(interp.stack_base as u128);
    let eligible = !post
        && next_depth <= u64::from(interp.cfg.max_depth)
        && next_depth <= u64::from(interp.max_depth_seen)
        && stack_used <= interp.max_stack_seen as u128
        && interp
            .cfg
            .stack_limit
            .is_none_or(|limit| stack_used <= limit as u128);
    let leaf = if eligible {
        match selector {
            0 | 1 => Some(Value::Int(0)),
            2 => Some(Value::Int(1)),
            3 => Some(Value::Int(total)),
            4 | 5 => row,
            _ => None,
        }
    } else {
        None
    };
    let result = interp.eval_op(&tree, id, call);
    assert!(
        result == leaf.map(Ok).unwrap_or(fallback),
        "wrong operand result"
    );
    assert!(
        interp.eval_count == u8::from(leaf.is_none()),
        "wrong number of fallback calls"
    );
    assert!(
        interp.lookup_count == u8::from(eligible && (3..6).contains(&selector)),
        "wrong number of lookups"
    );
}
