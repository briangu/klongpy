//! Route the typed, single-adverb shape of exact_notional.kg.
#[cfg(feature = "host")]
extern crate alloc;

#[path = "../../native/klong-core/src/adverbs/dispatch.rs"]
mod dispatch;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SymId(u32);

const SLASH: SymId = SymId(1);

struct Chain {
    verb: SymId,
    advs: [u32; 1],
    first_arity: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Int(i64),
    Rows {
        identity: usize,
        len: usize,
    },
    #[cfg(feature = "host")]
    #[allow(dead_code)]
    Ext((External,)),
}

#[cfg(feature = "host")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct External;

#[cfg(feature = "host")]
impl External {
    fn host_native(&self, _: &str) -> Option<Result<Value>> {
        panic!("native fold operands should pass preprocessing unchanged")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Error(u8);
impl Error {
    fn typ(_: &str) -> Self {
        panic!("the parsed adverb and its operands have matching arities")
    }
}
type Result<T> = core::result::Result<T, Error>;

struct Interner;
impl Interner {
    fn name(&self, symbol: SymId) -> &str {
        assert!(symbol == SLASH);
        "/"
    }
}

#[derive(Clone, Copy)]
enum Operand {
    Seed,
    Rows,
}

struct Interp {
    syms: Interner,
    evaluations: u8,
    failure: u8,
    fold_called: bool,
    result: Result<Value>,
    rows: Value,
    verb: SymId,
}

impl Interp {
    fn eval_operand(&mut self, operand: Operand, call: bool) -> Result<Value> {
        assert!(!call);
        let expected = match operand {
            Operand::Seed => 0,
            Operand::Rows => 1,
        };
        assert!(self.evaluations == expected);
        self.evaluations += 1;
        if self.failure == self.evaluations {
            return Err(Error(self.failure));
        }
        Ok(match operand {
            Operand::Seed => Value::Int(0),
            Operand::Rows => self.rows,
        })
    }

    fn evaluate(&mut self, chain: &Chain) -> Result<Value> {
        dispatch::eval_adverb_operands!(
            arity dispatch::last_arity(chain.advs.len(), chain.first_arity),
            monadic { panic!("the seeded fold cannot reach monadic reduction or fusion") },
            left seed = self.eval_operand(Operand::Seed, false),
            right rows = self.eval_operand(Operand::Rows, false),
            dyadic self.chain_call(chain, chain.advs.len(), seed, Some(rows)),
        )
    }

    fn chain_call(
        &mut self,
        chain: &Chain,
        level: usize,
        left: Value,
        right: Option<Value>,
    ) -> Result<Value> {
        dispatch::call_adverb_at_level!(self, chain, level, left, right)
    }

    fn adverb1(&mut self, _: &Chain, _: usize, _: SymId, _: Value) -> Result<Value> {
        panic!("the seeded fold is a dyadic adverb")
    }

    fn adverb2(
        &mut self,
        chain: &Chain,
        level: usize,
        glyph: SymId,
        left: Value,
        right: Value,
    ) -> Result<Value> {
        dispatch::dispatch_dyadic_adverb!(self, chain, level, glyph, left, right, _name => {
            _ => panic!("the parsed glyph denotes the seeded fold"),
        })
    }

    #[cfg(feature = "host")]
    fn host_adverb(
        &mut self,
        _: &Chain,
        _: usize,
        _: &str,
        _: &Value,
        _: Option<&Value>,
    ) -> Option<Result<Value>> {
        panic!("native operands cannot be handed to host adverbs")
    }

    fn fold_seeded(
        &mut self,
        chain: &Chain,
        level: usize,
        seed: Value,
        rows: Value,
    ) -> Result<Value> {
        assert!(!self.fold_called && self.evaluations == 2);
        assert!(chain.verb == self.verb && level == 1);
        assert!(seed == Value::Int(0) && rows == self.rows);
        self.fold_called = true;
        self.result
    }
}

#[kani::proof]
fn parsed_seeded_shape_routes_native_operands_in_order() {
    let verb = SymId(kani::any());
    let failure: u8 = kani::any();
    kani::assume(failure <= 2);
    let result = if kani::any() {
        Err(Error(kani::any()))
    } else {
        Ok(Value::Int(kani::any()))
    };
    let mut ip = Interp {
        syms: Interner,
        evaluations: 0,
        failure,
        fold_called: false,
        result,
        rows: Value::Rows {
            identity: kani::any(),
            len: kani::any(),
        },
        verb,
    };
    let chain = Chain {
        verb,
        advs: [SLASH.0],
        first_arity: 2,
    };
    let actual = ip.evaluate(&chain);
    if failure == 0 {
        assert!(ip.fold_called && ip.evaluations == 2 && actual == result);
    } else {
        assert!(!ip.fold_called && ip.evaluations == failure && actual == Err(Error(failure)));
    }
}

// The next boundary begins with the accumulated total and one packed row,
// after the separately checked traversal has selected them.
mod callback_handoff {
    use super::{dispatch as adverb_dispatch, SymId};

    mod callback_impl {
        include!("../../native/klong-core/src/adverbs/callback.rs");
    }
    mod chain_impl {
        include!("../../native/klong-core/src/interp/chain_call.rs");
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Value {
        Sym(SymId),
        Total(i64),
        Row {
            identity: u32,
            fields: [i64; 2],
        },
        #[cfg(feature = "speed")]
        Undefined,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Error {
        Tick(u8),
        Stack(u8),
        Depth,
        Callback(u8),
    }

    impl Error {
        fn range(_: &str) -> Self {
            Self::Depth
        }
        fn with_hint(self, _: &str) -> Self {
            self
        }
        fn typ(_: &str) -> Self {
            panic!("a named dyad receives exactly two operands")
        }
    }

    type Result<T> = core::result::Result<T, Error>;

    #[allow(dead_code)]
    enum Node {
        Sym,
        OpVal { op: SymId },
    }

    struct Tree {
        id: usize,
        node: Node,
    }

    impl Tree {
        fn node(&self, id: usize) -> &Node {
            assert!(id == self.id);
            &self.node
        }
    }

    struct Chain {
        tree: Tree,
        verb: usize,
        verb_arity: u8,
        verb_val: Value,
        advs: [u32; 1],
        first_arity: u8,
        #[cfg(feature = "speed")]
        body: Option<Value>,
    }

    mod ops {
        use super::*;
        pub(super) const TRACK: &str = "track";
        pub(super) struct Def {
            #[cfg(feature = "host")]
            pub(super) glyph: &'static str,
            pub(super) atomic: Option<u8>,
        }
        pub(super) fn by_id(_: SymId) -> Option<&'static Def> {
            panic!("named symbol is not an operator")
        }
        pub(super) fn atomic(_: &Symbols, _: u8, _: &Value, _: &Value) -> Result<Value> {
            panic!("named symbol is not atomic")
        }
    }

    struct Symbols;
    impl Symbols {
        fn name(&self, _: SymId) -> &str {
            panic!("named symbol is not an operator")
        }
    }

    struct Config {
        max_depth: u32,
    }

    struct Interp {
        syms: Symbols,
        depth: u32,
        cfg: Config,
        phase: u8,
        tick: Result<()>,
        stack: Result<()>,
        result: Result<Value>,
        callee: Value,
        total: Value,
        row: Value,
    }

    impl Interp {
        fn tick(&mut self) -> Result<()> {
            assert!(self.phase == 0);
            self.phase = 1;
            self.tick
        }

        fn check_stack(&mut self) -> Result<()> {
            assert!(self.phase == 1);
            self.phase = 2;
            self.stack
        }

        fn apply_fast(
            &mut self,
            callee: &Value,
            total: Value,
            row: Option<Value>,
        ) -> Result<Value> {
            assert!(self.phase == 2);
            assert!((*callee, total, row) == (self.callee, self.total, Some(self.row)));
            self.phase = 3;
            self.result
        }

        fn adverb1(&mut self, _: &Chain, _: usize, _: SymId, _: Value) -> Result<Value> {
            panic!("a single seeded adverb calls the verb at level zero")
        }

        fn adverb2(&mut self, _: &Chain, _: usize, _: SymId, _: Value, _: Value) -> Result<Value> {
            panic!("a single seeded adverb calls the verb at level zero")
        }

        fn monad(&mut self, _: SymId, _: Value) -> Result<Value> {
            panic!("a named dyad is not an operator")
        }
        fn dyad(&mut self, _: SymId, _: Value, _: Value) -> Result<Value> {
            panic!("a named dyad is not an operator")
        }
        fn op_def(&mut self, _: SymId) -> Result<&'static ops::Def> {
            panic!("a named dyad has no operator definition")
        }
        fn unknown_op(&mut self, _: SymId) -> Error {
            panic!("a named dyad is not an operator")
        }
        #[cfg(feature = "host")]
        fn ext_dyad(&mut self, _: &str, _: &Value, _: &Value) -> Option<Result<Value>> {
            panic!("a named dyad is not a host operator")
        }
        #[cfg(feature = "speed")]
        fn run_body(&mut self, _: Value, _: Value, _: Option<Value>) -> Result<Value> {
            panic!("a named symbol has no literal shortcut")
        }
    }

    #[kani::proof]
    fn seeded_named_callback_reaches_level_zero_in_order() {
        let callee = Value::Sym(SymId(kani::any()));
        let total = Value::Total(kani::any());
        let row = Value::Row {
            identity: kani::any(),
            fields: kani::any(),
        };
        let tick = kani::any::<bool>()
            .then_some(())
            .ok_or_else(|| Error::Tick(kani::any()));
        let stack = kani::any::<bool>()
            .then_some(())
            .ok_or_else(|| Error::Stack(kani::any()));
        let result = if kani::any() {
            Ok(Value::Total(kani::any()))
        } else {
            Err(Error::Callback(kani::any()))
        };
        let max_depth: u32 = kani::any();
        let depth: u32 = kani::any();
        let id = kani::any();
        let chain = Chain {
            tree: Tree {
                id,
                node: Node::Sym,
            },
            verb: id,
            verb_arity: 2,
            verb_val: callee,
            advs: [1],
            first_arity: 2,
            #[cfg(feature = "speed")]
            body: None,
        };
        let mut callback = Interp {
            syms: Symbols,
            depth,
            cfg: Config { max_depth },
            phase: 0,
            tick,
            stack,
            result,
            callee,
            total,
            row,
        };
        let actual = callback.f2(&chain, 1, total, row);
        let (phase, expected) = match (tick, stack) {
            (Err(e), _) => (1, Err(e)),
            (_, Err(e)) => (2, Err(e)),
            _ if depth > max_depth => (2, Err(Error::Depth)),
            _ => (3, result),
        };
        assert!(callback.phase == phase, "wrong callback stage");
        assert!(actual == expected, "handoff changed its result or error");
    }
}
