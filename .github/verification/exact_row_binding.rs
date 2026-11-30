//! Compose field selection and nested argument binding for one exact-notional
//! step. Production operand/argument sequencing and local-frame lookup run over
//! one state; the compact value, index operation and destination slots remain
//! explicit models.

#[macro_use]
#[path = "../../native/klong-core/src/interp/expression.rs"]
mod expression;
#[path = "../../native/klong-core/src/interp/local_scope.rs"]
mod local_scope;

use local_scope::{find, FrameRef};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SymId(u32);

const TOTAL: SymId = SymId(0);
const ROW: SymId = SymId(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Int(i64),
    Row([i64; 2]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Node {
    Total,
    Row,
    Index(usize),
    At(usize),
    Product,
}

struct Evaluator {
    frame_slots: [(SymId, Option<Value>); 2],
    frames: [FrameRef; 1],
    shadow: [u32; 2],
    mul: [Option<i64>; 2],
    add: [Option<i64>; 2],
    stage: u8,
    fail_at: u8,
    error: u32,
    field_reads: u8,
}

impl Evaluator {
    fn tick(&mut self) -> Result<(), u32> {
        self.stage += 1;
        if self.fail_at != 0 && self.stage == self.fail_at {
            Err(self.error)
        } else {
            Ok(())
        }
    }

    fn lookup(&self, symbol: SymId) -> Value {
        let slot = find(&self.frames, &self.frame_slots, &self.shadow, 0, None, symbol)
            .expect("the named step frame contains both parameters");
        self.frame_slots[slot].1.expect("the named parameter is initialized")
    }

    fn eval(&mut self, node: Node) -> Result<Value, u32> {
        match node {
            Node::Total => {
                self.tick()?;
                Ok(self.lookup(TOTAL))
            }
            Node::Row => {
                self.tick()?;
                Ok(self.lookup(ROW))
            }
            Node::Index(i) => {
                self.tick()?;
                Ok(Value::Int(i as i64))
            }
            Node::At(i) => eval_dyad_operands!(
                right y = self.eval(Node::Index(i)),
                missing false => unreachable!(),
                after_right { assert_eq!(y, Value::Int(i as i64)); },
                left x = self.eval(Node::Row),
                apply {
                    self.tick()?;
                    let (Value::Row(row), Value::Int(index)) = (x, y) else {
                        unreachable!()
                    };
                    assert_eq!(index, i as i64);
                    self.field_reads += 1;
                    Ok(Value::Int(row[i]))
                },
            ),
            Node::Product => {
                let inner = (|| -> Result<(), u32> {
                    eval_positional_arguments!(
                        [Node::At(0), Node::At(1)].iter(),
                        (slot, node) => { self.eval(node) },
                        value => self.bind_mul(slot, value),
                    );
                    Ok(())
                })();
                inner?;
                self.tick()?;
                let [Some(price), Some(quantity)] = self.mul else {
                    unreachable!()
                };
                Ok(Value::Int(price.wrapping_mul(quantity)))
            }
        }
    }

    fn bind_mul(&mut self, slot: usize, value: Value) -> Result<(), u32> {
        self.tick()?;
        let Value::Int(value) = value else { unreachable!() };
        assert!(self.mul[slot].is_none());
        self.mul[slot] = Some(value);
        Ok(())
    }

    fn bind_add(&mut self, slot: usize, value: Value) -> Result<(), u32> {
        self.tick()?;
        let Value::Int(value) = value else { unreachable!() };
        assert!(self.add[slot].is_none());
        self.add[slot] = Some(value);
        Ok(())
    }
}

#[kani::proof]
#[kani::unwind(5)]
fn symbolic_row_fields_reach_nested_exact_calls_or_preserve_slot_prefix() {
    let total: i64 = kani::any();
    let row: [i64; 2] = kani::any();
    let fail_at: u8 = kani::any();
    kani::assume(fail_at <= 12);
    let error: u32 = kani::any();
    let frame_slots = [(TOTAL, Some(Value::Int(total))), (ROW, Some(Value::Row(row)))];
    let mut shadow = [0; 2];
    let frame = FrameRef::enter(&frame_slots, &mut shadow, 2, 1);
    let mut ip = Evaluator {
        frame_slots,
        frames: [frame],
        shadow,
        mul: [None; 2],
        add: [None; 2],
        stage: 0,
        fail_at,
        error,
        field_reads: 0,
    };

    let result = (|| -> Result<(), u32> {
        eval_positional_arguments!(
            [Node::Total, Node::Product].iter(),
            (slot, node) => { ip.eval(node) },
            value => ip.bind_add(slot, value),
        );
        Ok(())
    })();

    let passed = |boundary| fail_at == 0 || fail_at > boundary;
    assert_eq!(ip.add[0], passed(2).then_some(total));
    assert_eq!(ip.mul[0], passed(6).then_some(row[0]));
    assert_eq!(ip.mul[1], passed(10).then_some(row[1]));
    assert_eq!(ip.field_reads, u8::from(passed(5)) + u8::from(passed(9)));
    let product = row[0].wrapping_mul(row[1]);
    assert_eq!(ip.add[1], passed(12).then_some(product));
    if fail_at == 0 {
        assert_eq!(result, Ok(()));
        assert_eq!(ip.stage, 12);
    } else {
        assert_eq!(result, Err(error));
        assert_eq!(ip.stage, fail_at);
    }
}
