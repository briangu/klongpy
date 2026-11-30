#[macro_use]
#[path = "../../native/klong-core/src/interp/expression.rs"]
mod expression;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Node {
    Row,
    Zero,
    One,
    Price,
    Quantity,
    Total,
    Product,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Value {
    Row([i32; 2]),
    Index(usize),
    Integer(i32),
}

#[kani::proof]
fn row_index_evaluates_right_then_left_and_preserves_errors() {
    let row: [i32; 2] = kani::any();
    let index = usize::from(kani::any::<bool>());
    let failure = u8::from(kani::any::<bool>()) + 2 * u8::from(kani::any::<bool>());
    let error: u32 = kani::any();
    let right = if index == 0 { Node::Zero } else { Node::One };
    let mut visited = 0;
    let read = |visited: &mut u8, node| {
        *visited += 1;
        if *visited == 1 {
            assert_eq!(node, right);
            if failure == 1 {
                return Err(error);
            }
            return Ok(Value::Index(index));
        }
        assert_eq!(*visited, 2);
        assert_eq!(node, Node::Row);
        if failure == 2 {
            Err(error)
        } else {
            Ok(Value::Row(row))
        }
    };
    let result = (|| {
        eval_dyad_operands!(
            right y = read(&mut visited, right),
            missing false => panic!("the parsed index expression has both operands"),
            after_right {
                assert_eq!(visited, 1);
                assert_ne!(failure, 1);
                assert_eq!(y, Value::Index(index));
            },
            left x = read(&mut visited, Node::Row),
            apply {
                assert_eq!(visited, 2);
                visited += 1;
                assert_eq!(x, Value::Row(row));
                assert_eq!(y, Value::Index(index));
                let (Value::Row(values), Value::Index(offset)) = (x, y) else {
                    panic!("the index must receive the row and scalar index in that order");
                };
                if failure == 3 {
                    Err(error)
                } else {
                    Ok(Value::Integer(values[offset]))
                }
            },
        )
    })();
    if failure == 0 {
        assert_eq!(result, Ok(Value::Integer(row[index])));
        assert_eq!(visited, 3);
    } else {
        assert_eq!(result, Err(error));
        assert_eq!(visited, failure);
    }
}

#[kani::proof]
fn exact_call_arguments_are_evaluated_and_bound_in_source_order() {
    let multiplication: bool = kani::any();
    let (first, second) = if multiplication {
        (Node::Price, Node::Quantity)
    } else {
        (Node::Total, Node::Product)
    };
    let values: [i32; 2] = kani::any();
    let error: u32 = kani::any();
    // 1–4 fail on the first eval, first bind, second eval or second bind.
    // Other values let the call bind both arguments successfully.
    let failure = kani::any::<u8>();
    let mut stage = 0;
    let result = (|| {
        eval_positional_arguments!(
            [first, second].iter(),
            (slot, node) => {
                assert_eq!(stage, 2 * slot);
                assert_eq!(node, if slot == 0 { first } else { second });
                stage += 1;
                if stage == usize::from(failure) {
                    Err(error)
                } else {
                    Ok(values[slot])
                }
            },
            value => {
                assert_eq!(stage, 2 * slot + 1);
                assert_eq!(value, values[slot]);
                stage += 1;
                if stage == usize::from(failure) {
                    Err(error)
                } else {
                    Ok(())
                }
            },
        );
        Ok(())
    })();
    if (1..=4).contains(&failure) {
        assert_eq!(result, Err(error));
        assert_eq!(stage, usize::from(failure));
    } else {
        assert_eq!(result, Ok(()));
        assert_eq!(stage, 4);
    }
}
