//! Opt-in scalar integer arithmetic. Ordinary Klong operators keep their machine-width semantics.
use alloc::rc::Rc;

#[cfg(feature = "bigint")]
use klong_core::big;
use klong_core::error::Result;
use klong_core::{Error, Int, Interp, Value};

#[cfg(kani)]
#[macro_use]
#[path = "../../klong-core/src/interp/expression.rs"]
mod evaluator_sequence;

#[derive(Clone, Copy)]
enum Operation {
    Add,
    Multiply,
    Subtract,
    Divide,
}

impl Operation {
    /// None means that both operands fit the machine width, but their result does not.
    fn machine(self, a: Int, b: Int) -> Result<Option<Int>> {
        match self {
            Self::Add => Ok(a.checked_add(b)),
            Self::Multiply => Ok(a.checked_mul(b)),
            Self::Subtract => Ok(a.checked_sub(b)),
            Self::Divide if b == 0 => Err(Error::range("exact division by zero")),
            Self::Divide => match a.checked_div(b) {
                Some(_) if a % b != 0 => {
                    Err(Error::range("exact division requires an integral quotient"))
                }
                quotient => Ok(quotient),
            },
        }
    }

    fn apply(self, args: &[Value]) -> Result<Value> {
        let [a, b] = args else {
            return Err(Error::arity("exact arithmetic takes two arguments"));
        };
        if let (Value::Int(left), Value::Int(right)) = (a, b) {
            if let Some(n) = self.machine(*left, *right)? {
                return Ok(Value::Int(n));
            }
            #[cfg(feature = "bigint")]
            return Ok(self.promote_overflow(*left, *right));
            #[cfg(not(feature = "bigint"))]
            return Err(Error::range(
                "exact result exceeds the integer width of this build",
            ));
        }

        #[cfg(not(feature = "bigint"))]
        return Err(Error::typ("exact arithmetic requires two scalar integers"));

        #[cfg(feature = "bigint")]
        self.wide(a, b)
    }

    /// Called only after machine arithmetic reports overflow. Two machine
    /// operands fit every intermediate here at both supported integer widths.
    #[cfg(feature = "bigint")]
    fn promote_overflow(self, a: Int, b: Int) -> Value {
        let (a, b) = (i128::from(a), i128::from(b));
        let result = match self {
            Self::Add => a + b,
            Self::Subtract => a - b,
            Self::Multiply => a * b,
            // The only overflowing signed quotient is MIN / -1.
            Self::Divide => -a,
        };
        big::from_i128(result)
    }

    #[cfg(feature = "bigint")]
    fn wide(self, a: &Value, b: &Value) -> Result<Value> {
        let type_error = || Error::typ("exact arithmetic requires two scalar integers");
        let a = big::int_of(a).ok_or_else(type_error)?;
        let b = big::int_of(b).ok_or_else(type_error)?;
        let result = match self {
            Self::Add => a + b,
            Self::Multiply => a * b,
            Self::Subtract => a - b,
            Self::Divide => {
                let quotient = a
                    .checked_div(&b)
                    .ok_or_else(|| Error::range("exact division by zero"))?;
                if &quotient * b != a {
                    return Err(Error::range("exact division requires an integral quotient"));
                }
                quotient
            }
        };
        Ok(big::norm(result))
    }
}

#[derive(Clone, Copy)]
enum RoundMode {
    HalfEven,
    HalfUp,
    HalfDown,
    Floor,
    Ceil,
    Trunc,
}

fn parse_round_mode(ip: &Interp, v: &Value) -> Result<RoundMode> {
    let name = match v {
        Value::Sym(s) => ip.syms.name(*s),
        Value::Str(s) => s.as_str(),
        _ => return Err(Error::typ(".exactround: mode must be a symbol or string")),
    };
    match name {
        "even" | "half_even" => Ok(RoundMode::HalfEven),
        "halfup" | "half_up" => Ok(RoundMode::HalfUp),
        "halfdown" | "half_down" => Ok(RoundMode::HalfDown),
        "floor" => Ok(RoundMode::Floor),
        "ceil" => Ok(RoundMode::Ceil),
        "trunc" => Ok(RoundMode::Trunc),
        _ => Err(Error::range(".exactround: unknown rounding mode (use :even, :halfup, :halfdown, :floor, :ceil, or :trunc)")),
    }
}

fn round_i128(n: i128, d: i128, mode: RoundMode) -> Result<i128> {
    if d == 0 {
        return Err(Error::range(".exactround: division by zero"));
    }
    let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
    let q = n / d;
    let r = n % d;
    if r == 0 {
        return Ok(q);
    }
    let step = if n < 0 { -1 } else { 1 };
    let cmp = r.unsigned_abs().checked_mul(2).unwrap_or(u128::MAX).cmp(&d.unsigned_abs());
    let away = match mode {
        RoundMode::Trunc => false,
        RoundMode::Floor => n < 0,
        RoundMode::Ceil => n > 0,
        RoundMode::HalfUp => cmp != core::cmp::Ordering::Less,
        RoundMode::HalfDown => cmp == core::cmp::Ordering::Greater,
        RoundMode::HalfEven => match cmp {
            core::cmp::Ordering::Greater => true,
            core::cmp::Ordering::Less => false,
            core::cmp::Ordering::Equal => (q & 1) != 0,
        },
    };
    Ok(if away { q + step } else { q })
}

#[cfg(feature = "bigint")]
fn round_bigint(n: &Value, d: &Value, mode: RoundMode) -> Result<Value> {
    let type_error = || Error::typ(".exactround requires integer numerator and denominator");
    let n = big::int_of(n).ok_or_else(type_error)?;
    let d = big::int_of(d).ok_or_else(type_error)?;
    let m = match mode {
        RoundMode::HalfEven => big::RoundMode::HalfEven,
        RoundMode::HalfUp => big::RoundMode::HalfUp,
        RoundMode::HalfDown => big::RoundMode::HalfDown,
        RoundMode::Floor => big::RoundMode::Floor,
        RoundMode::Ceil => big::RoundMode::Ceil,
        RoundMode::Trunc => big::RoundMode::Trunc,
    };
    big::round_div(&n, &d, m).ok_or_else(|| Error::range(".exactround: division by zero"))
}

fn exact_round(ip: &Interp, args: &[Value]) -> Result<Value> {
    let [num, den, mode] = args else {
        return Err(Error::arity(".exactround takes 3 arguments (numerator; denominator; mode)"));
    };
    let mode = parse_round_mode(ip, mode)?;
    if let (Value::Int(n), Value::Int(d)) = (num, den) {
        let q = round_i128(i128::from(*n), i128::from(*d), mode)?;
        if let Ok(v) = Int::try_from(q) {
            return Ok(Value::Int(v));
        }
        #[cfg(feature = "bigint")]
        return Ok(big::from_i128(q));
        #[cfg(not(feature = "bigint"))]
        return Err(Error::range("exact result exceeds the integer width of this build"));
    }
    #[cfg(feature = "bigint")]
    return round_bigint(num, den, mode);
    #[cfg(not(feature = "bigint"))]
    Err(Error::typ(".exactround requires integer numerator and denominator"))
}

fn exact_sum(args: &[Value]) -> Result<Value> {
    let [xs] = args else {
        return Err(Error::arity(".exactsum takes 1 argument"));
    };
    let xs = xs.unhost(".exactsum")?;
    if !xs.is_list() {
        return Err(Error::typ(".exactsum requires a list of integers"));
    }
    if let Value::Ints(a) = &xs {
        if a.rank() == 1 {
            let mut acc: Int = 0;
            for (idx, &v) in a.data.iter().enumerate() {
                if let Some(next) = acc.checked_add(v) {
                    acc = next;
                } else {
                    #[cfg(feature = "bigint")]
                    return Ok(big::sum_ints(acc, &a.data[idx..]));
                    #[cfg(not(feature = "bigint"))]
                    {
                        let _ = idx;
                        return Err(Error::range("exact result exceeds the integer width of this build"));
                    }
                }
            }
            return Ok(Value::Int(acc));
        }
    }
    let items = xs.items()?;
    let mut acc = Value::Int(0);
    for item in &items {
        acc = Operation::Add.apply(&[acc, item.clone()])?;
    }
    Ok(acc)
}

fn exact_dot(args: &[Value]) -> Result<Value> {
    let [xs, ys] = args else {
        return Err(Error::arity(".exactdot takes 2 arguments"));
    };
    let xs = xs.unhost(".exactdot")?;
    let ys = ys.unhost(".exactdot")?;
    if !xs.is_list() || !ys.is_list() {
        return Err(Error::typ(".exactdot requires two lists of integers"));
    }
    let n = xs.len().unwrap_or(0);
    if ys.len().unwrap_or(0) != n {
        return Err(Error::shape(".exactdot: operand lengths differ"));
    }
    if let (Value::Ints(a), Value::Ints(b)) = (&xs, &ys) {
        if a.rank() == 1 && b.rank() == 1 {
            let mut acc: Int = 0;
            for idx in 0..n {
                let prod = a.data[idx].checked_mul(b.data[idx]);
                if let Some(next) = prod.and_then(|p| acc.checked_add(p)) {
                    acc = next;
                } else {
                    #[cfg(feature = "bigint")]
                    return Ok(big::dot_ints(acc, &a.data[idx..], &b.data[idx..]));
                    #[cfg(not(feature = "bigint"))]
                    return Err(Error::range("exact result exceeds the integer width of this build"));
                }
            }
            return Ok(Value::Int(acc));
        }
    }
    let left = xs.items()?;
    let right = ys.items()?;
    let mut acc = Value::Int(0);
    for (a, b) in left.iter().zip(right.iter()) {
        let prod = Operation::Multiply.apply(&[a.clone(), b.clone()])?;
        acc = Operation::Add.apply(&[acc, prod])?;
    }
    Ok(acc)
}

fn invoke(operation: Operation, args: &[Value]) -> Result<Value> {
    operation.apply(args)
}

pub(crate) fn register(ip: &mut Interp) {
    for (name, operation) in [
        (".exactadd", Operation::Add),
        (".exactmul", Operation::Multiply),
        (".exactsub", Operation::Subtract),
        (".exactdiv", Operation::Divide),
    ] {
        ip.register(
            name,
            2,
            Rc::new(move |_: &mut Interp, args: &[Value]| invoke(operation, args)),
        );
    }
    ip.register(
        ".exactround",
        3,
        Rc::new(|ip: &mut Interp, args: &[Value]| exact_round(ip, args)),
    );
    ip.register(
        ".exactsum",
        1,
        Rc::new(|_: &mut Interp, args: &[Value]| exact_sum(args)),
    );
    ip.register(
        ".exactdot",
        2,
        Rc::new(|_: &mut Interp, args: &[Value]| exact_dot(args)),
    );
}

#[cfg(kani)]
mod proofs {
    use super::*;
    use core::mem::ManuallyDrop;
    use klong_core::Kind;

    // The full sum or product of two signed i64 (or i32) values fits i128.
    // None here specifies the precise point where apply must widen or signal range.
    #[kani::proof]
    fn checked_add_refines_integer_add() {
        let (a, b): (Int, Int) = kani::any();
        let mathematical = i128::from(a) + i128::from(b);
        assert!(
            matches!(Operation::Add.machine(a, b), Ok(v) if v == Int::try_from(mathematical).ok())
        );
    }

    #[kani::proof]
    fn checked_mul_refines_integer_mul() {
        let (a, b): (Int, Int) = kani::any();
        let mathematical = i128::from(a) * i128::from(b);
        assert!(
            matches!(Operation::Multiply.machine(a, b), Ok(v) if v == Int::try_from(mathematical).ok())
        );
    }

    #[kani::proof]
    fn checked_sub_refines_integer_sub() {
        let (a, b): (Int, Int) = kani::any();
        let mathematical = i128::from(a) - i128::from(b);
        assert!(
            matches!(Operation::Subtract.machine(a, b), Ok(v) if v == Int::try_from(mathematical).ok())
        );
    }

    // Compare the checked branch with signed truncating division and remainder,
    // evaluating those operators only where Rust defines them without overflow.
    #[kani::proof]
    fn checked_div_refines_integral_quotient() {
        let (a, b): (Int, Int) = kani::any();
        let result = Operation::Divide.machine(a, b);
        if b == 0 {
            assert!(matches!(result, Err(e) if e.kind == Kind::Range));
        } else if a == Int::MIN && b == -1 {
            assert!(matches!(result, Ok(None)));
        } else if a % b == 0 {
            assert!(matches!(result, Ok(Some(n)) if n == a / b));
        } else {
            assert!(matches!(result, Err(e) if e.kind == Kind::Range));
        }
    }

    #[cfg(feature = "bigint")]
    mod promotion {
        use super::*;
        use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

        static HI: AtomicU64 = AtomicU64::new(0);
        static LO: AtomicU64 = AtomicU64::new(0);
        static SEEN: AtomicBool = AtomicBool::new(false);

        fn inspect_wide(n: i128) -> Value {
            assert_eq!((n >> 64) as u64, HI.load(Relaxed));
            assert_eq!(n as u64, LO.load(Relaxed));
            assert!(!SEEN.swap(true, Relaxed));
            Value::Undefined
        }

        // The separate normalize_signed_i128 harness executes from_i128 on
        // every signed input and inspects its real Big/Int result.
        #[kani::proof]
        #[kani::stub(big::from_i128, inspect_wide)]
        fn promotion_preserves_widened_operands_and_operation() {
            let (a, b): (Int, Int) = kani::any();
            let (wide_a, wide_b) = (i128::from(a), i128::from(b));
            let (op, a, b, expected) = match kani::any::<u8>() % 4 {
                0 => (Operation::Add, a, b, wide_a + wide_b),
                1 => (Operation::Subtract, a, b, wide_a - wide_b),
                2 => (Operation::Multiply, a, b, wide_a * wide_b),
                _ => (Operation::Divide, Int::MIN, -1, i128::from(Int::MIN) / -1),
            };
            HI.store((expected >> 64) as u64, Relaxed);
            LO.store(expected as u64, Relaxed);
            let result = ManuallyDrop::new(op.promote_overflow(a, b));
            assert!(matches!(&*result, Value::Undefined));
            assert!(SEEN.load(Relaxed));
        }
    }

    // Observe the promotion call without symbolically executing num-bigint's allocator.
    #[cfg(feature = "bigint")]
    fn promotion_marker(_: Operation, _: Int, _: Int) -> Value {
        Value::Undefined
    }

    #[cfg(not(feature = "bigint"))]
    #[kani::proof]
    fn range_constructor_sets_range_kind() {
        let error = ManuallyDrop::new(Error::range(
            "exact result exceeds the integer width of this build",
        ));
        assert!(error.kind == Kind::Range);
    }

    #[kani::proof]
    #[cfg_attr(feature = "bigint", kani::stub(Operation::promote_overflow, promotion_marker))]
    fn apply_maps_checked_result() {
        let (a, b): (Int, Int) = kani::any();
        let op = if kani::any() {
            Operation::Add
        } else {
            Operation::Multiply
        };
        let checked = op.machine(a, b);
        // The contract observes return values at the call boundary. Dropping an
        // arbitrary Value would pull every heap-backed Klong type into this query.
        let args = ManuallyDrop::new([Value::Int(a), Value::Int(b)]);
        let result = ManuallyDrop::new(op.apply(&args[..]));
        match checked {
            Ok(Some(n)) => {
                assert!(matches!(&*result, Ok(Value::Int(value)) if *value == n));
            }
            #[cfg(not(feature = "bigint"))]
            Ok(None) => {
                assert!(matches!(&*result, Err(e) if e.kind == Kind::Range));
            }
            #[cfg(feature = "bigint")]
            Ok(None) => assert!(matches!(&*result, Ok(Value::Undefined))),
            Err(_) => panic!("add and multiply are total on mathematical integers"),
        }
    }

    #[cfg(not(feature = "bigint"))]
    fn nested_notional(total: Int, price: Int, quantity: Int, added: &mut bool) -> Result<Value> {
        let mut outer = [None; 2];
        eval_positional_arguments!(
            [0_u8, 1].iter(),
            (outer_slot, node) => {
                if node == 0 {
                    Ok(total)
                } else {
                    let mut inner = [None; 2];
                    eval_positional_arguments!(
                        [price, quantity].iter(),
                        (inner_slot, operand) => { Ok::<Int, Error>(operand) },
                        value => { inner[inner_slot] = Some(value); Ok::<(), Error>(()) },
                    );
                    let [Some(left), Some(right)] = inner else { unreachable!() };
                    let args = ManuallyDrop::new([Value::Int(left), Value::Int(right)]);
                    match Operation::Multiply.apply(&args[..])? {
                        Value::Int(product) => Ok(product),
                        _ => unreachable!("fixed-width exact multiplication returns an integer"),
                    }
                }
            },
            value => { outer[outer_slot] = Some(value); Ok::<(), Error>(()) },
        );
        let [Some(left), Some(right)] = outer else { unreachable!() };
        *added = true;
        let args = ManuallyDrop::new([Value::Int(left), Value::Int(right)]);
        Operation::Add.apply(&args[..])
    }

    #[cfg(not(feature = "bigint"))]
    #[kani::proof]
    #[kani::unwind(5)]
    fn fixed_profile_notional_preserves_operation_order() {
        let mut added = false;
        let product_error = ManuallyDrop::new(nested_notional(0, Int::MAX, 2, &mut added));
        assert!(!added);
        assert!(matches!(&*product_error, Err(error) if error.kind == Kind::Range));

        added = false;
        let sum_error = ManuallyDrop::new(nested_notional(Int::MAX, 1, 1, &mut added));
        assert!(added);
        assert!(matches!(&*sum_error, Err(error) if error.kind == Kind::Range));

        added = false;
        let success = ManuallyDrop::new(nested_notional(-7, 3, 2, &mut added));
        assert!(added);
        assert!(matches!(&*success, Ok(Value::Int(-1))));
    }

    #[cfg(not(feature = "bigint"))]
    mod notional_oracle {
        use super::*;
        use core::sync::atomic::{AtomicI64, AtomicU8, Ordering::Relaxed};

        static TOTAL: AtomicI64 = AtomicI64::new(0);
        static PRICE: AtomicI64 = AtomicI64::new(0);
        static QUANTITY: AtomicI64 = AtomicI64::new(0);
        static PRODUCT: AtomicI64 = AtomicI64::new(0);
        static SUM: AtomicI64 = AtomicI64::new(0);
        static CALL: AtomicU8 = AtomicU8::new(0);

        fn set(total: Int, price: Int, quantity: Int, product: Int, sum: Int) {
            TOTAL.store(i64::from(total), Relaxed);
            PRICE.store(i64::from(price), Relaxed);
            QUANTITY.store(i64::from(quantity), Relaxed);
            PRODUCT.store(i64::from(product), Relaxed);
            SUM.store(i64::from(sum), Relaxed);
            CALL.store(0, Relaxed);
        }

        fn expect(operation: Operation, left: Int, right: Int, call: u8) {
            assert_eq!(CALL.fetch_add(1, Relaxed), call);
            if call == 0 {
                assert!(matches!(operation, Operation::Multiply));
                assert_eq!(i64::from(left), PRICE.load(Relaxed));
                assert_eq!(i64::from(right), QUANTITY.load(Relaxed));
            } else {
                assert!(matches!(operation, Operation::Add));
                assert_eq!(i64::from(left), TOTAL.load(Relaxed));
                assert_eq!(i64::from(right), PRODUCT.load(Relaxed));
            }
        }

        fn success(operation: Operation, left: Int, right: Int) -> Result<Option<Int>> {
            let call = CALL.load(Relaxed);
            expect(operation, left, right, call);
            Ok(Some(if call == 0 { PRODUCT.load(Relaxed) } else { SUM.load(Relaxed) } as Int))
        }

        fn multiply_failure(operation: Operation, left: Int, right: Int) -> Result<Option<Int>> {
            expect(operation, left, right, 0);
            Ok(None)
        }

        fn add_failure(operation: Operation, left: Int, right: Int) -> Result<Option<Int>> {
            let call = CALL.load(Relaxed);
            expect(operation, left, right, call);
            Ok((call == 0).then(|| PRODUCT.load(Relaxed) as Int))
        }

        fn inputs() -> (Int, Int, Int, Int, Int) {
            kani::any()
        }

        #[kani::proof]
        #[kani::stub(Operation::machine, success)]
        #[kani::unwind(5)]
        fn arbitrary_notional_success_preserves_both_operands_and_order() {
            let (total, price, quantity, product, sum) = inputs();
            set(total, price, quantity, product, sum);
            let mut added = false;
            let result = ManuallyDrop::new(nested_notional(total, price, quantity, &mut added));
            assert!(added && CALL.load(Relaxed) == 2);
            assert!(matches!(&*result, Ok(Value::Int(value)) if *value == sum));
        }

        #[kani::proof]
        #[kani::stub(Operation::machine, multiply_failure)]
        #[kani::unwind(5)]
        fn arbitrary_notional_multiply_failure_stops_before_add() {
            let (total, price, quantity, product, sum) = inputs();
            set(total, price, quantity, product, sum);
            let mut added = false;
            let result = ManuallyDrop::new(nested_notional(total, price, quantity, &mut added));
            assert!(!added && CALL.load(Relaxed) == 1);
            assert!(matches!(&*result, Err(error) if error.kind == Kind::Range));
        }

        #[kani::proof]
        #[kani::stub(Operation::machine, add_failure)]
        #[kani::unwind(5)]
        fn arbitrary_notional_add_failure_follows_product() {
            let (total, price, quantity, product, sum) = inputs();
            set(total, price, quantity, product, sum);
            let mut added = false;
            let result = ManuallyDrop::new(nested_notional(total, price, quantity, &mut added));
            assert!(added && CALL.load(Relaxed) == 2);
            assert!(matches!(&*result, Err(error) if error.kind == Kind::Range));
        }
    }
    #[cfg(not(feature = "bigint"))]
    mod visited_exact_call {
        use super::*;
        use core::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, Ordering::Relaxed};

        static OP: AtomicU8 = AtomicU8::new(0);
        static LEFT: AtomicI64 = AtomicI64::new(0);
        static RIGHT: AtomicI64 = AtomicI64::new(0);
        static ANSWER: AtomicI64 = AtomicI64::new(0);
        static FITS: AtomicBool = AtomicBool::new(false);

        fn machine(operation: Operation, left: Int, right: Int) -> Result<Option<Int>> {
            assert_eq!(operation as u8, OP.load(Relaxed));
            assert_eq!(i64::from(left), LEFT.load(Relaxed));
            assert_eq!(i64::from(right), RIGHT.load(Relaxed));
            Ok(FITS.load(Relaxed).then(|| ANSWER.load(Relaxed) as Int))
        }

        fn apply_visited(operation: Operation, slots: &[(klong_core::SymId, Option<Value>)], expected: [Int; 2], answer: Int, fits: bool) {
            OP.store(operation as u8, Relaxed);
            LEFT.store(i64::from(expected[0]), Relaxed);
            RIGHT.store(i64::from(expected[1]), Relaxed);
            ANSWER.store(i64::from(answer), Relaxed);
            FITS.store(fits, Relaxed);
            let mut values = [None; 2];
            let mut count = 0;
            Interp::kani_visit_native_args(slots, 2, |value| {
                let Value::Int(value) = value else { panic!("machine integer expected") };
                values[count] = Some(*value);
                count += 1;
                Ok(())
            }).unwrap();
            assert_eq!(values, expected.map(Some));
            let args = ManuallyDrop::new([Value::Int(expected[0]), Value::Int(expected[1])]);
            let result = ManuallyDrop::new(invoke(operation, &args[..]));
            if fits {
                assert!(matches!(&*result, Ok(Value::Int(value)) if *value == answer));
            } else {
                assert!(matches!(&*result, Err(error) if error.kind == Kind::Range));
            }
        }

        #[kani::proof]
        #[kani::stub(Operation::machine, machine)]
        fn visited_multiply_handoff_preserves_operands_and_outcome() {
            let (total, price, quantity, answer): (Int, Int, Int, Int) = kani::any();
            let fits: bool = kani::any();
            let slots = ManuallyDrop::new([
                (klong_core::SymId(0), Some(Value::Int(total))),
                (klong_core::SymId(0), Some(Value::Int(price))),
                (klong_core::SymId(1), Some(Value::Int(quantity))),
            ]);
            apply_visited(Operation::Multiply, &slots[..], [price, quantity], answer, fits);
            assert!(matches!(slots[0], (_, Some(Value::Int(value))) if value == total));
        }

        #[kani::proof]
        #[kani::stub(Operation::machine, machine)]
        fn visited_add_handoff_preserves_operands_and_outcome() {
            let (total, product, answer): (Int, Int, Int) = kani::any();
            let fits: bool = kani::any();
            let slots = ManuallyDrop::new([
                (klong_core::SymId(0), Some(Value::Int(total))),
                (klong_core::SymId(1), Some(Value::Int(product))),
            ]);
            apply_visited(Operation::Add, &slots[..], [total, product], answer, fits);
            assert!(matches!(slots[0], (_, Some(Value::Int(value))) if value == total));
        }
    }

    // A compositional check for all four operations. The separate machine
    // harnesses specify which of these three outcomes real arithmetic produces.
    mod dispatch {
        use super::*;
        use core::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, Ordering::Relaxed};

        static LEFT: AtomicI64 = AtomicI64::new(0);
        static RIGHT: AtomicI64 = AtomicI64::new(0);
        static OP: AtomicU8 = AtomicU8::new(0);
        static OUTCOME: AtomicU8 = AtomicU8::new(0);
        static VALUE: AtomicI64 = AtomicI64::new(0);
        static CALLED: AtomicBool = AtomicBool::new(false);

        fn observe_machine(op: Operation, a: Int, b: Int) -> Result<Option<Int>> {
            assert_eq!(op as u8, OP.load(Relaxed));
            assert_eq!(i64::from(a), LEFT.load(Relaxed));
            assert_eq!(i64::from(b), RIGHT.load(Relaxed));
            assert!(!CALLED.swap(true, Relaxed));
            match OUTCOME.load(Relaxed) {
                0 => Ok(Some(VALUE.load(Relaxed) as Int)),
                1 => Ok(None),
                _ => Err(Error::range("nonintegral quotient")),
            }
        }

        #[cfg(feature = "bigint")]
        fn observe_promotion(op: Operation, left: Int, right: Int) -> Value {
            assert!(CALLED.load(Relaxed));
            assert_eq!(OUTCOME.load(Relaxed), 1);
            assert_eq!(op as u8, OP.load(Relaxed));
            assert_eq!(i64::from(left), LEFT.load(Relaxed));
            assert_eq!(i64::from(right), RIGHT.load(Relaxed));
            Value::Undefined
        }

        #[kani::proof]
        #[kani::stub(Operation::machine, observe_machine)]
        #[cfg_attr(feature = "bigint", kani::stub(Operation::promote_overflow, observe_promotion))]
        fn routes_each_machine_outcome() {
            let (left, right, value): (Int, Int, Int) = kani::any();
            let outcome = kani::any::<u8>() % 3;
            let op = match kani::any::<u8>() % 4 {
                0 => Operation::Add,
                1 => Operation::Subtract,
                2 => Operation::Multiply,
                _ => Operation::Divide,
            };
            OP.store(op as u8, Relaxed);
            LEFT.store(i64::from(left), Relaxed);
            RIGHT.store(i64::from(right), Relaxed);
            VALUE.store(i64::from(value), Relaxed);
            OUTCOME.store(outcome, Relaxed);

            let args = ManuallyDrop::new([Value::Int(left), Value::Int(right)]);
            let result = ManuallyDrop::new(op.apply(&args[..]));
            assert!(CALLED.load(Relaxed));
            match outcome {
                0 => assert!(matches!(&*result, Ok(Value::Int(n)) if *n == value)),
                #[cfg(feature = "bigint")]
                1 => assert!(matches!(&*result, Ok(Value::Undefined))),
                _ => assert!(matches!(&*result, Err(e) if e.kind == Kind::Range)),
            }
        }
    }
}

#[cfg(kani)]
mod registration_proofs {
    use super::*;
    use alloc::boxed::Box;
    use core::mem::ManuallyDrop;
    use core::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, AtomicU8, Ordering::Relaxed};
    use klong_core::error::ErrorData;
    use klong_core::sym::Interner;
    use klong_core::{Config, NoHooks};

    static OP: AtomicU8 = AtomicU8::new(0);
    static LEFT: AtomicI64 = AtomicI64::new(0);
    static RIGHT: AtomicI64 = AtomicI64::new(0);
    static ANSWER: AtomicI64 = AtomicI64::new(0);
    static FAIL: AtomicBool = AtomicBool::new(false);
    static CALLED: AtomicBool = AtomicBool::new(false);
    static RETURNED_ERROR: AtomicPtr<ErrorData> = AtomicPtr::new(core::ptr::null_mut());

    static SEEN: AtomicU8 = AtomicU8::new(0);

    // The registry is observed at its insertion boundary. An arbitrary callback
    // value or range error must travel through each installed closure unchanged.
    fn inspect(ip: &mut Interp, name: &str, arity: u8, f: klong_core::value::NativeFn) {
        let expected = match name {
            ".exactadd" => {
                assert_eq!(arity, 2);
                Operation::Add
            }
            ".exactmul" => {
                assert_eq!(arity, 2);
                Operation::Multiply
            }
            ".exactsub" => {
                assert_eq!(arity, 2);
                Operation::Subtract
            }
            ".exactdiv" => {
                assert_eq!(arity, 2);
                Operation::Divide
            }
            ".exactround" => {
                assert_eq!(arity, 3);
                let seen = SEEN.load(Relaxed);
                assert_eq!(seen & (1 << 4), 0);
                SEEN.store(seen | (1 << 4), Relaxed);
                return;
            }
            ".exactsum" => {
                assert_eq!(arity, 1);
                let seen = SEEN.load(Relaxed);
                assert_eq!(seen & (1 << 5), 0);
                SEEN.store(seen | (1 << 5), Relaxed);
                return;
            }
            ".exactdot" => {
                assert_eq!(arity, 2);
                let seen = SEEN.load(Relaxed);
                assert_eq!(seen & (1 << 6), 0);
                SEEN.store(seen | (1 << 6), Relaxed);
                return;
            }
            _ => panic!("unexpected exact function name"),
        };
        let bit = 1 << (expected as u8);
        let seen = SEEN.load(Relaxed);
        assert_eq!(seen & bit, 0);
        SEEN.store(seen | bit, Relaxed);
        OP.store(expected as u8, Relaxed);
        CALLED.store(false, Relaxed);
        RETURNED_ERROR.store(core::ptr::null_mut(), Relaxed);
        let args = ManuallyDrop::new([
            Value::Int(LEFT.load(Relaxed) as Int),
            Value::Int(RIGHT.load(Relaxed) as Int),
        ]);
        let result = ManuallyDrop::new(f(ip, &args[..]));
        if FAIL.load(Relaxed) {
            let expected = RETURNED_ERROR.load(Relaxed);
            assert!(!expected.is_null());
            assert!(matches!(&*result, Err(e) if core::ptr::eq(&**e, expected)));
            assert!(matches!(&*result, Err(e) if e.kind == klong_core::Kind::Range));
        } else {
            assert!(matches!(&*result, Ok(Value::Int(n)) if i64::from(*n) == ANSWER.load(Relaxed)));
        }
        assert!(CALLED.load(Relaxed));
    }

    fn observe(operation: Operation, args: &[Value]) -> Result<Value> {
        assert_eq!(operation as u8, OP.load(Relaxed));
        assert!(matches!(args, [Value::Int(a), Value::Int(b)] if
            i64::from(*a) == LEFT.load(Relaxed) && i64::from(*b) == RIGHT.load(Relaxed)));
        assert!(!CALLED.swap(true, Relaxed));
        if FAIL.load(Relaxed) {
            let mut error = Error::range("expected range");
            assert!(error.kind == klong_core::Kind::Range);
            RETURNED_ERROR.store(&mut *error, Relaxed);
            Err(error)
        } else {
            Ok(Value::Int(ANSWER.load(Relaxed) as Int))
        }
    }

    #[kani::proof]
    #[kani::stub(Interner::new, Interner::empty)]
    #[kani::stub(Interp::register, inspect)]
    #[kani::stub(Operation::apply, observe)]
    fn named_binding_calls_exact_operation() {
        let mut ip = ManuallyDrop::new(Interp::new(Config { strict: 2, ..Config::default() }, Box::new(NoHooks)));
        let (a, b, answer): (Int, Int, Int) = kani::any();
        LEFT.store(i64::from(a), Relaxed);
        RIGHT.store(i64::from(b), Relaxed);
        ANSWER.store(i64::from(answer), Relaxed);
        FAIL.store(kani::any(), Relaxed);
        register(&mut ip);
        assert_eq!(SEEN.load(Relaxed), 0b111_1111);
    }
}

#[cfg(test)]
mod contract_tests {
    use super::*;
    use alloc::{boxed::Box, format, vec::Vec};
    use core::cell::RefCell;
    use klong_core::{Config, Kind, NoHooks};

    #[test]
    fn registered_fold_checks_intermediates_before_cancellation() -> Result<()> {
        let config = Config {
            strict: 2,
            ..Config::default()
        };
        let mut interp = Interp::new(config, Box::new(NoHooks));
        register(&mut interp);
        let source = include_str!("../../../tests/v2/programs/exact_notional.kg");
        let parsed = interp.parse(source, "exact_notional.kg")?;
        assert_eq!(
            klong_core::dump::dump(&parsed.tree, &interp.syms, &parsed.stmts),
            include_str!("../../../docs/assets/verification/OrderedFold.ast")
        );
        interp.run(source, "exact_notional.kg")?;
        assert!(matches!(
            interp.run("foldNotional([])", "<test>")?,
            Some(Value::Int(0))
        ));
        assert!(matches!(
            interp.run("foldNotional([[3 2] [3 -2] [7 3]])", "<test>")?,
            Some(Value::Int(21))
        ));
        // Both products fit. The first failing operation is the second row's addition.
        let sum_call = format!("foldNotional([[{0} 1] [1 1] [-1 1]])", Int::MAX);
        let sum_result = interp.run(&sum_call, "<prefix-overflow>");
        #[cfg(feature = "bigint")]
        assert!(matches!(sum_result, Ok(Some(Value::Int(n))) if n == Int::MAX));
        #[cfg(not(feature = "bigint"))]
        assert!(matches!(sum_result, Err(e) if e.kind == Kind::Range));
        let call = format!("foldNotional([[{0} 2] [{0} -2] [7 3]])", Int::MAX);
        let result = interp.run(&call, "<test>");
        #[cfg(feature = "bigint")]
        assert!(matches!(result, Ok(Some(Value::Int(21)))));
        #[cfg(not(feature = "bigint"))]
        assert!(matches!(result, Err(e) if e.kind == Kind::Range));
        Ok(())
    }

    #[test]
    fn notional_callback_trace_preserves_operands_and_failure_point() -> Result<()> {
        let mut interp = Interp::new(
            Config {
                strict: 2,
                ..Config::default()
            },
            Box::new(NoHooks),
        );
        let trace = Rc::new(RefCell::new(Vec::new()));
        for (name, op) in [
            (".exactadd", Operation::Add),
            (".exactmul", Operation::Multiply),
        ] {
            let trace = trace.clone();
            interp.register(
                name,
                2,
                Rc::new(move |_, args: &[Value]| {
                    let [Value::Int(a), Value::Int(b)] = args else {
                        return Err(Error::typ("expected two machine operands in this trace"));
                    };
                    trace.borrow_mut().push((name, *a, *b));
                    op.apply(args)
                }),
            );
        }
        interp.run(
            include_str!("../../../tests/v2/programs/exact_notional.kg"),
            "exact_notional.kg",
        )?;
        assert!(matches!(interp.run("foldNotional([])", "<trace>")?, Some(Value::Int(0))));
        assert!(trace.borrow().is_empty());
        interp.run("foldNotional([[-2 3] [7 2]])", "<trace>")?;
        assert_eq!(
            &*trace.borrow(),
            &[
                (".exactmul", -2, 3),
                (".exactadd", 0, -6),
                (".exactmul", 7, 2),
                (".exactadd", -6, 14),
            ]
        );

        #[cfg(not(feature = "bigint"))]
        {
            trace.borrow_mut().clear();
            let call = format!("foldNotional([[{0} 1] [1 1] [-1 1]])", Int::MAX);
            assert!(matches!(interp.run(&call, "<trace>"), Err(e) if e.kind == Kind::Range));
            assert_eq!(
                &*trace.borrow(),
                &[
                    (".exactmul", Int::MAX, 1),
                    (".exactadd", 0, Int::MAX),
                    (".exactmul", 1, 1),
                    (".exactadd", Int::MAX, 1),
                ]
            );
            // A fused multiply-add could yield MAX here. The product must
            // fail before the second addition or the last row is evaluated.
            trace.borrow_mut().clear();
            let call = format!("foldNotional([[{} 1] [{} 2] [1 1]])", -Int::MAX, Int::MAX);
            assert!(matches!(interp.run(&call, "<trace>"), Err(e) if e.kind == Kind::Range));
            assert_eq!(
                &*trace.borrow(),
                &[
                    (".exactmul", -Int::MAX, 1),
                    (".exactadd", 0, -Int::MAX),
                    (".exactmul", Int::MAX, 2),
                ]
            );
        }
        Ok(())
    }

    #[test]
    fn add_and_mul_validate_arity_and_operand_tags() {
        for op in [Operation::Add, Operation::Multiply] {
            for args in [
                &[][..],
                &[Value::Int(1)],
                &[Value::Int(1), Value::Int(2), Value::Int(3)],
            ] {
                assert!(matches!(op.apply(args), Err(e) if e.kind == Kind::Arity));
            }
            for args in [
                [Value::Int(1), Value::Flt(2.0)],
                [Value::Undefined, Value::Int(1)],
            ] {
                assert!(matches!(op.apply(&args), Err(e) if e.kind == Kind::Type));
            }
        }
    }

    #[cfg(feature = "bigint")]
    #[test]
    fn overflowing_products_and_sums_promote_and_cancel_at_the_build_width() -> Result<()> {
        for (op, a, b, wide) in [
            (
                Operation::Multiply,
                Int::MIN,
                Int::MIN,
                i128::from(Int::MIN).pow(2),
            ),
            (Operation::Add, Int::MAX, 1, i128::from(Int::MAX) + 1),
        ] {
            let promoted = op.apply(&[Value::Int(a), Value::Int(b)])?;
            assert!(matches!(&promoted, Value::Big(n) if **n == wide.into()));
            let neg = Operation::Multiply.apply(&[Value::Int(-1), promoted.clone()])?;
            let zero = Operation::Add.apply(&[promoted, neg])?;
            assert!(matches!(zero, Value::Int(0)));
        }
        Ok(())
    }
}

#[cfg(all(test, not(feature = "bigint")))]
mod tests {
    use super::*;
    use klong_core::Kind;

    #[test]
    fn narrow_builds_report_overflow_but_keep_fitting_results() {
        for (operation, a, b) in [
            (Operation::Add, Int::MAX, 1),
            (Operation::Add, Int::MIN, -1),
            (Operation::Multiply, Int::MAX, 2),
            (Operation::Subtract, Int::MIN, 1),
            (Operation::Divide, Int::MIN, -1),
        ] {
            assert!(
                matches!(operation.apply(&[Value::Int(a), Value::Int(b)]), Err(e) if e.kind == Kind::Range)
            );
        }
        for (operation, a, b, expected) in [
            (Operation::Add, Int::MAX, Int::MIN, -1),
            (Operation::Add, Int::MIN, 0, Int::MIN),
            (Operation::Multiply, Int::MIN, 1, Int::MIN),
            (Operation::Subtract, Int::MAX, Int::MAX, 0),
            (Operation::Divide, Int::MIN, 2, Int::MIN / 2),
        ] {
            assert!(
                matches!(operation.apply(&[Value::Int(a), Value::Int(b)]), Ok(Value::Int(n)) if n == expected)
            );
        }
    }
}

#[cfg(all(any(test, kani), not(feature = "bigint")))]
mod joint_interp_step {
    use super::*;
    use alloc::{boxed::Box, vec};
    use core::cell::Cell;
    use klong_core::tree::{Node, NodeId, Range, Tree};
    use klong_core::value::{Arr, Func};
    use klong_core::{sym, Config, Kind, NoHooks, SymId};

    pub(super) fn run_joint_interp_step_check(
        ip: &mut Interp,
        outer_x: Int,
        total: Int,
        price: Int,
        quantity: Int,
        packed: bool,
    ) {
        for name in ["x", "y", "z", ".f"] {
            if ip.syms.lookup(name).is_none() {
                ip.syms.intern(name);
            }
        }
        register(ip);

        let add_sym = ip.syms.lookup(".exactadd").expect(".exactadd registered");
        let mul_sym = ip.syms.lookup(".exactmul").expect(".exactmul registered");
        let total_sym = ip.syms.intern("total");
        let row_sym = ip.syms.intern("row");
        let outer_x_sym = ip.syms.intern("outer_x");
        let at_op = SymId(sym::FIRST_OP + 12); // "@"

        let mut step_tree = Tree::new(None);
        step_tree.nodes = vec![
            Node::Lit(Value::Int(0)),
            Node::Lit(Value::Int(1)),
            Node::Sym(total_sym),
            Node::Sym(row_sym),
            Node::Dyad {
                op: at_op,
                l: NodeId(3),
                r: NodeId(0),
                missing: false,
            },
            Node::Dyad {
                op: at_op,
                l: NodeId(3),
                r: NodeId(1),
                missing: false,
            },
            Node::Sym(mul_sym),
            Node::Fn {
                a: NodeId(6),
                args: Range { start: 0, len: 2 },
                has_args: true,
                arity: 2,
                call: true,
                literal: false,
            },
            Node::Sym(add_sym),
            Node::Fn {
                a: NodeId(8),
                args: Range { start: 2, len: 2 },
                has_args: true,
                arity: 2,
                call: true,
                literal: false,
            },
            Node::Body {
                stmts: Range { start: 4, len: 1 },
                locals: Range { start: 0, len: 0 },
                params: Range { start: 5, len: 2 },
                has_params: true,
            },
            Node::Fn {
                a: NodeId(10),
                args: Range { start: 0, len: 0 },
                has_args: false,
                arity: 2,
                call: false,
                literal: false,
            },
        ];
        step_tree.spans = vec![(0, 0); step_tree.nodes.len()];
        step_tree.extra = vec![4, 5, 2, 7, 9, total_sym.0, row_sym.0];
        let step_tree = Rc::new(step_tree);
        let step_fn = Value::Fn(Rc::new(Func::code(step_tree, NodeId(11))));

        let observed = Rc::new(Cell::new((false, 0 as Int)));
        let observed_ref = Rc::clone(&observed);
        let step_for_catch = step_fn.clone();
        ip.register(
            ".catchstep",
            2,
            Rc::new(move |ip: &mut Interp, args: &[Value]| {
                assert_eq!(args.len(), 2);
                let snap_before = ip.frame_state_snapshot();
                let shadow_before = ip.shadow_sum();
                let res = ip.apply(&step_for_catch, args.to_vec(), None);
                assert_eq!(ip.frame_state_snapshot(), snap_before);
                assert_eq!(ip.shadow_sum(), shadow_before);
                match res {
                    Ok(Value::Int(v)) => {
                        observed_ref.set((true, v));
                        Ok(Value::Int(1))
                    }
                    Err(e) if e.kind == Kind::Range => {
                        observed_ref.set((false, 0));
                        Ok(Value::Int(0))
                    }
                    Ok(_) => panic!("unexpected non-integer step result"),
                    Err(_) => panic!("unexpected non-range step error"),
                }
            }),
        );
        let catch_sym = ip.syms.lookup(".catchstep").expect(".catchstep registered");

        let mut outer_tree = Tree::new(None);
        outer_tree.nodes = vec![
            Node::Sym(outer_x_sym),
            Node::Sym(total_sym),
            Node::Sym(row_sym),
            Node::Sym(catch_sym),
            Node::Fn {
                a: NodeId(3),
                args: Range { start: 0, len: 2 },
                has_args: true,
                arity: 2,
                call: true,
                literal: false,
            },
            Node::Body {
                stmts: Range { start: 2, len: 2 },
                locals: Range { start: 0, len: 0 },
                params: Range { start: 4, len: 3 },
                has_params: true,
            },
            Node::Fn {
                a: NodeId(5),
                args: Range { start: 0, len: 0 },
                has_args: false,
                arity: 3,
                call: false,
                literal: false,
            },
        ];
        outer_tree.spans = vec![(0, 0); outer_tree.nodes.len()];
        outer_tree.extra = vec![1, 2, 4, 0, outer_x_sym.0, total_sym.0, row_sym.0];
        let outer_tree = Rc::new(outer_tree);
        let outer_fn = Value::Fn(Rc::new(Func::code(outer_tree, NodeId(6))));

        let make_row = || {
            if packed {
                let history = Value::Ints(Rc::new(Arr::shaped(vec![price, quantity], &[1, 2])));
                history.item(0)
            } else {
                Value::raw_list(vec![Value::Int(price), Value::Int(quantity)]).unwrap()
            }
        };

        let expected = price
            .checked_mul(quantity)
            .and_then(|prod| total.checked_add(prod));

        let snap0 = ip.frame_state_snapshot();
        let shadow0 = ip.shadow_sum();

        // 1. Direct Interp::apply(&step, [total, row])
        let direct = core::mem::ManuallyDrop::new(
            ip.apply(&step_fn, vec![Value::Int(total), make_row()], None),
        );
        assert_eq!(ip.frame_state_snapshot(), snap0);
        assert_eq!(ip.shadow_sum(), shadow0);
        match (expected, &*direct) {
            (Some(v), Ok(Value::Int(got))) => assert_eq!(*got, v),
            (None, Err(e)) => assert_eq!(e.kind, Kind::Range),
            _ => panic!("direct Interp::apply(&step) mismatched checked arithmetic"),
        }

        // 2. Nested inside enclosing outer(outer_x; total; row) frame
        let outer_res = core::mem::ManuallyDrop::new(ip.apply(
            &outer_fn,
            vec![Value::Int(outer_x), Value::Int(total), make_row()],
            None,
        ));
        let Ok(Value::Int(x)) = &*outer_res else {
            panic!("outer wrapper catches Range unwind and reads outer_x");
        };
        assert_eq!(*x, outer_x);
        assert_eq!(ip.frame_state_snapshot(), snap0);
        assert_eq!(ip.shadow_sum(), shadow0);
        match expected {
            Some(v) => assert_eq!(observed.get(), (true, v)),
            None => assert_eq!(observed.get(), (false, 0)),
        }
    }

    #[cfg(test)]
    #[test]
    fn joint_interp_step_call_and_unwind_preserve_outer_slots_smoke() {
        let mut ip = Interp::new(
            Config {
                strict: 2,
                ..Config::default()
            },
            Box::new(NoHooks),
        );
        for packed in [true, false] {
            for (outer_x, total, price, quantity) in [
                (42, 0, 10, 5),
                (-99, 100, -7, 3),
                (777, 0, Int::MAX, 2),
                (-888, Int::MAX, 1, 1),
                (123, Int::MIN, -1, 1),
            ] {
                run_joint_interp_step_check(&mut ip, outer_x, total, price, quantity, packed);
            }
        }
    }

    #[cfg(kani)]
    fn omit_text(_: &mut dyn core::fmt::Write, _: core::fmt::Arguments<'_>) -> core::fmt::Result {
        Ok(())
    }

    #[cfg(kani)]
    #[kani::proof]
    #[kani::stub(klong_core::sym::Interner::new, klong_core::sym::Interner::empty_for_verification)]
    #[kani::stub(core::fmt::write, omit_text)]
    #[kani::unwind(20)]
    fn joint_interp_step_call_and_unwind_preserve_outer_slots() {
        let (outer_x, total, price, quantity): (Int, Int, Int, Int) = kani::any();
        let packed: bool = kani::any();
        let mut owned = core::mem::ManuallyDrop::new(Interp::new(
            Config {
                strict: 2,
                ..Config::default()
            },
            Box::new(NoHooks),
        ));
        run_joint_interp_step_check(&mut owned, outer_x, total, price, quantity, packed);
    }
}
