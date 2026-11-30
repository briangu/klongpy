// The exact dyad passes two machine values above one enclosing argument.
// Compile the production collector, dispatch and cleanup against these slots.
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::vec::Vec;

type SymId = u32;
const WILDCARD: u8 = u8::MAX;
mod sym {
    pub fn is_arg(id: super::SymId) -> bool { id < 3 }
}

#[derive(Clone, Debug, PartialEq)]
enum Value {
    Int(i64),
    Sym(SymId),
}

#[derive(Debug, PartialEq)]
enum Error {
    Memory,
    Arity,
    Callback(u32),
}

impl Error {
    #[cfg(feature = "wide-args")]
    fn memory() -> Self { Self::Memory }
}

type Result<T> = std::result::Result<T, Error>;
type NativeFn = fn(&mut Interp, &[Value]) -> Result<Value>;
struct Config { strict: u8 }
struct Interp {
    cfg: Config,
    slots: Vec<(SymId, Option<Value>)>,
    #[cfg(feature = "wide-args")]
    extra_args: Vec<Value>,
    left: i64,
    right: i64,
    response: std::result::Result<i64, u32>,
    calls: u8,
}
impl Interp {
    fn too_many(&self, name: &Value, arity: usize, given: usize) -> Error {
        assert_eq!(*name, Value::Sym(8));
        assert!(arity < 2);
        assert_eq!(given, 2);
        Error::Arity
    }
}

static FAIL_AT: AtomicUsize = AtomicUsize::new(usize::MAX);
fn try_push<T>(items: &mut Vec<T>, item: T) -> Result<()> {
    if items.len() == FAIL_AT.load(Relaxed) {
        return Err(Error::Memory);
    }
    items.push(item);
    Ok(())
}

#[path = "../../native/klong-core/src/interp/native_call.rs"]
mod native_call;

fn callback(ip: &mut Interp, args: &[Value]) -> Result<Value> {
    assert_eq!(args, [Value::Int(ip.left), Value::Int(ip.right)]);
    assert_eq!(ip.slots.len(), 3);
    ip.calls += 1;
    ip.response.map(Value::Int).map_err(Error::Callback)
}

#[kani::proof]
#[kani::unwind(5)]
fn native_dyad_propagates_and_releases_slots() {
    let (outer, left, right, answer): (i64, i64, i64, i64) = kani::any();
    let response = if kani::any() { Ok(answer) } else { Err(kani::any()) };
    let fail_at: usize = kani::any();
    FAIL_AT.store(fail_at, Relaxed);
    let arity: u8 = kani::any();
    let mut ip = Interp {
        cfg: Config { strict: 2 },
        slots: vec![(0, Some(Value::Int(outer))), (0, Some(Value::Int(left))), (1, Some(Value::Int(right)))],
        #[cfg(feature = "wide-args")]
        extra_args: Vec::new(),
        left, right, response, calls: 0,
    };
    let actual = ip.run_native(2, arity, callback, 8);
    let invokes = fail_at >= 2 && arity >= 2;
    let expected = if fail_at < 2 {
        Err(Error::Memory)
    } else if arity < 2 {
        Err(Error::Arity)
    } else {
        response.map(Value::Int).map_err(Error::Callback)
    };
    assert_eq!(ip.calls, u8::from(invokes));
    assert_eq!(actual, expected);
    assert_eq!(ip.slots.as_slice(), [(0, Some(Value::Int(outer)))]);
}

// Separate the three-slot collector from the wide invocation so CBMC can
// check each allocation independently. The collector proof checks the live
// values, order, capacity and each injected push failure against this boundary.
#[cfg(feature = "wide-args")]
fn three_ready(slots: &[(SymId, Option<Value>)], n: usize) -> Result<Vec<Value>> {
    assert_eq!(n, 3);
    let [_, (0, Some(a)), (1, Some(b)), (2, Some(c))] = slots else { panic!("expected ready slots") };
    if FAIL_AT.load(Relaxed) < n {
        Err(Error::Memory)
    } else {
        let mut args = Vec::with_capacity(4);
        args.push(a.clone());
        args.push(b.clone());
        args.push(c.clone());
        assert_eq!(args.capacity(), 4);
        Ok(args)
    }
}

#[cfg(feature = "wide-args")]
#[kani::proof]
#[kani::unwind(6)]
fn wide_prefix_matches_collector() {
    let (outer, a, b, c): (i64, i64, i64, i64) = kani::any();
    let slots = [(0, Some(Value::Int(outer))), (0, Some(Value::Int(a))),
                 (1, Some(Value::Int(b))), (2, Some(Value::Int(c)))];
    FAIL_AT.store(kani::any(), Relaxed);
    let actual = Interp::native_args(&slots, 3);
    if FAIL_AT.load(Relaxed) < 3 {
        assert!(matches!(actual, Err(Error::Memory)));
    } else {
        let args = actual.unwrap();
        assert_eq!(args.capacity(), 4);
        assert!(matches!(args.as_slice(), [Value::Int(x), Value::Int(y), Value::Int(z)]
            if *x == a && *y == b && *z == c));
    }
}

#[cfg(feature = "wide-args")]
#[kani::proof]
#[kani::stub(Interp::native_args, three_ready)]
#[kani::unwind(6)]
fn wide_callback_consumes_its_extra_arguments() {
    let (outer, a, b, c, extra): (i64, i64, i64, i64, i64) = kani::any();
    let fail_at: usize = kani::any();
    FAIL_AT.store(fail_at, Relaxed);
    let mut ip = Interp {
        cfg: Config { strict: 2 },
        slots: vec![(0, Some(Value::Int(outer))), (0, Some(Value::Int(a))),
                    (1, Some(Value::Int(b))), (2, Some(Value::Int(c)))],
        left: a, right: b, response: Ok(c), calls: 0,
        extra_args: vec![Value::Int(extra)],
    };
    let actual = ip.run_native(3, WILDCARD, |ip, args| {
        assert_eq!(args.len(), 4);
        assert_eq!(args[0], Value::Int(ip.left));
        assert_eq!(args[1], Value::Int(ip.right));
        assert_eq!(args[2], Value::Int(ip.response.unwrap()));
        assert!(ip.extra_args.is_empty());
        ip.calls += 1;
        Ok(args[3].clone())
    }, 8);
    assert!(ip.extra_args.is_empty());
    assert_eq!(ip.slots.as_slice(), [(0, Some(Value::Int(outer)))]);
    assert_eq!(ip.calls, u8::from(fail_at >= 3));
    assert_eq!(actual, if fail_at < 3 { Err(Error::Memory) } else { Ok(Value::Int(extra)) });
}
