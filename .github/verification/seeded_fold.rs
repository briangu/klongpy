#![feature(proc_macro_hygiene, stmt_expr_attributes)]

#[cfg(not(klong_verify_fold))]
compile_error!("The traversal proof requires the loop invariant.");

// Model the admitted list by its length and each row by its ordinal.
// Only nonempty lists reach is_atom after the production empty check.
#[derive(Copy, Clone)]
struct Value(usize);
impl Value {
    fn is_empty(self) -> bool {
        self.0 == 0
    }
    fn is_atom(self) -> bool {
        false
    }
    fn len(self) -> Option<usize> {
        Some(self.0)
    }
    fn item(self, i: usize) -> Value {
        assert!(i < self.0);
        Value(i)
    }
}
struct Interp {
    visits: usize,
    stop: usize,
    len: usize,
    salt: usize,
    chain: Chain,
    level: usize,
    error: usize,
}
impl Interp {
    // Every successful prefix passes a distinct accumulator token to the next call.
    fn prefix(&self, idx: usize, acc: &Value) -> bool {
        self.visits == idx && idx <= self.stop && acc.0 == (idx ^ self.salt)
    }
    fn f2(&mut self, chain: &Chain, level: usize, acc: Value, row: Value) -> Result<Value> {
        assert_eq!(*chain, self.chain);
        assert_eq!(level, self.level);
        let i = self.visits;
        assert!(i < self.len && i <= self.stop && row.0 == i && acc.0 == (i ^ self.salt));
        self.visits = i + 1;
        if i == self.stop {
            Err(self.error)
        } else {
            Ok(Value((i + 1) ^ self.salt))
        }
    }
}
type Chain = usize;
type Result<T> = core::result::Result<T, usize>;
#[path = "../../native/klong-core/src/adverbs/seeded.rs"]
mod seeded;
#[kani::proof]
fn ordered_callbacks_and_first_failure() {
    let len = kani::any();
    let stop = kani::any();
    let salt = kani::any();
    let chain = kani::any();
    let level = kani::any();
    let error = kani::any();
    let mut ip = Interp {
        chain,
        level,
        error,
        visits: 0,
        stop,
        len,
        salt,
    };
    let r = ip.fold_seeded(&chain, level, Value(salt), Value(len));
    if stop < len {
        assert!(matches!(r,Err(n) if n == error));
        assert_eq!(ip.visits, stop + 1);
    } else {
        assert!(matches!(r,Ok(v) if v.0 == (len ^ salt)));
        assert_eq!(ip.visits, len);
    }
}

// One induction step for the actual Range iterator used by the production
// for-loop. If the callback returns, each visit consumes one remaining row.
#[kani::proof]
fn range_step_decreases_remaining_rows() {
    let start: usize = kani::any();
    let end: usize = kani::any();
    kani::assume(start <= end);
    let mut remaining = start..end;
    let before = remaining.len();
    match remaining.next() {
        Some(row) => {
            assert!(start < end && row == start);
            assert_eq!(remaining.start, start + 1);
            assert_eq!(remaining.end, end);
            assert_eq!(remaining.len(), before - 1);
        }
        None => assert_eq!(start, end),
    }
}
