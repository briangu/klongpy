//! A one-step check of the actual desktop dot controller.
use std::ops::Add;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed};

#[cfg(dot_verify_tagged)]
use std::sync::atomic::AtomicPtr;

#[cfg(dot_verify_tagged)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Flt(u8);
#[cfg(not(dot_verify_tagged))]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Flt;

fn token(_value: u8) -> Flt {
    #[cfg(dot_verify_tagged)]
    {
        Flt(_value)
    }
    #[cfg(not(dot_verify_tagged))]
    {
        Flt
    }
}

const LEFT: u8 = 1;
const RIGHT: u8 = 2;
const SERIAL: u8 = 3;
const COMBINED: u8 = 4;
const BOTH: u8 = LEFT | RIGHT;

static LENGTH: AtomicUsize = AtomicUsize::new(0);
static TASKS: AtomicUsize = AtomicUsize::new(0);
static JOINED: AtomicBool = AtomicBool::new(false);
static SERIAL_CALLED: AtomicBool = AtomicBool::new(false);
static COMBINED_ONCE: AtomicBool = AtomicBool::new(false);
static ACTIVE_CHILD: AtomicU8 = AtomicU8::new(0);
static CHILDREN: AtomicU8 = AtomicU8::new(0);

#[cfg(dot_verify_tagged)]
static FIRST_INPUT: AtomicPtr<Flt> = AtomicPtr::new(core::ptr::null_mut());
#[cfg(dot_verify_tagged)]
static SECOND_INPUT: AtomicPtr<Flt> = AtomicPtr::new(core::ptr::null_mut());

fn expect_parallel() -> bool {
    TASKS.load(Relaxed) > 1 && LENGTH.load(Relaxed) > 128
}

fn check_slices(a: &[Flt], b: &[Flt], offset: usize, length: usize) {
    assert!(
        a.len() == length && b.len() == length,
        "both operands use the expected subrange length"
    );
    #[cfg(dot_verify_tagged)]
    {
        let first = FIRST_INPUT.load(Relaxed).wrapping_add(offset).cast_const();
        let second = SECOND_INPUT.load(Relaxed).wrapping_add(offset).cast_const();
        assert!(
            a.as_ptr() == first && b.as_ptr() == second,
            "both operands preserve source identity and offset"
        );
    }
    #[cfg(not(dot_verify_tagged))]
    let _ = offset;
}

mod reduce {
    pub(super) use super::native_split::split;
    use super::*;

    pub(super) fn product_sum(a: &[Flt], b: &[Flt]) -> Flt {
        assert!(!expect_parallel() && !SERIAL_CALLED.load(Relaxed));
        SERIAL_CALLED.store(true, Relaxed);
        check_slices(a, b, 0, LENGTH.load(Relaxed));
        token(SERIAL)
    }
}

mod rayon_core {
    use super::*;

    pub(super) fn join(left: impl FnOnce() -> Flt, right: impl FnOnce() -> Flt) -> (Flt, Flt) {
        assert!(expect_parallel() && !JOINED.load(Relaxed));
        JOINED.store(true, Relaxed);
        let (left_result, right_result);
        // The relative execution order is independent of the returned pair.
        if kani::any() {
            ACTIVE_CHILD.store(RIGHT, Relaxed);
            right_result = right();
            ACTIVE_CHILD.store(LEFT, Relaxed);
            left_result = left();
        } else {
            ACTIVE_CHILD.store(LEFT, Relaxed);
            left_result = left();
            ACTIVE_CHILD.store(RIGHT, Relaxed);
            right_result = right();
        }
        ACTIVE_CHILD.store(0, Relaxed);
        (left_result, right_result)
    }
}

// Recursive calls reach this observer. The caller runs the real root body.
fn partial(a: &[Flt], b: &[Flt], tasks: usize) -> Flt {
    let length = LENGTH.load(Relaxed);
    let budget = TASKS.load(Relaxed);
    let midpoint = (length / 16) * 8;
    let child = ACTIVE_CHILD.load(Relaxed);
    assert!(matches!(child, LEFT | RIGHT));
    let visited = CHILDREN.load(Relaxed);
    assert!(visited & child == 0);
    CHILDREN.store(visited | child, Relaxed);
    if child == LEFT {
        check_slices(a, b, 0, midpoint);
        assert_eq!(tasks, budget / 2);
    } else {
        check_slices(a, b, midpoint, length - midpoint);
        assert_eq!(tasks, budget / 2 + budget % 2);
    }
    token(child)
}

impl Add for Flt {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        assert!(expect_parallel() && CHILDREN.load(Relaxed) == BOTH);
        assert!(!COMBINED_ONCE.load(Relaxed));
        assert!(
            self == token(LEFT) && rhs == token(RIGHT),
            "combine receives left then right"
        );
        COMBINED_ONCE.store(true, Relaxed);
        token(COMBINED)
    }
}

include!(env!("KLONG_DOT_PARTIAL_SOURCE"));

#[kani::proof]
fn production_scheduling_step() {
    let length: usize = kani::any();
    let tasks: usize = kani::any();
    LENGTH.store(length, Relaxed);
    TASKS.store(tasks, Relaxed);

    #[cfg(dot_verify_tagged)]
    let (first, second) = {
        kani::assume(length <= 260);
        let first = [token(11); 260];
        let second = [token(12); 260];
        (first, second)
    };
    #[cfg(dot_verify_tagged)]
    let (a, b) = (&first[..length], &second[..length]);
    #[cfg(not(dot_verify_tagged))]
    let backing = Flt;
    #[cfg(not(dot_verify_tagged))]
    // Every element is an initialized, zero-sized Flt. Any count therefore
    // covers zero bytes at this non-null, aligned pointer.
    let (a, b) = unsafe {
        let slice = core::slice::from_raw_parts(&backing, length);
        (slice, slice)
    };
    #[cfg(dot_verify_tagged)]
    {
        FIRST_INPUT.store(a.as_ptr().cast_mut(), Relaxed);
        SECOND_INPUT.store(b.as_ptr().cast_mut(), Relaxed);
    }
    let actual = actual_partial(a, b, tasks);
    let parallel = expect_parallel();
    assert!(JOINED.load(Relaxed) == parallel && COMBINED_ONCE.load(Relaxed) == parallel);
    assert!(SERIAL_CALLED.load(Relaxed) == !parallel);
    assert!(actual == token(if parallel { COMBINED } else { SERIAL }));
}
