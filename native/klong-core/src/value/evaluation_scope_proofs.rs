//! Bounded single-thread check of the std evaluation-state handles.
use super::*;

#[derive(Clone, Copy, kani::Arbitrary)]
enum Pending {
    None,
    Depth,
    Memory,
}

impl Pending {
    fn install(self) {
        let _ = take_deferred();
        match self {
            Self::None => {}
            Self::Depth => defer_depth(),
            Self::Memory => defer_memory(),
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Depth => PENDING_DEPTH,
            Self::Memory => PENDING_MEMORY,
        }
    }
}

fn observe(owner: Option<&EvaluationState>, limit: u32, pending: Pending) {
    ACTIVE.with(|active| {
        let active = active.borrow();
        let matches_owner = match (active.as_ref(), owner) {
            (None, None) => true,
            (Some(actual), Some(expected)) => Arc::ptr_eq(actual, &expected.state),
            _ => false,
        };
        assert!(matches_owner, "wrong active evaluation owner");
    });
    assert!(
        max_nest() == limit.clamp(4, 4096),
        "wrong evaluation nesting limit"
    );
    assert!(
        with_deferred_state(|state| state.pending.load(Ordering::Relaxed)) == pending.code(),
        "wrong deferred evaluation failure"
    );
}

#[derive(Clone, Copy, kani::Arbitrary)]
enum Exit {
    Success,
    ErrorInA,
    ErrorInB,
}

fn nested_history(
    a: &EvaluationState,
    b: &EvaluationState,
    original_a: (u32, Pending),
    updated_a: (u32, Pending),
    state_b: (u32, Pending),
    exit: Exit,
) -> Result<()> {
    let (limit_a, pending_a) = original_a;
    let (new_limit, new_pending) = updated_a;
    let (limit_b, pending_b) = state_b;
    let _switch = b.enter(limit_b, false);
    observe(Some(b), limit_b, Pending::None);
    pending_b.install();
    {
        let _resume = a.enter(limit_b, true);
        observe(Some(a), limit_a, pending_a);
        set_max_nest(new_limit);
        new_pending.install();
        {
            let _same = a.enter(limit_b, true);
            observe(Some(a), new_limit, new_pending);
        }
        observe(Some(a), new_limit, new_pending);
        if matches!(exit, Exit::ErrorInA) {
            return Err(Error::range("resumed evaluation failed"));
        }
    }
    observe(Some(b), limit_b, pending_b);
    if matches!(exit, Exit::ErrorInB) {
        Err(Error::range("nested evaluation failed"))
    } else {
        Ok(())
    }
}

#[kani::proof]
fn evaluation_scope_restores_owned_state_on_return() {
    let limit_a = kani::any();
    let limit_b = kani::any();
    let pending_a: Pending = kani::any();
    let pending_b: Pending = kani::any();
    let updated_a: (u32, Pending) = kani::any();
    let exit: Exit = kani::any();
    let a = EvaluationState::new(limit_a);
    let b = EvaluationState::new(limit_b);
    defer_memory();
    observe(None, limit_b, Pending::Memory);
    {
        let _root = a.enter(limit_a, false);
        observe(Some(&a), limit_a, Pending::None);
        pending_a.install();
        let outcome = nested_history(
            &a,
            &b,
            (limit_a, pending_a),
            updated_a,
            (limit_b, pending_b),
            exit,
        );
        assert!(outcome.is_ok() == matches!(exit, Exit::Success));
        observe(Some(&a), updated_a.0, updated_a.1);
    }
    observe(None, updated_a.0, updated_a.1);
    {
        let _root = b.enter(limit_b, false);
        observe(Some(&b), limit_b, Pending::None);
    }
    observe(None, limit_b, Pending::None);
}
