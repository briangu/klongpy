use super::*;
use core::mem::ManuallyDrop;

fn arbitrary_pending(level: u32) -> Pending {
    let id = kani::any();
    kani::assume(id != 0);
    Pending {
        id,
        blocking: kani::any(),
        deadline: kani::any(),
        level,
    }
}

fn ready_session<const N: usize>(levels: [VecDeque<Pending>; N]) -> ManuallyDrop<Session> {
    let mut session = Session::client(Config::default());
    session.state = State::Ready;
    session.capability = DEFAULT_CAPABILITY;
    session.peer_capability = DEFAULT_CAPABILITY;
    session.hello_sent = true;
    session.levels = Vec::from(levels);
    session.services = (1..N as u32).collect();
    session.next_service = N as u32;
    ManuallyDrop::new(session)
}

fn check_level<const N: usize>(actual: &VecDeque<Pending>, expected: [Pending; N]) {
    assert!(actual.len() == N, "remaining queue length");
    for index in 0..N {
        let want = expected[index];
        let got = actual[index];
        assert!(got.id == want.id, "remaining request identity and order");
        assert!(
            got.blocking == want.blocking
                && got.deadline == want.deadline
                && got.level == want.level,
            "remaining request metadata"
        );
    }
}

#[kani::proof]
#[kani::unwind(5)]
fn response_matches_oldest_request_at_deepest_nonempty_level() {
    let outer = [arbitrary_pending(0), arbitrary_pending(0)];
    let middle = [arbitrary_pending(1)];
    let inner = [arbitrary_pending(2), arbitrary_pending(2)];
    let mut session = ready_session([
        VecDeque::from(outer),
        VecDeque::from(middle),
        VecDeque::from(inner),
    ]);
    assert!(
        session.match_response() == Some(inner[0].id),
        "deepest level and FIFO response ID"
    );
    assert!(session.levels.len() == 3);
    check_level(&session.levels[0], outer);
    check_level(&session.levels[1], middle);
    check_level(&session.levels[2], [inner[1]]);
}

#[kani::proof]
#[kani::unwind(5)]
fn response_skips_an_empty_inner_level() {
    let outer = [arbitrary_pending(0)];
    let middle = [arbitrary_pending(1), arbitrary_pending(1)];
    let mut session = ready_session([
        VecDeque::from(outer),
        VecDeque::from(middle),
        VecDeque::new(),
    ]);
    assert!(
        session.match_response() == Some(middle[0].id),
        "oldest request below an empty level"
    );
    assert!(session.levels.len() == 3);
    check_level(&session.levels[0], outer);
    check_level(&session.levels[1], [middle[1]]);
    check_level(&session.levels[2], []);
}

#[kani::proof]
#[kani::unwind(5)]
fn response_skips_two_empty_levels_then_reports_empty() {
    let outer = [arbitrary_pending(0), arbitrary_pending(0)];
    let mut session = ready_session([VecDeque::from(outer), VecDeque::new(), VecDeque::new()]);
    assert!(
        session.match_response() == Some(outer[0].id),
        "first outer request"
    );
    assert!(session.levels.len() == 3);
    check_level(&session.levels[0], [outer[1]]);
    check_level(&session.levels[1], []);
    check_level(&session.levels[2], []);

    assert!(
        session.match_response() == Some(outer[1].id),
        "second outer request"
    );
    assert!(session.levels.len() == 3);
    check_level(&session.levels[0], []);
    check_level(&session.levels[1], []);
    check_level(&session.levels[2], []);

    assert!(session.match_response() == None, "no outstanding request");
    assert!(session.levels.len() == 3);
    check_level(&session.levels[0], []);
    check_level(&session.levels[1], []);
    check_level(&session.levels[2], []);
}
