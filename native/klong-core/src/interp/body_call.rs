//! Enter and leave the context of a resolved `Node::Body` call.
//! Expand in `run_fn` to keep its existing stack frame.

macro_rules! run_code_body {
    ($ip:ident, $tree:ident, $f:ident, $n:ident, $stmts:ident, $locals:ident, $has_params:ident, $callback:ident) => {{
        let body_locals = $tree.ids(*$locals);
        let saved = $ip.enter_mod($tree.module.get());
        if let Err(e) = $ip.open_fn_frame($n, $f, body_locals) {
            $ip.leave_mod(saved);
            return Err(e);
        }
        let base = $ip.lex_base;
        if *$has_params {
            $ip.lex_base = $ip.frames.len() - 1;
        } else {
            $ip.lex_base = $ip.callback_base(*$callback);
        }
        let result = $ip.eval_seq($tree, *$stmts);
        $ip.lex_base = base;
        $ip.pop_frame();
        $ip.leave_mod(saved);
        result
    }};
}

#[cfg(kani)]
mod proofs {
    use core::cell::Cell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Range {
        start: u32,
        len: u32,
    }

    struct Tree {
        module: Cell<u16>,
        locals: Range,
        local_names: [u32; 3],
    }

    impl Tree {
        fn ids(&self, range: Range) -> &[u32] {
            assert_eq!(range, self.locals);
            &self.local_names[..range.len as usize]
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Error(u8);
    type Result = core::result::Result<i64, Error>;

    struct FrameCount(usize);

    impl FrameCount {
        fn len(&self) -> usize {
            self.0
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Phase {
        Start,
        Rejected,
        Open,
        Evaluated,
        Popped,
    }

    struct Observer<'a> {
        cur_mod: u16,
        lex_base: usize,
        frames: FrameCount,
        initial_frames: usize,
        caller_base: usize,
        callee: &'a Tree,
        function: u32,
        stmts: Range,
        phase: Phase,
        open_error: Option<Error>,
        result: Result,
    }

    impl Observer<'_> {
        fn open_fn_frame(
            &mut self,
            n: usize,
            function: u32,
            locals: &[u32],
        ) -> core::result::Result<(), Error> {
            assert!(self.phase == Phase::Start && self.frames.len() == self.initial_frames);
            assert!(self.cur_mod == self.callee.module.get() && self.lex_base == self.caller_base);
            assert!(n == 2 && function == self.function);
            assert!(core::ptr::eq(
                locals,
                &self.callee.local_names[..self.callee.locals.len as usize]
            ));
            if let Some(error) = self.open_error {
                self.phase = Phase::Rejected;
                return Err(error);
            }
            self.frames.0 += 1;
            self.phase = Phase::Open;
            Ok(())
        }

        fn eval_seq(&mut self, tree: &Tree, stmts: Range) -> Result {
            assert!(self.phase == Phase::Open && self.frames.len() == self.initial_frames + 1);
            assert!(
                self.cur_mod == self.callee.module.get() && self.lex_base == self.initial_frames
            );
            assert!(core::ptr::eq(tree, self.callee) && stmts == self.stmts);
            self.phase = Phase::Evaluated;
            self.result
        }

        fn pop_frame(&mut self) {
            assert!(self.phase == Phase::Evaluated && self.frames.len() == self.initial_frames + 1);
            assert!(self.cur_mod == self.callee.module.get() && self.lex_base == self.caller_base);
            self.frames.0 -= 1;
            self.phase = Phase::Popped;
        }

        fn enter_mod(&mut self, new_mod: u16) -> u16 {
            core::mem::replace(&mut self.cur_mod, new_mod)
        }

        fn leave_mod(&mut self, saved: u16) {
            self.cur_mod = saved;
        }

        fn callback_base(&self, _: Option<u8>) -> usize {
            panic!("a named body must start its own lexical scope")
        }

        fn run(&mut self, tree: &Tree, f: u32, stmts: &Range, locals: &Range) -> Result {
            let n = 2;
            let has_params = &true;
            let callback = &None;
            run_code_body!(self, tree, f, n, stmts, locals, has_params, callback)
        }
    }

    #[kani::proof]
    fn named_body_call_restores_context_and_returns_observed_result() {
        let initial_frames: usize = kani::any();
        let caller_base: usize = kani::any();
        kani::assume(caller_base <= initial_frames && initial_frames < usize::MAX);
        let (caller_mod, callee_mod) = kani::any();
        let locals = Range {
            start: kani::any(),
            len: kani::any(),
        };
        let stmts = Range {
            start: kani::any(),
            len: kani::any(),
        };
        kani::assume(locals.len <= 3);
        let tree = Tree {
            module: Cell::new(callee_mod),
            locals,
            local_names: kani::any(),
        };
        let function = kani::any();
        let open_error = if kani::any() {
            Some(Error(kani::any()))
        } else {
            None
        };
        let result = if kani::any() {
            Ok(kani::any())
        } else {
            Err(Error(kani::any()))
        };
        let mut ip = Observer {
            cur_mod: caller_mod,
            lex_base: caller_base,
            frames: FrameCount(initial_frames),
            initial_frames,
            caller_base,
            callee: &tree,
            function,
            stmts,
            phase: Phase::Start,
            open_error,
            result,
        };
        let actual = ip.run(&tree, function, &stmts, &locals);
        if let Some(error) = open_error {
            assert!(ip.phase == Phase::Rejected && actual == Err(error));
        } else {
            assert!(ip.phase == Phase::Popped && actual == result);
        }
        assert!(
            ip.cur_mod == caller_mod
                && ip.lex_base == caller_base
                && ip.frames.len() == initial_frames
        );
    }
}
