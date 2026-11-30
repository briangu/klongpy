//! Decide how to apply a named body to a single ready argument layer.
//! Expanding this in `apply_in` keeps the dispatch in its existing stack frame.

macro_rules! apply_named_ready {
    ($ip:ident, $callee:ident, $body:ident, $values:ident, $given:ident, $project:ident) => {
        if let Some((tree, params)) = Self::params_of(&$body) {
            let expected = params.len as usize;
            if $project && $given < expected {
                return $ip.value_projection($callee, $values, expected - $given);
            }
            if $given != expected {
                return Err($ip.too_many($callee, expected, $given));
            }
            $ip.bind_named_values(tree.ids(params), $values)?;
            return $ip.run_fn($body, $given);
        }
    };
}

#[cfg(kani)]
mod proofs {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Value {
        Total(i64),
        Row(i64, i64),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Body {
        id: u32,
        params: [u32; 2],
    }

    struct Params {
        len: usize,
    }

    impl Body {
        fn ids(&self, params: Params) -> &[u32] {
            assert_eq!(params.len, self.params.len());
            &self.params
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Error {
        Bind(u8),
        Run(u8),
    }

    struct Observer {
        expected_body: Body,
        expected_values: [Value; 2],
        bound: bool,
        entered: bool,
        bind_error: Option<u8>,
        result: Result<i64, Error>,
    }

    impl Observer {
        fn params_of(body: &Body) -> Option<(&Body, Params)> {
            Some((body, Params { len: 2 }))
        }

        fn value_projection(&mut self, _: u32, _: [Value; 2], _: usize) -> Result<i64, Error> {
            panic!("both arguments are ready")
        }

        fn too_many(&mut self, _: u32, _: usize, _: usize) -> Error {
            panic!("both arguments fit the named body")
        }

        fn bind_named_values(&mut self, params: &[u32], values: [Value; 2]) -> Result<(), Error> {
            assert!(!self.bound && !self.entered);
            assert_eq!(params, self.expected_body.params);
            assert_eq!(values, self.expected_values);
            self.bound = true;
            match self.bind_error {
                Some(error) => Err(Error::Bind(error)),
                None => Ok(()),
            }
        }

        fn run_fn(&mut self, body: Body, given: usize) -> Result<i64, Error> {
            assert!(self.bound && !self.entered && self.bind_error.is_none());
            assert_eq!(body, self.expected_body);
            assert_eq!(given, 2);
            self.entered = true;
            self.result
        }

        fn apply(&mut self, callee: u32, body: Body, values: [Value; 2]) -> Result<i64, Error> {
            let given = values.len();
            let project_named = false;
            apply_named_ready!(self, callee, body, values, given, project_named);
            panic!("the named body needs the named binder")
        }
    }

    #[kani::proof]
    fn resolved_two_argument_call_passes_named_dispatch() {
        let body = Body {
            id: kani::any(),
            params: kani::any(),
        };
        let values = [
            Value::Total(kani::any()),
            Value::Row(kani::any(), kani::any()),
        ];
        let bind_error = if kani::any() { Some(kani::any()) } else { None };
        let result = if kani::any() {
            Ok(kani::any())
        } else {
            Err(Error::Run(kani::any()))
        };
        let mut ip = Observer {
            expected_body: body,
            expected_values: values,
            bound: false,
            entered: false,
            bind_error,
            result,
        };
        let actual = ip.apply(kani::any(), body, values);
        assert!(ip.bound);
        if let Some(error) = bind_error {
            assert!(!ip.entered && actual == Err(Error::Bind(error)));
        } else {
            assert!(ip.entered && actual == result);
        }
    }
}
