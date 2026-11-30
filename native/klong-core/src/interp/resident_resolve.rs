//! Select the next node of a resident `Func::Code`. The caller has already
//! checked nonzero arity and obtained the code tree, node and callback scope.
//! Expand this in `resolve` so the evaluator keeps the same stack frame.

macro_rules! resolve_resident_code {
    ($ip:ident, $tree:ident, $id:ident, $callback:ident, $layers:ident, $next:ident) => {
        if let Node::Fn {
            a,
            args,
            has_args,
            arity: fa,
            ..
        } = $tree.node(*$id)
        {
            if !*has_args {
                // At strict level 2 a quoted name is the result of the function body.
                if !($ip.cfg.strict == 2 && matches!($tree.node(*a), Node::QSym(_))) {
                    let body = if $ip.callback_base(*$callback) == $ip.lex_base {
                        $ip.node_value($tree, *a)
                    } else {
                        Value::Fn(Rc::new(Func::Code {
                            tree: $tree.clone(),
                            node: *a,
                            callback: *$callback,
                        }))
                    };
                    $next = Some((body, *fa));
                }
            } else if $tree.ids(*args).contains(&NONE.0) {
                try_push($layers, Layer::Tree($tree.clone(), *args))?;
                $next = Some(($ip.node_value($tree, *a), *fa));
            }
        }
    };
}

#[cfg(kani)]
mod proofs {
    extern crate alloc;
    use self::alloc::rc::Rc;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct NodeId(u8);

    const NONE: NodeId = NodeId(255);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Range;

    #[allow(dead_code)]
    enum Node {
        Fn {
            a: NodeId,
            args: Range,
            has_args: bool,
            arity: u8,
        },
        Body,
        QSym(u32),
    }

    struct Tree([Node; 2]);

    impl Tree {
        fn node(&self, id: NodeId) -> &Node {
            &self.0[id.0 as usize]
        }

        fn ids(&self, _: Range) -> &[u8] {
            panic!("the named step is a literal without an applied argument list")
        }
    }

    enum Func {
        Code {
            tree: Rc<Tree>,
            node: NodeId,
            callback: Option<u8>,
        },
    }

    enum Value {
        Fn(Rc<Func>),
    }

    #[allow(dead_code)]
    enum Layer {
        Tree(Rc<Tree>, Range),
        Ready([i64; 3]),
    }

    fn try_push(_: &mut [Layer; 1], _: Layer) -> Result<(), ()> {
        panic!("the ready argument layer takes no projected expressions")
    }

    struct Config {
        strict: u8,
    }

    struct Observer {
        cfg: Config,
        lex_base: usize,
        body: NodeId,
        reads: u8,
    }

    impl Observer {
        fn callback_base(&self, callback: Option<u8>) -> usize {
            assert!(callback.is_none());
            self.lex_base
        }

        fn node_value(&mut self, tree: &Rc<Tree>, node: NodeId) -> Value {
            assert_eq!(node, self.body);
            assert!(matches!(tree.node(node), Node::Body));
            self.reads += 1;
            Value::Fn(Rc::new(Func::Code {
                tree: Rc::clone(tree),
                node,
                callback: None,
            }))
        }

        fn advance(
            &mut self,
            code: &Func,
            layers: &mut [Layer; 1],
        ) -> Result<Option<(Value, u8)>, ()> {
            let Func::Code {
                tree,
                node: id,
                callback,
            } = code;
            let mut next = None;
            resolve_resident_code!(self, tree, id, callback, layers, next);
            Ok(next)
        }
    }

    #[kani::proof]
    fn named_resident_code_selects_body_and_leaves_ready_layer() {
        let body_first: bool = kani::any();
        let body_node = NodeId(u8::from(!body_first));
        let header = Node::Fn {
            a: body_node,
            args: Range,
            has_args: false,
            arity: 2,
        };
        let nodes = if body_first {
            [Node::Body, header]
        } else {
            [header, Node::Body]
        };
        let tree = Rc::new(Tree(nodes));
        let closure = Func::Code {
            tree: Rc::clone(&tree),
            node: NodeId(u8::from(body_first)),
            callback: None,
        };
        let args = kani::any();
        let mut layers = [Layer::Ready(args)];
        let mut ip = Observer {
            cfg: Config { strict: 2 },
            lex_base: kani::any(),
            body: body_node,
            reads: 0,
        };
        let Ok(Some((Value::Fn(body), 2))) = ip.advance(&closure, &mut layers) else {
            panic!("the dyadic named body is the next code node")
        };
        let Func::Code {
            tree: selected,
            node,
            callback,
        } = &*body;
        assert!(Rc::ptr_eq(selected, &tree) && *node == body_node && callback.is_none());
        for _ in 0..2 {
            assert!(matches!(ip.advance(&body, &mut layers), Ok(None)));
        }
        assert_eq!(ip.reads, 1);
        assert!(matches!(layers, [Layer::Ready([total, price, quantity])] if
            total == args[0] && price == args[1] && quantity == args[2]));
    }
}
