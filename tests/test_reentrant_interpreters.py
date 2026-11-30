from queue import Queue
from threading import Thread, get_ident

from klongpy import KlongInterpreter


def test_python_callbacks_reenter_a_suspended_interpreter():
    outer = KlongInterpreter(strict=2)
    inner = KlongInterpreter(strict=2)
    callbacks = []

    def to_inner(value):
        callbacks.append(("outer", int(value)))
        return inner["bounce"](value)

    def back_to_outer(value):
        callbacks.append(("inner", int(value)))
        return outer["read"](value) + outer("shared+1")

    outer["toInner"] = to_inner
    inner["toOuter"] = back_to_outer
    outer("shared::20; read(v)::{shared+v}; start(v)::{v+toInner(v)}")
    inner("shared::100; bounce(v)::{shared+toOuter(v)}")

    assert outer["start"](5) == 151
    assert callbacks == [("outer", 5), ("inner", 5)]
    assert outer("shared") == 20
    assert inner("shared") == 100


def test_python_callback_can_lend_the_suspended_interpreter_to_another_thread():
    outer = KlongInterpreter(strict=2)
    caller = get_ident()

    def lend(value):
        result = Queue()

        def evaluate():
            try:
                result.put((get_ident(), outer["read"](value)))
            except Exception as error:
                result.put(error)

        worker = Thread(target=evaluate, daemon=True)
        worker.start()
        outcome = result.get(timeout=5)
        worker.join(timeout=5)
        assert not worker.is_alive()
        if isinstance(outcome, Exception):
            raise outcome
        thread, answer = outcome
        assert thread != caller
        return answer

    outer["lend"] = lend
    outer("shared::20; read(v)::{shared+v}; start(v)::{v+lend(v)}")
    assert outer["start"](5) == 30
