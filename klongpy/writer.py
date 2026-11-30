"""
KlongPy output formatting and writing functions.

This module contains all the functions for converting Klong values to strings:
- Symbol, number, character, string formatting
- List and dictionary formatting
- Array sorting utilities
"""
import sys

from .backend import np
from .types import (
    KGSym, KGChar, KGFn, KGOp, KGChannel, KGChannelDir, KLONG_UNDEFINED,
    is_integer, is_float, is_list, is_iterable, is_empty,
    get_dtype_kind
)


def kg_write_symbol(x, display=False):
    return str(x) if display else f":{x}"


# Python 3.11+ refuses str() of an integer above 4300 digits (the limit is
# process-global and a library must not change it), but exact powers can be
# ~315000 digits. Below this many bits str() always works.
_STR_SAFE_BITS = 12000


def _big_int_str(x):
    """Decimal text of a non-negative int of any size, without int->str conversion limits (divide and conquer)."""
    pows = {}

    def rec(v, k):
        # v < 10**k, returned as exactly k digits
        if k <= 1000:
            return str(v).zfill(k)
        h = k // 2
        p = pows.get(h)
        if p is None:
            p = pows[h] = 10 ** h
        q, r = divmod(v, p)
        return rec(q, k - h) + rec(r, h)

    k = int(x.bit_length() * 0.30103) + 2
    return rec(x, k).lstrip('0') or '0'


def kg_write_integer(x, display=False):
    x = int(x)
    if x.bit_length() <= _STR_SAFE_BITS:
        return str(x)
    return '-' + _big_int_str(-x) if x < 0 else _big_int_str(x)


def kg_write_float(x, display=False):
    return str(x)


def kg_write_char(c, display=False):
    return c if display else f"0c{c}"


def kg_write_string(s, display=False):
    if display:
        return s
    arr = ['"']
    for c in s:
        if c == '"':
            arr.append('"')
        arr.append(c)
    arr.append('"')
    return ''.join(arr)


def kg_write_dict(d, backend, display=False):
    # determine if the object d has overwritten the default __str__ and call it
    # if so, otherwise use the default dict str
    if d.__class__.__name__ != 'dict':
        return str(d)
    return ''.join([':{', ' '.join([kg_write(list(e), backend, display=display) for e in d.items()]), '}'])


def kg_write_list(x, backend, display=False):
    return ''.join(['[', ' '.join([kg_write(q, backend, display=display) for q in x]), ']'])


def kg_write_fn(x, display=False):
    return str(x)


def kg_write_op(x, display=False):
    """An operator value prints as its glyph: ::, +, :+ ..."""
    return str(x.a)


def kg_write_channel(x, display=False):
    if x.channel_dir == KGChannelDir.INPUT:
        return ":inchan.0"
    return f":outchan.{2 if x.raw == sys.stderr else 1}"


def kg_write(a, backend, display=False):
    _backend = backend
    # Convert backend arrays (e.g., torch tensors) to display-friendly format
    a = _backend.to_display(a)
    if a is KLONG_UNDEFINED:
        return ":undefined"
    if isinstance(a, KGSym):
        return kg_write_symbol(a, display=display)
    elif is_integer(a, _backend):
        return kg_write_integer(a, display=display)
    elif is_float(a, _backend):
        return kg_write_float(a, display=display)
    elif isinstance(a, KGChar):
        return kg_write_char(a, display=display)
    elif isinstance(a, str):
        return kg_write_string(a, display=display)
    elif isinstance(a, dict):
        return kg_write_dict(a, _backend, display=display)
    elif is_list(a):
        return kg_write_list(a, _backend, display=display)
    elif isinstance(a, KGFn):
        return kg_write_fn(a, display=display)
    elif isinstance(a, KGOp):
        return kg_write_op(a, display=display)
    elif isinstance(a, KGChannel):
        return kg_write_channel(a, display=display)
    elif hasattr(a, '__str__'):
        return str(a)


def kg_argsort(a, backend, descending=False):
    """
    Return the indices of the sorted array (may be nested) or a string.
    Duplicate elements are disambiguated by their position in the array.

    argsort("foobar") => [4 3 0 1 2 5]
                                ^ ^
                            arbitrary ordering resolved by index position

    argsort("foobar",descending=True) => [5 2 1 0 3 4]
                                            ^ ^
                            arbitrary ordering resolved by index position
    """
    if not is_iterable(a) or len(a) == 0:
        return a

    # Fast path: for simple 1D numeric arrays, use native argsort
    if hasattr(a, 'ndim') and a.ndim == 1:
        dtype_kind = get_dtype_kind(a, backend)
        if dtype_kind in ('i', 'f', 'u'):
            return backend.argsort(a, descending=descending)
    if getattr(a, 'ndim', 0) > 1 and get_dtype_kind(a, backend) in ('i', 'f', 'u') and all(a.shape[1:]):
        # Order numeric rows by their maximum, with NaN last in ascending order.
        arr = backend.to_numpy(a)
        maxima = np.max(arr, axis=tuple(range(1, arr.ndim)))
        indices = np.argsort(maxima, kind='stable')
        return indices[::-1].copy() if descending else indices

    # Strings (a list of them, or characters) compare as Python strings: sort the keys
    # themselves. Ties keep position order; descending is the exact reverse (later first).
    if hasattr(a, 'ndim') and a.ndim == 1 and a.dtype == object:
        items = a.tolist()
        if all(isinstance(x, str) and x for x in items):  # (an empty string takes the general path)
            n = len(items)
            if descending:
                return np.asarray(sorted(range(n - 1, -1, -1), key=items.__getitem__, reverse=True))
            return np.asarray(sorted(range(n), key=items.__getitem__))

    # Slow path: nested arrays or strings need element-by-element comparison
    # NumPy reductions must receive host arrays, not backend tensor methods.
    def _e(x):
        if is_empty(a[x]):
            return (-np.inf, x)
        if is_list(a[x]):
            maximum = np.max(backend.to_numpy(a[x]))
            return (backend.scalar_to_python(maximum), x)
        return (backend.scalar_to_python(a[x]), x)
    return np.asarray(sorted(range(len(a)), key=_e, reverse=descending))
