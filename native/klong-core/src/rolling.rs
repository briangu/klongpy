//! Rolling window aggregations (`.mavg`, `.msum`, `.mstd`) using O(N) block prefix/suffix (SWAG)
//! with Neumaier summation and Chan's parallel Welford state.
use alloc::rc::Rc;
use alloc::vec::Vec;

use crate::error::Result;
use crate::value::{try_vec, Arr, MAX_RANK};
use crate::{Error, Flt, Int, Value};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RollingOp {
    Sum,
    Avg,
    Std,
}

#[inline(always)]
fn fabs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline(always)]
fn sqrt_f64(x: f64) -> f64 {
    libm::sqrt(x)
}

#[derive(Clone, Copy)]
struct SumState {
    count: usize,
    sum: f64,
    comp: f64,
}

impl SumState {
    #[inline(always)]
    fn empty() -> Self {
        Self { count: 0, sum: 0.0, comp: 0.0 }
    }

    #[inline(always)]
    fn push(self, x: f64) -> Self {
        if self.count == 0 {
            return Self { count: 1, sum: x, comp: 0.0 };
        }
        if !self.sum.is_finite() || !x.is_finite() {
            return Self { count: self.count + 1, sum: self.sum + x, comp: 0.0 };
        }
        let t = self.sum + x;
        if !t.is_finite() {
            return Self { count: self.count + 1, sum: t, comp: 0.0 };
        }
        let c = if fabs_f64(self.sum) >= fabs_f64(x) {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        Self {
            count: self.count + 1,
            sum: t,
            comp: self.comp + c,
        }
    }

    #[inline(always)]
    fn combine(a: Self, b: Self) -> Self {
        if a.count == 0 {
            return b;
        }
        if b.count == 0 {
            return a;
        }
        if !a.sum.is_finite() || !b.sum.is_finite() {
            return Self {
                count: a.count + b.count,
                sum: a.sum + b.sum,
                comp: 0.0,
            };
        }
        let t = a.sum + b.sum;
        if !t.is_finite() {
            return Self {
                count: a.count + b.count,
                sum: t,
                comp: 0.0,
            };
        }
        let c = if fabs_f64(a.sum) >= fabs_f64(b.sum) {
            (a.sum - t) + b.sum
        } else {
            (b.sum - t) + a.sum
        };
        Self {
            count: a.count + b.count,
            sum: t,
            comp: a.comp + b.comp + c,
        }
    }

    #[inline(always)]
    fn total(self) -> f64 {
        if !self.sum.is_finite() || self.comp == 0.0 {
            self.sum
        } else {
            self.sum + self.comp
        }
    }
}

#[derive(Clone, Copy)]
struct IntSumState {
    count: usize,
    sum: i128,
}

impl IntSumState {
    #[inline(always)]
    fn empty() -> Self {
        Self { count: 0, sum: 0 }
    }

    #[inline(always)]
    fn push(self, x: i128) -> Self {
        Self {
            count: self.count + 1,
            sum: self.sum.wrapping_add(x),
        }
    }

    #[inline(always)]
    fn combine(a: Self, b: Self) -> Self {
        Self {
            count: a.count + b.count,
            sum: a.sum.wrapping_add(b.sum),
        }
    }
}

#[derive(Clone, Copy)]
struct WelfordState {
    count: usize,
    mean: f64,
    m2: f64,
    non_finite: bool,
}

impl WelfordState {
    #[inline(always)]
    fn empty() -> Self {
        Self { count: 0, mean: 0.0, m2: 0.0, non_finite: false }
    }

    #[inline(always)]
    fn push(self, x: f64) -> Self {
        if !x.is_finite() || self.non_finite {
            return Self {
                count: self.count + 1,
                mean: 0.0,
                m2: 0.0,
                non_finite: true,
            };
        }
        let count = self.count + 1;
        let delta = x - self.mean;
        let mean = self.mean + delta / (count as f64);
        let delta2 = x - mean;
        let m2 = self.m2 + delta * delta2;
        if !delta.is_finite() || !mean.is_finite() || !m2.is_finite() {
            return Self {
                count,
                mean: 0.0,
                m2: 0.0,
                non_finite: true,
            };
        }
        Self { count, mean, m2, non_finite: false }
    }

    #[inline(always)]
    fn combine(a: Self, b: Self) -> Self {
        if a.count == 0 {
            return b;
        }
        if b.count == 0 {
            return a;
        }
        if a.non_finite || b.non_finite {
            return Self {
                count: a.count + b.count,
                mean: 0.0,
                m2: 0.0,
                non_finite: true,
            };
        }
        let count = a.count + b.count;
        let na = a.count as f64;
        let nb = b.count as f64;
        let n = count as f64;
        let delta = b.mean - a.mean;
        let mean = a.mean + delta * (nb / n);
        let m2 = a.m2 + b.m2 + delta * delta * (na * nb / n);
        if !delta.is_finite() || !mean.is_finite() || !m2.is_finite() {
            return Self {
                count,
                mean: 0.0,
                m2: 0.0,
                non_finite: true,
            };
        }
        Self { count, mean, m2, non_finite: false }
    }

    #[inline(always)]
    fn std_pop(self) -> f64 {
        if self.non_finite {
            return f64::NAN;
        }
        if self.count <= 1 {
            return 0.0;
        }
        let var = self.m2 / (self.count as f64);
        if !var.is_finite() {
            return f64::NAN;
        }
        sqrt_f64(var.max(0.0))
    }
}

#[inline(always)]
fn i128_to_value(n: i128) -> core::result::Result<Value, ()> {
    match Int::try_from(n) {
        Ok(v) => Ok(Value::Int(v)),
        Err(_) => {
            #[cfg(feature = "bigint")]
            {
                Ok(crate::big::from_i128(n))
            }
            #[cfg(not(feature = "bigint"))]
            {
                Err(())
            }
        }
    }
}

#[cfg(feature = "bigint")]
fn build_shaped_big_ints(sums: &[i128], dims: &[u32]) -> Result<Value> {
    if dims.len() <= 1 {
        let mut items = try_vec(sums.len())?;
        for &s in sums {
            items.push(crate::big::from_i128(s));
        }
        return Value::from_items(items);
    }
    let rows = dims[0] as usize;
    let sub_dims = &dims[1..];
    let stride: usize = sub_dims.iter().map(|&d| d as usize).product();
    let mut items = try_vec(rows)?;
    for r in 0..rows {
        let start = r * stride;
        items.push(build_shaped_big_ints(&sums[start..start + stride], sub_dims)?);
    }
    Value::from_items(items)
}

fn arr_dims<T: Copy>(a: &Arr<T>) -> ([u32; MAX_RANK], usize) {
    let mut dims = [0u32; MAX_RANK];
    let rank = a.rank();
    if rank > 1 {
        dims[0] = a.len() as u32;
        dims[1..rank].copy_from_slice(a.row_dims());
    }
    (dims, rank)
}

fn finish_arr<T: Copy>(data: Vec<T>, a_rank: usize, dims: &[u32]) -> Arr<T> {
    if a_rank <= 1 {
        Arr::vec(data)
    } else {
        Arr::shaped(data, &dims[..a_rank])
    }
}

/// Run SWAG block prefix/suffix over `rows` elements accessed via `get(row)` and written via `put(row, state)`.
fn swag_1d<S: Copy>(
    rows: usize,
    n: usize,
    suffix: &mut [S],
    empty: S,
    push: impl Fn(S, usize) -> S,
    combine: impl Fn(S, S) -> S,
    mut put: impl FnMut(usize, S),
) {
    let mut b = 0usize;
    while b < rows {
        let end = (b + n).min(rows);
        let len = end - b;
        let mut prefix = empty;
        if b == 0 {
            for k in 0..len {
                prefix = push(prefix, b + k);
                put(b + k, prefix);
            }
        } else {
            for k in 0..len {
                prefix = push(prefix, b + k);
                let state = if k + 1 < n {
                    combine(suffix[k + 1], prefix)
                } else {
                    prefix
                };
                put(b + k, state);
            }
        }
        if end < rows {
            let mut s = empty;
            for k in (0..len).rev() {
                s = push(s, b + k);
                suffix[k] = s;
            }
        }
        b = end;
    }
}

fn rolling_ints(op: RollingOp, n: usize, a: &Arr<Int>, orig: &Value) -> Result<Value> {
    let rows = a.len();
    let stride = if a.rank() <= 1 { 1 } else { a.row_size() };
    let total = a.data.len();
    let (dims, rank) = arr_dims(a);

    match op {
        RollingOp::Sum => {
            if n == 1 {
                return Ok(orig.clone());
            }
            let mut out = try_vec(total)?;
            out.resize(total, 0);
            let mut overflow = false;
            if n >= rows {
                for col in 0..stride {
                    let mut sum: i128 = 0;
                    for r in 0..rows {
                        let idx = r * stride + col;
                        sum = sum.wrapping_add(i128::from(a.data[idx]));
                        match Int::try_from(sum) {
                            Ok(v) => out[idx] = v,
                            Err(_) => overflow = true,
                        }
                    }
                }
            } else {
                let mut suffix = try_vec(n)?;
                suffix.resize(n, 0i128);
                for col in 0..stride {
                    swag_1d(
                        rows,
                        n,
                        &mut suffix,
                        0i128,
                        |s, r| s.wrapping_add(i128::from(a.data[r * stride + col])),
                        |a, b| a.wrapping_add(b),
                        |r, s| {
                            let idx = r * stride + col;
                            match Int::try_from(s) {
                                Ok(v) => out[idx] = v,
                                Err(_) => overflow = true,
                            }
                        },
                    );
                }
            }
            if !overflow {
                return Ok(Value::Ints(Rc::new(finish_arr(out, rank, &dims))));
            }
            #[cfg(not(feature = "bigint"))]
            {
                Err(Error::range(".msum: integer sum exceeds machine integer width"))
            }
            #[cfg(feature = "bigint")]
            {
                drop(out);
                let mut wide_out = try_vec(total)?;
                wide_out.resize(total, 0i128);
                if n >= rows {
                    for col in 0..stride {
                        let mut sum: i128 = 0;
                        for r in 0..rows {
                            let idx = r * stride + col;
                            sum = sum.wrapping_add(i128::from(a.data[idx]));
                            wide_out[idx] = sum;
                        }
                    }
                } else {
                    let mut suffix = try_vec(n)?;
                    suffix.resize(n, 0i128);
                    for col in 0..stride {
                        swag_1d(
                            rows,
                            n,
                            &mut suffix,
                            0i128,
                            |s, r| s.wrapping_add(i128::from(a.data[r * stride + col])),
                            |a, b| a.wrapping_add(b),
                            |r, s| {
                                wide_out[r * stride + col] = s;
                            },
                        );
                    }
                }
                build_shaped_big_ints(&wide_out, &dims[..rank])
            }
        }
        RollingOp::Avg => {
            let mut out = try_vec(total)?;
            out.resize(total, 0.0 as Flt);
            if n == 1 {
                for (dst, &src) in out.iter_mut().zip(&a.data) {
                    *dst = src as Flt;
                }
            } else if n >= rows {
                for col in 0..stride {
                    let mut sum: i128 = 0;
                    for r in 0..rows {
                        let idx = r * stride + col;
                        sum = sum.wrapping_add(i128::from(a.data[idx]));
                        out[idx] = (sum as f64 / ((r + 1) as f64)) as Flt;
                    }
                }
            } else {
                let mut suffix = try_vec(n)?;
                suffix.resize(n, IntSumState::empty());
                for col in 0..stride {
                    swag_1d(
                        rows,
                        n,
                        &mut suffix,
                        IntSumState::empty(),
                        |s, r| s.push(i128::from(a.data[r * stride + col])),
                        IntSumState::combine,
                        |r, s| {
                            out[r * stride + col] = (s.sum as f64 / (s.count as f64)) as Flt;
                        },
                    );
                }
            }
            Ok(Value::Flts(Rc::new(finish_arr(out, rank, &dims))))
        }
        RollingOp::Std => {
            let mut out = try_vec(total)?;
            out.resize(total, 0.0 as Flt);
            if n == 1 {
                // Already initialized to 0.0 for all finite integers.
            } else if n >= rows {
                for col in 0..stride {
                    let mut state = WelfordState::empty();
                    for r in 0..rows {
                        let idx = r * stride + col;
                        state = state.push(a.data[idx] as f64);
                        out[idx] = state.std_pop() as Flt;
                    }
                }
            } else {
                let mut suffix = try_vec(n)?;
                suffix.resize(n, WelfordState::empty());
                for col in 0..stride {
                    swag_1d(
                        rows,
                        n,
                        &mut suffix,
                        WelfordState::empty(),
                        |s, r| s.push(a.data[r * stride + col] as f64),
                        WelfordState::combine,
                        |r, s| {
                            out[r * stride + col] = s.std_pop() as Flt;
                        },
                    );
                }
            }
            Ok(Value::Flts(Rc::new(finish_arr(out, rank, &dims))))
        }
    }
}

fn rolling_flts(op: RollingOp, n: usize, a: &Arr<Flt>, orig: &Value) -> Result<Value> {
    let rows = a.len();
    let stride = if a.rank() <= 1 { 1 } else { a.row_size() };
    let total = a.data.len();
    let (dims, rank) = arr_dims(a);

    match op {
        RollingOp::Sum | RollingOp::Avg => {
            if n == 1 {
                return Ok(orig.clone());
            }
            let is_avg = op == RollingOp::Avg;
            let mut out = try_vec(total)?;
            out.resize(total, 0.0 as Flt);
            if n >= rows {
                for col in 0..stride {
                    let mut state = SumState::empty();
                    for r in 0..rows {
                        let idx = r * stride + col;
                        state = state.push(f64::from(a.data[idx]));
                        let tot = state.total();
                        out[idx] = if is_avg { (tot / (state.count as f64)) as Flt } else { tot as Flt };
                    }
                }
            } else {
                let mut suffix = try_vec(n)?;
                suffix.resize(n, SumState::empty());
                for col in 0..stride {
                    swag_1d(
                        rows,
                        n,
                        &mut suffix,
                        SumState::empty(),
                        |s, r| s.push(f64::from(a.data[r * stride + col])),
                        SumState::combine,
                        |r, s| {
                            let tot = s.total();
                            out[r * stride + col] = if is_avg { (tot / (s.count as f64)) as Flt } else { tot as Flt };
                        },
                    );
                }
            }
            Ok(Value::Flts(Rc::new(finish_arr(out, rank, &dims))))
        }
        RollingOp::Std => {
            let mut out = try_vec(total)?;
            out.resize(total, 0.0 as Flt);
            if n == 1 {
                for (dst, &src) in out.iter_mut().zip(&a.data) {
                    *dst = if src.is_finite() { 0.0 } else { Flt::NAN };
                }
            } else if n >= rows {
                for col in 0..stride {
                    let mut state = WelfordState::empty();
                    for r in 0..rows {
                        let idx = r * stride + col;
                        state = state.push(f64::from(a.data[idx]));
                        out[idx] = state.std_pop() as Flt;
                    }
                }
            } else {
                let mut suffix = try_vec(n)?;
                suffix.resize(n, WelfordState::empty());
                for col in 0..stride {
                    swag_1d(
                        rows,
                        n,
                        &mut suffix,
                        WelfordState::empty(),
                        |s, r| s.push(f64::from(a.data[r * stride + col])),
                        WelfordState::combine,
                        |r, s| {
                            out[r * stride + col] = s.std_pop() as Flt;
                        },
                    );
                }
            }
            Ok(Value::Flts(Rc::new(finish_arr(out, rank, &dims))))
        }
    }
}

fn rolling_list(op_name: &str, op: RollingOp, n: usize, items: &[Value]) -> Result<Value> {
    let rows = items.len();
    let mut all_ints = true;
    for v in items {
        match v {
            Value::Int(_) | Value::Undefined => {}
            Value::Flt(_) => all_ints = false,
            _ => {
                return Err(Error::typ(crate::msg!(
                    "{}: list elements must be numbers or :undefined",
                    op_name
                )));
            }
        }
    }

    let mut out = try_vec(rows)?;
    out.resize(rows, Value::Undefined);

    match op {
        RollingOp::Sum if all_ints => {
            if n == 1 {
                for (dst, src) in out.iter_mut().zip(items) {
                    *dst = src.clone();
                }
            } else if n >= rows {
                let mut state = IntSumState::empty();
                for (r, v) in items.iter().enumerate() {
                    if let Value::Int(i) = v {
                        state = state.push(i128::from(*i));
                    }
                    if state.count > 0 {
                        out[r] = i128_to_value(state.sum)
                            .map_err(|()| Error::range(".msum: integer sum exceeds machine integer width"))?;
                    }
                }
            } else {
                let mut suffix = try_vec(n)?;
                suffix.resize(n, IntSumState::empty());
                let mut overflow = false;
                swag_1d(
                    rows,
                    n,
                    &mut suffix,
                    IntSumState::empty(),
                    |s, r| match &items[r] {
                        Value::Int(i) => s.push(i128::from(*i)),
                        _ => s,
                    },
                    IntSumState::combine,
                    |r, s| {
                        if s.count > 0 {
                            match i128_to_value(s.sum) {
                                Ok(v) => out[r] = v,
                                Err(()) => overflow = true,
                            }
                        }
                    },
                );
                if overflow {
                    return Err(Error::range(".msum: integer sum exceeds machine integer width"));
                }
            }
        }
        RollingOp::Sum | RollingOp::Avg => {
            let is_avg = op == RollingOp::Avg;
            if n == 1 {
                for (dst, src) in out.iter_mut().zip(items) {
                    *dst = match src {
                        Value::Int(i) => Value::Flt(*i as Flt),
                        Value::Flt(f) => Value::Flt(*f),
                        _ => Value::Undefined,
                    };
                }
            } else if n >= rows {
                let mut state = SumState::empty();
                for (r, v) in items.iter().enumerate() {
                    match v {
                        Value::Int(i) => state = state.push(*i as f64),
                        Value::Flt(f) => state = state.push(f64::from(*f)),
                        _ => {}
                    }
                    if state.count > 0 {
                        let tot = state.total();
                        let val = if is_avg { tot / (state.count as f64) } else { tot };
                        out[r] = Value::Flt(val as Flt);
                    }
                }
            } else {
                let mut suffix = try_vec(n)?;
                suffix.resize(n, SumState::empty());
                swag_1d(
                    rows,
                    n,
                    &mut suffix,
                    SumState::empty(),
                    |s, r| match &items[r] {
                        Value::Int(i) => s.push(*i as f64),
                        Value::Flt(f) => s.push(f64::from(*f)),
                        _ => s,
                    },
                    SumState::combine,
                    |r, s| {
                        if s.count > 0 {
                            let tot = s.total();
                            let val = if is_avg { tot / (s.count as f64) } else { tot };
                            out[r] = Value::Flt(val as Flt);
                        }
                    },
                );
            }
        }
        RollingOp::Std => {
            if n == 1 {
                for (dst, src) in out.iter_mut().zip(items) {
                    *dst = match src {
                        Value::Int(_) => Value::Flt(0.0),
                        Value::Flt(f) => Value::Flt(if f.is_finite() { 0.0 } else { Flt::NAN }),
                        _ => Value::Undefined,
                    };
                }
            } else if n >= rows {
                let mut state = WelfordState::empty();
                for (r, v) in items.iter().enumerate() {
                    match v {
                        Value::Int(i) => state = state.push(*i as f64),
                        Value::Flt(f) => state = state.push(f64::from(*f)),
                        _ => {}
                    }
                    if state.count > 0 {
                        out[r] = Value::Flt(state.std_pop() as Flt);
                    }
                }
            } else {
                let mut suffix = try_vec(n)?;
                suffix.resize(n, WelfordState::empty());
                swag_1d(
                    rows,
                    n,
                    &mut suffix,
                    WelfordState::empty(),
                    |s, r| match &items[r] {
                        Value::Int(i) => s.push(*i as f64),
                        Value::Flt(f) => s.push(f64::from(*f)),
                        _ => s,
                    },
                    WelfordState::combine,
                    |r, s| {
                        if s.count > 0 {
                            out[r] = Value::Flt(s.std_pop() as Flt);
                        }
                    },
                );
            }
        }
    }

    Value::from_items(out)
}

pub fn eval_rolling(op_name: &str, op: RollingOp, win: &Value, input: &Value) -> Result<Value> {
    let win = win.unhost(op_name)?;
    let n = match win {
        Value::Int(k) if k >= 1 => usize::try_from(k).unwrap_or(usize::MAX),
        Value::Int(_) => return Err(Error::range(crate::msg!("{}: window size must be positive", op_name))),
        _ => return Err(Error::typ(crate::msg!("{}: window size must be an integer", op_name))),
    };
    let x = input.unhost(op_name)?;
    if !x.is_list() {
        return Err(Error::typ(crate::msg!("{}: input must be a list or array", op_name)));
    }
    if x.is_empty() {
        return Ok(Value::empty());
    }
    match &x {
        Value::Ints(a) => rolling_ints(op, n, a, &x),
        Value::Flts(a) => rolling_flts(op, n, a, &x),
        Value::List(l) => rolling_list(op_name, op, n, l),
        _ => Err(Error::typ(crate::msg!("{}: input must be a list or array", op_name))),
    }
}
