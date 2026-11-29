//! Packed floating reductions. Eight lanes and the 128-element leaves determine
//! the rounding order of Klong's sum. Dot feeds rounded products into that tree.
use crate::Flt;

/// Left subtree length of a pairwise reduction, or None for a leaf.
pub fn split(n: usize) -> Option<usize> {
    (n > 128).then(|| (n / 2) & !7)
}

fn pairwise(lo: usize, hi: usize, leaf: &impl Fn(usize, usize) -> Flt) -> Flt {
    if let Some(left) = split(hi - lo) {
        let mid = lo + left;
        pairwise(lo, mid, leaf) + pairwise(mid, hi, leaf)
    } else {
        leaf(lo, hi)
    }
}

#[inline]
fn sum_blocks(mut blocks: impl Iterator<Item = [Flt; 8]>, tail: impl Iterator<Item = Flt>) -> Flt {
    let sum = if let Some(mut lanes) = blocks.next() {
        for block in blocks {
            for i in 0..8 {
                lanes[i] += block[i];
            }
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        ((a + b) + (c + d)) + ((e + f) + (g + h))
    } else {
        0.0
    };
    tail.fold(sum, |s, x| s + x)
}

/// Over a singleton returns that element, including a negative zero.
pub(crate) fn float_sum(row: &[Flt]) -> Flt {
    if row.len() == 1 {
        return row[0];
    }
    row[0]
        + pairwise(1, row.len(), &|lo, hi| {
            let (blocks, tail) = row[lo..hi].as_chunks::<8>();
            sum_blocks(blocks.iter().copied(), tail.iter().copied())
        })
}

#[cfg(feature = "speed")]
/// Sum rounded products of equally long slices using the pairwise tree.
pub fn product_sum(a: &[Flt], b: &[Flt]) -> Flt {
    debug_assert_eq!(a.len(), b.len());
    pairwise(0, a.len(), &|lo, hi| {
        let (xs, xt) = a[lo..hi].as_chunks::<8>();
        let (ys, yt) = b[lo..hi].as_chunks::<8>();
        let products = xs
            .iter()
            .zip(ys)
            .map(|(x, y)| core::array::from_fn(|i| x[i] * y[i]));
        sum_blocks(products, xt.iter().zip(yt).map(|(x, y)| x * y))
    })
}

#[cfg(feature = "speed")]
/// Klong dot on equally long, nonempty float vectors, including singleton signed zero.
pub fn dot(a: &[Flt], b: &[Flt]) -> Flt {
    let first = a[0] * b[0];
    if a.len() == 1 {
        return first;
    }
    first + product_sum(&a[1..], &b[1..])
}
