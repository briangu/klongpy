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

#[inline(always)]
fn accumulate_block(lanes: &mut [Flt; 8], block: [Flt; 8], mut add: impl FnMut(Flt, Flt) -> Flt) {
    for i in 0..8 {
        lanes[i] = add(lanes[i], block[i]);
    }
}

#[inline]
fn sum_blocks(mut blocks: impl Iterator<Item = [Flt; 8]>, tail: impl Iterator<Item = Flt>) -> Flt {
    let sum = if let Some(mut lanes) = blocks.next() {
        for block in blocks {
            accumulate_block(&mut lanes, block, |previous, next| previous + next);
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        ((a + b) + (c + d)) + ((e + f) + (g + h))
    } else {
        // Adding the identity must preserve the sign of an all-negative-zero tail.
        -0.0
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

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn pairwise_split_partitions_interval() {
        let (lo, hi): (usize, usize) = kani::any();
        kani::assume(lo <= hi);
        let len = hi - lo;
        match split(len) {
            None => assert!(len <= 128),
            Some(left) => {
                assert!(len > 128);
                assert_eq!(left % 8, 0);
                assert!(left <= len / 2 && len / 2 - left < 8);
                let mid = lo + left;
                assert!(lo < mid && mid < hi);
            }
        }
    }

    #[kani::proof]
    fn block_step_combines_matching_lane_bits_in_order() {
        let before: [Flt; 8] = kani::any();
        let block: [Flt; 8] = kani::any();
        let returned: [Flt; 8] = kani::any();
        let mut actual = before;
        let mut calls = 0;
        accumulate_block(&mut actual, block, |old, next| {
            assert!(calls < 8);
            assert!(old.to_bits() == before[calls].to_bits());
            assert!(
                next.to_bits() == block[calls].to_bits(),
                "the update reads the incoming value at the same lane"
            );
            let value = returned[calls];
            calls += 1;
            value
        });
        assert_eq!(calls, 8);
        for lane in 0..8 {
            assert!(actual[lane].to_bits() == returned[lane].to_bits());
        }
    }

    #[kani::proof]
    fn eight_lane_chunks_partition_any_length() {
        let length: usize = kani::any();
        // Zero-sized elements represent the full range without allocating.
        let items = alloc::vec![(); length];
        let (blocks, tail) = items.as_chunks::<8>();
        assert_eq!(blocks.len(), length / 8);
        assert_eq!(tail.len(), length % 8);
        let mut remaining = blocks.iter();
        let before = remaining.len();
        if remaining.next().is_some() {
            assert!(before > 0 && remaining.len() == before - 1);
        } else {
            assert_eq!(before, 0);
        }
    }

    #[kani::proof]
    fn full_lane_update_and_tail_follow_the_leaf_tree() {
        // Include cancellation at the precision boundary and both signs of zero.
        let large = (1u64 << Flt::MANTISSA_DIGITS) as Flt;
        let a: [Flt; 8] = core::array::from_fn(|_| if kani::any() { large } else { 1.0 });
        let b: [Flt; 8] = core::array::from_fn(|_| if kani::any() { -large } else { 1.0 });
        let last = if kani::any() { 0.0 } else { -0.0 };
        let actual = sum_blocks([a, b].into_iter(), core::iter::once(last));

        // Independent expression for the two-block tree, including its association.
        let low = ((a[0] + b[0]) + (a[1] + b[1])) + ((a[2] + b[2]) + (a[3] + b[3]));
        let high = ((a[4] + b[4]) + (a[5] + b[5])) + ((a[6] + b[6]) + (a[7] + b[7]));
        let expected = (low + high) + last;
        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    #[cfg(feature = "speed")]
    #[kani::proof]
    fn dot_matches_materialized_first_block() {
        // Nine products exercise the separate first product and a full eight-lane leaf.
        const N: usize = 9;
        fn operand() -> Flt {
            let large = (1u64 << Flt::MANTISSA_DIGITS) as Flt;
            match kani::any::<u8>() % 6 {
                0 => 0.0,
                1 => -0.0,
                2 => 1.0,
                3 => -1.0,
                4 => large,
                _ => -large,
            }
        }
        let xs: [Flt; N] = core::array::from_fn(|_| operand());
        let ys: [Flt; N] = core::array::from_fn(|_| operand());
        let products: [Flt; N] = core::array::from_fn(|i| xs[i] * ys[i]);
        assert_eq!(dot(&xs, &ys).to_bits(), float_sum(&products).to_bits());
    }
}
