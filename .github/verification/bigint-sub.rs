macro_rules! portable_sub {
    ($module:ident, $digit:ty, $wide:ty) => {
        mod $module {
            type BigDigit = $digit;
            #[cfg(not(kani))]
            use self::owned::{BigUint, NormalizeDigits};
            #[cfg(not(kani))]
            use std::ops::{Sub, SubAssign};
            include!(env!("NUM_BIGINT_PORTABLE_SUB_SOURCE"));

            #[cfg(not(kani))]
            mod owned {
                use super::BigDigit;

                // Model BigDigits as a Vec. The included implementations supply
                // the owned, borrowed and assignment subtraction route unchanged.
                pub(super) struct BigUint {
                    pub(super) data: Vec<BigDigit>,
                }

                pub(super) trait NormalizeDigits {
                    fn normalize(&mut self);
                }

                impl NormalizeDigits for Vec<BigDigit> {
                    fn normalize(&mut self) {
                        while self.last() == Some(&0) {
                            self.pop();
                        }
                    }
                }

                pub(super) fn check_owned() {
                    let left = BigUint { data: vec![0, 1] };
                    let left_buffer = left.data.as_ptr();
                    let mut right = BigUint {
                        data: Vec::with_capacity(64),
                    };
                    right.data.push(BigDigit::MAX);
                    let output = left - right;
                    assert_eq!(
                        output.data,
                        [1],
                        "owned subtraction leaves a redundant high zero"
                    );
                    assert_eq!(
                        output.data.as_ptr(),
                        left_buffer,
                        "owned subtraction changed the in-place destination"
                    );
                    let zero = BigUint { data: vec![4] } - BigUint { data: vec![4] };
                    assert!(
                        zero.data.is_empty(),
                        "owned subtraction leaves a nonempty zero"
                    );
                }
            }

            #[cfg(kani)]
            #[kani::proof]
            fn limb_matches_widened_difference() {
                let (left, right, borrow): (BigDigit, BigDigit, bool) = kani::any();
                let mut out = kani::any();
                let next = sbb(u8::from(borrow), left, right, &mut out);
                let unsigned_left = <$wide>::from(left);
                let needed = <$wide>::from(right) + <$wide>::from(borrow);
                let radix = <$wide>::from(BigDigit::MAX) + 1;
                let (expected, borrowed) = if unsigned_left < needed {
                    (unsigned_left + radix - needed, 1)
                } else {
                    (unsigned_left - needed, 0)
                };
                assert_eq!(<$wide>::from(out), expected);
                assert_eq!(next, borrowed);
            }

            #[cfg(not(kani))]
            fn expect_underflow(left: &mut [BigDigit], right: &[BigDigit]) {
                let result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sub2(left, right)));
                let Err(failure) = result else {
                    panic!("expected underflow")
                };
                let message = failure
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| failure.downcast_ref::<String>().map(String::as_str));
                assert_eq!(
                    message,
                    Some("Cannot subtract b from a because b is larger than a.")
                );
            }

            #[cfg(not(kani))]
            pub fn check_chains() {
                let mut empty = [];
                sub2(&mut empty, &[]);
                sub2(&mut empty, &[0, 0]);
                expect_underflow(&mut empty, &[0, 1]);

                for size in [1, 2, 3, 64, 257] {
                    let mut left = vec![0; size];
                    left.extend([19, 23, BigDigit::MAX]);
                    sub2(&mut left, &[1]);
                    let mut expected = vec![BigDigit::MAX; size];
                    expected.extend([18, 23, BigDigit::MAX]);
                    assert_eq!(left, expected, "borrow stops at size {size}");
                    expect_underflow(&mut vec![0; size], &[1]);
                }

                let mut left = [0, 0, 7];
                sub2(&mut left, &[1, 0, 5]);
                assert_eq!(left, [BigDigit::MAX, BigDigit::MAX, 1]);

                let mut left = [9, 5];
                sub2(&mut left, &[1, 2, 0, 0]);
                assert_eq!(left, [8, 3]);
                expect_underflow(&mut [9, 5], &[1, 2, 0, 1]);
                owned::check_owned();
            }
        }
    };
}

portable_sub!(limb32, u32, u64);
portable_sub!(limb64, u64, u128);

#[cfg(not(kani))]
fn main() {
    limb32::check_chains();
    limb64::check_chains();
    println!("num-bigint portable subtraction: borrow chains and underflow at both limb widths");
}
