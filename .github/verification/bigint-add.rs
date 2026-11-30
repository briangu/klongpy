macro_rules! portable_add {
    ($module:ident, $digit:ty, $wide:ty) => {
        mod $module {
            type BigDigit = $digit;
            include!(env!("NUM_BIGINT_PORTABLE_ADD_SOURCE"));

            use core::cmp::Ordering;
            include!(env!("NUM_BIGINT_MAGNITUDE_ORDER_SOURCE"));

            include!(env!("NUM_BIGINT_NORMALIZE_SOURCE"));

            #[cfg(not(kani))]
            use std::ops::{Add, AddAssign};
            #[cfg(not(kani))]
            include!(env!("NUM_BIGINT_OWNED_ADD_SOURCE"));

            #[cfg(not(kani))]
            pub fn check_owned_wrapper() {
                let from = |words: &[BigDigit]| BigUint { data: BigDigits::from_slice(words) };
                let sum = from(&[]) + from(&[]);
                assert!(sum.data.is_normal());
                assert_eq!(&*sum.data, &[]);
                let sum = from(&[]) + from(&[12]);
                assert!(sum.data.is_normal());
                assert_eq!(&*sum.data, &[12]);

                for len in [1, 2, 64, 257] {
                    let sum = from(&vec![BigDigit::MAX; len]) + from(&[1]);
                    let mut expected = vec![0; len];
                    expected.push(1);
                    assert_eq!(&*sum.data, expected, "final carry limb after {len} saturated limbs");
                    assert!(sum.data.is_normal());
                }

                // Force the shorter operand to supply the backing buffer in
                // either argument order. The longer operand supplies high limbs.
                for shorter_left in [false, true] {
                    let mut reserved = Vec::with_capacity(32);
                    reserved.push(BigDigit::MAX);
                    let pointer = reserved.as_ptr();
                    let shorter = BigUint { data: BigDigits::Heap(reserved) };
                    let longer = from(&[1, BigDigit::MAX, 7]);
                    assert!(shorter.capacity() > longer.capacity());
                    let sum = if shorter_left { shorter + longer } else { longer + shorter };
                    assert_eq!(sum.data.as_ptr(), pointer, "larger capacity was not reused");
                    assert_eq!(&*sum.data, &[0, 0, 8]);
                    assert!(sum.data.is_normal());
                }

                let left = from(&[3, 9]);
                let right = from(&[5, 2]);
                assert_eq!(left.capacity(), right.capacity());
                let pointer = left.data.as_ptr();
                let sum = left + right;
                assert_eq!(sum.data.as_ptr(), pointer, "equal capacities reuse the left buffer");
                assert_eq!(&*sum.data, &[8, 11]);
                assert!(sum.data.is_normal());
            }

            fn assert_normalized(mut stored: BigDigits, expected: &[BigDigit]) {
                stored.normalize();
                assert!(stored.is_normal());
                let actual = match &stored {
                    BigDigits::Inline(word) => word.as_slice(),
                    BigDigits::Heap(words) => words.as_slice(),
                };
                assert_eq!(actual.len(), expected.len());
                for (index, &digit) in expected.iter().enumerate() {
                    assert_eq!(actual[index], digit);
                }
            }

            #[cfg(kani)]
            #[kani::proof]
            #[kani::unwind(5)]
            fn normalization_preserves_retained_digits() {
                let words: [BigDigit; 3] = kani::any();
                let inline = words[0];
                let keep_inline = usize::from(inline != 0);
                assert_normalized(BigDigits::Inline(Some(inline)), &words[..keep_inline]);
                let used = if words[2] != 0 { 3 } else if words[1] != 0 { 2 } else { keep_inline };
                assert_normalized(BigDigits::Heap(Vec::from(words)), &words[..used]);
            }

            #[cfg(kani)]
            #[kani::proof]
            #[kani::unwind(4)]
            fn two_limb_order_matches_integer() {
                let a: [BigDigit; 2] = kani::any();
                let b: [BigDigit; 2] = kani::any();
                let length = |v: &[BigDigit; 2]| {
                    if v[1] != 0 { 2 } else { usize::from(v[0] != 0) }
                };
                let integer = |v: &[BigDigit; 2]| {
                    <$wide>::from(v[0]) | (<$wide>::from(v[1]) << BigDigit::BITS)
                };
                assert_eq!(cmp_slice(&a[..length(&a)], &b[..length(&b)]), integer(&a).cmp(&integer(&b)));
            }

            #[cfg(not(kani))]
            pub fn check_order() {
                assert_normalized(BigDigits::Inline(None), &[]);
                let mut spare = Vec::with_capacity(16);
                spare.extend_from_slice(&[43, 0, 7, 0, 0]);
                assert_normalized(BigDigits::Heap(spare), &[43, 0, 7]);
                assert_normalized(BigDigits::Heap(vec![29, 0, 0, 0, 0]), &[29]);
                assert_eq!(cmp_slice(&[], &[1]), Ordering::Less);
                assert_eq!(cmp_slice(&[BigDigit::MAX], &[0, 1]), Ordering::Less);
                assert_eq!(cmp_slice(&[0, 2], &[1, 1]), Ordering::Greater);
                assert_eq!(cmp_slice(&[1, 7], &[1, 7]), Ordering::Equal);
            }


            #[cfg(kani)]
            #[kani::proof]
            fn limb_matches_widened_sum() {
                let (left, right, carry): (BigDigit, BigDigit, bool) = kani::any();
                let mut out = kani::any();
                let next = adc(u8::from(carry), left, right, &mut out);
                let wide = <$wide>::from(left) + <$wide>::from(right) + <$wide>::from(carry);
                assert_eq!(out, wide as BigDigit);
                assert_eq!(<$wide>::from(next), wide >> BigDigit::BITS);
            }

            #[cfg(not(kani))]
            pub fn check_chains() {
                let mut empty = [];
                assert_eq!(__add2(&mut empty, &[]), 0);
                for size in [1, 2, 3, 64, 257] {
                    let mut left = vec![BigDigit::MAX; size];
                    assert_eq!(__add2(&mut left, &[1]), 1, "full carry at size {size}");
                    assert_eq!(left, vec![0; size]);

                    let mut left = vec![BigDigit::MAX; size];
                    left.extend([19, 23, BigDigit::MAX]);
                    assert_eq!(__add2(&mut left, &[1]), 0);
                    let mut expected = vec![0; size];
                    expected.extend([20, 23, BigDigit::MAX]);
                    assert_eq!(left, expected, "carry stops at size {size}");
                }

                let mut left = [BigDigit::MAX, BigDigit::MAX, 7];
                assert_eq!(__add2(&mut left, &[1, 0, 5]), 0);
                assert_eq!(left, [0, 0, 13]);
                assert_eq!(__add2(&mut left, &[]), 0);
                assert_eq!(left, [0, 0, 13]);
            }
        }
    };
}

portable_add!(limb32, u32, u64);
portable_add!(limb64, u64, u128);

mod signed {
    use self::Sign::{Minus, NoSign, Plus};
    use std::cmp::Ordering::{Equal, Greater, Less};
    use std::ops::{Add, Sub};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Sign {
        Minus,
        NoSign,
        Plus,
    }

    // Magnitude arithmetic, comparison, and resetting a zero magnitude are
    // supplied by this harness. Eight-bit inputs fit the wider magnitude.
    #[derive(Debug, Eq, Ord, PartialEq, PartialOrd)]
    struct BigUint(u32);

    impl BigUint {
        const ZERO: Self = Self(0);

        fn is_zero(&self) -> bool {
            self.0 == 0
        }

        fn assign_from_slice(&mut self, limbs: &[u32]) {
            assert!(limbs.is_empty());
            *self = Self::ZERO;
        }
    }

    impl Add for BigUint {
        type Output = Self;
        fn add(self, other: Self) -> Self {
            Self(self.0 + other.0)
        }
    }

    impl Sub for BigUint {
        type Output = Self;
        fn sub(self, other: Self) -> Self {
            Self(self.0 - other.0)
        }
    }

    struct BigInt {
        sign: Sign,
        data: BigUint,
    }

    include!(env!("NUM_BIGINT_SIGNED_ADD_SOURCE"));

    fn input(magnitude: u8, negative: bool) -> BigInt {
        let sign = if magnitude == 0 {
            NoSign
        } else if negative {
            Minus
        } else {
            Plus
        };
        BigInt { sign, data: BigUint(u32::from(magnitude)) }
    }

    fn check(left: u8, left_negative: bool, right: u8, right_negative: bool) {
        let lhs = i32::from(left) * if left_negative { -1 } else { 1 };
        let rhs = i32::from(right) * if right_negative { -1 } else { 1 };
        let sum = lhs + rhs;
        let sign = match sum.cmp(&0) {
            Less => Minus,
            Equal => NoSign,
            Greater => Plus,
        };
        let actual = input(left, left_negative) + input(right, right_negative);
        assert_eq!(actual.sign, sign, "wrong signed result sign");
        assert_eq!(actual.data.0, sum.unsigned_abs(), "wrong signed result magnitude");
    }

    #[cfg(kani)]
    #[kani::proof]
    fn owned_add_matches_signed_oracle() {
        let (left, left_negative, right, right_negative) = kani::any();
        check(left, left_negative, right, right_negative);
    }

    #[cfg(not(kani))]
    pub fn check_cases() {
        for left in [0, 1, 19, 127, 128, 254, 255] {
            for right in [0, 1, 19, 127, 128, 254, 255] {
                for left_negative in [false, true] {
                    for right_negative in [false, true] {
                        check(left, left_negative, right, right_negative);
                    }
                }
            }
        }
        println!("num-bigint owned signed addition: 196 sign/magnitude cases");
    }
}

#[cfg(not(kani))]
fn main() {
    limb32::check_order();
    limb64::check_order();
    limb32::check_chains();
    limb64::check_chains();
    println!("num-bigint portable addition: 26 carry-chain cases at 32 and 64 bits");
    limb32::check_owned_wrapper();
    limb64::check_owned_wrapper();
    println!("num-bigint owned magnitude wrapper: 18 carry and buffer cases across both limb widths");
    signed::check_cases();
}
