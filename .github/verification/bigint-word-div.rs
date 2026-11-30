macro_rules! verify_width {
    ($module:ident, $digit:ty, $wide:ty) => {
        mod $module {
            type BigDigit = $digit;
            type DoubleBigDigit = $wide;

            pub trait Integer: Sized {
                fn div_rem(&self, divisor: &Self) -> (Self, Self);
            }
            impl Integer for BigDigit {
                fn div_rem(&self, divisor: &Self) -> (Self, Self) {
                    (*self / *divisor, *self % *divisor)
                }
            }

            mod big_digit {
                use super::BigDigit;
                pub const HALF_BITS: u8 = BigDigit::BITS as u8 / 2;
                pub const HALF: BigDigit = (1 << HALF_BITS) - 1;
            }

            include!(env!("NUM_BIGINT_DIV_HALF_SOURCE"));

            fn check(rem: BigDigit, digit: BigDigit, divisor: BigDigit) {
                let (quotient, remainder) = div_half(rem, digit, divisor);
                let radix = DoubleBigDigit::from(BigDigit::MAX) + 1;
                let total = DoubleBigDigit::from(rem) * radix + DoubleBigDigit::from(digit);
                assert_eq!(DoubleBigDigit::from(quotient) * DoubleBigDigit::from(divisor)
                    + DoubleBigDigit::from(remainder), total);
                assert!(remainder < divisor);
            }

            #[cfg(kani)]
            #[kani::proof]
            fn production_div_half_contract() {
                let rem: BigDigit = kani::any();
                let digit: BigDigit = kani::any();
                // This is the exact Toom interpolation divisor. Keeping it
                // constant avoids an unbounded symbolic hardware-divider query.
                let divisor: BigDigit = 3;
                kani::assume(rem < divisor);
                check(rem, digit, divisor);
            }

            #[cfg(not(kani))]
            pub fn smoke() {
                for (rem, digit, divisor) in [
                    (0, 0, 1), (0, BigDigit::MAX, 3), (2, BigDigit::MAX, 3),
                    (big_digit::HALF - 1, BigDigit::MAX, big_digit::HALF),
                ] { check(rem, digit, divisor); }
            }
        }
    };
}

verify_width!(limb32, u32, u64);
verify_width!(limb64, u64, u128);

#[cfg(not(kani))]
fn main() { limb32::smoke(); limb64::smoke(); }
