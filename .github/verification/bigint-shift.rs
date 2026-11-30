macro_rules! verify_width {
    ($module:ident, $digit:ty, $wide:ty) => {
        mod $module {
            type BigDigit = $digit;
            type DoubleBigDigit = $wide;

            // This is emitted by check-bigint-shift.py only after the locked
            // biguint_shl2 loop has matched these exact operations.
            include!(env!("NUM_BIGINT_SHIFT_STEP"));

            #[cfg(kani)]
            #[kani::proof]
            fn production_shift_digit_contract() {
                let elem: BigDigit = kani::any();
                let shift: u32 = kani::any();
                kani::assume(0 < shift && shift < BigDigit::BITS);
                let carry: BigDigit = kani::any();
                kani::assume(carry < ((1 as BigDigit) << shift));

                let (out, next) = shift_digit(elem, carry, shift);
                let scalar = (1 as DoubleBigDigit) << shift;
                let radix = DoubleBigDigit::from(BigDigit::MAX) + 1;
                let total = DoubleBigDigit::from(elem) * scalar + DoubleBigDigit::from(carry);
                assert_eq!(DoubleBigDigit::from(out) + radix * DoubleBigDigit::from(next), total);
                assert_eq!(DoubleBigDigit::from(out), total % radix);
                assert_eq!(DoubleBigDigit::from(next), total / radix);
                assert!(next < ((1 as BigDigit) << shift));
            }

            #[cfg(kani)]
            #[kani::proof]
            fn production_power_of_two_route() {
                let scalar: BigDigit = kani::any();
                kani::assume(scalar != 0 && scalar != 1 && scalar.is_power_of_two());
                let k = scalar.trailing_zeros();
                assert!(0 < k && k < BigDigit::BITS);
                assert_eq!(scalar, (1 as BigDigit) << k);
                // This is the initial premise of the ordered limb induction.
                assert!(0 < ((1 as BigDigit) << k));
            }

            #[cfg(not(kani))]
            pub fn smoke() {
                for shift in [1, BigDigit::BITS - 1] {
                    for (elem, carry) in [(0, 0), (BigDigit::MAX, 0),
                        (BigDigit::MAX, ((1 as BigDigit) << shift) - 1)] {
                        let (out, next) = shift_digit(elem, carry, shift);
                        let scalar = (1 as DoubleBigDigit) << shift;
                        let radix = DoubleBigDigit::from(BigDigit::MAX) + 1;
                        let total = DoubleBigDigit::from(elem) * scalar + DoubleBigDigit::from(carry);
                        assert_eq!(DoubleBigDigit::from(out) + radix * DoubleBigDigit::from(next), total);
                    }
                }
            }
        }
    };
}

verify_width!(limb32, u32, u64);
verify_width!(limb64, u64, u128);

#[cfg(not(kani))]
fn main() {
    limb32::smoke();
    limb64::smoke();
    println!("num-bigint biguint_shl2 digit contracts hold");
}
