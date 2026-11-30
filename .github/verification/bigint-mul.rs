macro_rules! verify_width {
    ($module:ident, $digit:ty, $wide:ty) => {
        mod $module {
            type BigDigit = $digit;
            type DoubleBigDigit = $wide;

            mod big_digit {
                pub const BITS: u8 = super::BigDigit::BITS as u8;
            }

            include!(env!("NUM_BIGINT_MUL_SOURCE"));

            #[cfg(kani)]
            #[kani::proof]
            fn production_mul_with_carry_contract() {
                let a: BigDigit = kani::any();
                let b: BigDigit = kani::any();
                let incoming: BigDigit = kani::any();
                let mut carry = DoubleBigDigit::from(incoming);
                let digit = mul_with_carry(a, b, &mut carry);

                // This checked expression also proves that the production `+=`
                // cannot overflow its double-width accumulator.
                let total = DoubleBigDigit::from(a)
                    .checked_mul(DoubleBigDigit::from(b)).unwrap()
                    .checked_add(DoubleBigDigit::from(incoming)).unwrap();
                let radix = DoubleBigDigit::from(BigDigit::MAX) + 1;
                assert_eq!(DoubleBigDigit::from(digit) + radix * carry, total);
                assert!(carry < radix);
            }

            #[cfg(not(kani))]
            pub fn smoke() {
                for (a, b, incoming) in [
                    (0, 0, 0),
                    (1, 1, 0),
                    (BigDigit::MAX, BigDigit::MAX, BigDigit::MAX),
                ] {
                    let mut carry = DoubleBigDigit::from(incoming);
                    let digit = mul_with_carry(a, b, &mut carry);
                    let total = DoubleBigDigit::from(a) * DoubleBigDigit::from(b)
                        + DoubleBigDigit::from(incoming);
                    let radix = DoubleBigDigit::from(BigDigit::MAX) + 1;
                    assert_eq!(DoubleBigDigit::from(digit) + radix * carry, total);
                    assert!(carry < radix);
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
    println!("num-bigint mul_with_carry contracts hold for boundary cases");
}
