macro_rules! verify_width {
    ($module:ident, $digit:ty, $wide:ty) => {
        mod $module {
            type BigDigit = $digit;
            type DoubleBigDigit = $wide;
            mod big_digit {
                pub const BITS: u8 = super::BigDigit::BITS as u8;
            }
            include!(env!("NUM_BIGINT_MAC_SOURCE"));

            #[cfg(kani)]
            #[kani::proof]
            fn production_mac_with_carry_contract() {
                let destination: BigDigit = kani::any();
                let input: BigDigit = kani::any();
                let scalar: BigDigit = kani::any();
                let incoming: BigDigit = kani::any();
                let mut carry = DoubleBigDigit::from(incoming);
                let digit = mac_with_carry(destination, input, scalar, &mut carry);
                let total = DoubleBigDigit::from(destination).checked_add(
                    DoubleBigDigit::from(input)
                        .checked_mul(DoubleBigDigit::from(scalar)).unwrap()).unwrap()
                    .checked_add(DoubleBigDigit::from(incoming)).unwrap();
                let radix = DoubleBigDigit::from(BigDigit::MAX) + 1;
                assert_eq!(DoubleBigDigit::from(digit) + radix * carry, total);
                assert!(carry < radix);
            }

            #[cfg(not(kani))]
            pub fn smoke() {
                for (destination, input, scalar, incoming) in [
                    (0, 0, 0, 0),
                    (1, 2, 3, 4),
                    (BigDigit::MAX, BigDigit::MAX, BigDigit::MAX, BigDigit::MAX),
                ] {
                    let mut carry = DoubleBigDigit::from(incoming);
                    let digit = mac_with_carry(destination, input, scalar, &mut carry);
                    let total = DoubleBigDigit::from(destination)
                        + DoubleBigDigit::from(input) * DoubleBigDigit::from(scalar)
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
    println!("num-bigint mac_with_carry contracts hold for boundary cases");
}
