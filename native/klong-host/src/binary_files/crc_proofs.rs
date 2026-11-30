//! The portable bytewise CRC transition used by the journal's CRC dependency.

fn oracle_byte(seed: u32, octet: u8) -> u32 {
    let mut crc = !seed ^ u32::from(octet);
    for _ in 0..8 {
        let polynomial = if crc & 1 == 0 { 0 } else { 0xedb8_8320 };
        crc = (crc >> 1) ^ polynomial;
    }
    !crc
}

#[kani::proof]
fn portable_crc_octet_matches_bit_oracle() {
    let (seed, octet, previous_len): (u32, u8, u64) = kani::any();
    kani::assume(previous_len < u64::MAX);
    let mut hasher = crc32fast::Hasher::internal_new_baseline(seed, previous_len);
    hasher.update(&[]);
    assert_eq!(hasher.total_len(), previous_len);
    assert_eq!(hasher.clone().finalize(), seed);
    hasher.update(&[octet]);
    assert_eq!(hasher.total_len(), previous_len + 1);
    assert_eq!(hasher.finalize(), oracle_byte(seed, octet));
}

#[kani::proof]
fn portable_crc_short_update_matches_bit_oracle() {
    let (seed, bytes, previous_len): (u32, [u8; 3], u64) = kani::any();
    let len = if kani::any::<bool>() { 2 } else { 3 };
    kani::assume(previous_len <= u64::MAX - len as u64);
    let input = &bytes[..len];
    let mut hasher = crc32fast::Hasher::internal_new_baseline(seed, previous_len);
    hasher.update(input);
    assert!(hasher.total_len() == previous_len + len as u64);
    let expected = input.iter().copied().fold(seed, oracle_byte);
    assert!(hasher.finalize() == expected);
}
