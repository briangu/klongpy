mod table {
    include!(concat!(env!("CRC32FAST_SOURCE"), "/table.rs"));
}

mod baseline {
    include!(concat!(env!("CRC32FAST_SOURCE"), "/baseline.rs"));
}

const POLY: u32 = 0xedb8_8320;

fn raw_byte(state: u32, byte: u8) -> u32 {
    let mut crc = state ^ u32::from(byte);
    for _ in 0..8 {
        let low_bit = crc & 1;
        crc >>= 1;
        if low_bit != 0 {
            crc ^= POLY;
        }
    }
    crc
}

fn check_table(table: &[[u32; 256]; 16]) -> Result<(), (usize, usize)> {
    for byte in 0..=255u8 {
        let mut expected = raw_byte(0, byte);
        for (slice, row) in table.iter().enumerate() {
            if row[usize::from(byte)] != expected {
                return Err((slice, usize::from(byte)));
            }
            expected = raw_byte(expected, 0);
        }
    }
    Ok(())
}

fn check_update(raw_seed: u32, bytes: &[u8]) {
    let expected = bytes.iter().copied().fold(raw_seed, raw_byte);
    // Remove the external complements so the basis is for the raw linear map.
    let actual = !baseline::update_fast_16(!raw_seed, bytes);
    assert_eq!(
        actual, expected,
        "length {}, raw seed {raw_seed:08x}, input bit in {:?}",
        bytes.len(),
        bytes.iter().position(|&byte| byte != 0).map(|i| (i, bytes[i]))
    );
}

fn main() {
    assert_eq!(check_table(&table::CRC32_TABLE), Ok(()));
    let mut corrupt = table::CRC32_TABLE;
    corrupt[15][255] ^= 1;
    assert_eq!(check_table(&corrupt), Err((15, 255)));

    // Include every remainder before and after one 64-byte unroll. At fixed
    // length the checked table maps and surrounding XOR/byte selection are
    // linear on raw state and input, so check zero and each basis vector.
    let mut cases = 0;
    for len in 0..128 {
        let mut bytes = vec![0; len];
        check_update(0, &bytes);
        for bit in 0..32 {
            check_update(1 << bit, &bytes);
        }
        for index in 0..len {
            for bit in 0..8 {
                bytes[index] = 1 << bit;
                check_update(0, &bytes);
            }
            bytes[index] = 0;
        }
        cases += 1 + 32 + 8 * len;
    }
    println!("crc32fast portable: 4096 table entries, 1 detected corruption, {cases} zero/basis cases");
}
