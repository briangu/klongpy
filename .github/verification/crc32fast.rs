mod table {
    include!(concat!(env!("CRC32FAST_SOURCE"), "/table.rs"));
}

mod baseline {
    include!(concat!(env!("CRC32FAST_SOURCE"), "/baseline.rs"));

    pub(super) fn raw_block(seed: u32, bytes: &[u8]) -> u32 {
        fold_16(seed, bytes)
    }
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

// Exhaust the complete byte domain to establish that each actual table row
// maps an XOR of input bits to the XOR of their individual images.
fn check_linear_table(table: &[[u32; 256]; 16]) {
    for row in table {
        for byte in 0..256 {
            let mut image = 0;
            for bit in 0..8 {
                if byte & (1 << bit) != 0 {
                    image ^= row[1 << bit];
                }
            }
            assert_eq!(row[byte], image);
        }
    }
}

fn check_update(raw_seed: u32, bytes: &[u8]) {
    let expected = bytes.iter().copied().fold(raw_seed, raw_byte);
    // These are the exact local premises of portable_update_refines_checksum.
    match bytes.len() {
        16 => assert_eq!(baseline::raw_block(raw_seed, bytes), expected),
        0..=15 => assert_eq!(!baseline::update_short(!raw_seed, bytes), expected),
        _ => {}
    }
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
    check_linear_table(&table::CRC32_TABLE);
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
