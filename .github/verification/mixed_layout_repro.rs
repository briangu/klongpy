//! Standalone reproducer for the open Kani 0.68.0 mixed-width finding.
use std::rc::Rc;

#[allow(dead_code)]
enum Mixed {
    Integer(i32),
    Real(f64),
    Char(char),
    Data(Rc<i32>),
}

fn read_cell(cell: i32) -> i32 {
    let value = Mixed::Data(Rc::new(cell));
    let Mixed::Data(data) = value else { unreachable!() };
    *data
}

#[cfg(kani)]
#[kani::proof]
fn read_minus_one() {
    assert_eq!(read_cell(-1), -1);
}

#[cfg(kani)]
#[kani::proof]
fn unwrapped_cell() {
    let cell: i32 = kani::any();
    assert_eq!(*Rc::new(cell), cell);
}

#[cfg(test)]
#[test]
fn read_signed_values() {
    for cell in [i32::MIN, -1, 0, 1, i32::MAX] {
        assert_eq!(read_cell(cell), cell);
    }
}
