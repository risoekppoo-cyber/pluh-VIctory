/// The integer recipe of `Lower::f16_nearest_bits`, on the CPU.
fn bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = (b & 0x8000_0000) >> 16;
    let a = b & 0x7FFF_FFFF;
    let h = if a >= (127 + 16) << 23 {
        if a > 0x7F80_0000 { 0x7E00 } else { 0x7C00 }
    } else if a < 113 << 23 {
        let magic = ((127 - 15) + (23 - 10) + 1) << 23;
        (f32::from_bits(a) + f32::from_bits(magic)).to_bits().wrapping_sub(magic)
    } else {
        let odd = (a >> 13) & 1;
        a.wrapping_add((((15i32 - 127) << 23) + 0xFFF) as u32).wrapping_add(odd) >> 13
    };
    (h | sign) as u16
}

/// An independent reference: the nearest half by exhaustive search over the 2^15
/// magnitudes (ties to the even one), infinity from 65520 up, NaN stays NaN.
fn reference(f: f32) -> u16 {
    let sign = if f.is_sign_negative() { 0x8000 } else { 0 };
    if f.is_nan() {
        return 0x7E00 | sign;
    }
    let a = f64::from(f.abs());
    if a >= 65520.0 {
        return 0x7C00 | sign;
    }
    let value = |h: u16| {
        let (e, m) = (i32::from(h >> 10), f64::from(h & 0x3FF));
        if e == 0 {
            m * 2f64.powi(-24)
        } else {
            (1.0 + m / 1024.0) * 2f64.powi(e - 15)
        }
    };
    let mut best = 0u16;
    for h in 0..0x7C00u16 {
        let (d, db) = ((value(h) - a).abs(), (value(best) - a).abs());
        if d < db || (d == db && h & 1 == 0 && best & 1 == 1) {
            best = h;
        }
    }
    best | sign
}

#[test]
fn the_integer_recipe_rounds_to_nearest_even_on_every_kind_of_value() {
    let mut values = vec![
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        65504.0,
        65519.0,
        65520.0,
        65536.0,
        1e9,
        f32::INFINITY,
        f32::NEG_INFINITY,
        6.0e-8,
        5.96e-8,
        2.98e-8,
        2.99e-8,
        1e-10,
        6.1035e-5,
        6.1e-5,
        3.0e-5,
        0.1,
        0.333_333,
        2049.0,
        2051.0,
        4097.0,
        1.0 + 1.0 / 2048.0,
        1.0 + 3.0 / 2048.0,
    ];
    // A spread of magnitudes, both signs.
    let mut x = 1.0e-9f32;
    while x < 1.0e6 {
        values.push(x);
        values.push(-x * 1.37);
        x *= 1.618;
    }
    for f in values {
        assert_eq!(bits(f), reference(f), "{f} ({:#x})", f.to_bits());
    }
    assert_eq!(bits(f32::NAN) & 0x7E00, 0x7E00);
}
