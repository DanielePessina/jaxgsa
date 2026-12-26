//! The random stream the kernels draw from: splitmix64, and the seeds of the resamples.

use crate::par;

/// Number `i` of the splitmix64 stream that starts at `seed`.
pub fn random_word(seed: u64, i: u64) -> u64 {
    let x = seed.wrapping_add((i.wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut z = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Maps 32 random bits to `0..n`.
pub fn place(bits: u64, n: u64) -> u64 {
    (bits.wrapping_mul(n)) >> 32
}

/// The stream of resample `r`. It depends on `r` alone, not on block sizes or threads.
pub fn row_seed(seed: u64, r: u64) -> u64 {
    let mut z = seed
        .wrapping_add(1)
        .wrapping_mul(0xD6E8_FEB8_6659_FD93)
        .wrapping_add(r.wrapping_mul(0xA076_1D64_78BD_642F));
    z = (z ^ (z >> 32)).wrapping_mul(0xE703_7ED1_A0B4_28DB);
    z ^ (z >> 29)
}

/// Fills `row` with draws from `0..n` with replacement, two from each number of the stream.
pub fn draw_row(seed: u64, n: u64, row: &mut [i32]) {
    for (i, value) in row.iter_mut().enumerate() {
        let z = random_word(seed, (i / 2) as u64);
        let bits = if i % 2 == 0 { z >> 32 } else { z & 0xFFFF_FFFF };
        *value = place(bits, n) as i32;
    }
}

/// Fills `row` with the first numbers of a random order of `0..n`, by Fisher and Yates.
pub fn shuffle_row(seed: u64, n: u64, row: &mut [i32]) {
    let mut all = crate::alloc::i32_indexes(usize::try_from(n).expect("row too long"));
    for i in 0..row.len() {
        let j = i as u64 + place(random_word(seed, i as u64) >> 32, n - i as u64);
        row[i] = all[j as usize];
        all[j as usize] = all[i];
    }
}

/// Draws the resamples `first..first + r`, `keep` rows out of `n` each, into `out`, `(r, keep)`.
pub fn draw_rows(seed: u64, first: u64, n: u64, keep: u64, shuffled: u32, out: &mut [i32]) {
    par::for_each_chunk(out, keep as usize, |t, row| {
        let own = row_seed(seed, first + t as u64);
        if shuffled == 1 {
            shuffle_row(own, n, row);
        } else {
            draw_row(own, n, row);
        }
    });
}
