//! A SIMD implementation of the BLAKE2s compression function.
//! Based on <https://github.com/oconnor663/blake2_simd/blob/master/blake2s/src/avx2.rs>.

use std::array;
use std::mem::transmute;
use std::simd::u32x16;

use bytemuck::cast_slice;
use itertools::Itertools;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::SimdBackend;
use super::m31::LOG_N_LANES;
use crate::core::fields::m31::BaseField;
use crate::core::vcs::MerkleHasher;
use crate::core::vcs::blake2_hash::{Blake2sHash, reduce_to_m31};
use crate::core::vcs::blake2_merkle::{Blake2sM31MerkleHasher, Blake2sMerkleHasher};
use crate::parallel_iter;
use crate::prover::backend::{Col, Column, ColumnOps};
use crate::prover::vcs::ops::MerkleOps;

pub const IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

pub const INITIAL_STATE: [u32x16; 8] = [
    // |Key| = 0x00, |HashLength| = 0x20.
    u32x16::splat(IV[0] ^ 0x01010020),
    u32x16::splat(IV[1]),
    u32x16::splat(IV[2]),
    u32x16::splat(IV[3]),
    u32x16::splat(IV[4]),
    u32x16::splat(IV[5]),
    u32x16::splat(IV[6]),
    u32x16::splat(IV[7]),
];

pub const SIGMA: [[u8; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

impl ColumnOps<Blake2sHash> for SimdBackend {
    type Column = Vec<Blake2sHash>;

    fn bit_reverse_column(_column: &mut Self::Column) {
        unimplemented!()
    }
}

impl MerkleOps<Blake2sMerkleHasher> for SimdBackend {
    fn commit_on_layer(
        log_size: u32,
        prev_layer: Option<&Vec<Blake2sHash>>,
        columns: &[&Col<Self, BaseField>],
    ) -> Vec<Blake2sHash> {
        if log_size < LOG_N_LANES {
            return parallel_iter!(0..1 << log_size)
                .map(|i| {
                    Blake2sMerkleHasher::hash_node(
                        prev_layer.map(|prev_layer| (prev_layer[2 * i], prev_layer[2 * i + 1])),
                        &columns.iter().map(|column| column.at(i)).collect_vec(),
                    )
                })
                .collect();
        }

        if let Some(prev_layer) = prev_layer {
            assert_eq!(prev_layer.len(), 1 << (log_size + 1));
        }

        // Commit to columns.
        let mut res = vec![Blake2sHash::default(); 1 << log_size];
        #[cfg(not(feature = "parallel"))]
        let iter = res.chunks_mut(1 << LOG_N_LANES);

        #[cfg(feature = "parallel")]
        let iter = res.par_chunks_mut(1 << LOG_N_LANES);

        iter.enumerate().for_each(|(i, chunk)| {
            let mut state = INITIAL_STATE;
            // No columns in the layer.
            if columns.is_empty() {
                let (prev_chunk_u32s, t) = match prev_layer {
                    Some(prev_layer) => {
                        (cast_slice::<_, u32>(&prev_layer[(i << 5)..((i + 1) << 5)]), 64)
                    }
                    None => ([0; 16].as_slice(), 0),
                };
                let msgs: [u32x16; 16] = array::from_fn(|j| {
                    u32x16::from_array(std::array::from_fn(|k| prev_chunk_u32s[16 * j + k]))
                });
                let state = compress_finalize(state, transpose_msgs(msgs), t);
                let state: [Blake2sHash; 16] = unsafe { transmute(untranspose_states(state)) };
                chunk.copy_from_slice(&state);
                return;
            }

            let mut t: u64 = 0;
            // Hash prev_layer, if exists.
            if let Some(prev_layer) = prev_layer {
                let prev_chunk_u32s = cast_slice::<_, u32>(&prev_layer[(i << 5)..((i + 1) << 5)]);
                t += 64;
                // Note: prev_layer might be unaligned.
                let msgs: [u32x16; 16] = array::from_fn(|j| {
                    u32x16::from_array(std::array::from_fn(|k| prev_chunk_u32s[16 * j + k]))
                });
                state = compress_unfinalized(state, transpose_msgs(msgs), t);
            }

            // Hash columns in chunks of 16.
            let mut col_chunk_iter = columns.chunks(16);
            let last_chunk = unsafe { col_chunk_iter.next_back().unwrap_unchecked() };
            for col_chunk in &mut col_chunk_iter {
                t += 64;
                let mut msgs: [u32x16; 16] = unsafe { std::mem::zeroed() };
                for (j, column) in col_chunk.iter().enumerate() {
                    msgs[j] = column.data[i].into_simd();
                }
                state = compress_unfinalized(state, msgs, t);
            }

            t += last_chunk.len() as u64 * 4;
            let mut last_block: [u32x16; 16] = unsafe { std::mem::zeroed() };
            for (j, column) in last_chunk.iter().enumerate() {
                last_block[j] = column.data[i].into_simd();
            }
            let state = compress_finalize(state, last_block, t);
            let state: [Blake2sHash; 16] = unsafe { transmute(untranspose_states(state)) };
            chunk.copy_from_slice(&state);
        });
        res
    }
}

impl MerkleOps<Blake2sM31MerkleHasher> for SimdBackend {
    fn commit_on_layer(
        log_size: u32,
        prev_layer: Option<&Vec<Blake2sHash>>,
        columns: &[&Col<Self, BaseField>],
    ) -> Vec<Blake2sHash> {
        let mut res = <SimdBackend as MerkleOps<Blake2sMerkleHasher>>::commit_on_layer(
            log_size, prev_layer, columns,
        );
        for x in res.iter_mut() {
            x.0 = reduce_to_m31(x.0);
        }
        res
    }
}

pub const ZEROS: u32x16 = u32x16::splat(0);

// `t` is the number of compressed bytes including the current block.
pub fn compress_unfinalized(state: [u32x16; 8], chunk: [u32x16; 16], t: u64) -> [u32x16; 8] {
    compress16(
        state,
        chunk,
        u32x16::splat(t as u32),
        // t >> 32 is 0 for our use case.
        ZEROS,
        ZEROS,
        ZEROS,
    )
}

pub fn compress_finalize(state: [u32x16; 8], last_block: [u32x16; 16], t: u64) -> [u32x16; 8] {
    compress16(state, last_block, u32x16::splat(t as u32), ZEROS, u32x16::splat(0xFFFFFFFF), ZEROS)
}

/// Compresses and finalizes 16 instances of BLAKE2s.
///
/// # Arguments
///
/// * `msg_vecs` - 16 instances of BLAKE2s message (512 bits each).
/// * `bytes_in_msg` - Number of bytes in the message. NOTE: number of bytes above 64 is most likely
///   incorrect.
pub fn hash_16(msg_vecs: [u32x16; 16], bytes_in_msg: u64) -> [u32x16; 8] {
    compress_finalize(INITIAL_STATE, msg_vecs, bytes_in_msg)
}

/// Applies [`u32::rotate_right(N)`] to each element of the vector
///
/// [`u32::rotate_right(N)`]: u32::rotate_right
#[inline(always)]
fn rotate<const N: u32>(x: u32x16) -> u32x16 {
    (x >> N) | (x << (u32::BITS - N))
}

/// The BLAKE2s mixing function G (RFC 7693, section 3.1) on the working vector entries `a`, `b`,
/// `c` and `d`, with the message words `x` and `y`.
#[inline(always)]
fn mix(v: &mut [u32x16; 16], a: usize, b: usize, c: usize, d: usize, x: u32x16, y: u32x16) {
    v[a] += x;
    v[a] += v[b];
    v[d] ^= v[a];
    v[d] = rotate::<16>(v[d]);
    v[c] += v[d];
    v[b] ^= v[c];
    v[b] = rotate::<12>(v[b]);
    v[a] += y;
    v[a] += v[b];
    v[d] ^= v[a];
    v[d] = rotate::<8>(v[d]);
    v[c] += v[d];
    v[b] ^= v[c];
    v[b] = rotate::<7>(v[b]);
}

/// One BLAKE2s round: the four column mixes, then the four diagonal mixes.
///
/// The mixes of a half-round act on disjoint entries of `v`, so their order does not change the
/// result. They are written one after the other, not interleaved statement by statement: one mix
/// keeps four entries live, which fits the registers of a target where a `u32x16` takes two of
/// them (AVX2), while four interleaved mixes keep all sixteen live and are compiled to code that
/// moves them to and from the stack between statements.
// `inline(always)` can cause code parsing errors for wasm: "locals exceed maximum".
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
pub fn round(v: &mut [u32x16; 16], m: [u32x16; 16], r: usize) {
    let sigma = &SIGMA[r];
    mix(v, 0, 4, 8, 12, m[sigma[0] as usize], m[sigma[1] as usize]);
    mix(v, 1, 5, 9, 13, m[sigma[2] as usize], m[sigma[3] as usize]);
    mix(v, 2, 6, 10, 14, m[sigma[4] as usize], m[sigma[5] as usize]);
    mix(v, 3, 7, 11, 15, m[sigma[6] as usize], m[sigma[7] as usize]);

    mix(v, 0, 5, 10, 15, m[sigma[8] as usize], m[sigma[9] as usize]);
    mix(v, 1, 6, 11, 12, m[sigma[10] as usize], m[sigma[11] as usize]);
    mix(v, 2, 7, 8, 13, m[sigma[12] as usize], m[sigma[13] as usize]);
    mix(v, 3, 4, 9, 14, m[sigma[14] as usize], m[sigma[15] as usize]);
}

/// Transposes input chunks (16 chunks of 16 `u32`s each), to get 16 `u32x16`, each
/// representing 16 packed instances of a message word.
pub fn transpose_msgs(mut data: [u32x16; 16]) -> [u32x16; 16] {
    // Index abcd:xyzw, refers to a specific word in data as follows:
    //   abcd - chunk index (in base 2)
    //   xyzw - word offset (in base 2)
    // Transpose by applying 4 times the index permutation:
    //   abcd:xyzw => wabc:dxyz
    // In other words, rotate the index to the right by 1.
    for _ in 0..4 {
        let (d0, d8) = data[0].deinterleave(data[1]);
        let (d1, d9) = data[2].deinterleave(data[3]);
        let (d2, d10) = data[4].deinterleave(data[5]);
        let (d3, d11) = data[6].deinterleave(data[7]);
        let (d4, d12) = data[8].deinterleave(data[9]);
        let (d5, d13) = data[10].deinterleave(data[11]);
        let (d6, d14) = data[12].deinterleave(data[13]);
        let (d7, d15) = data[14].deinterleave(data[15]);
        data = [d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15];
    }

    data
}

pub fn untranspose_states(mut states: [u32x16; 8]) -> [u32x16; 8] {
    // Index abc:xyzw, refers to a specific word in data as follows:
    //   abc - chunk index (in base 2)
    //   xyzw - word offset (in base 2)
    // Transpose by applying 3 times the index permutation:
    //   abc:xyzw => bcx:yzwa
    // In other words, rotate the index to the left by 1.
    for _ in 0..3 {
        let (d0, d1) = states[0].interleave(states[4]);
        let (d2, d3) = states[1].interleave(states[5]);
        let (d4, d5) = states[2].interleave(states[6]);
        let (d6, d7) = states[3].interleave(states[7]);
        states = [d0, d1, d2, d3, d4, d5, d6, d7];
    }
    states
}

/// Compresses 16 blake2s instances.
pub fn compress16(
    h_vecs: [u32x16; 8],
    msg_vecs: [u32x16; 16],
    count_low: u32x16,
    count_high: u32x16,
    lastblock: u32x16,
    lastnode: u32x16,
) -> [u32x16; 8] {
    let mut v = [
        h_vecs[0],
        h_vecs[1],
        h_vecs[2],
        h_vecs[3],
        h_vecs[4],
        h_vecs[5],
        h_vecs[6],
        h_vecs[7],
        u32x16::splat(IV[0]),
        u32x16::splat(IV[1]),
        u32x16::splat(IV[2]),
        u32x16::splat(IV[3]),
        u32x16::splat(IV[4]) ^ count_low,
        u32x16::splat(IV[5]) ^ count_high,
        u32x16::splat(IV[6]) ^ lastblock,
        u32x16::splat(IV[7]) ^ lastnode,
    ];

    round(&mut v, msg_vecs, 0);
    round(&mut v, msg_vecs, 1);
    round(&mut v, msg_vecs, 2);
    round(&mut v, msg_vecs, 3);
    round(&mut v, msg_vecs, 4);
    round(&mut v, msg_vecs, 5);
    round(&mut v, msg_vecs, 6);
    round(&mut v, msg_vecs, 7);
    round(&mut v, msg_vecs, 8);
    round(&mut v, msg_vecs, 9);

    [
        h_vecs[0] ^ v[0] ^ v[8],
        h_vecs[1] ^ v[1] ^ v[9],
        h_vecs[2] ^ v[2] ^ v[10],
        h_vecs[3] ^ v[3] ^ v[11],
        h_vecs[4] ^ v[4] ^ v[12],
        h_vecs[5] ^ v[5] ^ v[13],
        h_vecs[6] ^ v[6] ^ v[14],
        h_vecs[7] ^ v[7] ^ v[15],
    ]
}

#[cfg(test)]
mod tests {
    use std::array;
    use std::mem::transmute;
    use std::simd::u32x16;

    use aligned::{A64, Aligned};
    use bytemuck::cast_slice;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    use super::{SIGMA, compress16, hash_16, rotate, round, transpose_msgs, untranspose_states};
    use crate::core::vcs::blake2_hash::Blake2sHasher;
    use crate::prover::backend::simd::blake2s_ref::compress;

    #[test]
    fn compress16_works() {
        let states: Aligned<A64, [[u32; 8]; 16]> =
            Aligned(array::from_fn(|i| array::from_fn(|j| (i + j) as u32)));
        let msgs: Aligned<A64, [[u32; 16]; 16]> =
            Aligned(array::from_fn(|i| array::from_fn(|j| (i + j + 20) as u32)));
        let count_low = 1;
        let count_high = 2;
        let lastblock = 3;
        let lastnode = 4;
        let res_unvectorized = array::from_fn(|i| {
            compress(states[i], msgs[i], count_low, count_high, lastblock, lastnode)
        });

        let res_vectorized: [[u32; 8]; 16] = unsafe {
            transmute(untranspose_states(compress16(
                transpose_states(transmute::<Aligned<A64, [[u32; 8]; 16]>, [u32x16; 8]>(states)),
                transpose_msgs(transmute::<Aligned<A64, [[u32; 16]; 16]>, [u32x16; 16]>(msgs)),
                u32x16::splat(count_low),
                u32x16::splat(count_high),
                u32x16::splat(lastblock),
                u32x16::splat(lastnode),
            )))
        };

        assert_eq!(res_vectorized, res_unvectorized);
    }

    #[test]
    fn untranspose_states_is_transpose_states_inverse() {
        let states = array::from_fn(|i| u32x16::from(array::from_fn(|j| (i + j) as u32)));
        let transposed_states = transpose_states(states);

        let untrasponsed_transposed_states = untranspose_states(transposed_states);

        assert_eq!(untrasponsed_transposed_states, states)
    }

    #[test]
    fn hash_16_works() {
        let mut rng = SmallRng::seed_from_u64(1055);
        let msgs: [[u32; 16]; 16] = array::from_fn(|_| rng.random::<[u32; 16]>());
        let expected: [[u8; 32]; 16] = array::from_fn(|i| {
            let state = msgs[i];
            let mut hasher = Blake2sHasher::new();
            hasher.update(cast_slice(&state));
            hasher.finalize().0
        });
        let transposed_msgs: [u32x16; 16] =
            array::from_fn(|i| u32x16::from_array(array::from_fn(|j| msgs[j][i])));

        let res = hash_16(transposed_msgs, 64);

        let res: [[u8; 32]; 16] = unsafe { transmute(untranspose_states(res)) };
        assert_eq!(res, expected);
    }

    /// The inputs of one `compress16` call: `h_vecs`, `msg_vecs`, `count_low`, `count_high`,
    /// `lastblock` and `lastnode`.
    type Compress16Inputs = ([u32x16; 8], [u32x16; 16], u32x16, u32x16, u32x16, u32x16);

    fn random_inputs(rng: &mut SmallRng) -> Compress16Inputs {
        let mut vector = || u32x16::from_array(rng.random::<[u32; 16]>());
        (
            array::from_fn(|_| vector()),
            array::from_fn(|_| vector()),
            vector(),
            vector(),
            vector(),
            vector(),
        )
    }

    /// `compress16` lane by lane with the scalar compression of `blake2s_ref`.
    fn compress16_by_lane(inputs: &Compress16Inputs) -> [u32x16; 8] {
        let (h_vecs, msg_vecs, count_low, count_high, lastblock, lastnode) = inputs;
        let digests: [[u32; 8]; 16] = array::from_fn(|lane| {
            compress(
                array::from_fn(|word| h_vecs[word][lane]),
                array::from_fn(|word| msg_vecs[word][lane]),
                count_low[lane],
                count_high[lane],
                lastblock[lane],
                lastnode[lane],
            )
        });
        array::from_fn(|word| u32x16::from_array(array::from_fn(|lane| digests[lane][word])))
    }

    #[test]
    fn compress16_equals_the_scalar_compression_on_random_inputs() {
        let mut rng = SmallRng::seed_from_u64(0x008);
        for _ in 0..2000 {
            let inputs = random_inputs(&mut rng);
            let (h_vecs, msg_vecs, count_low, count_high, lastblock, lastnode) = inputs;

            let res = compress16(h_vecs, msg_vecs, count_low, count_high, lastblock, lastnode);

            assert_eq!(res, compress16_by_lane(&inputs));
        }
    }

    #[test]
    fn compress16_equals_the_scalar_compression_on_boundary_words() {
        for word in [0, 1, 64, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001, u32::MAX] {
            for flag in [0, u32::MAX] {
                let inputs: Compress16Inputs = (
                    [u32x16::splat(word); 8],
                    [u32x16::splat(!word); 16],
                    u32x16::splat(word),
                    u32x16::splat(0),
                    u32x16::splat(flag),
                    u32x16::splat(0),
                );
                let (h_vecs, msg_vecs, count_low, count_high, lastblock, lastnode) = inputs;

                let res = compress16(h_vecs, msg_vecs, count_low, count_high, lastblock, lastnode);

                assert_eq!(res, compress16_by_lane(&inputs));
            }
        }
    }

    #[test]
    fn compress16_lanes_are_independent() {
        let mut rng = SmallRng::seed_from_u64(0x1a7e);
        for lane in 0..16 {
            let inputs = random_inputs(&mut rng);
            let (h_vecs, msg_vecs, count_low, count_high, lastblock, lastnode) = inputs;
            let res = compress16(h_vecs, msg_vecs, count_low, count_high, lastblock, lastnode);

            // Change every input of one lane.
            let (mut h_vecs, mut msg_vecs, mut count_low, mut lastblock) =
                (h_vecs, msg_vecs, count_low, lastblock);
            for vector in h_vecs.iter_mut().chain(msg_vecs.iter_mut()) {
                vector[lane] ^= rng.random::<u32>() | 1;
            }
            count_low[lane] ^= 64;
            lastblock[lane] ^= u32::MAX;
            let changed = compress16(h_vecs, msg_vecs, count_low, count_high, lastblock, lastnode);

            for word in 0..8 {
                for other_lane in (0..16).filter(|other_lane| *other_lane != lane) {
                    assert_eq!(changed[word][other_lane], res[word][other_lane]);
                }
            }
            let changed_lane: [u32; 8] = array::from_fn(|word| changed[word][lane]);
            let expected_lane: [u32; 8] = array::from_fn(|word| {
                compress16_by_lane(&(h_vecs, msg_vecs, count_low, count_high, lastblock, lastnode))
                    [word][lane]
            });
            assert_eq!(changed_lane, expected_lane);
        }
    }

    #[test]
    fn round_equals_the_round_with_interleaved_mixes() {
        let mut rng = SmallRng::seed_from_u64(0x70d);
        for r in 0..10 {
            for _ in 0..200 {
                let mut v: [u32x16; 16] =
                    array::from_fn(|_| u32x16::from_array(rng.random::<[u32; 16]>()));
                let m: [u32x16; 16] =
                    array::from_fn(|_| u32x16::from_array(rng.random::<[u32; 16]>()));
                let mut expected = v;
                round_with_interleaved_mixes(&mut expected, m, r);

                round(&mut v, m, r);

                assert_eq!(v, expected);
            }
        }
    }

    /// The round as it was written before the mixes were taken one at a time: the four mixes of
    /// a half-round interleaved statement by statement. Kept as the reference `round` is tested
    /// against.
    fn round_with_interleaved_mixes(v: &mut [u32x16; 16], m: [u32x16; 16], r: usize) {
        v[0] += m[SIGMA[r][0] as usize];
        v[1] += m[SIGMA[r][2] as usize];
        v[2] += m[SIGMA[r][4] as usize];
        v[3] += m[SIGMA[r][6] as usize];
        v[0] += v[4];
        v[1] += v[5];
        v[2] += v[6];
        v[3] += v[7];
        v[12] ^= v[0];
        v[13] ^= v[1];
        v[14] ^= v[2];
        v[15] ^= v[3];
        v[12] = rotate::<16>(v[12]);
        v[13] = rotate::<16>(v[13]);
        v[14] = rotate::<16>(v[14]);
        v[15] = rotate::<16>(v[15]);
        v[8] += v[12];
        v[9] += v[13];
        v[10] += v[14];
        v[11] += v[15];
        v[4] ^= v[8];
        v[5] ^= v[9];
        v[6] ^= v[10];
        v[7] ^= v[11];
        v[4] = rotate::<12>(v[4]);
        v[5] = rotate::<12>(v[5]);
        v[6] = rotate::<12>(v[6]);
        v[7] = rotate::<12>(v[7]);
        v[0] += m[SIGMA[r][1] as usize];
        v[1] += m[SIGMA[r][3] as usize];
        v[2] += m[SIGMA[r][5] as usize];
        v[3] += m[SIGMA[r][7] as usize];
        v[0] += v[4];
        v[1] += v[5];
        v[2] += v[6];
        v[3] += v[7];
        v[12] ^= v[0];
        v[13] ^= v[1];
        v[14] ^= v[2];
        v[15] ^= v[3];
        v[12] = rotate::<8>(v[12]);
        v[13] = rotate::<8>(v[13]);
        v[14] = rotate::<8>(v[14]);
        v[15] = rotate::<8>(v[15]);
        v[8] += v[12];
        v[9] += v[13];
        v[10] += v[14];
        v[11] += v[15];
        v[4] ^= v[8];
        v[5] ^= v[9];
        v[6] ^= v[10];
        v[7] ^= v[11];
        v[4] = rotate::<7>(v[4]);
        v[5] = rotate::<7>(v[5]);
        v[6] = rotate::<7>(v[6]);
        v[7] = rotate::<7>(v[7]);

        v[0] += m[SIGMA[r][8] as usize];
        v[1] += m[SIGMA[r][10] as usize];
        v[2] += m[SIGMA[r][12] as usize];
        v[3] += m[SIGMA[r][14] as usize];
        v[0] += v[5];
        v[1] += v[6];
        v[2] += v[7];
        v[3] += v[4];
        v[15] ^= v[0];
        v[12] ^= v[1];
        v[13] ^= v[2];
        v[14] ^= v[3];
        v[15] = rotate::<16>(v[15]);
        v[12] = rotate::<16>(v[12]);
        v[13] = rotate::<16>(v[13]);
        v[14] = rotate::<16>(v[14]);
        v[10] += v[15];
        v[11] += v[12];
        v[8] += v[13];
        v[9] += v[14];
        v[5] ^= v[10];
        v[6] ^= v[11];
        v[7] ^= v[8];
        v[4] ^= v[9];
        v[5] = rotate::<12>(v[5]);
        v[6] = rotate::<12>(v[6]);
        v[7] = rotate::<12>(v[7]);
        v[4] = rotate::<12>(v[4]);
        v[0] += m[SIGMA[r][9] as usize];
        v[1] += m[SIGMA[r][11] as usize];
        v[2] += m[SIGMA[r][13] as usize];
        v[3] += m[SIGMA[r][15] as usize];
        v[0] += v[5];
        v[1] += v[6];
        v[2] += v[7];
        v[3] += v[4];
        v[15] ^= v[0];
        v[12] ^= v[1];
        v[13] ^= v[2];
        v[14] ^= v[3];
        v[15] = rotate::<8>(v[15]);
        v[12] = rotate::<8>(v[12]);
        v[13] = rotate::<8>(v[13]);
        v[14] = rotate::<8>(v[14]);
        v[10] += v[15];
        v[11] += v[12];
        v[8] += v[13];
        v[9] += v[14];
        v[5] ^= v[10];
        v[6] ^= v[11];
        v[7] ^= v[8];
        v[4] ^= v[9];
        v[5] = rotate::<7>(v[5]);
        v[6] = rotate::<7>(v[6]);
        v[7] = rotate::<7>(v[7]);
        v[4] = rotate::<7>(v[4]);
    }

    #[test]
    fn hash_16_of_abc_is_the_rfc_7693_digest() {
        // RFC 7693, appendix B: BLAKE2s-256("abc").
        let expected: [u8; 32] = [
            0x50, 0x8C, 0x5E, 0x8C, 0x32, 0x7C, 0x14, 0xE2, 0xE1, 0xA7, 0x2B, 0xA3, 0x4E, 0xEB,
            0x45, 0x2F, 0x37, 0x45, 0x8B, 0x20, 0x9E, 0xD6, 0x3A, 0x29, 0x4D, 0x99, 0x9B, 0x4C,
            0x86, 0x67, 0x59, 0x82,
        ];
        let mut msg_vecs = [u32x16::splat(0); 16];
        msg_vecs[0] = u32x16::splat(u32::from_le_bytes(*b"abc\0"));

        let res = hash_16(msg_vecs, 3);

        let digests: [Vec<u8>; 16] =
            array::from_fn(|lane| res.iter().flat_map(|word| word[lane].to_le_bytes()).collect());
        assert_eq!(digests, array::from_fn(|_| expected.to_vec()));
    }

    /// Transposes states, from 8 packed words, to get 16 results, each of size 32B.
    fn transpose_states(mut states: [u32x16; 8]) -> [u32x16; 8] {
        // Index abc:xyzw, refers to a specific word in data as follows:
        //   abc - chunk index (in base 2)
        //   xyzw - word offset (in base 2)
        // Transpose by applying 3 times the index permutation:
        //   abc:xyzw => wab:cxyz
        // In other words, rotate the index to the right by 1.
        for _ in 0..3 {
            let (s0, s4) = states[0].deinterleave(states[1]);
            let (s1, s5) = states[2].deinterleave(states[3]);
            let (s2, s6) = states[4].deinterleave(states[5]);
            let (s3, s7) = states[6].deinterleave(states[7]);
            states = [s0, s1, s2, s3, s4, s5, s6, s7];
        }

        states
    }
}
