//! `bitwise_xor_row` against the `input_to_row` map it replaces in the
//! `verify_bitwise_xor_{4,7,8,9}` claim generators: the same row for every row of each table,
//! `None` exactly where the map has no entry, and the same multiplicities when inputs are added
//! from many threads at once.

use std::sync::Arc;

use circuit_common::preprocessed::PreprocessedCircuit;
use circuits::context::Context;
use circuits::ivalue::qm31_from_u32s;
use circuits::ops::{add, guess};

use super::prelude::*;
use super::{
    verify_bitwise_xor_4, verify_bitwise_xor_7, verify_bitwise_xor_8, verify_bitwise_xor_9,
};

/// The bit widths of the tables whose generators index with `bitwise_xor_row`.
const N_BITS: [u32; 4] = [4, 7, 8, 9];
/// The Mersenne prime 2^31 - 1, the M31 modulus.
const P: u32 = (1 << 31) - 1;

/// The preprocessed trace of a small circuit: it holds every fixed table, the XOR tables among
/// them.
fn preprocessed_trace() -> Arc<PreProcessedTrace> {
    let mut context = Context::<QM31>::default();
    let a = guess(&mut context, qm31_from_u32s(1, 2, 3, 4));
    let b = guess(&mut context, qm31_from_u32s(5, 6, 7, 8));
    let _sum = add(&mut context, a, b);
    PreprocessedCircuit::preprocess_circuit(&mut context.finalize(false)).preprocessed_trace
}

fn column_ids(n_bits: u32) -> [PreProcessedColumnId; 3] {
    from_fn(|index| PreProcessedColumnId { id: format!("bitwise_xor_{n_bits}_{index}") })
}

/// The map the generators built before: input triple to row.
fn input_to_row(trace: &PreProcessedTrace, n_bits: u32) -> HashMap<[M31; 3], usize> {
    make_input_to_row(trace, column_ids(n_bits))
}

fn triple(a: u32, b: u32, c: u32) -> [M31; 3] {
    // Built from the raw value, not reduced, so a non-canonical `P` stays `P`.
    [M31(a), M31(b), M31(c)]
}

/// A deterministic stream of 64-bit values (SplitMix64).
fn split_mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[test]
fn test_row_is_the_maps_row_for_every_row_of_every_table() {
    let trace = preprocessed_trace();
    for n_bits in N_BITS {
        let map = input_to_row(&trace, n_bits);
        // One entry per row: no two rows hold the same triple.
        assert_eq!(map.len(), 1 << (2 * n_bits), "bitwise_xor_{n_bits}");
        for (input, row) in &map {
            assert_eq!(bitwise_xor_row(n_bits, input), Some(*row as u32), "{input:?}");
        }
        assert_bitwise_xor_table_layout(&trace, n_bits, &column_ids(n_bits));
    }
}

#[test]
fn test_row_is_none_exactly_where_the_map_has_no_entry() {
    let trace = preprocessed_trace();
    for n_bits in N_BITS {
        let map = input_to_row(&trace, n_bits);
        let expected = |input: &[M31; 3]| map.get(input).map(|row| *row as u32);
        let bound = 1 << n_bits;
        // Every operand value up to twice the bound, on the two smallest tables exhaustively.
        if n_bits <= 7 {
            for a in 0..2 * bound {
                for b in 0..2 * bound {
                    for c in [a ^ b, (a ^ b) ^ 1, (a ^ b) ^ bound, a, b, 0] {
                        let input = triple(a, b, c);
                        assert_eq!(bitwise_xor_row(n_bits, &input), expected(&input), "{input:?}");
                    }
                }
            }
        }
        // Values at and around the bound, the modulus, and the largest u32, in every position.
        let edges = [0, 1, bound - 1, bound, bound + 1, 2 * bound - 1, P - 1, P, u32::MAX];
        for a in edges {
            for b in edges {
                for c in edges.into_iter().chain([a ^ b]) {
                    let input = triple(a, b, c);
                    assert_eq!(bitwise_xor_row(n_bits, &input), expected(&input), "{input:?}");
                }
            }
        }
        // Random triples, half of them on the table.
        let mut state = u64::from(n_bits);
        for _ in 0..200_000 {
            let word = split_mix(&mut state);
            let a = (word as u32) & (2 * bound - 1);
            let b = ((word >> 32) as u32) & (2 * bound - 1);
            let c = if word >> 63 == 0 { a ^ b } else { a ^ b ^ ((word >> 40) as u32 & 0xff) };
            let input = triple(a, b, c);
            assert_eq!(bitwise_xor_row(n_bits, &input), expected(&input), "{input:?}");
        }
    }
}

#[test]
fn test_row_at_the_corners_of_each_table() {
    for n_bits in N_BITS {
        let max = (1 << n_bits) - 1;
        assert_eq!(bitwise_xor_row(n_bits, &triple(0, 0, 0)), Some(0));
        assert_eq!(bitwise_xor_row(n_bits, &triple(0, max, max)), Some(max));
        assert_eq!(bitwise_xor_row(n_bits, &triple(max, 0, max)), Some(max << n_bits));
        assert_eq!(bitwise_xor_row(n_bits, &triple(max, max, 0)), Some((1 << (2 * n_bits)) - 1));
        // One past the largest operand, in either place, and a wrong XOR.
        assert_eq!(bitwise_xor_row(n_bits, &triple(max + 1, 0, max + 1)), None);
        assert_eq!(bitwise_xor_row(n_bits, &triple(0, max + 1, max + 1)), None);
        assert_eq!(bitwise_xor_row(n_bits, &triple(max, max, 1)), None);
        // The non-canonical representation of zero is not zero.
        assert_eq!(bitwise_xor_row(n_bits, &triple(P, 0, P)), None);
        assert_eq!(bitwise_xor_row(n_bits, &triple(0, 0, P)), None);
    }
}

#[test]
#[should_panic(expected = "is not a row of the bitwise_xor_8 table")]
fn test_an_input_off_the_table_panics_as_the_map_lookup_did() {
    let generator = verify_bitwise_xor_8::ClaimGenerator::new(preprocessed_trace());
    generator.add_input(&triple(1, 2, 4), 0);
}

#[test]
#[should_panic(expected = "is not a row of the bitwise_xor_4 table")]
fn test_an_operand_past_the_table_panics() {
    let generator = verify_bitwise_xor_4::ClaimGenerator::new(preprocessed_trace());
    generator.add_input(&triple(16, 0, 16), 0);
}

#[test]
#[should_panic(expected = "row 0 of the bitwise_xor_4 table is not where it is indexed")]
fn test_a_table_in_another_order_is_refused() {
    let n_bits = 4;
    let n_rows = 1_usize << (2 * n_bits);
    let mask = (1 << n_bits) - 1;
    // The rows reversed: the same triples, at other rows.
    let rows: Vec<usize> = (0..n_rows).rev().collect();
    let lhs: Vec<usize> = rows.iter().map(|row| row >> n_bits).collect();
    let rhs: Vec<usize> = rows.iter().map(|row| row & mask).collect();
    let xor: Vec<usize> = rows.iter().map(|row| (row >> n_bits) ^ (row & mask)).collect();
    assert_bitwise_xor_columns_layout(n_bits, [&lhs, &rhs, &xor]);
}

#[test]
#[should_panic(expected = "the bitwise_xor_4 columns do not all have 256 rows")]
fn test_a_table_of_another_size_is_refused() {
    let column: Vec<usize> = vec![0; 128];
    assert_bitwise_xor_columns_layout(4, [&column, &column, &column]);
}

/// Inputs on the `n_bits` table, packed: mostly uniform, with every 8th packed input one hot row
/// repeated, so that many threads add to the same counters at once.
fn packed_inputs(n_bits: u32, n_packed: usize, seed: u64) -> Vec<[PackedM31; 3]> {
    let mask = (1 << n_bits) - 1;
    let mut state = seed;
    (0..n_packed)
        .map(|index| {
            let lanes: [[M31; 3]; N_LANES] = from_fn(|_| {
                let word = split_mix(&mut state);
                let (a, b) = if index % 8 == 0 {
                    (3 & mask, 5 & mask)
                } else {
                    (word as u32 & mask, (word >> 32) as u32 & mask)
                };
                triple(a, b, a ^ b)
            });
            from_fn(|position| PackedM31::from_array(lanes.map(|lane| lane[position])))
        })
        .collect()
}

/// The multiplicities of `inputs`, counted one at a time through the map.
fn counted_through_the_map(
    map: &HashMap<[M31; 3], usize>,
    inputs: &[[PackedM31; 3]],
    n_rows: usize,
) -> Vec<u32> {
    let mut counts = vec![0_u32; n_rows];
    for packed in inputs {
        for input in packed.unpack() {
            counts[map[&input]] += 1;
        }
    }
    counts
}

fn as_counts(column: MultiplicityCounts) -> Vec<u32> {
    column
        .into_simd_vec()
        .iter()
        .flat_map(|packed| packed.to_array().map(|value| value.0))
        .collect()
}

#[test]
fn test_inputs_added_in_parallel_count_as_through_the_map() {
    let trace = preprocessed_trace();
    let n_packed = 1 << 14;
    macro_rules! check {
        ($component:ident, $n_bits:expr, $relations:expr) => {{
            let map = input_to_row(&trace, $n_bits);
            let inputs: Vec<_> = (0..$relations)
                .map(|relation| packed_inputs($n_bits, n_packed, 1000 * $n_bits + relation))
                .collect();
            // In pools of one thread to sixteen: the counts do not depend on how many threads
            // count, nor on how they split the inputs.
            for n_threads in [1, 2, 4, 16] {
                let generator = $component::ClaimGenerator::new(trace.clone());
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(n_threads)
                    .build()
                    .expect("a thread pool");
                // Each relation's inputs from many threads (`add_packed_inputs` is a rayon
                // loop), both relations at once.
                pool.scope(|scope| {
                    for (relation, relation_inputs) in inputs.iter().enumerate() {
                        let generator = &generator;
                        scope
                            .spawn(move |_| generator.add_packed_inputs(relation_inputs, relation));
                    }
                });
                for (relation, column) in generator.mults.into_iter().enumerate() {
                    let counts = as_counts(column);
                    let expected =
                        counted_through_the_map(&map, &inputs[relation], 1 << (2 * $n_bits));
                    assert_eq!(
                        counts, expected,
                        "bitwise_xor_{} relation {relation}, {n_threads} threads",
                        $n_bits
                    );
                    assert_eq!(
                        counts.iter().map(|count| u64::from(*count)).sum::<u64>(),
                        (n_packed * N_LANES) as u64
                    );
                }
            }
        }};
    }
    check!(verify_bitwise_xor_4, 4, 1);
    check!(verify_bitwise_xor_7, 7, 1);
    check!(verify_bitwise_xor_8, 8, 2);
    check!(verify_bitwise_xor_9, 9, 1);
}
