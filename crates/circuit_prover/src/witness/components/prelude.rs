pub use std::array::from_fn;
pub use std::collections::HashMap;
pub use std::simd::num::{SimdInt, SimdUint};
pub use std::simd::{Simd, u32x16};
pub use std::sync::Arc;
pub use std::sync::atomic::{AtomicU32, Ordering};

pub use circuit_common::Qm31OpsTraceGenerator;
pub use circuit_common::preprocessed::PreProcessedTrace;
pub use circuit_verifier::circuit_claim::{ClaimedSum, ComponentLogSize};
pub use circuit_verifier::relations;
pub use itertools::{Itertools, multizip};
pub use num_traits::{One, Zero};
pub use rayon::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator,
};
pub use stwo::core::fields::m31::M31;
pub use stwo::core::fields::qm31::{QM31, SecureField};
pub use stwo::core::poly::circle::CanonicCoset;
pub use stwo::core::vcs_lifted::blake2_merkle::Blake2sM31MerkleChannel;
pub use stwo::prover::TreeBuilder;
pub use stwo::prover::backend::Col;
pub use stwo::prover::backend::simd::SimdBackend;
pub use stwo::prover::backend::simd::column::BaseColumn;
pub use stwo::prover::backend::simd::conversion::{Pack, Unpack};
pub use stwo::prover::backend::simd::m31::{LOG_N_LANES, N_LANES, PackedM31};
pub use stwo::prover::backend::simd::qm31::PackedQM31;
pub use stwo::prover::poly::BitReversedOrder;
pub use stwo::prover::poly::circle::CircleEvaluation;
pub use stwo_air_utils::trace::component_trace::ComponentTrace;
pub use stwo_air_utils_derive::{IterMut, ParIterMut, Uninitialized};
pub use stwo_cairo_common::preprocessed_columns::blake::{
    BLAKE_SIGMA, BLAKE_SIGMA_TABLE, N_BLAKE_ROUNDS, N_BLAKE_SIGMA_COLS, sigma, sigma_m31,
};
pub use stwo_cairo_common::preprocessed_columns::preprocessed_trace::{PreProcessedColumn, Seq};
pub use stwo_cairo_common::prover_types::cpu::{UInt16, UInt32};
pub use stwo_cairo_common::prover_types::simd::{
    PackedBool, PackedM31Type, PackedUInt16, PackedUInt32, SIMD_ENUMERATION_0,
};
pub use stwo_cairo_prover::witness::fast_deduction::blake::{
    G_STATE_INDICES, PackedBlakeRoundSigma, PackedTripleXor32,
};
pub use stwo_cairo_prover::witness::utils::{AtomicMultiplicityColumn, Enabler};
pub use stwo_constraint_framework::preprocessed_columns::PreProcessedColumnId;
pub use stwo_constraint_framework::{LogupTraceGenerator, Relation};

pub use crate::witness::multiplicity_counts::MultiplicityCounts;
pub use crate::witness::utils::pack_values;

const NUM_INPUT_WORDS_G: usize = 6;
const NUM_OUTPUT_WORDS_G: usize = 4;

/// Local shim for stwo-cairo's `PackedBlakeG` with a public `blake_g` method
/// (upstream keeps it private).
#[derive(Debug)]
pub struct PackedBlakeG {}

impl PackedBlakeG {
    pub fn deduce_output(
        input: [PackedUInt32; NUM_INPUT_WORDS_G],
    ) -> [PackedUInt32; NUM_OUTPUT_WORDS_G] {
        PackedBlakeG::blake_g(input.map(|x| x.simd)).map(|simd| PackedUInt32 { simd })
    }

    pub fn blake_g(input: [u32x16; NUM_INPUT_WORDS_G]) -> [u32x16; NUM_OUTPUT_WORDS_G] {
        let [mut a, mut b, mut c, mut d, m0, m1] = input;

        a = a + b + m0;
        d ^= a;
        d = (d >> 16) | (d << (u32::BITS - 16));

        c += d;
        b ^= c;
        b = (b >> 12) | (b << (u32::BITS - 12));

        a = a + b + m1;
        d ^= a;
        d = (d >> 8) | (d << (u32::BITS - 8));

        c += d;
        b ^= c;
        b = (b >> 7) | (b << (u32::BITS - 7));

        [a, b, c, d]
    }
}

/// Create the input_to_row map used in const-size components.
///
/// `preprocessed_trace` - The preprocessed trace.
/// `column_ids` - PreProcessedColumnId for each input column of the component.
///
/// Returns a mapping from input tuple to its row number. Used to find
/// out which multiplicity value to update for a given input.
pub fn make_input_to_row<const N: usize>(
    preprocessed_trace: &PreProcessedTrace,
    column_ids: [PreProcessedColumnId; N],
) -> HashMap<[M31; N], usize> {
    let mut result: HashMap<[M31; N], usize> = HashMap::new();

    let columns = column_ids.iter().map(|id| preprocessed_trace.get_column(id)).collect_vec();
    let log_size = columns[0].len().ilog2();
    assert!(
        columns.iter().all(|c| c.len().ilog2() == log_size),
        "input_to_row columns of different sizes"
    );

    for packed_row in 0..(1 << (log_size - LOG_N_LANES)) {
        let row_offset = packed_row * N_LANES;
        for i in 0..N_LANES {
            let key: [M31; N] = columns
                .iter()
                .map(|column| M31::from(column[row_offset + i]))
                .collect_vec()
                .try_into()
                .expect("Unexpected number of column values");
            result.insert(key, row_offset + i);
        }
    }

    result
}

/// The row of `input` in the `bitwise_xor_{n_bits}` table, or `None` if `input` is not a row of
/// that table.
///
/// Row `r` of the table holds `[r >> n_bits, r & (2^n_bits - 1), (r >> n_bits) ^ (r & (2^n_bits -
/// 1))]` for `r` in `0..2^(2 * n_bits)` (`circuit_common::preprocessed`'s `xor_table_columns`), so
/// `[a, b, c]` is a row exactly when `a < 2^n_bits`, `b < 2^n_bits` and `c == a ^ b`, and it is row
/// `(a << n_bits) | b`. This is the row `make_input_to_row` maps it to, found without hashing. A
/// `Some` row is always below `2^(2 * n_bits)`, the table's size.
/// [`assert_bitwise_xor_table_layout`] checks the layout against the preprocessed trace.
#[inline(always)]
pub fn bitwise_xor_row(n_bits: u32, input: &[M31; 3]) -> Option<u32> {
    let [M31(a), M31(b), M31(c)] = *input;
    let bound = 1 << n_bits;
    (a < bound && b < bound && c == a ^ b).then_some((a << n_bits) | b)
}

/// Panics unless the columns `column_ids` of `preprocessed_trace` are the `bitwise_xor_{n_bits}`
/// table that [`bitwise_xor_row`] indexes: `2^(2 * n_bits)` rows, row `r` being the triple that
/// [`bitwise_xor_row`] maps to `r`.
pub fn assert_bitwise_xor_table_layout(
    preprocessed_trace: &PreProcessedTrace,
    n_bits: u32,
    column_ids: &[PreProcessedColumnId; 3],
) {
    let columns = column_ids.each_ref().map(|id| preprocessed_trace.get_column(id).as_slice());
    assert_bitwise_xor_columns_layout(n_bits, columns);
}

/// [`assert_bitwise_xor_table_layout`] on the table's three columns.
pub fn assert_bitwise_xor_columns_layout(n_bits: u32, columns: [&[usize]; 3]) {
    let n_rows = 1_usize << (2 * n_bits);
    assert!(
        columns.iter().all(|column| column.len() == n_rows),
        "the bitwise_xor_{n_bits} columns do not all have {n_rows} rows"
    );
    for row in 0..n_rows {
        let input = columns.map(|column| M31::from(column[row]));
        assert_eq!(
            bitwise_xor_row(n_bits, &input),
            Some(row as u32),
            "row {row} of the bitwise_xor_{n_bits} table is not where it is indexed"
        );
    }
}

pub fn pack_preprocessed_column(column: &[usize]) -> Vec<PackedM31> {
    let values: Vec<M31> = column.par_iter().map(|&v| M31::from(v)).collect();
    pack_values(&values)
}
