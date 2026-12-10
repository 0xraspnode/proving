#![allow(unused_parens)]
use crate::circuit_air::components::verify_bitwise_xor_8::{
    Claim, InteractionClaim, LOG_SIZE, N_TRACE_COLUMNS,
};
use crate::witness::components::prelude::*;

/// Bits of each XOR operand: the table has 2^(2 * N_BITS) = 2^LOG_SIZE rows.
const N_BITS: u32 = LOG_SIZE / 2;
const _: () = assert!(N_BITS == 8 && 2 * N_BITS == LOG_SIZE);

pub type InputType = [M31; 3];
pub type PackedInputType = [PackedM31; 3];

pub struct ClaimGenerator {
    pub mults: [MultiplicityCounts; 2],
    preprocessed_trace: Arc<PreProcessedTrace>,
}

impl ClaimGenerator {
    pub fn new(preprocessed_trace: Arc<PreProcessedTrace>) -> Self {
        let mults = from_fn(|_| MultiplicityCounts::new(1 << LOG_SIZE));
        let column_ids = [
            PreProcessedColumnId { id: "bitwise_xor_8_0".to_owned() },
            PreProcessedColumnId { id: "bitwise_xor_8_1".to_owned() },
            PreProcessedColumnId { id: "bitwise_xor_8_2".to_owned() },
        ];
        assert_bitwise_xor_table_layout(&preprocessed_trace, N_BITS, &column_ids);

        Self { mults, preprocessed_trace }
    }

    pub fn write_trace(
        self,
    ) -> (ComponentTrace<N_TRACE_COLUMNS>, Claim, InteractionClaimGenerator) {
        let mults = self.mults.into_iter().map(|v| v.into_simd_vec()).collect::<Vec<_>>();

        let (trace, lookup_data) = write_trace_simd(&self.preprocessed_trace, mults);

        (trace, Claim {}, InteractionClaimGenerator { lookup_data })
    }

    pub fn add_input(&self, input: &InputType, relation_index: usize) {
        self.mults[relation_index].increase_at(Self::row(input));
    }

    pub fn add_packed_inputs(&self, packed_inputs: &[PackedInputType], relation_index: usize) {
        self.mults[relation_index].add_packed_inputs(packed_inputs, Self::row);
    }

    /// The row of `input` in the table. Panics if `input` is not a row of it.
    fn row(input: &InputType) -> u32 {
        // A row is below 2^(2 * N_BITS) = 2^LOG_SIZE, the length of each multiplicity column.
        bitwise_xor_row(N_BITS, input)
            .unwrap_or_else(|| panic!("{input:?} is not a row of the bitwise_xor_8 table"))
    }
}

#[allow(clippy::useless_conversion)]
#[allow(unused_variables)]
#[allow(clippy::double_parens)]
#[allow(non_snake_case)]
fn write_trace_simd(
    preprocessed_trace: &PreProcessedTrace,
    mults: Vec<Vec<PackedM31>>,
) -> (ComponentTrace<N_TRACE_COLUMNS>, LookupData) {
    let log_n_packed_rows = LOG_SIZE - LOG_N_LANES;
    let (mut trace, mut lookup_data) = unsafe {
        (
            ComponentTrace::<N_TRACE_COLUMNS>::uninitialized(LOG_SIZE),
            LookupData::uninitialized(log_n_packed_rows),
        )
    };

    let relation_id = PackedM31::broadcast(M31::from(112558620));
    let relation_id_b = PackedM31::broadcast(M31::from(521092554));
    let bitwise_xor_8_0 =
        preprocessed_trace.get_column(&PreProcessedColumnId { id: "bitwise_xor_8_0".to_owned() });
    let bitwise_xor_8_1 =
        preprocessed_trace.get_column(&PreProcessedColumnId { id: "bitwise_xor_8_1".to_owned() });
    let bitwise_xor_8_2 =
        preprocessed_trace.get_column(&PreProcessedColumnId { id: "bitwise_xor_8_2".to_owned() });
    let bitwise_xor_8_0 = pack_preprocessed_column(bitwise_xor_8_0);
    let bitwise_xor_8_1 = pack_preprocessed_column(bitwise_xor_8_1);
    let bitwise_xor_8_2 = pack_preprocessed_column(bitwise_xor_8_2);

    (trace.par_iter_mut(), lookup_data.par_iter_mut()).into_par_iter().enumerate().for_each(
        |(row_index, (row, lookup_data))| {
            let bitwise_xor_8_0 = bitwise_xor_8_0[row_index];
            let bitwise_xor_8_1 = bitwise_xor_8_1[row_index];
            let bitwise_xor_8_2 = bitwise_xor_8_2[row_index];
            *lookup_data.verify_bitwise_xor_8_0 =
                [relation_id, bitwise_xor_8_0, bitwise_xor_8_1, bitwise_xor_8_2];
            *lookup_data.verify_bitwise_xor_8_b_0 =
                [relation_id_b, bitwise_xor_8_0, bitwise_xor_8_1, bitwise_xor_8_2];
            let mult = &mults[0];
            let mult_at_row = *mult.get(row_index).unwrap_or(&PackedM31::zero());
            *row[0] = mult_at_row;
            *lookup_data.mults_0 = mult_at_row;
            let mult = &mults[1];
            let mult_at_row = *mult.get(row_index).unwrap_or(&PackedM31::zero());
            *row[1] = mult_at_row;
            *lookup_data.mults_1 = mult_at_row;
        },
    );

    (trace, lookup_data)
}

#[derive(Uninitialized, IterMut, ParIterMut)]
struct LookupData {
    verify_bitwise_xor_8_0: Vec<[PackedM31; 4]>,
    verify_bitwise_xor_8_b_0: Vec<[PackedM31; 4]>,
    mults_0: Vec<PackedM31>,
    mults_1: Vec<PackedM31>,
}

pub struct InteractionClaimGenerator {
    lookup_data: LookupData,
}
impl InteractionClaimGenerator {
    pub fn write_interaction_trace(
        self,
        common_lookup_elements: &relations::CommonLookupElements,
    ) -> (Vec<CircleEvaluation<SimdBackend, M31, BitReversedOrder>>, InteractionClaim) {
        let mut logup_gen = unsafe { LogupTraceGenerator::uninitialized(LOG_SIZE) };

        // Sum logup terms in pairs.
        let mut col_gen = logup_gen.new_col();
        (
            col_gen.par_iter_mut(),
            &self.lookup_data.verify_bitwise_xor_8_0,
            &self.lookup_data.verify_bitwise_xor_8_b_0,
            self.lookup_data.mults_0,
            self.lookup_data.mults_1,
        )
            .into_par_iter()
            .for_each(|(writer, values0, values1, mults_0, mults_1)| {
                let denom0: PackedQM31 = common_lookup_elements.combine(values0);
                let denom1: PackedQM31 = common_lookup_elements.combine(values1);
                writer.write_frac(-(denom0 * mults_1 + denom1 * mults_0), denom0 * denom1);
            });
        col_gen.finalize_col();

        let (trace, claimed_sum) = logup_gen.finalize_last();

        (trace, InteractionClaim { claimed_sum })
    }
}
