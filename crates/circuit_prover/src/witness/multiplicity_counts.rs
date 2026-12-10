//! The multiplicity column of a lookup table whose rows are known in advance: how many times each
//! row is looked up.

use std::sync::atomic::{AtomicU32, Ordering};

use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
use stwo::core::fields::m31::{M31, P};
use stwo::prover::backend::simd::conversion::Unpack;
use stwo::prover::backend::simd::m31::{N_LANES, PackedM31};

/// The fewest packed inputs one thread counts into a histogram of its own in
/// [`MultiplicityCounts::add_packed_inputs`]: a call makes at most `packed_inputs.len() /
/// MIN_PACKED_INPUTS_PER_HISTOGRAM + 1` histograms, each as large as the table.
const MIN_PACKED_INPUTS_PER_HISTOGRAM: usize = 1 << 11;

/// The number of lookups of each row of a table, counted from many threads.
///
/// A count is the exact number of lookups of its row, whatever the number of threads and the
/// order they run in: every addition is an atomic add of a positive number, and additions
/// commute. Counts are read only by [`Self::into_simd_vec`], which owns the column, so no read
/// races an addition and `Ordering::Relaxed` is enough.
///
/// A count that would pass `u32::MAX` panics where it is added, and one that is not below the
/// M31 modulus panics where the column is read: neither wraps into another multiplicity.
pub struct MultiplicityCounts {
    counts: Vec<AtomicU32>,
}

impl MultiplicityCounts {
    /// A column of `n_rows` counts, all zero.
    pub fn new(n_rows: usize) -> Self {
        Self { counts: (0..n_rows).map(|_| AtomicU32::new(0)).collect() }
    }

    /// The number of rows of the table.
    pub fn n_rows(&self) -> usize {
        self.counts.len()
    }

    /// Adds one lookup of `row`. Panics if `row` is not a row of the table.
    pub fn increase_at(&self, row: u32) {
        self.add_at(row as usize, 1);
    }

    /// Adds `count` lookups of `row`. Panics if `row` is not a row of the table, or if its count
    /// would pass `u32::MAX`.
    pub fn add_at(&self, row: usize, count: u32) {
        // The count only grows, so if the total ever passes u32::MAX, the addition that crosses it
        // sees a previous value it cannot be added to.
        let previous = self.counts[row].fetch_add(count, Ordering::Relaxed);
        assert!(
            previous.checked_add(count).is_some(),
            "the multiplicity of row {row} overflows u32"
        );
    }

    /// Adds one lookup of the row `row_of` gives for each input of `packed_inputs`, in parallel.
    /// Panics if `row_of` gives a row that is not a row of the table.
    ///
    /// Each thread counts its share of the inputs in a histogram of its own, then adds the
    /// histogram to the column: a thread writes the shared counts once per row it met, not once
    /// per input. Threads that look up the same rows (every padding row of a component looks up
    /// one row) therefore do not contend for them. The counts are those of calling
    /// [`Self::increase_at`] on every input.
    pub fn add_packed_inputs<const N: usize>(
        &self,
        packed_inputs: &[[PackedM31; N]],
        row_of: impl Fn(&[M31; N]) -> u32 + Sync,
    ) {
        // A histogram counts at most all the inputs, so its counts do not overflow.
        assert!(
            packed_inputs.len() <= u32::MAX as usize / N_LANES,
            "more inputs than a u32 counts"
        );
        packed_inputs
            .par_iter()
            .with_min_len(MIN_PACKED_INPUTS_PER_HISTOGRAM)
            .fold(
                || vec![0_u32; self.n_rows()],
                |mut histogram, packed_input| {
                    for input in packed_input.unpack() {
                        histogram[row_of(&input) as usize] += 1;
                    }
                    histogram
                },
            )
            .for_each(|histogram| self.add_histogram(&histogram));
    }

    /// Adds `histogram[row]` lookups of every `row`. Panics if `histogram` is not as long as the
    /// table.
    fn add_histogram(&self, histogram: &[u32]) {
        assert_eq!(histogram.len(), self.n_rows(), "a histogram of another table");
        for (row, count) in histogram.iter().enumerate() {
            if *count != 0 {
                self.add_at(row, *count);
            }
        }
    }

    /// The counts as a packed M31 column: row `r` is lane `r % N_LANES` of element `r / N_LANES`,
    /// and the lanes past the last row are zero. Panics if a count is not below the M31 modulus.
    pub fn into_simd_vec(self) -> Vec<PackedM31> {
        let counts: Vec<u32> = self.counts.into_iter().map(AtomicU32::into_inner).collect();
        counts
            .chunks(N_LANES)
            .enumerate()
            .map(|(packed_row, chunk)| {
                PackedM31::from_array(std::array::from_fn(|lane| {
                    let count = chunk.get(lane).copied().unwrap_or(0);
                    assert!(
                        count < P,
                        "the multiplicity of row {} is not below the M31 modulus",
                        packed_row * N_LANES + lane
                    );
                    M31::from_u32_unchecked(count)
                }))
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "multiplicity_counts_test.rs"]
mod multiplicity_counts_test;
