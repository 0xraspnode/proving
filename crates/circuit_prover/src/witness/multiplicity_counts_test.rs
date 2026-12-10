//! `MultiplicityCounts`: the counts are those of counting the inputs one by one, for every number
//! of threads and under contention; they are the column `AtomicMultiplicityColumn` gives; and a
//! count that does not fit panics instead of wrapping.

use rayon::ThreadPoolBuilder;
use stwo::core::fields::m31::{M31, P};
use stwo::prover::backend::simd::m31::{N_LANES, PackedM31};
use stwo_cairo_prover::witness::utils::AtomicMultiplicityColumn;

use super::MultiplicityCounts;

/// The sizes of the thread pools every counting test runs in.
const THREAD_COUNTS: [usize; 6] = [1, 2, 3, 4, 8, 16];

/// Runs `operation` in a rayon pool of `n_threads` threads.
fn in_pool<R: Send>(n_threads: usize, operation: impl FnOnce() -> R + Send) -> R {
    ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .expect("a thread pool")
        .install(operation)
}

/// A deterministic stream of 64-bit values (SplitMix64).
fn split_mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `n_inputs` rows below `n_rows`, a quarter of them row 0, as a component's padding is.
fn random_rows(n_inputs: usize, n_rows: u32, seed: u64) -> Vec<u32> {
    let mut state = seed;
    (0..n_inputs)
        .map(|_| {
            let word = split_mix(&mut state);
            if word >> 62 == 0 { 0 } else { (word as u32) % n_rows }
        })
        .collect()
}

/// `rows`, whose number is a multiple of `N_LANES`, as packed one-element inputs.
fn packed(rows: &[u32]) -> Vec<[PackedM31; 1]> {
    rows.chunks_exact(N_LANES)
        .map(|chunk| [PackedM31::from_array(std::array::from_fn(|lane| M31::from(chunk[lane])))])
        .collect()
}

/// The row of a one-element input: its value.
fn row_of(input: &[M31; 1]) -> u32 {
    input[0].0
}

/// The counts of `rows`, counted one by one.
fn counted_one_by_one(rows: &[u32], n_rows: usize) -> Vec<u32> {
    let mut counts = vec![0_u32; n_rows];
    for row in rows {
        counts[*row as usize] += 1;
    }
    counts
}

/// The column's counts, row by row, without the lanes past the last row.
fn read(counts: MultiplicityCounts) -> Vec<u32> {
    let n_rows = counts.n_rows();
    let mut values: Vec<u32> = counts
        .into_simd_vec()
        .iter()
        .flat_map(|packed| packed.to_array().map(|value| value.0))
        .collect();
    assert!(values[n_rows..].iter().all(|value| *value == 0), "a lane past the last row is not 0");
    values.truncate(n_rows);
    values
}

#[test]
fn test_counts_are_those_of_counting_one_by_one_for_every_thread_count() {
    // A table of 256 rows, which every thread hits everywhere, and one of 2^18 rows.
    for (n_rows, n_inputs) in [(1_u32 << 8, 1_usize << 18), (1 << 18, 1 << 19)] {
        let rows = random_rows(n_inputs, n_rows, u64::from(n_rows));
        let expected = counted_one_by_one(&rows, n_rows as usize);
        let inputs = packed(&rows);
        for n_threads in THREAD_COUNTS {
            // Three times each: the threads split the inputs differently from run to run.
            for _ in 0..3 {
                let counts = MultiplicityCounts::new(n_rows as usize);
                in_pool(n_threads, || counts.add_packed_inputs(&inputs, row_of));
                assert_eq!(read(counts), expected, "{n_rows} rows, {n_threads} threads");
            }
        }
    }
}

#[test]
fn test_every_thread_on_one_row_counts_every_input() {
    let (n_rows, n_inputs) = (1_usize << 8, 1_usize << 20);
    let inputs = packed(&vec![7; n_inputs]);
    for n_threads in THREAD_COUNTS {
        let counts = MultiplicityCounts::new(n_rows);
        in_pool(n_threads, || counts.add_packed_inputs(&inputs, row_of));
        let mut expected = vec![0; n_rows];
        expected[7] = n_inputs as u32;
        assert_eq!(read(counts), expected, "{n_threads} threads");
    }
}

#[test]
fn test_calls_at_once_and_single_lookups_add_up() {
    let n_rows = 1_u32 << 10;
    let lists: Vec<Vec<u32>> =
        (0..6).map(|seed| random_rows(1 << 16, n_rows, 100 + seed)).collect();
    let singles = random_rows(1 << 14, n_rows, 7);
    let counts = MultiplicityCounts::new(n_rows as usize);
    in_pool(16, || {
        rayon::scope(|scope| {
            for list in &lists {
                let counts = &counts;
                scope.spawn(move |_| counts.add_packed_inputs(&packed(list), row_of));
            }
            // Single lookups from threads outside the pool, while the lists are counted.
            std::thread::scope(|threads| {
                for part in singles.chunks(1 << 12) {
                    let counts = &counts;
                    threads.spawn(move || part.iter().for_each(|row| counts.increase_at(*row)));
                }
            });
        });
    });
    let every_row: Vec<u32> = lists.iter().flatten().chain(&singles).copied().collect();
    assert_eq!(read(counts), counted_one_by_one(&every_row, n_rows as usize));
}

#[test]
fn test_no_input_one_input_and_the_first_and_last_rows() {
    let n_rows = 48;
    let counts = MultiplicityCounts::new(n_rows);
    counts.add_packed_inputs(&[] as &[[PackedM31; 1]], row_of);
    assert_eq!(read(counts), vec![0; n_rows]);

    // One packed input: the first row, the last row, and fourteen of row 20.
    let mut rows = vec![20; N_LANES];
    rows[0] = 0;
    rows[N_LANES - 1] = n_rows as u32 - 1;
    let counts = MultiplicityCounts::new(n_rows);
    counts.add_packed_inputs(&packed(&rows), row_of);
    counts.increase_at(0);
    counts.increase_at(n_rows as u32 - 1);
    let mut expected = vec![0; n_rows];
    (expected[0], expected[20], expected[n_rows - 1]) = (2, 14, 2);
    assert_eq!(read(counts), expected);
}

#[test]
fn test_a_table_that_is_not_whole_packed_rows_ends_in_zero_lanes() {
    let n_rows = N_LANES + 4;
    let counts = MultiplicityCounts::new(n_rows);
    counts.add_at(n_rows - 1, 5);
    let column = counts.into_simd_vec();
    assert_eq!(column.len(), 2);
    let mut last = [0; N_LANES];
    last[3] = 5;
    assert_eq!(column[0].to_array().map(|value| value.0), [0; N_LANES]);
    assert_eq!(column[1].to_array().map(|value| value.0), last);
}

#[test]
fn test_the_column_is_the_one_the_atomic_column_gives() {
    let n_rows = 1_u32 << 12;
    let rows = random_rows(1 << 17, n_rows, 3);
    let atomic_column = AtomicMultiplicityColumn::new(n_rows as usize);
    rows.iter().for_each(|row| atomic_column.increase_at(*row));
    let counts = MultiplicityCounts::new(n_rows as usize);
    in_pool(8, || counts.add_packed_inputs(&packed(&rows), row_of));
    let expected: Vec<[M31; N_LANES]> =
        atomic_column.into_simd_vec().iter().map(|packed| packed.to_array()).collect();
    let column: Vec<[M31; N_LANES]> =
        counts.into_simd_vec().iter().map(|packed| packed.to_array()).collect();
    assert_eq!(column, expected);
}

#[test]
#[should_panic(expected = "index out of bounds: the len is 32 but the index is 32")]
fn test_a_row_past_the_table_panics_and_writes_nothing() {
    let counts = MultiplicityCounts::new(32);
    counts.add_packed_inputs(&packed(&[32; N_LANES]), row_of);
}

#[test]
#[should_panic(expected = "index out of bounds: the len is 32 but the index is 32")]
fn test_a_single_lookup_past_the_table_panics() {
    MultiplicityCounts::new(32).increase_at(32);
}

#[test]
fn test_a_count_reaches_the_largest_u32() {
    let counts = MultiplicityCounts::new(N_LANES);
    counts.add_at(3, u32::MAX - N_LANES as u32);
    // Sixteen more lookups of row 3 make exactly u32::MAX.
    counts.add_packed_inputs(&packed(&[3; N_LANES]), row_of);
    counts.add_at(2, P - 1);
    assert_eq!(counts.counts[3].load(std::sync::atomic::Ordering::Relaxed), u32::MAX);
    assert_eq!(counts.counts[2].load(std::sync::atomic::Ordering::Relaxed), P - 1);
}

#[test]
#[should_panic(expected = "the multiplicity of row 3 overflows u32")]
fn test_a_single_lookup_past_the_largest_u32_panics() {
    let counts = MultiplicityCounts::new(N_LANES);
    counts.add_at(3, u32::MAX);
    counts.increase_at(3);
}

#[test]
#[should_panic(expected = "the multiplicity of row 3 overflows u32")]
fn test_a_histogram_past_the_largest_u32_panics() {
    let counts = MultiplicityCounts::new(N_LANES);
    counts.add_at(3, u32::MAX - N_LANES as u32 + 1);
    counts.add_packed_inputs(&packed(&[3; N_LANES]), row_of);
}

#[test]
fn test_the_largest_multiplicity_is_one_below_the_modulus() {
    let counts = MultiplicityCounts::new(N_LANES);
    counts.add_at(5, P - 1);
    assert_eq!(read(counts)[5], P - 1);
}

#[test]
#[should_panic(expected = "the multiplicity of row 21 is not below the M31 modulus")]
fn test_a_multiplicity_of_the_modulus_panics() {
    let counts = MultiplicityCounts::new(2 * N_LANES);
    counts.add_at(21, P);
    counts.into_simd_vec();
}
