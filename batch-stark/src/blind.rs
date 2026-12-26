//! Committed zero-sum blinding of multi-table `lookup_terminals` in ZK mode.
//!
//! # Problem
//!
//! In a multi-table batch STARK with `k >= 2` lookup-participating AIRs, standard LogUp
//! emits each AIR's unblinded cumulative sum `T_j ∈ EF` in `BatchProof::lookup_terminals`
//! and checks `Σ T_j == 0`. Even when the PCS is hiding (`config.is_zk() == 1`), each
//! individual `T_j` leaks a function of AIR `j`'s private lookup multiplicity histogram.
//!
//! # Protocol (Committed Zero-Sum Accumulator Shift)
//!
//! Active **only** when `config.is_zk() == 1` and `k >= 2` AIRs declare lookups:
//!
//! 1. The prover samples uniform random masks `m_0, ..., m_{k-2} ← EF` from OS entropy
//!    (unbiased rejection sampling) and sets `m_{k-1} = -Σ_{j=0}^{k-2} m_j`, so
//!    `Σ_{j=0}^{k-1} m_j = 0`.
//! 2. For each lookup AIR `j` (index `i_j`, trace domain `H_j`), the prover shifts column 0
//!    (the running-sum accumulator) of its permutation trace by `+m_j` on every row:
//!    `S_j[r] = acc_j[r] + m_j`, and emits the blinded terminal `T'_j = T_j + m_j`.
//!    - Row 0 satisfies `S_j(x_0) = m_j` (where `x_0 = H_j.first_point()`).
//!    - Transitions (`S_j[r+1] - S_j[r] - row_sum_j[r] = 0`) and last-row terminal binding
//!      (`T'_j - S_j[N_j-1] - row_sum_j[N_j-1] = 0`) still hold, telescoping to
//!      `T'_j - S_j(x_0) = T_j`.
//!    - Under `HidingFriPcs`, the committed polynomial is
//!      `S̃_j(X) = S_{j, H_j}(X) + Z_{H_j}(X) · R_j(X)` with `deg(S̃_j) < 2 N_j` and
//!      `S̃_j(x_0) = m_j`.
//! 3. Let `i*` be the canonical anchor instance among lookup AIRs with maximum trace degree
//!    `N* = max_j N_j` (first index on ties).
//!    - Non-anchor lookup AIRs omit the row-0 constraint `is_first_row * acc = 0`.
//!    - The anchor AIR `i*` replaces `is_first_row * S̃_{i*}(X) = 0` with the cross-table
//!      zero-sum boundary constraint:
//!      `is_first_row_{H*}(X) · (Σ_{j=0}^{k-1} S̃_j(X)) = 0 (mod Z_{H*}(X))`.
//!      Because `is_first_row_{H*}(X) / Z_{H*}(X) = x_0 / (X - x_0)` and
//!      `deg(Σ S̃_j) < 2 N* <= |quotient_domain_{i*}|`, this quotient is a valid
//!      low-degree polynomial **if and only if** `Σ_{j=0}^{k-1} S̃_j(x_0) = 0`.
//! 4. The verifier checks all per-AIR quotient identities (including the anchor's cross-table
//!    row-0 sum using the already-opened `permutation_local[0]` values of every lookup AIR)
//!    and `Σ_{j=0}^{k-1} T'_j == 0`.
//!
//! # Soundness
//!
//! Telescoping each lookup AIR's transition + last-row constraints yields
//! `T'_j - S̃_j(x_0) = T_j`. Summing over all `j` gives
//! `Σ T_j = Σ T'_j - Σ S̃_j(x_0) = 0 - 0 = 0`. A cheating prover with `Σ T_j = Δ ≠ 0`
//! who chooses `Σ m_j = -Δ` to pass `Σ T'_j = 0` necessarily has `Σ S̃_j(x_0) = -Δ ≠ 0`,
//! which fails the anchor instance's row-0 quotient divisibility check.

use alloc::vec::Vec;
use core::cmp::Reverse;

use p3_air::{Air, ExtensionBuilder, PermutationAirBuilder, WindowAccess};
use p3_field::{ExtensionField, Field, PrimeCharacteristicRing, PrimeField64};
use p3_lookup::logup::LogUpGadget;
use p3_lookup::{Lookup, LookupError, LookupProtocol, LookupTerminal};
use p3_matrix::dense::RowMajorMatrix;

/// Role an AIR instance plays in blinded lookup-terminal checking.
#[derive(Clone, Copy, Debug)]
pub(crate) enum BlindedRole<E> {
    /// Standard unblinded LogUp (`is_zk() == 0`, `< 2` lookup tables, or AIR has no lookups).
    Standard,
    /// Blinded multi-table ZK mode, non-anchor lookup AIR: omits `when_first_row(acc[0] == 0)`.
    NonAnchor,
    /// Blinded multi-table ZK mode, anchor lookup AIR: enforces
    /// `when_first_row(acc[0] + other_acc_sum == 0)`.
    Anchor { other_acc_sum: E },
}

/// Prover-side role tag for blinded lookup quotient evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProverBlindMode {
    NonAnchor,
    Anchor,
}

/// Symbolic/layout-compatible `LookupProtocol` adapter for non-anchor blinded lookup AIRs.
///
/// Identical to [`LogUpGadget`] except [`LookupProtocol::eval_accumulator`] omits the
/// `when_first_row().assert_zero_ext(acc_local)` constraint so `get_constraint_layout`
/// computes the exact constraint count and `alpha` power decomposition matching the verifier.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BlindedNonAnchorGadget;

impl LookupProtocol for BlindedNonAnchorGadget {
    fn num_challenges(&self) -> usize {
        LogUpGadget::new().num_challenges()
    }

    fn eval_fraction<AB: PermutationAirBuilder>(&self, builder: &mut AB, lookup: &Lookup<AB::F>) {
        LogUpGadget::new().eval_fraction(builder, lookup);
    }

    fn eval_accumulator<AB: PermutationAirBuilder>(
        &self,
        builder: &mut AB,
        lookups: &[Lookup<AB::F>],
        terminal: AB::ExprEF,
    ) {
        eval_accumulator_blinded(builder, lookups, terminal, None);
    }

    fn generate_permutation<F: Field, EF: ExtensionField<F>>(
        &self,
        main: &RowMajorMatrix<F>,
        preprocessed: &Option<RowMajorMatrix<F>>,
        public_values: &[F],
        lookups: &[Lookup<F>],
        challenges: &[EF],
    ) -> (RowMajorMatrix<EF>, Option<LookupTerminal<EF>>) {
        LogUpGadget::new().generate_permutation(
            main,
            preprocessed,
            public_values,
            lookups,
            challenges,
        )
    }

    fn verify_terminal_sum<EF: Field>(
        &self,
        terminals: &[Option<LookupTerminal<EF>>],
    ) -> Result<(), LookupError> {
        LogUpGadget::new().verify_terminal_sum(terminals)
    }

    fn constraint_degree<F: Field>(&self, lookup: &Lookup<F>) -> usize {
        LogUpGadget::new().constraint_degree(lookup)
    }
}

/// Evaluate AIR and lookup constraints under the specified [`BlindedRole`].
///
/// - [`BlindedRole::Standard`] delegates directly to [`LogUpGadget::eval_air_and_lookups`].
/// - [`BlindedRole::NonAnchor`] omits the row-0 accumulator anchor constraint.
/// - [`BlindedRole::Anchor`] replaces the row-0 accumulator anchor constraint with
///   `when_first_row().assert_zero_ext(acc_local + other_acc_sum)`.
pub(crate) fn eval_air_and_lookups_blinded<AB, A>(
    lookup_gadget: &LogUpGadget,
    air: &A,
    builder: &mut AB,
    lookups: &[Lookup<AB::F>],
    role: BlindedRole<AB::ExprEF>,
) where
    AB: PermutationAirBuilder,
    A: Air<AB>,
{
    match role {
        BlindedRole::Standard => {
            lookup_gadget.eval_air_and_lookups(air, builder, lookups);
        }
        BlindedRole::NonAnchor => {
            air.eval(builder);
            if !lookups.is_empty() {
                eval_all_blinded(lookup_gadget, builder, lookups, None);
            } else {
                assert_eq!(
                    0,
                    builder.permutation_values().len(),
                    "permutation values count mismatch"
                );
            }
        }
        BlindedRole::Anchor { other_acc_sum } => {
            air.eval(builder);
            if !lookups.is_empty() {
                eval_all_blinded(lookup_gadget, builder, lookups, Some(other_acc_sum));
            } else {
                assert_eq!(
                    0,
                    builder.permutation_values().len(),
                    "permutation values count mismatch"
                );
            }
        }
    }
}

fn eval_all_blinded<AB: PermutationAirBuilder>(
    lookup_gadget: &LogUpGadget,
    builder: &mut AB,
    lookups: &[Lookup<AB::F>],
    anchor_other_acc_sum: Option<AB::ExprEF>,
) {
    assert_eq!(
        1,
        builder.permutation_values().len(),
        "permutation values count mismatch"
    );
    let terminal: AB::ExprEF = builder.permutation_values()[0].clone().into();

    for lookup in lookups {
        lookup_gadget.eval_fraction(builder, lookup);
    }

    eval_accumulator_blinded(builder, lookups, terminal, anchor_other_acc_sum);
}

fn eval_accumulator_blinded<AB: PermutationAirBuilder>(
    builder: &mut AB,
    lookups: &[Lookup<AB::F>],
    terminal: AB::ExprEF,
    anchor_other_acc_sum: Option<AB::ExprEF>,
) {
    let acc_local: AB::ExprEF;
    let acc_next: AB::ExprEF;
    let row_sum: AB::ExprEF;
    {
        let permutation = builder.permutation();
        assert!(
            permutation.current_slice().len() > lookups.len(),
            "Permutation trace has insufficient width"
        );
        acc_local = permutation.current(0).unwrap().into();
        acc_next = permutation.next(0).unwrap().into();
        row_sum = lookups.iter().fold(AB::ExprEF::ZERO, |sum, lookup| {
            sum + permutation.current(lookup.column + 1).unwrap().into()
        });
    }

    if let Some(other_acc_sum) = anchor_other_acc_sum {
        builder
            .when_first_row()
            .assert_zero_ext(acc_local.clone() + other_acc_sum);
    }

    builder
        .when_transition()
        .assert_zero_ext(acc_next - acc_local.clone() - row_sum.clone());

    builder
        .when_last_row()
        .assert_zero_ext(terminal - acc_local - row_sum);
}

/// Select the canonical anchor AIR index for blinded lookup-terminal zero-sum checking.
///
/// Picks the lookup AIR with the largest extended degree (breaking ties by smallest instance
/// index), guaranteeing `deg(S̃_j) < 2 N_j <= 2 N_anchor <= |quotient_domain_anchor|` for
/// every lookup AIR `j`.
///
/// Returns `None` unless `is_zk == 1` and `lookup_instances.len() >= 2`.
pub(crate) fn select_anchor_instance(
    is_zk: usize,
    lookup_instances: &[usize],
    log_ext_degrees: &[usize],
) -> Option<usize> {
    if is_zk != 1 || lookup_instances.len() < 2 {
        return None;
    }
    lookup_instances
        .iter()
        .copied()
        .max_by_key(|&i| (log_ext_degrees[i], Reverse(i)))
}

/// Sample one uniform base-field element using exact rejection sampling (zero modulo bias).
pub(crate) fn sample_uniform_field<F: PrimeField64>(mut next_u64: impl FnMut() -> u64) -> F {
    let order = F::ORDER_U64;
    let bits = 64 - (order - 1).leading_zeros();
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    loop {
        let candidate = next_u64() & mask;
        if candidate < order {
            return F::from_u64(candidate);
        }
    }
}

/// Sample one uniform extension-field element from `next_u64` with zero modulo bias.
pub(crate) fn sample_uniform_challenge<F: PrimeField64, EF: ExtensionField<F>>(
    next_u64: &mut impl FnMut() -> u64,
) -> EF {
    EF::from_basis_coefficients_fn(|_| sample_uniform_field::<F>(&mut *next_u64))
}

/// Sample `count >= 2` random extension-field masks whose sum is `EF::ZERO`.
pub(crate) fn sample_zero_sum_masks_with<F: PrimeField64, EF: ExtensionField<F>>(
    count: usize,
    mut next_u64: impl FnMut() -> u64,
) -> Vec<EF> {
    assert!(count >= 2, "zero-sum blinding requires at least 2 tables");
    let mut masks = Vec::with_capacity(count);
    let mut sum = EF::ZERO;
    for _ in 0..count - 1 {
        let m = sample_uniform_challenge::<F, EF>(&mut next_u64);
        sum += m;
        masks.push(m);
    }
    masks.push(-sum);
    debug_assert!(masks.iter().copied().sum::<EF>().is_zero());
    masks
}

/// Sample `count >= 2` zero-sum random extension-field masks from OS entropy (`getrandom`).
pub(crate) fn sample_zero_sum_masks_os<F: PrimeField64, EF: ExtensionField<F>>(
    count: usize,
) -> Vec<EF> {
    sample_zero_sum_masks_with::<F, EF>(count, || {
        let mut buf = [0u8; 8];
        getrandom::fill(&mut buf).expect("OS CSPRNG unavailable for ZK lookup terminal blinding");
        u64::from_le_bytes(buf)
    })
}

#[cfg(test)]
mod tests {
    use p3_baby_bear::BabyBear;
    use p3_field::extension::BinomialExtensionField;
    use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;

    type F = BabyBear;
    type EF = BinomialExtensionField<F, 4>;

    #[test]
    fn zero_sum_masks_sum_to_zero_and_vary() {
        for count in [2, 3, 5] {
            let masks_a = sample_zero_sum_masks_os::<F, EF>(count);
            let masks_b = sample_zero_sum_masks_os::<F, EF>(count);
            assert_eq!(masks_a.len(), count);
            assert_eq!(masks_b.len(), count);
            assert_eq!(masks_a.iter().copied().sum::<EF>(), EF::ZERO);
            assert_eq!(masks_b.iter().copied().sum::<EF>(), EF::ZERO);
            assert_ne!(masks_a, masks_b);
        }
    }

    #[test]
    fn zero_sum_masks_deterministic_helper_is_unbiased_and_reproducible() {
        let mut rng1 = SmallRng::seed_from_u64(42);
        let mut rng2 = SmallRng::seed_from_u64(42);
        let m1 = sample_zero_sum_masks_with::<F, EF>(4, || rng1.random::<u64>());
        let m2 = sample_zero_sum_masks_with::<F, EF>(4, || rng2.random::<u64>());
        assert_eq!(m1, m2);
        assert_eq!(m1.iter().copied().sum::<EF>(), EF::ZERO);
        assert!(m1.iter().all(|m| !BasedVectorSpace::<F>::as_basis_coefficients_slice(m).is_empty()));
    }

    #[test]
    fn anchor_selection_prefers_tallest_then_smallest_index() {
        assert_eq!(select_anchor_instance(0, &[0, 1], &[6, 7]), None);
        assert_eq!(select_anchor_instance(1, &[0], &[6]), None);
        assert_eq!(select_anchor_instance(1, &[0, 1], &[6, 6]), Some(0));
        assert_eq!(select_anchor_instance(1, &[0, 1, 2], &[6, 8, 8]), Some(1));
        assert_eq!(select_anchor_instance(1, &[1, 3], &[9, 5, 10, 7]), Some(3));
    }
}
