//! Integration tests for committed zero-sum blinding of `lookup_terminals`
//! in `p3-batch-stark` when `config.is_zk() == 1` and there are `>= 2` lookup tables.

use std::collections::BTreeSet;

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_baby_bear::{BabyBear, Poseidon2BabyBear};
use p3_batch_stark::{ProverData, StarkGenericConfig, StarkInstance, prove_batch, verify_batch};
use p3_challenger::DuplexChallenger;
use p3_commit::ExtensionMmcs;
use p3_dft::Radix2DitParallel;
use p3_field::extension::BinomialExtensionField;
use p3_field::{BasedVectorSpace, Field, PrimeCharacteristicRing, PrimeField64};
use p3_fri::{FriParameters, HidingFriPcs, TwoAdicFriPcs};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::{MerkleTreeHidingMmcs, MerkleTreeMmcs};
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use p3_uni_stark::StarkConfig;
use rand::SeedableRng;
use rand::rngs::{SmallRng, StdRng};

type Val = BabyBear;
type Challenge = BinomialExtensionField<Val, 4>;
type Perm = Poseidon2BabyBear<16>;
type MyHash = PaddingFreeSponge<Perm, 16, 8, 8>;
type MyCompress = TruncatedPermutation<Perm, 2, 8, 16>;
type ValMmcs =
    MerkleTreeMmcs<<Val as Field>::Packing, <Val as Field>::Packing, MyHash, MyCompress, 2, 8>;
type HidingValMmcs = MerkleTreeHidingMmcs<
    <Val as Field>::Packing,
    <Val as Field>::Packing,
    MyHash,
    MyCompress,
    StdRng,
    2,
    8,
    4,
>;
type ChallengeMmcs = ExtensionMmcs<Val, Challenge, ValMmcs>;
type HidingChallengeMmcs = ExtensionMmcs<Val, Challenge, HidingValMmcs>;
type Challenger = DuplexChallenger<Val, Perm, 16, 8>;
type Dft = Radix2DitParallel<Val>;
type MyPcs = TwoAdicFriPcs<Val, Dft, ValMmcs, ChallengeMmcs>;
type HidingPcs = HidingFriPcs<Val, Dft, HidingValMmcs, HidingChallengeMmcs, StdRng>;
type MyConfig = StarkConfig<MyPcs, Challenge, Challenger>;
type MyHidingConfig = StarkConfig<HidingPcs, Challenge, Challenger>;

fn make_config(seed: u64) -> MyConfig {
    let mut rng = SmallRng::seed_from_u64(seed);
    let perm = Perm::new_from_rng_128(&mut rng);
    let hash = MyHash::new(perm.clone());
    let compress = MyCompress::new(perm.clone());
    let val_mmcs = ValMmcs::new(hash, compress, 0);
    let challenge_mmcs = ChallengeMmcs::new(val_mmcs.clone());
    let dft = Dft::default();
    let fri_params = FriParameters::new_testing(challenge_mmcs, 2);
    let pcs = MyPcs::new(dft, val_mmcs, fri_params);
    let challenger = Challenger::new(perm);
    StarkConfig::new(pcs, challenger)
}

fn make_config_zk(seed: u64) -> MyHidingConfig {
    let mut rng = SmallRng::seed_from_u64(seed);
    let perm = Perm::new_from_rng_128(&mut rng);
    let hash = MyHash::new(perm.clone());
    let compress = MyCompress::new(perm.clone());
    let val_mmcs = HidingValMmcs::new(hash, compress, 2, StdRng::seed_from_u64(1));
    let challenge_mmcs = HidingChallengeMmcs::new(val_mmcs.clone());
    let dft = Dft::default();
    let fri_params = FriParameters::new_testing(challenge_mmcs, 2);
    let pcs = HidingPcs::new(dft, val_mmcs, fri_params, 4, StdRng::seed_from_u64(2));
    let challenger = Challenger::new(perm);
    StarkConfig::new(pcs, challenger)
}

const BUS_NAME: &str = "blinded_terminal_test_bus";

/// Simple bus-endpoint AIR: sends or receives `row[0]` with multiplicity `row[1]`.
#[derive(Clone)]
struct BusEndpointAir {
    is_sender: bool,
}

impl BaseAir<Val> for BusEndpointAir {
    fn width(&self) -> usize {
        2
    }
}

impl<AB: AirBuilder<F = Val> + InteractionBuilder> Air<AB> for BusEndpointAir {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row = main.current_slice();
        let val: AB::Expr = row[0].into();
        let mult: AB::Expr = row[1].into();
        if self.is_sender {
            builder.push_interaction(BUS_NAME, vec![val], Count::provided(mult));
        } else {
            builder.push_interaction(BUS_NAME, vec![val], Count::provided(-mult));
        }
    }
}

/// Non-lookup dummy AIR to test batches mixing lookup and non-lookup instances.
#[derive(Clone)]
struct PlainAir;

impl BaseAir<Val> for PlainAir {
    fn width(&self) -> usize {
        2
    }
}

impl<AB: AirBuilder<F = Val> + InteractionBuilder> Air<AB> for PlainAir {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row = main.current_slice();
        builder.assert_eq(row[0], row[1]);
    }
}

/// Self-balanced single-table lookup AIR to verify 1-table ZK lookup stays at terminal = 0.
#[derive(Clone)]
struct SelfLookupAir;

impl BaseAir<Val> for SelfLookupAir {
    fn width(&self) -> usize {
        2
    }
}

impl<AB: AirBuilder<F = Val> + InteractionBuilder> Air<AB> for SelfLookupAir {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row = main.current_slice();
        let a: AB::Expr = row[0].into();
        let b: AB::Expr = row[1].into();
        builder.push_local_interaction(vec![
            (vec![a], Count::bounded(AB::Expr::ONE, 1)),
            (vec![b], Count::bounded(-AB::Expr::ONE, 1)),
        ]);
    }
}

#[derive(Clone)]
enum MixedAir {
    Bus(BusEndpointAir),
    Plain(PlainAir),
}

impl BaseAir<Val> for MixedAir {
    fn width(&self) -> usize {
        2
    }
}

impl<AB: AirBuilder<F = Val> + InteractionBuilder> Air<AB> for MixedAir {
    fn eval(&self, builder: &mut AB) {
        match self {
            Self::Bus(a) => a.eval(builder),
            Self::Plain(a) => a.eval(builder),
        }
    }
}

fn make_bus_trace(height: usize, pairs: &[(u64, u64)]) -> RowMajorMatrix<Val> {
    let mut vals = Val::zero_vec(height * 2);
    for (r, &(v, m)) in pairs.iter().enumerate() {
        vals[r * 2] = Val::from_u64(v);
        vals[r * 2 + 1] = Val::from_u64(m);
    }
    RowMajorMatrix::new(vals, 2)
}

fn make_plain_trace(height: usize) -> RowMajorMatrix<Val> {
    let mut vals = Val::zero_vec(height * 2);
    for r in 0..height {
        let x = Val::from_u64(r as u64 + 1);
        vals[r * 2] = x;
        vals[r * 2 + 1] = x;
    }
    RowMajorMatrix::new(vals, 2)
}

#[test]
fn zk_two_table_completeness_and_non_leakage_same_witness() {
    let log_h = 5; // 32 rows (satisfies HidingFriPcs budget for test config)
    let h = 1usize << log_h;

    let airs = [
        BusEndpointAir { is_sender: true },
        BusEndpointAir { is_sender: false },
    ];
    let setup_cfg = make_config_zk(1001);
    let prover_data = ProverData::<MyHidingConfig>::from_airs_and_degrees(
        &setup_cfg,
        &airs,
        &[log_h + setup_cfg.is_zk(), log_h + setup_cfg.is_zk()],
    )
    .unwrap();

    // Fixed witness proved multiple times with IDENTICAL config seed:
    // even if PCS RNG is seeded identically, OS-entropy terminal blinding MUST produce
    // fresh, distinct blinded terminals on every run while maintaining Σ T'_i == 0.
    let trace_send = make_bus_trace(h, &[(10, 2), (20, 3), (30, 1)]);
    let trace_recv = make_bus_trace(h, &[(10, 2), (20, 3), (30, 1)]);
    let traces = [&trace_send, &trace_recv];
    let instances = StarkInstance::new_multiple(&airs, &traces, &[vec![], vec![]]);

    let trials = 16usize;
    let mut seen_t0 = BTreeSet::new();
    let mut seen_coords: [BTreeSet<u64>; 4] = Default::default();

    for _ in 0..trials {
        let cfg = make_config_zk(1001);
        let proof = prove_batch(&cfg, &instances, &prover_data).unwrap();
        verify_batch(&cfg, &airs, &proof, &[vec![], vec![]], &prover_data.common)
            .expect("honest blinded ZK proof must verify");

        let t0 = proof.lookup_terminals[0].expect("sender terminal").0;
        let t1 = proof.lookup_terminals[1].expect("receiver terminal").0;
        assert_eq!(
            t0 + t1,
            Challenge::ZERO,
            "blinded terminals must still sum to zero"
        );

        let coords: Vec<u64> = BasedVectorSpace::<Val>::as_basis_coefficients_slice(&t0)
            .iter()
            .map(PrimeField64::as_canonical_u64)
            .collect();
        seen_t0.insert(coords.clone());
        for (c, &v) in coords.iter().enumerate() {
            seen_coords[c].insert(v);
        }
    }

    assert_eq!(
        seen_t0.len(),
        trials,
        "repeated ZK proofs for identical witness must produce distinct blinded lookup_terminals"
    );
    for (c, set) in seen_coords.iter().enumerate() {
        assert_eq!(
            set.len(),
            trials,
            "EF basis coordinate {c} should be randomized on every run"
        );
    }
}

#[test]
fn zk_three_tables_mixed_heights_and_plain_air_completeness_and_blinding() {
    // 4 AIRs: [Plain(32), SenderA(32), Receiver(64 -> anchor!), SenderB(32)]
    let log_h_small = 5;
    let log_h_large = 6;
    let h_small = 1usize << log_h_small;
    let h_large = 1usize << log_h_large;

    let airs = [
        MixedAir::Plain(PlainAir),
        MixedAir::Bus(BusEndpointAir { is_sender: true }),
        MixedAir::Bus(BusEndpointAir { is_sender: false }),
        MixedAir::Bus(BusEndpointAir { is_sender: true }),
    ];

    let cfg = make_config_zk(2026);
    let prover_data = ProverData::<MyHidingConfig>::from_airs_and_degrees(
        &cfg,
        &airs,
        &[
            log_h_small + cfg.is_zk(),
            log_h_small + cfg.is_zk(),
            log_h_large + cfg.is_zk(),
            log_h_small + cfg.is_zk(),
        ],
    )
    .unwrap();

    // SenderA sends (5, x2), SenderB sends (5, x1) + (9, x4); Receiver receives (5, x3) + (9, x4).
    let plain_trace = make_plain_trace(h_small);
    let send_a = make_bus_trace(h_small, &[(5, 2)]);
    let recv = make_bus_trace(h_large, &[(5, 3), (9, 4)]);
    let send_b = make_bus_trace(h_small, &[(5, 1), (9, 4)]);

    let traces = [&plain_trace, &send_a, &recv, &send_b];
    let instances = StarkInstance::new_multiple(
        &airs,
        &traces,
        &[vec![], vec![], vec![], vec![]],
    );

    let proof1 = prove_batch(&make_config_zk(2026), &instances, &prover_data).unwrap();
    let proof2 = prove_batch(&make_config_zk(2026), &instances, &prover_data).unwrap();

    for proof in [&proof1, &proof2] {
        verify_batch(
            &make_config_zk(2026),
            &airs,
            proof,
            &[vec![], vec![], vec![], vec![]],
            &prover_data.common,
        )
        .expect("3-lookup-table mixed-height ZK proof must verify");

        assert!(proof.lookup_terminals[0].is_none());
        let sum: Challenge = proof
            .lookup_terminals
            .iter()
            .flatten()
            .map(|t| t.0)
            .sum();
        assert_eq!(sum, Challenge::ZERO);
    }

    // All three lookup terminals must differ between the two proofs for the exact same witness.
    for idx in [1, 2, 3] {
        assert_ne!(
            proof1.lookup_terminals[idx].unwrap().0,
            proof2.lookup_terminals[idx].unwrap().0,
            "lookup_terminals[{idx}] must be freshly blinded per proof"
        );
    }
}

#[test]
fn zk_single_lookup_table_remains_unblinded_zero() {
    let log_h = 5;
    let h = 1usize << log_h;

    let airs = [SelfLookupAir];
    let cfg = make_config_zk(5555);
    let prover_data =
        ProverData::<MyHidingConfig>::from_airs_and_degrees(&cfg, &airs, &[log_h + cfg.is_zk()])
            .unwrap();

    // Permutation of 0..h between col 0 and col 1.
    let mut vals = Val::zero_vec(h * 2);
    for r in 0..h {
        vals[r * 2] = Val::from_u64(r as u64);
        vals[r * 2 + 1] = Val::from_u64(((r + 7) % h) as u64);
    }
    let trace = RowMajorMatrix::new(vals, 2);
    let traces = [&trace];
    let instances = StarkInstance::new_multiple(&airs, &traces, &[vec![]]);

    let proof = prove_batch(&cfg, &instances, &prover_data).unwrap();
    assert_eq!(proof.lookup_terminals[0].unwrap().0, Challenge::ZERO);
    verify_batch(&cfg, &airs, &proof, &[vec![]], &prover_data.common)
        .expect("single-table ZK lookup proof must verify");
}

#[test]
fn zk_zero_sum_terminal_tampering_is_rejected() {
    let log_h = 5;
    let h = 1usize << log_h;

    let airs = [
        BusEndpointAir { is_sender: true },
        BusEndpointAir { is_sender: false },
    ];
    let cfg = make_config_zk(7777);
    let prover_data = ProverData::<MyHidingConfig>::from_airs_and_degrees(
        &cfg,
        &airs,
        &[log_h + cfg.is_zk(), log_h + cfg.is_zk()],
    )
    .unwrap();

    let trace_send = make_bus_trace(h, &[(3, 1), (8, 2)]);
    let trace_recv = make_bus_trace(h, &[(3, 1), (8, 2)]);
    let traces = [&trace_send, &trace_recv];
    let instances = StarkInstance::new_multiple(&airs, &traces, &[vec![], vec![]]);

    let mut proof = prove_batch(&cfg, &instances, &prover_data).unwrap();

    // Tamper in a ZERO-SUM way (T'_0 += 1, T'_1 -= 1) so Σ T'_i == 0 still holds!
    proof.lookup_terminals[0].as_mut().unwrap().0 += Challenge::ONE;
    proof.lookup_terminals[1].as_mut().unwrap().0 -= Challenge::ONE;
    assert_eq!(
        proof.lookup_terminals[0].unwrap().0 + proof.lookup_terminals[1].unwrap().0,
        Challenge::ZERO
    );

    assert!(
        verify_batch(&cfg, &airs, &proof, &[vec![], vec![]], &prover_data.common).is_err(),
        "zero-sum tampering of lookup_terminals MUST be rejected"
    );
}

#[test]
fn zk_distinct_histograms_blinded_terminals_all_distinct_and_zero_sum() {
    let log_h = 5;
    let h = 1usize << log_h;

    let airs = [
        BusEndpointAir { is_sender: true },
        BusEndpointAir { is_sender: false },
    ];
    let setup_cfg = make_config_zk(8888);
    let prover_data = ProverData::<MyHidingConfig>::from_airs_and_degrees(
        &setup_cfg,
        &airs,
        &[log_h + setup_cfg.is_zk(), log_h + setup_cfg.is_zk()],
    )
    .unwrap();

    let hist_a = [(1, 4), (2, 1), (3, 2)];
    let hist_b = [(9, 7)];

    let mut seen_t0 = BTreeSet::new();
    for hist in [hist_a.as_slice(), hist_b.as_slice()] {
        let trace_send = make_bus_trace(h, hist);
        let trace_recv = make_bus_trace(h, hist);
        let traces = [&trace_send, &trace_recv];
        let instances = StarkInstance::new_multiple(&airs, &traces, &[vec![], vec![]]);

        for _ in 0..8 {
            let cfg = make_config_zk(8888);
            let proof = prove_batch(&cfg, &instances, &prover_data).unwrap();
            verify_batch(&cfg, &airs, &proof, &[vec![], vec![]], &prover_data.common)
                .expect("honest blinded proof for distinct histogram must verify");

            let t0 = proof.lookup_terminals[0].unwrap().0;
            let t1 = proof.lookup_terminals[1].unwrap().0;
            assert_eq!(t0 + t1, Challenge::ZERO);
            let coords: Vec<u64> = BasedVectorSpace::<Val>::as_basis_coefficients_slice(&t0)
                .iter()
                .map(PrimeField64::as_canonical_u64)
                .collect();
            seen_t0.insert(coords);
        }
    }
    assert_eq!(seen_t0.len(), 16);
}

#[test]
fn zk_unbalanced_multi_table_witness_is_rejected() {
    let log_h = 5;
    let h = 1usize << log_h;

    let airs = [
        BusEndpointAir { is_sender: true },
        BusEndpointAir { is_sender: false },
    ];
    let cfg = make_config_zk(9999);
    let prover_data = ProverData::<MyHidingConfig>::from_airs_and_degrees(
        &cfg,
        &airs,
        &[log_h + cfg.is_zk(), log_h + cfg.is_zk()],
    )
    .unwrap();

    // Unbalanced: sender emits 42, receiver expects 99.
    let trace_send = make_bus_trace(h, &[(42, 1)]);
    let trace_recv = make_bus_trace(h, &[(99, 1)]);
    let traces = [&trace_send, &trace_recv];
    let instances = StarkInstance::new_multiple(&airs, &traces, &[vec![], vec![]]);

    #[cfg(debug_assertions)]
    {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prove_batch(&cfg, &instances, &prover_data)
        }));
        match res {
            Err(_) => {} // debug check_lookups caught unbalanced bus
            Ok(Ok(proof)) => assert!(
                verify_batch(&cfg, &airs, &proof, &[vec![], vec![]], &prover_data.common).is_err(),
                "unbalanced multi-table ZK witness must be rejected"
            ),
            Ok(Err(_)) => {}
        }
    }
    #[cfg(not(debug_assertions))]
    {
        let proof = prove_batch(&cfg, &instances, &prover_data).unwrap();
        assert!(
            verify_batch(&cfg, &airs, &proof, &[vec![], vec![]], &prover_data.common).is_err(),
            "unbalanced multi-table ZK witness must be rejected in release mode"
        );
    }
}

#[test]
fn non_zk_multi_table_terminals_remain_deterministic_and_unblinded() {
    let log_h = 4;
    let h = 1usize << log_h;

    let airs = [
        BusEndpointAir { is_sender: true },
        BusEndpointAir { is_sender: false },
    ];
    let cfg = make_config(3030);
    let prover_data =
        ProverData::<MyConfig>::from_airs_and_degrees(&cfg, &airs, &[log_h, log_h]).unwrap();

    let trace_send = make_bus_trace(h, &[(11, 2), (22, 1)]);
    let trace_recv = make_bus_trace(h, &[(11, 2), (22, 1)]);
    let traces = [&trace_send, &trace_recv];
    let instances = StarkInstance::new_multiple(&airs, &traces, &[vec![], vec![]]);

    let proof1 = prove_batch(&make_config(3030), &instances, &prover_data).unwrap();
    let proof2 = prove_batch(&make_config(3030), &instances, &prover_data).unwrap();

    assert_eq!(
        proof1.lookup_terminals[0].unwrap().0,
        proof2.lookup_terminals[0].unwrap().0,
        "non-ZK mode must remain 100% deterministic and unblinded"
    );
    assert_eq!(
        proof1.lookup_terminals[1].unwrap().0,
        proof2.lookup_terminals[1].unwrap().0,
    );
    verify_batch(&cfg, &airs, &proof1, &[vec![], vec![]], &prover_data.common)
        .expect("non-ZK proof must verify");
}

#[test]
fn zk_large_height_gap_exercises_idft_dft_fallback_branch() {
    // log_h_small = 5 -> ext = 64 -> lde.height() = 64 * 4 = 256.
    // log_h_large = 10 -> ext = 2048 -> q_size = 2048 * 2 = 4096.
    // Since lde.height() (256) < q_size (4096), evaluating the smaller table's permutation
    // polynomial on the anchor's quotient domain exercises the iDFT/DFT fallback branch of
    // `TwoAdicFriPcs::get_evaluations_on_domain`.
    let log_h_small = 5;
    let log_h_large = 10;
    let h_small = 1usize << log_h_small;
    let h_large = 1usize << log_h_large;

    let airs = [
        BusEndpointAir { is_sender: true },
        BusEndpointAir { is_sender: false },
    ];
    let setup_cfg = make_config_zk(4040);
    let prover_data = ProverData::<MyHidingConfig>::from_airs_and_degrees(
        &setup_cfg,
        &airs,
        &[
            log_h_small + setup_cfg.is_zk(),
            log_h_large + setup_cfg.is_zk(),
        ],
    )
    .unwrap();

    let send = make_bus_trace(h_small, &[(17, 3), (42, 5), (99, 2)]);
    let recv = make_bus_trace(h_large, &[(17, 3), (42, 5), (99, 2)]);
    let traces = [&send, &recv];
    let instances = StarkInstance::new_multiple(&airs, &traces, &[vec![], vec![]]);

    let proof1 = prove_batch(&make_config_zk(4040), &instances, &prover_data).unwrap();
    let proof2 = prove_batch(&make_config_zk(4040), &instances, &prover_data).unwrap();

    for proof in [&proof1, &proof2] {
        verify_batch(
            &make_config_zk(4040),
            &airs,
            proof,
            &[vec![], vec![]],
            &prover_data.common,
        )
        .expect("large height-gap blinded ZK proof must verify");
        let t0 = proof.lookup_terminals[0].unwrap().0;
        let t1 = proof.lookup_terminals[1].unwrap().0;
        assert_eq!(t0 + t1, Challenge::ZERO);
    }

    assert_ne!(
        proof1.lookup_terminals[0].unwrap().0,
        proof2.lookup_terminals[0].unwrap().0,
        "large height-gap proofs must emit fresh blinded terminals"
    );
}

#[test]
fn zk_height_tie_with_taller_plain_air_at_index_zero() {
    // [Plain(128), LookupA(64), LookupB(64)]:
    // Instance 0 is the tallest overall, but has no lookups; anchor selection must ignore
    // it and break the 64 == 64 lookup tie in favor of index 1 (LookupA).
    let log_h_plain = 7; // 128 rows
    let log_h_lookup = 6; // 64 rows
    let h_plain = 1usize << log_h_plain;
    let h_lookup = 1usize << log_h_lookup;

    let airs = [
        MixedAir::Plain(PlainAir),
        MixedAir::Bus(BusEndpointAir { is_sender: true }),
        MixedAir::Bus(BusEndpointAir { is_sender: false }),
    ];
    let setup_cfg = make_config_zk(6060);
    let prover_data = ProverData::<MyHidingConfig>::from_airs_and_degrees(
        &setup_cfg,
        &airs,
        &[
            log_h_plain + setup_cfg.is_zk(),
            log_h_lookup + setup_cfg.is_zk(),
            log_h_lookup + setup_cfg.is_zk(),
        ],
    )
    .unwrap();

    let plain = make_plain_trace(h_plain);
    let send = make_bus_trace(h_lookup, &[(13, 2), (29, 4)]);
    let recv = make_bus_trace(h_lookup, &[(13, 2), (29, 4)]);
    let traces = [&plain, &send, &recv];
    let instances = StarkInstance::new_multiple(&airs, &traces, &[vec![], vec![], vec![]]);

    let proof1 = prove_batch(&make_config_zk(6060), &instances, &prover_data).unwrap();
    let proof2 = prove_batch(&make_config_zk(6060), &instances, &prover_data).unwrap();

    for proof in [&proof1, &proof2] {
        verify_batch(
            &make_config_zk(6060),
            &airs,
            proof,
            &[vec![], vec![], vec![]],
            &prover_data.common,
        )
        .expect("height-tie blinded ZK proof with taller plain AIR must verify");

        assert!(proof.lookup_terminals[0].is_none());
        let t1 = proof.lookup_terminals[1].unwrap().0;
        let t2 = proof.lookup_terminals[2].unwrap().0;
        assert_eq!(t1 + t2, Challenge::ZERO);
    }

    assert_ne!(
        proof1.lookup_terminals[1].unwrap().0,
        proof2.lookup_terminals[1].unwrap().0,
        "tied-height lookup terminals must be freshly blinded per proof"
    );
}

const MULTI_BUS_A: &str = "multi_lookup_constrained_bus_a";
const MULTI_BUS_B: &str = "multi_lookup_constrained_bus_b";

/// Multi-lookup AIR combining four base constraints, an explicit `num_constraints() > 0`,
/// and two global lookup interactions per instance.
///
/// Columns: `[val_a, mult, counter, sum_ac, prod_ac]`.
#[derive(Clone)]
struct MultiLookupConstrainedAir {
    is_sender: bool,
}

impl BaseAir<Val> for MultiLookupConstrainedAir {
    fn width(&self) -> usize {
        5
    }

    fn num_constraints(&self) -> Option<usize> {
        Some(4)
    }
}

impl<AB: AirBuilder<F = Val> + InteractionBuilder> Air<AB> for MultiLookupConstrainedAir {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.current_slice();
        let next = main.next_slice();

        let val_a: AB::Expr = local[0].into();
        let mult: AB::Expr = local[1].into();
        let counter: AB::Expr = local[2].into();
        let sum_ac: AB::Expr = local[3].into();
        let prod_ac: AB::Expr = local[4].into();
        let counter_next: AB::Expr = next[2].into();

        // 4 base constraints (matching `num_constraints() == Some(4)`):
        builder.assert_eq(sum_ac.clone(), val_a.clone() + counter.clone());
        builder.assert_eq(prod_ac, val_a.clone() * counter.clone());
        builder.when_first_row().assert_zero(counter.clone());
        builder
            .when_transition()
            .assert_eq(counter_next, counter.clone() + AB::Expr::ONE);

        // 2 global lookup interactions (multi-lookup permutation trace width = 3):
        let signed_mult = if self.is_sender { mult } else { -mult };
        builder.push_interaction(MULTI_BUS_A, vec![val_a], Count::provided(signed_mult.clone()));
        builder.push_interaction(
            MULTI_BUS_B,
            vec![counter, sum_ac],
            Count::provided(signed_mult),
        );
    }
}

fn make_multi_lookup_constrained_trace(
    height: usize,
    active_rows: &[(usize, u64, u64)],
) -> RowMajorMatrix<Val> {
    let mut vals = Val::zero_vec(height * 5);
    for r in 0..height {
        let counter = Val::from_u64(r as u64);
        vals[r * 5 + 2] = counter;
        // Default val_a = 0 => sum_ac = counter, prod_ac = 0.
        vals[r * 5 + 3] = counter;
    }
    for &(r, val_a_u64, mult_u64) in active_rows {
        let val_a = Val::from_u64(val_a_u64);
        let mult = Val::from_u64(mult_u64);
        let counter = Val::from_u64(r as u64);
        vals[r * 5] = val_a;
        vals[r * 5 + 1] = mult;
        vals[r * 5 + 2] = counter;
        vals[r * 5 + 3] = val_a + counter;
        vals[r * 5 + 4] = val_a * counter;
    }
    RowMajorMatrix::new(vals, 5)
}

#[test]
fn zk_multi_lookup_air_with_base_constraints_and_num_constraints() {
    // Mixed heights so one MultiLookupConstrainedAir is NonAnchor (32 rows) and the other
    // is Anchor (64 rows), verifying `decompose_alpha` alignment with base + multi-lookup
    // extension constraints and `num_constraints() == Some(4)`.
    let log_h0 = 5;
    let log_h1 = 6;
    let h0 = 1usize << log_h0;
    let h1 = 1usize << log_h1;

    let airs = [
        MultiLookupConstrainedAir { is_sender: true },
        MultiLookupConstrainedAir { is_sender: false },
    ];
    let setup_cfg = make_config_zk(7070);
    let prover_data = ProverData::<MyHidingConfig>::from_airs_and_degrees(
        &setup_cfg,
        &airs,
        &[log_h0 + setup_cfg.is_zk(), log_h1 + setup_cfg.is_zk()],
    )
    .unwrap();

    // Matching rows so both MULTI_BUS_A and MULTI_BUS_B balance across the two tables.
    let active = [(1, 10, 2), (4, 25, 3), (7, 40, 1)];
    let send = make_multi_lookup_constrained_trace(h0, &active);
    let recv = make_multi_lookup_constrained_trace(h1, &active);
    let traces = [&send, &recv];
    let instances = StarkInstance::new_multiple(&airs, &traces, &[vec![], vec![]]);

    let proof1 = prove_batch(&make_config_zk(7070), &instances, &prover_data).unwrap();
    let proof2 = prove_batch(&make_config_zk(7070), &instances, &prover_data).unwrap();

    for proof in [&proof1, &proof2] {
        verify_batch(
            &make_config_zk(7070),
            &airs,
            proof,
            &[vec![], vec![]],
            &prover_data.common,
        )
        .expect("multi-lookup AIR with base constraints and num_constraints() > 0 must verify");

        let t0 = proof.lookup_terminals[0].unwrap().0;
        let t1 = proof.lookup_terminals[1].unwrap().0;
        assert_eq!(t0 + t1, Challenge::ZERO);
    }

    assert_ne!(
        proof1.lookup_terminals[0].unwrap().0,
        proof2.lookup_terminals[0].unwrap().0,
        "multi-lookup constrained AIR terminals must be freshly blinded per proof"
    );
}
