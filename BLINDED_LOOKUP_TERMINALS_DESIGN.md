# Blinded `lookup_terminals` for Multi-Table HVZK in `p3-batch-stark`

> Branch: `feat/blinded-lookup-terminals` (seeded from `p3-batch-stark 0.9.0-rc.2` at `main`).

## Problem
In `p3-batch-stark 0.9.0-rc.2` (`batch-stark/src/prover.rs:303, 369-376, 795` and
`batch-stark/src/verifier/mod.rs:843`), `BatchProof::lookup_terminals` emits each table's
unblinded global LogUp cumulative sum `T_i ∈ EF` and absorbs all `T_i` into the transcript:

- For **single-table** proofs, `T_0 = 0`, so nothing leaks.
- For **multi-table** proofs, `Σ T_i = 0`, but each individual `T_i` leaks a function of
  table `i`'s private lookup multiplicity histogram even when `HidingFriPcs` is enabled.

## Why Naive Additive Masking (`T_i' = T_i + m_i`) Is Unsound Alone
If the prover simply adds secret masks `m_i` with `Σ m_i = 0` to `lookup_terminals[i]` and the
verifier only checks `Σ T_i' = 0`, a cheating prover with `Σ T_i = Δ ≠ 0` can pick `Σ m_i = -Δ`
and pass `verify_terminal_sum` completely bypassing LogUp soundness.

## Sound Upstream PR Options

### Option A — Committed Blinding Vector / Random Linear Check
- Commit a per-table constant mask `m_i` (satisfying `Σ m_i = 0`) inside the prover's
  randomization/permutation commitment with an explicit algebraic proof that `Σ m_i = 0`
  (zero-sum polynomial check or dedicated 1-row blinding instance).
- Shift table `i`'s permutation trace `S_i(row) += m_i` (transitions unchanged; boundary check
  becomes `S_i(last) = T_i + m_i`).

### Option B — Reserved-Tag Blinding Pair (`1 / (α - k)`)
- For each pair of tables `(A, B)` sharing a bus, add one blinding term `+r / (α - k)` to `T_A`
  and `-r / (α - k)` to `T_B` with a fresh random key `k` from a domain-separated reserved tag
  space (never colliding with valid table keys).
- Preserves `T_A' + T_B' = T_A + T_B = 0` identically with zero extra soundness assumptions.

## Local `formalVM` Wiring (CI-Safe)
To test locally against this fork without breaking GitHub CI (which only checks out `formalVM/`),
temporarily uncomment in `formalVM/Cargo.toml` (and `crates/formalvm-recursion/Cargo.toml`):

```toml
[patch.crates-io]
p3-batch-stark = { path = "../Plonky3-fork/batch-stark" }
```

Once pushed to a GitHub fork of `Plonky3/Plonky3`, replace `path` with:

```toml
[patch.crates-io]
p3-batch-stark = { git = "https://github.com/<org>/Plonky3", rev = "<commit-sha>" }
```

Drop `[patch.crates-io]` once upstream merges and releases the change.
