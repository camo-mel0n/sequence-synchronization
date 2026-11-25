# Sequence Synchronization under Edit Errors

**Information theory · Error-correcting codes · Computational mathematics**

Research code and numerical experiments developed in the context of UCLA Electrical and Computer Engineering research mentorship with Professor Lara Dolecek's research group and graduate mentor Michael Ni.

## Research objective

Investigate efficient synchronization of binary sequences affected by insertions, deletions and substitutions, with emphasis on communication overhead, alignment, local edit recovery and residual error correction.

## Protocol architecture

| Module | Method | Implementation |
| --- | --- | --- |
| I — Pivot Matching | Exact pivot candidates, graph feasibility, dynamic programming and segment alignment | [Module I](src/protocol/module1_pivot_matching.py) |
| II — Edit Recovery | VT syndromes, two-edit syndrome decoding and fallback transmission | [Module II](src/protocol/module2_edit_recovery.py) |
| III — Error Correction | Sequence stitching, interleaved Reed–Solomon parity and CRC32 verification | [Module III](src/protocol/module3_error_correction.py) |

The [modular runner](src/protocol/run_modular.py) connects these stages and reports communication costs, correction statistics and final reconstruction accuracy. Shared coding primitives remain in [functions.py](src/protocol/functions.py). The original drivers are preserved for comparison.

## Delimiter research

The complementary delimiter study investigates cyclic and partially cyclic delimiter structures, recursive splitting and mismatch behavior. Numerical scripts, annotated cases, probability calculations and CSV outputs are collected in [experiments/delimiters](experiments/delimiters/).

### Numerical visualization

![Ratio experiment](figures/R_vs_Pd_n_1_over_Pd.png)

## Repository organization

```text
src/protocol/          Current implementation and modular runner
experiments/delimiters/ Numerical experiments and data
figures/               Research plots
archive/               Earlier implementations and prototypes
references/            Literature bibliography
requirements.txt       Core Python dependencies
```

## Running the protocol

From the repository root, preferably in an isolated Python environment:

```bash
python3 -m pip install -r requirements.txt
python3 src/protocol/run_modular.py 5 1200 0.05 1 1 5
```

Arguments are trial count, sequence length, edit parameter beta, segment-length multiplier, random seed and legacy round-budget parameter. The current implementation requires at least one pivot; choose sequence lengths accordingly. The inherited round-budget parameter is not enforced by the current driver.

For comparison, the original no-status-bar driver can be run with:

```bash
python3 src/protocol/main_nostatusbar.py
```

Earlier archived experiments may require MOSEK and a valid solver license.

## Scope and limitations

- The current simulated channel preserves pivots and limits edits to two per original segment. It is not an unrestricted edit channel.
- The simulation uses access to the original sequence to select correction paths and measure errors. It is not a deployed independent sender/receiver protocol.
- Fallback transmission of original segments is included in the inherited accounting. CRC32 checks are not mathematical proofs of equality.
- The two-edit decoder enumerates candidate sequences; no end-to-end polynomial-time complexity or theoretical redundancy bound is established by these experiments alone.
- Modular extraction preserves the original algorithmic stages; runtime equivalence and reproducibility testing are pending.

## Research contributions and attribution

This repository is a collaborative research working archive. Michael Zhao's work includes numerical analysis, simulations, research visualizations and investigation of delimiter mismatch behavior. Existing protocol designs, theoretical results and mentor-provided implementations must be attributed to their respective authors; this archive does not claim independent authorship of those results.

## References

See [reference literature](references/README.md). Publisher PDFs and internal handouts are not redistributed here.

## Status

Ongoing research. Private working repository; public release and redistribution require appropriate research-group approval.
