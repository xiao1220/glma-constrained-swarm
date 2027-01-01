# Anonymous GLMA reproduction and paired-seed audit artifact

This release contains the executed experiment source, frozen feature caches, the locked M36 calibration, all 5,750 original evaluation episode JSONs, 21 small final training checkpoints, and the recorded statistical audits. It contains no newly generated experimental observations. The main and supplement sources are included for numerical traceability. Intermediate checkpoints, raw logs, multi-gigabyte pretrained weights, and per-episode trajectory NPZs are excluded. Published-paper authors in citation metadata are attribution, not the submission authors.

## Setup

Use Python 3.12 and PyTorch **2.5.1** (the recorded execution environment used macOS/Apple Silicon CPU). A compatible environment can be installed from the provided lock file; installation requires an already provisioned package cache or separately available package sources. The experiments themselves use local caches only. Commands below are run from `glma_repro/`:

```sh
cd glma_repro
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-m3-lock.txt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD"
```

The unmodified executable modules and locked calibration have eight recorded hash checks in `ARTIFACT_PROVENANCE.json`. The HCL runner additionally matches its recorded M12 source hash. The merge script is an exact source copy; its historical hash was not recorded in M12. JSON copies have only local path/contact metadata redacted; numerical leaves and every episode JSON remain unchanged. The authentic prior-work citation extract is retained with source-path/contact/affiliation lines redacted; its original and released hashes are explicitly recorded, not represented as identical.

## Audit existing observations (no training)

```sh
python -u bench/audit_artifact_release.py
```

This verifies all episode hashes, per-seed means/sample SDs, the 279 paired two-sided Wilcoxon tests and global Holm adjustment, protected source hashes, and all displayed numerical/significance cells of paper Tables 1–3 (including Table 3 efficiency). The supplied final weights allow read-only checkpoint analysis. `python -u bench/merge_m12_stats.py` recomputes the merge in this **released copy** from the supplied original episodes and final checkpoints; save a copy of the recorded merged JSON first if keeping its original file metadata matters. Do not point scripts at a separate original experiment directory.

| Paper evidence | Packaged source |
|---|---|
| Table 1, including both main HCL variants | `results/m12_hcl2026/M12B_MERGED_STATS.json`, `results/*/configs/*/episodes/*.json` |
| Table 2 ablations/modalities/budgets | Same merged audit; `results/m3_full/tables/statistics_complete.json` |
| Table 3 sensitivity/stress and interpolation | Same merged audit and the original config summaries |
| Table 3 active parameters/training/CPU costs | `results/m3_full/M5_EFFICIENCY_AUDIT.json`, training metrics, final checkpoints |
| All 54 configs / 21 training jobs / 5,750 episodes / 279 tests | M12 merged audit `integrity`, `tests`, and raw episode hash map |
| Convergence prerequisite | `results/m333/pilot/REPORT_M39.json` and three model `metrics.json` files |
| HCL adaptation/protocol/provenance | `results/m12_hcl2026/HCL2026_SUMMARY.json`; `bench/run_m12_hcl2026.py` |

HCL is a local shared-interface continuous-control adaptation, not an official AVC/SMAC reproduction. One training seed (7) and 50 paired test seeds (42000–42049) do not establish multi-training-seed reliability. Unsuccessful runs can have high SCS. Source timings are recorded measurements, not runtime guarantees on another machine.

## Fresh production reproduction

**Do not resume the supplied historical result directories with the curated release fingerprint.** The immutable runner intentionally rejects changed source/protocol provenance. The helper below archives the supplied M3 and HCL results under `reference_results/`; it does not modify their contents, generate observations, or start training. It refuses to overwrite an existing archive. M36 and M333 prerequisites remain in place.

```sh
python -u bench/prepare_fresh_release_run.py --archive-reference-results
```

The three core reproduction commands are identical to the manuscript:

```sh
python -u bench/run_m3.py --preset full --workers 4 --resume
python -u bench/run_m12_hcl2026.py --workers 2 --resume
python -u bench/merge_m12_stats.py
```

Run them in order. **Between the first and second commands**, generate the new base-run audits/statistics with `python -u bench/audit_and_plot_m4.py`; this supplies `M4A_AUDIT_REPORT.json` and `tables/statistics_complete.json` required by the HCL/merge scripts. That script's summary-only plotting outputs are diagnostic drafts, not replacement publication figures. The base run creates the common control snapshot used by HCL. Later `--resume` calls are safe within each newly created run's unchanged source/protocol. Preserve all intermediate run metadata during execution. The base-grid planning estimate is roughly 2–3 hours with four CPU workers; actual duration and CPU sharing vary. No production training was executed during release packaging.

## Cached encoders and omitted artifacts

The verified cache files permit the production benchmark to run offline without executing external encoders. Frozen encoder IDs recorded in `assets/encoder_manifest_m36.json` are `sentence-transformers/all-MiniLM-L6-v2`, `facebook/wav2vec2-base-960h`, `openai/clip-vit-base-patch16`, and `FacebookAI/roberta-base` (evaluation only). The text encoder's underlying configuration identifies `nreimers/MiniLM-L6-H384-uncased`; this is distinct from its full encoder identifier. Lightweight original configs/tokenizer files and `assets/PRETRAINED_IDENTIFIERS.json` are supplied. Large pretrained weight files are not supplied. Re-extracting embeddings or running encoder-loading tests requires separately obtaining the exact original weights; no random/fallback embeddings are substituted. Some historical pilot/checkpoint unit tests also require omitted milestone fixtures and therefore cannot be claimed to pass in this minimal release without those fixtures. The no-rollout release verifier above requires neither those fixtures nor pretrained weights.

`ARTIFACT_PROVENANCE.json` lists omitted development scripts. Historical synthetic optimizer projections and obsolete manuscript-rewrite scripts are excluded; PPO sampling, procedural scenes, bootstrap resampling, and synthetic **unit-test fixtures** remain legitimate algorithm/test code. A static review cannot establish universal absence of all possible scientific defects; the release audit certifies the concrete hash, data, numerical and provenance checks it executes.

## Anonymous URL

Anonymous review URL: https://anonymous.4open.science/r/glma-constrained-swarm-2D1C . This local audit does not verify the remotely published snapshot.

## Follow-up audit scripts and recorded findings

The authentic scripts and all six final reviewer-audit JSON records are now packaged below. They are exact byte copies of the saved local sources and records; no experiment was run and no numerical observation was changed during packaging. These audits remain separate from the original main grid and its 279-test global Holm family. The main-grid seed-7 statement above does not describe the additional training seeds in these follow-up records.

All paths in this table are relative to `glma_repro/results/reviewer_audits/`. Within a row, script basenames share the displayed directory prefix.

| Audit | Exact script paths | Exact final record path |
|---|---|---|
| Original interface, early switching and seed-7 projection | `interface_switch_projection_20261229_104424/source_snapshots/run_m13_early_switch_executed.py`; `interface_switch_projection_20261229_104424/source_snapshots/run_m13_projection_ablation_executed.py` | `interface_switch_projection_20261229_104424/FINAL_REVIEWER_AUDIT.json` |
| Three-seed frozen-trunk projection, guard and modality audits | `final_3traps_v2/scripts/run_stage2_seed.py`, `guard_and_modalities.py`, `summarize_v2.py`, `recover_completed_summaries.py`; `final_3traps_v2/source_snapshots/run_stage2_seed_executed.py` | `final_3traps_v2/FINAL_REVIEWER_AUDIT_V2.json` |
| Matched one-phase joint ablation | `final_joint_ablation_v3/scripts/run_joint.py`, `joint_run_generated.py`, `resume_joint.py`, `finalize_v3.py` | `final_joint_ablation_v3/FINAL_REVIEWER_AUDIT_V3.json` |
| Independent end-to-end seeds and saved-log physical diagnostics | `final_e2e_seeds_v4/scripts/run_seed.py`, `audit_saved_logs.py`, `finalize_v4.py` | `final_e2e_seeds_v4/FINAL_REVIEWER_AUDIT_V4.json` |
| Saved-checkpoint mechanistic and interpolation diagnostics | `final_diag_v5/run_diagnostics.py` | `final_diag_v5/FINAL_REVIEWER_AUDIT_V5.json` |
| Matched frozen-bundle swap and operational one-step switching | `final_causal_switch_v6/common.py`, `collect_archived.py`, `run_training.py`, `run_switching.py`, `validate_transaction.py`, `finalize_v6.py` | `final_causal_switch_v6/FINAL_REVIEWER_AUDIT_V6.json` |

Shared entry points and helpers are `glma_repro/bench/run_m13_early_switch.py`, `glma_repro/bench/run_m13_projection_ablation.py`, and `glma_repro/bench/summarize_m13_reviewer_audits.py`. Source snapshots record the executed versions and are retained for provenance, not advertised as standalone entry points. Use the scripts' existing CLI arguments and the original repository layout, with `PYTHONPATH` set as in Setup.

This lightweight follow-up package contains scripts and final JSON audit records only. Follow-up model weights, training continuation state, large intermediate logs and auxiliary per-episode audit files are excluded. Scripts that train, resume, collect checkpoint diagnostics or finalize intermediate outputs require the corresponding authentic prerequisites; the final JSON records can be inspected without executing them. Fresh reruns regenerate their own prerequisites and outputs. Do not overwrite archived observations or treat a historical resume/finalizer script as an automatic fresh-run launcher. No claim is made that the lightweight records alone permit every checkpoint-dependent follow-up to execute immediately.

