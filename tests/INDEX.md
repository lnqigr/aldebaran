# Test index

Run everything offline from the project root: `python -B -m unittest discover -s tests -v`.

## Renamed test files (V93-W0-3, 2026-11-20)

Files named after an internal task or decision ID were renamed after the behaviour they test. Test logic is unchanged; only the file names and the imports between test files changed. Each old name is kept as a small alias file (`test_<old>.py`) so recorded commands and evidence scripts still work: `python -m unittest tests.<old>`, `tests.<old>.<TestClass>` and `discover -p <old>.py` run the real tests, while a plain `discover` collects every test once, from the new file only (`_old_name_alias.py`).

| New file | What it tests | Old name (origin) |
|---|---|---|
| `test_detector_failure_states.py` | A failed TIC, Gaia, TPF or archival query ends as an explicit ERROR or INCOMPLETE state; suppressed failures are counted; a partial sector run says INCOMPLETE | `test_s3_1_c1_fixes.py` (S3.1) |
| `test_cp_default_all_ranks_journal.py` | Cp-AR is the only detector policy: all-ranks journal, fail-closed host status, Mode 2 label, SCI-74 diagnostics | `test_s3_3_cp_default.py` (S3.3) |
| `test_known_signal_masks.py` | Known-signal registry and masks: duplicate entries, per-planet ephemerides, FP and FA exclusion, masks carried through TPF, archive and Pleiades | `test_s3_4_known_signals.py` (S3.4) |
| `test_known_signal_csv_and_replay_controls.py` | TOI mask CSV contract and replay-corruption controls for the known-signal change | `test_s3_4_revision.py` (S3.4) |
| `test_run_identity_bound_resume.py` | Run identity, frozen environment, MAST product hashes and interruption-safe bound resume of the long runners | `test_s3_6_run_identity.py` (S3.6) |
| `test_heuristic_labels_and_vps_wording.py` | multi_sde heuristic labels, uncalibrated VPS wording, Pleiades is_clean AND conditions | `test_s3_7_c6.py` (S3.7, C6) |
| `test_centroid_gate_without_data.py` | Filter 4 centroid gate when the centroid data are missing or carry no information | `test_s3_8_centroid.py` (S3.8) |
| `test_pleiades_antares_failure_states.py` | Pleiades catalog checks and Antares product failures end as explicit states, never a pass or a reject | `test_s3_9_c1fg.py` (S3.9, C1f, C1g) |
| `test_pleiades_fit_failed.py` | A failed Pleiades transit fit is INCOMPLETE_FIT_FAILED with negative flags, through Stage 3A and merge_shards | `test_s3_10_fit_failed.py` (S3.10) |
| `test_missing_tpf_and_secondary_not_evaluated.py` | Missing TPF product on MAST and a secondary scan that could not be evaluated | `test_s3_11_missing.py` (S3.11) |
| `test_archival_sigma_p_ref.py` | sigma_P,ref of the archival secondary stability diagnostic and the SCI-78 ratios; the archival decision does not change | `test_s3_12_sigma.py` (S3.12) |
| `test_packager_centroid_cap_and_ctoi_gate.py` | Stage 3B centroid cap and the ctoi_packager candidate gate | `test_s3_13_packagers.py` (S3.13) |
| `test_pleiades_antares_output_schemas.py` | One output schema per Pleiades and Antares table | `test_s2_5_output_schemas.py` (S2.5) |
| `test_cp_cascade_legacy_retired.py` | Real-cascade policy and hold regressions; the legacy path is refused | `test_port_cp_legacy_isolation.py` (PORT-CP-01) |
| `test_cp_policy_boundaries.py` | Boundary controls of the accepted Cp production functions | `test_port_cp_policy.py` (PORT-CP-01) |
| `test_detector_rc2_rules.py` | RC2 detector rules on the production cascade; switches stay off for existing callers | `test_rc2_dev.py` (RC2-DEV-01) |
| `test_worker_pool_run_config.py` | Tier 1 spawn workers receive the parent's run configuration explicitly | `test_rc2_freeze_run_config.py` (RC2-FREEZE-01) |
| `test_m_harness_m1_draw_and_support_policy.py` | M1 draw, retries, geometry, bin edges and support counts (ARGON_DECISIONS item 43) | `test_m_harness_item43.py` |
| `test_m_harness_m4_noise_pregate.py` | M4 noise pre-gate: at most 5 % of stars above the ACF shift, per lag (item 44) | `test_m_harness_item44.py` |
| `test_m_harness_m1_family_exhaustion.py` | M1 injection family exhaustion, denominators and the C14 freeze requirement (item 46) | `test_m_harness_item46.py` |
| `test_m_harness_m1_family_population_guard.py` | M1 family population guard, fewer than three events, scoped limits (item 47) | `test_m_harness_item47.py` |
| `test_same_run_membership_and_review_blocking.py` | Downstream stages accept only same-run Tier 1 candidates; REVIEW rows never promote or export (SCI-83) | `test_v93_w0_2_same_run_membership.py` (V93-W0-2) |
| `test_sharded_driver_and_run_kit_guards.py` | Sharded M driver equivalence, run kit guards, 120 s SPOC archival guard, flux perturbation stability | `test_v93_w0_1_sharded_and_guards.py` (V93-W0-1) |
| `test_deep_transit_clipping_and_serialized_m1.py` | Deep transits survive Pleiades and LOYO clipping; SHA256-bound serialized M1 injections | `test_v93_p0_delta.py` (V93-P0-DELTA) |

## Other test files, by area

- Detector and vetting: `test_secondary_scan.py`, `test_secondary_branch_selection.py`, `test_char_verify_and_filter_tpf.py`, `test_kovacs_sde.py`, `test_depth_contract.py`, `test_ephemeris_contract.py`, `test_ephemeris_and_provenance.py`, `test_v9_ephemeris_and_multiplanet.py`, `test_tier1_observer.py`, `test_decision_ledger.py`, `test_v93_p2a_core_and_multisector.py`, `test_v93_p2b_vetting_and_pixel_gaia.py`.
- Known signals and catalogs: `test_known_signals.py`, `test_known_signal_diagnostics.py`, `test_binary_catalogs.py`, `test_tess_eb_fetch.py`, `test_tic_proper_motion.py`; opt-in real-input replay `historical_known_signals.py`.
- Tier 2 and 3 (Pleiades, Antares, TRICERATOPS, VPS): `test_char_pleiades_deep_vet.py`, `test_pleiades_cp_secondary.py`, `test_char_antares_archival_drill.py`, `test_stage3b_blend_check.py`, `test_stage3c_empty_outputs.py`, `test_vps_contract.py`, `test_triceratops_adapter.py`, `test_triceratops_contract.py`; real-library smoke `triceratops_runtime_smoke.py`.
- Transit models: `test_mandel_agol_batman.py`, `test_ring_accuracy.py`.
- Measurement harness (M1 to M4): `test_m_harness_cohort_run.py`, `test_m_harness_estimands.py`, `test_m_harness_fidelity_model.py`, `test_m_harness_injection_routing.py`, `test_m_harness_m2_siblings.py`, `test_m_harness_preflight_runner.py`, `test_m_harness_stats_nulls.py`, `test_m4_only_run.py`, `test_m4_header_writer.py`, `test_harness_stellar_normalization.py`.
- Runners, merge and cluster wrappers: `test_merge_shards.py`, `test_toi_companions_auditable.py`, `test_run_aldebaran_pbs.py`, `test_run_merge_pbs.py`, `test_run_toi_companions_pbs.py`, `test_submit_all.py`.
- Network and TLS: `test_http_tls.py`, `test_ssl_check.py`.
- Benchmarks (not unit tests): `benchmark_false_alarm_rate.py`, `benchmark_injection.py`, `benchmark_vps_roc.py`.
