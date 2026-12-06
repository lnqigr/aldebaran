# Aldebaran: TESS Transit-Candidate Search and Vetting Pipeline (0.9.3-rc1, pre-release)

**Aldebaran** is an automated, high-throughput digital signal processing (DSP) pipeline designed to search archival and newly released sectors of the NASA TESS Extended Mission (2-minute SPOC cadence) for low-SNR transit candidates and route them through follow-up checks.

**Aldebaran's output is a preliminary transit candidate list that needs external secondary-eclipse or RV vetting.** In the 0.9.3 release measurement, 15 of 72 known false positives (20.8 %, one-sided 95 % upper bound 30.3 %) still ended as candidates. This false-positive statement is **preliminary**: the sample is almost entirely TFOPWG false positives, measured with an empty catalogue context, and it is not a population false-positive rate.

**No false-alarm rate is certified for 0.9.3, and no grey-zone gain is claimed.** The release measurement did not pass its mandatory gates (see below). Every number in this README is a descriptive measurement, not a certified claim. This code is published as the pre-release **0.9.3-rc1** (tag `v0.9.3-rc1`): a snapshot of the measured code and its measurement record, not a finished Tier 1. Where this README and the measurement record say 0.9.3, they mean this measured code. Development of the final 0.9.3 continues with a finished Tier 1 and a new preregistered measurement on fresh hosts; the 0.9.3-rc1 hosts will not be reused for it. Version history, including the 0.9.2 measurement, is in [CHANGELOG.md](CHANGELOG.md).

## Scientific status and limits

Aldebaran 0.9.3 was measured once, on fresh TESS hosts never used in its development. The protocol was preregistered and frozen before any detector ran, and every decision-driving number was recomputed independently from the per-case records (0 discrepancies). Full record: [docs/MEASUREMENT_V9_3.md](docs/MEASUREMENT_V9_3.md).

The measurement covers Tier 1 only (`aldebaran.py` and `aldebaran_core/`, the "Cell A" configuration). Each result is paired against 0.9.2 on identical inputs. The primary comparator is a symmetric re-implementation of the 0.9.2 product contract with its grey-zone cap (sym + A(b)); released 0.9.2 (`e474c65c2c`) was run as well. Tier 2 to 4 were not measured and are deprecated (see Pipeline Architecture).

**Outcome of the preregistered gates:**

| Endpoint | Verdict |
|---|---|
| D3_next, false alarms on quiet stars | UNESTABLISHED |
| G1, bright-signal non-inferiority | UNESTABLISHED |
| D2_next, no added harm on false positives | **FAIL** |
| D1_next, grey-zone gain | UNESTABLISHED (claim withdrawn) |
| D2_abs, absolute false-positive pass rate | FAIL (statement stays preliminary) |
| SHERLOCK benchmark | Not performed |

UNESTABLISHED counts as FAIL. The three UNESTABLISHED verdicts come from 290 deterministic technical errors caused by a defect in the offline measurement harness (stellar records reached the detector without the production normalization), not by the detector logic. The rules allowed no restart, so the errors stay charged. A post-hoc rerun with the fix changes no verdict, because D2_next fails with no technical error at all.

Consequences, fixed before the run:
- No certified false-alarm rate, no grey-zone superiority claim and no priority claim for peaks below SDE 7.5.
- The purity grid and the Sector 108 expected-yield and review-hours line are withheld.
- **Sector 108: PERMANENT ACTIVE HOLD for 0.9.3-rc1. No scan.**
- No retuning and no second confirmation on these data.

The declared domain:
- 120 s SPOC light curves and target pixel files; hosts with CROWDSAP $\ge$ 0.70, RUWE $\le$ 1.4, $0 < R_\star \le 1.75\,R_\odot$, $0 < T_\text{eff} \le$ 9,500 K, quality bitmask 175;
- transits 180 to 35,000 ppm deep, $R_p$ 0.8 to 15 $R_\oplus$, impact parameter $\le$ 0.8 for injections;
- periods searched 0.8 to 13.0 d, measured 1.0 to 13.0 d;
- search thresholds SDE 6.0 per sector and SDE 8.5 for the multi-sector joint search. Observed in the measurement: single-sector candidates at SDE $\ge$ 6.5, multi-sector candidates at SDE $\ge$ 6.0.

| Measured on fresh hosts (Cell A) | Result |
|---|---|
| Injected planets ending as a matched candidate, by injected SNR (571 to 588 drawn per bin) | 5 to 6: 16.6 %; 6 to 7: 27.6 %; 7 to 8: 35.7 %; 8 to 9: 42.8 %; 9 to 10: 57.3 %; 10 to 20: 65.1 %; 20 to 35: 80.4 % |
| Quiet stars, flux-inverted (N_inv, 1,000 single-sector + 1,000 multi-sector), ending as a candidate | 10 of 2,000 observed (0.50 %, one-sided 95 % upper bound 0.85 %); with the technical errors charged, single-sector 10 of 1,000 (upper bound 1.69 %, above the required 1.5 %). Not a certified rate. |
| The same 2,000 stars unmodified (N2, can contain real signals) | 8 of 2,000 (0.40 %, upper bound 0.72 %) |
| Known planets recovered, in domain (155) | 57 (36.8 %); sym + A(b) and released 0.9.2: 45 (29.0 %) |
| Planets missed by SPOC and QLP (49) | 0 recovered by any arm |
| Known false positives ending as candidates (72) | 15 (20.8 %, upper bound 30.3 %) |
| Period error of matched injections (1,676) | median −0.0000014 d; 68 % between −0.00064 and +0.00049 d |

Paired differences, Cell A minus comparator (descriptive):
- **Grey zone, injected SNR 5 to 10:** +12.0 percentage points against sym + A(b) (one-sided 95 % lower bound +9.9), relative to the symmetric product contract; not established relative to released v9.2. Against released 0.9.2: +8.5 points (lower bound +6.3). The claim is withdrawn because D3_next was not established.
- **Bright signals, SNR 10 to 35:** +1.4 points against sym + A(b) (lower bound −1.3), relative to the symmetric product contract; not established relative to released v9.2. Against released 0.9.2: −0.2 points with lower bound −3.06, below the −3.0 point non-inferiority margin.
- **Transits longer than 0.18 d:** Cell A recovered more than sym + A(b) (exact host sign test, p = 1.9e-9 in the grey zone).
- **Known false positives:** Cell A passed fewer than sym + A(b) (7 hosts passed only in Cell A, 12 only in the comparator; −6.9 points), but the preregistered bound on added harm (one-sided 95 % upper bound $\le$ +3.0 points) was not met (+3.71). This is the D2_next failure. Against released 0.9.2: −8.3 points (7 Cell A-only, 13 released-only), upper bound +2.11, which meets the margin; it does not change the D2_next verdict or the Sector 108 hold.

**Why the comparator is symmetric.** In development, Cell A first failed its strict bar against released 0.9.2: 7 of 35 known planets against 8 of 35. The single extra 0.9.2 recovery was CoRoT-19 b, whose archival sectors have CROWDSAP 0.69 and 0.63, below the 0.70 floor that Cell A enforces (discovery sector 0.74). Under the symmetric product contract both arms report that planet as archival-unavailable and tie at 7 of 35. The comparator was switched before any confirmatory data existed; both development results are kept here as the preregistration requires.

Limits:
- One measurement on one cohort. The intervals do not cover other populations, cadences or sectors, nor active or non-quiet stars.
- Injections scale pixel flux inside the pipeline aperture only (no PRF model), so no pixel or centroid completeness beyond that model is claimed.
- No competitor comparison was made for 0.9.3.
- Purity, the fraction of real planets among candidates, is not stated.

Known limitations of the Tier 1 vetting itself include small-sample odd/even statistics (a candidate whose odd and even transits cannot both be replicated is labelled `ODD_EVEN_NOT_TESTABLE` rather than tested). The persisted `Confirmed_in_Sectors_*` archival status is a legacy signal-match sentinel, not an independent confirmation. Historical candidate examples are not validated discoveries.

---

## Pipeline Architecture

> **Status (0.9.3):** The supported workflow is **Tier 1 (`aldebaran.py` + `aldebaran_core/`) → Offline 48-hour Dossier (`aldebaran_core/dossier.py`, `tools/generate_dossier.py`) → Deterministic Human Triage (`CTOI-MIN-V93`)**. Legacy Tier 2–4 scripts (`pleiades.py`, `antares.py`, `antares_packager.py`, `validate_triceratops.py`, `loyo_validator.py`, `ctoi_packager.py`, `vps_contract.py`) are **`DEPRECATED / UNCALIBRATED LEGACY`**, excluded from all 0.9.3 workflows and claims, and retained only behind `--allow-uncalibrated-legacy` for historical reproduction. Only Tier 1 was measured; the dossier and human triage are supported workflow tools, not measured stages.

```
                    NASA TESS 2-Minute SPOC Cadence
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│         TIER 1: Measured Discovery & Vetting (aldebaran.py + core)      │
├─────────────────────────────────────────────────────────────────────────┤
│  • Catalog Cross-Match (ExoFOP, TOIs, Confirmed Planets, EBs)           │
│  • Multi-Planet Companion Search with Known-Transit Masking &           │
│    Pre-Filter Linear Interpolation + Harmonic Veto                      │
│  • SPOC Bitwise Quality Filtering (bitmask=175) & Gap Ramp Trimming     │
│  • Biweight / Iterative Savitzky-Golay Detrending with Transit Masking  │
│  • Multi-Sector Joint Search & Scale-Invariant Whitened Kovács SDE      │
│  • Multi-Peak BLS Period Search (Top 3 Peaks; SDE gates 6.0 / 8.5)      │
│  • Vetting Cascade (measured end-to-end via offline m_harness):         │
│     0. Aperture Dilution: SPOC CROWDSAP >= 0.70                         │
│     1. Detection & Duty Cycle: SDE gate, T_dur / P <= 0.095             │
│     2. Transit Profile: Integrated SNR >= 5.5σ, Shoulder (noise-aware), │
│        Full-T14 Depth & V-shape check                                   │
│     3. Multiplicity & Consistency: N_transits >= 3, Odd/Even v2,        │
│        Epoch Consistency & LOTO Single-Event Dominance                  │
│     4. Full-Orbit Secondary Eclipse (Cp) & Model-Shift Uniqueness       │
│     5. Astrometric Centroid Stability & Signed 2D-Gaussian dI Centroid  │
│     6. Stellar Bounds (TIC v8.2 / Gaia DR3 RUWE <= 1.4, R_* <= 1.75)    │
│        + Offline SHA256-Bound Gaia DR3 Soft-Flag Diagnostics            │
│     7. Target Pixel Stamp (TPF): Difference Image Aperture Localization │
│     8. Non-Circular Archival Verification (verify_multi_epoch, Cp)      │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ candidates_report.csv +
                                     │ experimental_v2_vetting.jsonl
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│             MULTI-NODE SHARD REDUCER (merge_shards.py)                  │
├─────────────────────────────────────────────────────────────────────────┤
│  • Loads explicit manifest-declared, integrity-checked shard inputs     │
│  • Preserves signal identities and provenance across sector inputs      │
│  • Merges scanned_tics.txt registries across parallel nodes             │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│   OFFLINE 48-HOUR TRIAGE DOSSIER (aldebaran_core/dossier.py)            │
├─────────────────────────────────────────────────────────────────────────┤
│  • Zero runtime network calls (local SPOC LC/TPF FITS + Gaia DR3 cache) │
│  • Deterministic zero-fit REVIEW ordering: SDE desc within subclass     │
│  • Multi-sector phase-folded transit, dI / empirical sigma pixel maps,  │
│    Gaia DR3 neighbour projection, & human review timing (dossier.html)  │
│  • Human follow-up triage via CTOI-MIN-V93 (no TRICERATOPS/VPS needed)  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Deprecated legacy modules

Legacy Tier 2 to 4 scripts (`pleiades.py`, `antares.py`, `antares_packager.py`, `ctoi_packager.py`, `validate_triceratops.py`, `loyo_validator.py`, and the `vps_contract.py` library they use) were not measured and are deprecated in 0.9.3. The scripts run only with `--allow-uncalibrated-legacy` or `ALDEBARAN_ALLOW_UNCALIBRATED_LEGACY=1`, for historical reproduction. Their details, former commands and environment notes are in [CHANGELOG.md](CHANGELOG.md). A single offline-routed `aldebaran_core/pleiades.py` is planned to replace them in a later version.

Caveats that still apply when they are run (unchanged from the 0.9.2 README): VPS is an uncalibrated heuristic penalty score (0.1–99.9 points), not a calibrated probability; `TIER-2 HEURISTIC SCREEN PASS`, `TIER-3 VETTED CANDIDATE`, and historical `HIGH-CONFIDENCE` labels are heuristic screen tags, not independent validation. Pleiades `is_clean` requires unrounded clipped VPS < 5.0 joined by `AND` with `b < 0.82`, `sec_snr <= sec_snr_threshold`, `not is_sec_eb`, `not is_tess_eb`, `not is_gaia_nss`, `0.35 <= dur_ratio <= 1.38`, and `stitched_primary_snr >= 5.5`; Antares Stage 3A filters survivors with validated VPS <= 25.0 (default). The legacy `fp_risk_percent` field is a compatibility alias for VPS points (0–100), not a probability. `multi_sde` and `est_multi_sde_proxy` are heuristic proxies (`sde * sqrt(1 + 0.5 * n_archival_sectors)` on archival pass, or discovery `sde` otherwise), not a recomputed multi-sector BLS SDE. TRICERATOPS FPP/NFPP are conditional on their inputs and scenario model; passing a model threshold is not independent validation. LOYO timing outputs and candidate labels alone do not establish independent confirmation.

---

## Test Suite (`tests/`)

Aldebaran includes tests and benchmark scripts for several pipeline components. Their presence or passing status does not establish end-to-end scientific validation:
* `tests/test_v9_ephemeris_and_multiplanet.py`: Tests TOI catalog ingestion, known-transit masking, sibling planet recovery, contiguous strict projection, and multi-year Cramer-Rao trial scaling.
* `tests/test_mandel_agol_batman.py`: Numerical comparison cases; record whether batman or the related annulus fallback supplied the reference. Not a universal production accuracy bound.
* `tests/benchmark_false_alarm_rate.py`: Synthetic Gumbel-based false-alarm demonstration ($N=2000$ draws), not measured survey FAR.
* `tests/benchmark_injection.py`: Synthetic BLS-focused injection recovery; default 288 trials across 36 cells, not full-cascade completeness.
* `tests/benchmark_vps_roc.py`: ROC/Youden demonstration on artificially generated scores, not independent empirical VPS calibration.
* `tests/test_kovacs_sde.py`: unittest; whitened Kovács SDE on synthetic white noise (no detection above SDE 6) and one injected transit (detected near P = 4 d). Seeded synthetic data only.
* `tests/test_secondary_scan.py`: unittest; `scan_full_orbit_secondary_eclipse` on one synthetic clean planet (no EB flag) and one synthetic eccentric EB at phase 0.35 (flagged). Seeded synthetic data only.
* `tests/test_ring_accuracy.py`: manual script (`python tests/test_ring_accuracy.py`), prints ring-model error versus a 20,000-ring reference for an in-file model; no assertions, not collected by unittest.
* `tests/test_ssl_check.py`: manual network script, prints TLS reachability of ExoFOP, NASA Exoplanet Archive, Gaia TAP and MAST; not collected by unittest.
* `tests/test_binary_catalogs.py`: manual network script with assertions on its own copy of the catalog cross-match (not `pleiades.check_binary_catalogs`); not collected by unittest.
* `tests/test_tess_eb_fetch.py`: manual network script that fetches the Prša et al. (2022) EB table; no assertions, not collected by unittest.

---

## Quickstart

**Sector 108 is on PERMANENT ACTIVE HOLD for 0.9.3-rc1, and no survey scan is authorized with this version.** The commands below run the measured Cell A profile on a target queue you supply. The profile adds Sector 108 to the protected sectors; the command also lists it explicitly.

### Install (Linux, Python 3.11.11)

```bash
python -m venv .venv
# Activate .venv for your shell first.
python -m pip install pip==26.2.1 setuptools==80.10.2 wheel==0.45.1 || exit 1
python -m pip install --no-build-isolation -c constraints-linux-py311.txt -r requirements.txt || exit 1
python -m pip check || exit 1
```

`requirements.txt` is the main pipeline profile and `constraints-linux-py311.txt` pins the exact Linux versions (for example NumPy 2.4.6 and SciPy 1.17.1). TRICERATOPS is not part of this profile; it belongs to the deprecated Tier 4 (see CHANGELOG). Stop on any install or dependency-check failure.

### Tier 1 on a bound target queue

```bash
ALDEBARAN_V93_PROFILE=1 \
ALDEBARAN_PROTECTED_SECTORS=108 \
ALDEBARAN_V93_GAIA_CACHE=/abs/path/gaia_dr3_cache.json \
ALDEBARAN_V93_GAIA_CACHE_SHA256=<64-hex-sha256> \
ALDEBARAN_TARGET_LIST_FILE=/abs/path/target_queue.json \
ALDEBARAN_OUTPUT_DIR=/abs/path/run_out \
python aldebaran.py
```

`target_queue.json` is `{"sector": <int>, "targets": ["<TIC>", ...], "target_list_sha256": "<optional>"}`. A protected sector is refused with `PROTECTED_SECTOR_FORBIDDEN`. If `target_list_sha256` is given, it must equal the SHA256 of the sorted unique TIC list joined by newlines. Without `ALDEBARAN_TARGET_LIST_FILE`, the detector chooses the sector and targets itself from its preferred-sector list, skipping protected sectors.

### Offline triage dossier

```bash
# Triage index: triage_index.json and triage_index.md, zero-fit SDE order per REVIEW subclass
python tools/generate_dossier.py \
  --trace-jsonl /abs/path/run_out/experimental_v2_vetting.jsonl \
  --out /abs/path/run_out/dossiers

# One dossier (dossier.html with embedded figures, plus JSON and Markdown) for one signal
python tools/generate_dossier.py \
  --tic <TIC> --status <STATUS> \
  --period <days> --t0 <BTJD> --duration <days> \
  --sde <SDE> --depth-ppm <ppm> \
  --lc-fits /path/to/target_lc.fits \
  --tpf-fits /path/to/target_tp.fits \
  --gaia-cache /path/to/gaia_dr3_cache.json \
  --out /abs/path/run_out/dossiers
```

Where the inputs come from:
- Use `triage_index.json` only to choose the signal: its `tic_id`, `status` and `peak_rank`. The index does not contain the duration or the gate trace.
- Take the ephemeris from the matching gate trace in `/abs/path/run_out/rc2_all_gates.jsonl`. Match it on `tic_id`, on the `attempt_id` of the same TIC's record in `experimental_v2_vetting.jsonl`, and on `peak_rank`.
- From that one trace, take `period_days`, `t0_btjd` and `duration_days` (all in days) together.
- `--sde` (the trace's `sde`) and `--depth-ppm` (`metrics.core_depth_ppm` of its `DEPTH` gate) are optional and may be omitted.

### Tests

```bash
ALDEBARAN_OFFLINE=1 python -m unittest discover -s tests
```

A passing suite does not establish scientific validation. The live catalog download test is skipped unless `ALDEBARAN_NETWORK_TESTS=1` is set.

### HPC (MetaCentrum)

PBS scripts are kept in `cluster/` (`run_aldebaran.pbs`, `run_merge.pbs`, `submit_all.sh`) together with the reducer `merge_shards.py`; [docs/README_METACENTRUM.md](docs/README_METACENTRUM.md) describes them as written for 0.9.2. **No scan submission is documented or authorized for 0.9.3.** `cluster/submit_all.sh` passes no Cell A profile, and the PBS array maps index 1 to Sector 108, so do not use it with 0.9.3. Any PBS run must pass the same variables as the local command through `qsub -v`, with absolute paths visible on the compute nodes and `PIP_CONSTRAINT` set; `run_aldebaran.pbs` verifies the Cell A profile only when `ALDEBARAN_V93_PROFILE=1`.
