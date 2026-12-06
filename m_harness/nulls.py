"""N1 and N1-Archival null constructions (ARGON_DECISIONS item 31.7; roadmap 0.6; NULL-FIDELITY-01 preregistration
sections 4 and 5, carried unchanged by item 32).

The transforms act on the product files, before any production detrending or masking: the production reader then
sees a real light curve whose valid flux values are in a different order. TIME, TIMECORR, CADENCENO and QUALITY,
headers and invalid cadences stay as they are; every other per-cadence column moves with its cadence.

  N1           split the valid cadences at gaps above 0.5 d (the orbit gap). Two segments: orbit 1 is time-reversed
               onto its own valid timestamps, orbit 2 stays forward. More than two: segments are taken in pairs, each
               pair contributes the later segment forward and then the earlier one reversed; an odd last segment is
               reversed. The discovery target pixel file gets the same cadence permutation.
  N1-Archival  the N1 permutation, then a circular shift of the permuted valid values by round(f_s * N_s) cadences,
               f_s = 0.25 + 0.5 * frac(s * phi), phi = (sqrt(5) - 1) / 2, s the sector number.
               v93=True (item 61, Q57 option 1a, amended by item 62): every contiguous run (no gap above 0.10 d,
               no forced split) is time-reversed onto its own timestamps instead (no pair swap, no shift); an exact
               involution that moves no value across a gap. The shift above stays the v93=False construction.

The first block of functions is the accepted NULL-FIDELITY-01 code (agent_exchange/null_fidelity_01/n1.py), moved
unchanged; agent_exchange/s4_m_package/port_equivalence.py checks AST equality function by function. V93-W0-1
changed only the write path of transform_lc and transform_tpf: write a sibling .partial file inside the open
context, replace the original after closing it (Windows refuses to overwrite an open file); bytes are identical.
"""
import math
import shutil
from collections import Counter
from pathlib import Path
import numpy as np
from astropy.io import fits

KEEP_COLUMNS = ('TIME', 'TIMECORR', 'CADENCENO', 'QUALITY')
GAP_DAYS = 0.5
ARCHIVAL_GAP_DAYS_V93 = 0.10    # item 62 (Q58.1): 2.4 h, splits the EM2 mid-orbit downlink gaps, not momentum dumps
PHI = (math.sqrt(5.0) - 1.0) / 2.0


QUALITY_BITMASK_V93 = 175       # V93_PREPROCESS: lightkurve default bitmask, as extract_and_stitch_arrays(v93_preprocess=True)


def valid_mask(data, v93=False):
    """Section 4.1: cadences extract_and_stitch_arrays can keep. v93=True keeps (QUALITY & 175) == 0 instead of
    QUALITY == 0 (item 57.1); the default is the byte-identical v9.2 rule."""
    t = np.asarray(data['TIME'], float)
    f = np.asarray(data['PDCSAP_FLUX'], float)
    q = np.asarray(data['QUALITY'])
    with np.errstate(invalid='ignore'):
        ok = (q & QUALITY_BITMASK_V93) == 0 if v93 else q == 0
        return np.isfinite(t) & np.isfinite(f) & (f > 0) & ok


def segments(tv):
    """Section 4.2: positions (into the valid cadences) of each segment."""
    n = len(tv)
    if n < 2:
        return [np.arange(n)]
    d = np.diff(tv)
    cuts = np.where(d > GAP_DAYS)[0] + 1
    if len(cuts) == 0:
        cuts = np.array([int(np.argmax(d)) + 1])
    return np.split(np.arange(n), cuts)


def contiguous_runs(tv, gap_days=ARCHIVAL_GAP_DAYS_V93):
    """Item 62 (Q58.1): positions of each run of timestamps with no gap above gap_days. One run when there is no such
    gap (no forced split)."""
    n = len(tv)
    if n < 2:
        return [np.arange(n)]
    cuts = np.where(np.diff(tv) > gap_days)[0] + 1
    return np.split(np.arange(n), cuts) if len(cuts) else [np.arange(n)]


def n1_order(tv):
    """Sections 4.3 and 4.4: src[i] = valid position whose value is placed on valid position i."""
    segs = segments(tv)
    if len(segs) == 2:
        return np.concatenate([segs[0][::-1], segs[1]]), len(segs)
    parts = []
    for j in range(0, len(segs) - 1, 2):
        parts += [segs[j + 1], segs[j][::-1]]
    if len(segs) % 2 == 1:
        parts.append(segs[-1][::-1])
    return np.concatenate(parts), len(segs)


def archival_fraction(sector):
    """Section 5.2: f_s = 0.25 + 0.5 x frac(s x phi)."""
    return 0.25 + 0.5 * math.modf(int(sector) * PHI)[0]


def reverse_in_place(segs):
    """Items 61 and 62: every run time-reversed onto its own timestamps (no pair swap, no circular shift), an exact
    involution that moves no value across a gap."""
    return np.concatenate([s[::-1] for s in segs])


def n1_discovery_v93(tv, gap_days=ARCHIVAL_GAP_DAYS_V93):
    """Item 65 (Q60, Candidate B1): v93=True Discovery N1 on contiguous runs (no gap above gap_days, zero cross-gap
    swaps, exact involution). Runs whose midpoint is at or before the sector midpoint are reversed in place and later
    runs stay forward. If either direction holds fewer than max(2, int(0.10 * n)) cadences (including a single
    contiguous run or < 10 % edge stubs), the longest run is bisected at its cadence midpoint and orientation is
    recomputed around that dominant run's time midpoint."""
    tv = np.asarray(tv, float)
    n = len(tv)
    if n >= 2 and np.any(np.diff(tv) < 0):
        raise ValueError('NON_MONOTONIC_TIMESTAMPS')
    runs = contiguous_runs(tv, gap_days=gap_days)
    if n < 2:
        return np.arange(n), runs, [False] * len(runs), runs, 'trivial'
    if n < 4:
        return np.arange(n)[::-1], [np.arange(n)], [True], runs, 'tiny_reversed'
    t_mid = 0.5 * (tv[0] + tv[-1])
    rev = [bool(0.5 * (tv[r[0]] + tv[r[-1]]) <= t_mid) for r in runs]
    n_rev = sum(len(r) for r, f in zip(runs, rev) if f)
    if min(n_rev, n - n_rev) < max(2, int(0.10 * n)):
        dom = int(np.argmax([len(r) for r in runs]))
        r = runs[dom]
        if len(r) >= 2:
            h = len(r) // 2
            eff_runs = runs[:dom] + [r[:h], r[h:]] + runs[dom + 1:]
            t_dom_mid = 0.5 * (tv[r[0]] + tv[r[-1]])
            rev = [bool(0.5 * (tv[s[0]] + tv[s[-1]]) <= t_dom_mid) for s in eff_runs]
            if not (any(rev) and not all(rev)):       # degenerate tied timestamps inside dominant run
                rev = [i <= dom for i in range(len(eff_runs))]
            mode = 'single_run_midpoint_half_reversed' if len(runs) == 1 else 'dominant_run_midpoint_half_reversed'
        else:
            eff_runs = runs
            rev = [i < n // 2 for i in range(len(runs))]
            mode = 'contiguous_runs_half_reversed'
    else:
        eff_runs = runs
        mode = 'contiguous_runs_half_reversed'
    src = np.concatenate([s[::-1] if f else s for s, f in zip(eff_runs, rev)])
    return src, eff_runs, rev, runs, mode


def permutation(data, archival_sector=None, v93=False):
    """Full-row permutation (identity on invalid rows) and a description. v93=True with an archival sector is the
    item 61/62 null (all contiguous runs reversed in place); v93=True discovery is the item 65 null (contiguous runs
    half-reversed in place); v93=False is the accepted NULL-FIDELITY-01 construction, unchanged."""
    v = np.where(valid_mask(data, v93))[0]
    tv = np.asarray(data['TIME'], float)[v]
    if archival_sector is not None and v93:
        runs = contiguous_runs(tv)
        src = reverse_in_place(runs)
        info = dict(n_rows=len(data), n_valid=int(len(v)), n_segments=int(len(runs)),
                    segment_lengths=[int(len(s)) for s in runs], archival_sector=int(archival_sector),
                    archival_mode='all_segments_reversed_in_place', roll_cadences=0,
                    baseline_days=float(tv[-1] - tv[0]) if len(tv) else 0.0)
        perm = np.arange(len(data))
        perm[v] = v[src]
        return perm, info
    if archival_sector is None and v93:
        src, eff_runs, _, runs, mode = n1_discovery_v93(tv)
        info = dict(n_rows=len(data), n_valid=int(len(v)), n_segments=int(len(eff_runs)),
                    segment_lengths=[int(len(s)) for s in eff_runs], n_contiguous_runs=int(len(runs)),
                    discovery_mode=mode, baseline_days=float(tv[-1] - tv[0]) if len(tv) >= 2 else 0.0)
        perm = np.arange(len(data))
        perm[v] = v[src]
        return perm, info
    src, nseg = n1_order(tv)
    info = dict(n_rows=len(data), n_valid=int(len(v)), n_segments=int(nseg),
                segment_lengths=[int(len(s)) for s in segments(tv)])
    if archival_sector is not None:
        f = archival_fraction(archival_sector)
        k = int(round(f * len(v)))
        src = np.roll(src, k)
        info.update(archival_fraction=f, roll_cadences=k, baseline_days=float(tv[-1] - tv[0]),
                    shift_days_nominal=float(f * (tv[-1] - tv[0])))
    perm = np.arange(len(data))
    perm[v] = v[src]
    return perm, info


def _permute_table(hdu, perm):
    for name in hdu.columns.names:
        if name in KEEP_COLUMNS:
            continue
        col = hdu.data[name]
        hdu.data[name] = col[perm].copy()


def transform_lc(path, archival_sector=None, v93=False):
    """In place. Returns (info, cadence permutation as dict CADENCENO -> source CADENCENO for valid rows)."""
    path = Path(path)
    with fits.open(path, memmap=False) as h:
        perm, info = permutation(h[1].data, archival_sector, v93)
        cad = np.asarray(h[1].data['CADENCENO']).copy()
        valid_cad = cad[valid_mask(h[1].data, v93)].tolist()
        _permute_table(h[1], perm)
        tmp = path.with_name(path.name + '.partial')
        h.writeto(tmp, overwrite=True, output_verify='exception')
    tmp.replace(path)
    moved = perm != np.arange(len(perm))
    return info, dict(zip(cad[moved].tolist(), cad[perm[moved]].tolist())), valid_cad


def transform_tpf(path, lc_cad_map, lc_valid_cadences):
    """Section 4.6: the light curve permutation applied to target pixel rows matched by CADENCENO."""
    path = Path(path)
    with fits.open(path, memmap=False) as h:
        headers = []
        with path.open('rb') as stream:
            for hdu in h:
                info = hdu.fileinfo()
                stream.seek(info['hdrLoc'])
                headers.append((info['hdrLoc'], stream.read(info['datLoc'] - info['hdrLoc']),
                                Counter(card.image for card in hdu.header.cards)))
        cad = np.asarray(h[1].data['CADENCENO'])
        pos = {int(c): i for i, c in enumerate(cad)}
        missing = [c for c in lc_valid_cadences if int(c) not in pos]
        if missing:
            return dict(ok=False, reason='LC_VALID_CADENCE_MISSING_IN_TPF', n_missing=len(missing))
        perm = np.arange(len(cad))
        for dst, src in lc_cad_map.items():
            perm[pos[int(dst)]] = pos[int(src)]
        _permute_table(h[1], perm)
        tmp = path.with_name(path.name + '.partial')
        h.writeto(tmp, overwrite=True, output_verify='exception')
    tmp.replace(path)
    # Astropy reorders column-display cards during serialization. Restore the exact
    # original blocks only after proving that layout and every card image survived.
    with fits.open(path, memmap=False) as written:
        if len(written) != len(headers):
            raise ValueError('TPF_HDU_LAYOUT_CHANGED')
        for hdu, (offset, block, cards) in zip(written, headers):
            info = hdu.fileinfo()
            if (info['hdrLoc'] != offset or info['datLoc'] != offset + len(block) or
                    Counter(card.image for card in hdu.header.cards) != cards):
                raise ValueError('TPF_HEADER_CONTENT_OR_LAYOUT_CHANGED')
    with path.open('r+b') as stream:
        for offset, block, _ in headers:
            stream.seek(offset)
            stream.write(block)
    return dict(ok=True, n_rows=int(len(cad)), n_moved=int(np.sum(perm != np.arange(len(cad)))))


# ------------------------------------------------------------------------------------------- harness additions
NULL_KINDS = ("N1", "N2")
V93_NULL_KINDS = ("N_inv", "N2")  # Q61 owner decision 2026-11-27: orthogonal flux inversion + N2 pair


def n1_values(time, values, archival_sector=None, v93=False):
    """The N1 (or N1-Archival) value sequence for already valid, time-ordered cadences: values[src] placed on the
    unchanged timestamps. Array form of `permutation`, for tests and for arrays that never were a file."""
    time = np.asarray(time, float)
    if archival_sector is not None and v93:                    # items 61 and 62, as in `permutation`
        runs = contiguous_runs(time)
        src = reverse_in_place(runs)
        return np.asarray(values)[src], dict(n_segments=int(len(runs)), source_index=src)
    if archival_sector is None and v93:                        # item 65 (Q60, Candidate B1), as in `permutation`
        src, eff_runs, _, runs, mode = n1_discovery_v93(time)
        return np.asarray(values)[src], dict(n_segments=int(len(eff_runs)), n_contiguous_runs=int(len(runs)),
                                             discovery_mode=mode, source_index=src)
    src, nseg = n1_order(time)
    if archival_sector is not None:
        src = np.roll(src, int(round(archival_fraction(archival_sector) * len(time))))
    return np.asarray(values)[src], dict(n_segments=int(nseg), source_index=src)


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    floats = np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating)
    return bool(np.array_equal(a, b, equal_nan=floats))


def invariants(orig, new, archival_sector=None, v93=False):
    """Transform invariants of one file pair (NULL-FIDELITY-01 control V2): headers, the kept columns, the other
    HDUs and the invalid rows are identical; the production valid mask is identical; every transformed column holds
    the same multiset of valid values; a two-segment N1 applied twice is the identity; and the file really changed
    (a transform that keeps the original order fails `values_moved`)."""
    out = dict(file=Path(new).name)
    with fits.open(orig, memmap=False) as a, fits.open(new, memmap=False) as b:
        out['n_hdu_equal'] = len(a) == len(b)
        out['headers_equal'] = all(x.header.tostring() == y.header.tostring() for x, y in zip(a, b))
        out['other_hdus_equal'] = all(_eq(a[i].data, b[i].data) for i in range(len(a)) if i != 1 and a[i].data is not None)
        da, db = a[1].data, b[1].data
        out['keep_columns_equal'] = all(_eq(da[c], db[c]) for c in KEEP_COLUMNS if c in da.columns.names)
        if 'PDCSAP_FLUX' in da.columns.names:
            va, vb = valid_mask(da, v93), valid_mask(db, v93)
            out['valid_mask_equal'] = _eq(va, vb)
            inv_ok, multiset_ok = True, True
            for c in da.columns.names:
                if c in KEEP_COLUMNS:
                    continue
                xa, xb = np.asarray(da[c]), np.asarray(db[c])
                inv_ok &= _eq(xa[~va], xb[~va])
                multiset_ok &= _eq(np.sort(xa[va], axis=0), np.sort(xb[va], axis=0))
            out['invalid_rows_equal'] = bool(inv_ok)
            out['valid_multiset_equal'] = bool(multiset_ok)
            perm, info = permutation(da, archival_sector, v93)
            out['n_segments'] = info['n_segments']
            out['values_placed_by_permutation'] = _eq(np.asarray(da['PDCSAP_FLUX'])[perm], np.asarray(db['PDCSAP_FLUX']))
            out['values_moved'] = bool(np.any(perm != np.arange(len(perm))))
            if info['n_segments'] == 2 and archival_sector is None:
                out['involution'] = bool(np.array_equal(perm[perm], np.arange(len(perm))))
            if v93 and archival_sector is not None:            # item 61: involution for any segment count, and orbit-local
                v = np.where(va)[0]
                tv = np.asarray(da['TIME'], float)[v]
                out['involution'] = bool(np.array_equal(perm[perm], np.arange(len(perm))))
                out['segments_reversed_in_place'] = bool(all(np.array_equal(perm[v[s]], v[s[::-1]]) for s in contiguous_runs(tv)))
            if v93 and archival_sector is None:                # item 65: involution, run-local, both directions for any segment count
                v = np.where(va)[0]
                tv = np.asarray(da['TIME'], float)[v]
                _, eff_runs, rev, _, _ = n1_discovery_v93(tv)
                out['involution'] = bool(np.array_equal(perm[perm], np.arange(len(perm))))
                out['runs_preserved_in_place'] = bool(all(np.array_equal(perm[v[s]], v[s[::-1]] if f else v[s])
                                                          for s, f in zip(eff_runs, rev)))
                out['both_directions_present'] = bool(len(v) < 4 or (any(rev) and not all(rev)))
    out['passed'] = all(v for v in out.values() if isinstance(v, bool))
    return out


def transform_case(case, root, sha256_file, v93=False):
    """Apply N1 to the discovery light curve and target pixel file of one detector case and N1-Archival to every
    other light curve, in place under root, and update the SHA256 fields of the case. Returns the transform record
    with the invariants of every file. A target pixel file that lacks a valid light curve cadence leaves the case
    NOT_RUN (ok False) and the caller reports it; nothing is skipped silently."""
    root = Path(root)
    info = dict(ok=True, discovery=None, tpf=None, archival=[], invariants=[])
    backups = {}
    for r in case['lightcurves']:
        p = root / r['path']
        backups[r['path']] = p.with_name(p.name + '.orig')
        shutil.copyfile(p, backups[r['path']])
    tp = root / case['tpf_fits']
    tp_orig = tp.with_name(tp.name + '.orig')
    shutil.copyfile(tp, tp_orig)
    try:
        for r in case['lightcurves']:
            p = root / r['path']
            if int(r['sector']) == int(case['sector']):
                i, cmap, vcad = transform_lc(p, v93=v93)
                info['discovery'] = i
                info['tpf'] = transform_tpf(tp, cmap, vcad)
                info['invariants'].append(invariants(backups[r['path']], p, v93=v93))
                if info['tpf']['ok']:
                    info['invariants'].append(dict(invariants(tp_orig, tp, v93=v93), tpf=True))
            else:
                i, _, _ = transform_lc(p, archival_sector=r['sector'], v93=v93)
                info['archival'].append(dict(i, sector=int(r['sector'])))
                info['invariants'].append(invariants(backups[r['path']], p, archival_sector=r['sector'], v93=v93))
            r['sha256'] = sha256_file(p)
        disc = next(x for x in case['lightcurves'] if int(x['sector']) == int(case['sector']))
        case['source_sha256'] = disc['sha256']
        case['tpf_sha256'] = sha256_file(tp)
    finally:
        for o in list(backups.values()) + [tp_orig]:
            if o.exists():
                o.unlink()
    info['ok'] = bool(info['tpf'] and info['tpf']['ok'] and all(v['passed'] for v in info['invariants']))
    if info['tpf'] and not info['tpf']['ok']:
        info['reason'] = info['tpf']['reason']
    elif not info['ok']:
        info['reason'] = 'TRANSFORM_INVARIANT_FAILED'
    return info


def corridor_reach_days(sigma_p_days, n_cycles, n_sigma=3.5):
    """Timing reach of the item 18 period corridor (+/- n_sigma sigma_P') at an archival sector n_cycles away."""
    return float(n_sigma * abs(sigma_p_days) * abs(n_cycles))


def shift_outside_corridor(shift_days, sigma_p_days, n_cycles, period_days, n_sigma=3.5):
    """Diagnostic for "outside the item 18 corridor": the N1-Archival shift, folded to the nearest transit of the
    trial period, compared with the corridor's timing reach. None when an input is missing."""
    vals = (shift_days, sigma_p_days, n_cycles, period_days)
    if any(v is None or not np.isfinite(v) for v in vals) or period_days <= 0:
        return None
    folded = abs(((shift_days + 0.5 * period_days) % period_days) - 0.5 * period_days)
    reach = corridor_reach_days(sigma_p_days, n_cycles, n_sigma)
    return dict(shift_days=float(shift_days), folded_offset_days=float(folded), corridor_reach_days=reach,
                outside=bool(folded > reach))
