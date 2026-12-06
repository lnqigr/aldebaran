"""V93_MULTISECTOR_JOINT (SCI-66): which 2-minute SPOC sectors enter one coherent search."""

SECTOR1_START_BTJD, SECTOR_DAYS = 1325.3, 27.4  # approximate: only the choice of sectors uses it, never the data times
DEFAULT_MULTISECTOR_SDE_THRESHOLD = None        # must be calibrated empirically on S5 nulls


def sector_start_btjd(sector):
    return SECTOR1_START_BTJD + SECTOR_DAYS * (int(sector) - 1)


def select_joint_sectors(available, discovery_sector, max_sectors=10, max_span_days=400.0, fallback_span_days=800.0):
    """Discovery sector plus the nearest other sectors by time, while the set spans at most max_span_days and holds at
    most max_sectors. If available has >= 2 sectors and none falls within max_span_days, allows up to fallback_span_days
    (one adjacent TESS cycle) so 2-cycle hosts still stitch while multi-year 6-year gaps stay bounded."""
    chosen = [int(discovery_sector)]
    others = sorted({int(s) for s in available if int(s) != int(discovery_sector)},
                    key=lambda s: (abs(sector_start_btjd(s) - sector_start_btjd(discovery_sector)), s))
    for s in others:
        if len(chosen) >= max_sectors:
            break
        starts = [sector_start_btjd(x) for x in chosen + [s]]
        if max(starts) - min(starts) <= max_span_days:
            chosen.append(s)
    if len(chosen) == 1 and others and fallback_span_days and fallback_span_days > max_span_days:
        for s in others:
            if len(chosen) >= max_sectors:
                break
            starts = [sector_start_btjd(x) for x in chosen + [s]]
            if max(starts) - min(starts) <= fallback_span_days:
                chosen.append(s)
    return sorted(chosen)
