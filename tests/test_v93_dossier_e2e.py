"""V93-P2c Shortened Path A step 2: CODEX-D-P3-1 temporal JSON scalars, the v9.3 zero-fit REVIEW triage order, the
reviewer timing panel and log, the local Gaia cache projection and the real local SPOC FITS path of
tools/generate_dossier.py. Offline: real-FITS tests read files already on disk and skip when they are absent."""
import glob
import json
import math
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import aldebaran as ald                  # noqa: E402
import generate_dossier as gd            # noqa: E402
from aldebaran_core import dossier       # noqa: E402

HOSTS = Path("/mnt/c/Users/user/Desktop/exoplanet search/agent_exchange/inj_cal_01/inputs/hosts")
S5 = Path("/mnt/c/Users/user/Desktop/exoplanet search/agent_exchange/v93_p2/p2b/v93_s5_gaia_dr3_cache.json")


def dumps(x):
    return json.loads(json.dumps(dossier._json_safe(x), allow_nan=False, default=str))


class JsonSafeTemporal(unittest.TestCase):
    """CODEX-D-P3-1: np.timedelta64 subclasses np.integer (raw ticks via int()); np.datetime64 fell to default=str."""

    def test_timedelta_is_a_readable_duration_not_ticks(self):
        self.assertEqual(dumps(np.timedelta64(5, "s")), "5 seconds")

    def test_datetime_is_iso(self):
        self.assertEqual(dumps(np.datetime64("2026-11-25T12:00:00")), "2026-11-25T12:00:00")

    def test_nat_is_null(self):
        self.assertEqual(dumps([np.timedelta64("NaT"), np.datetime64("NaT")]), [None, None])

    def test_longdouble_and_other_scalars_kept(self):
        self.assertEqual(dumps([np.longdouble("2.5"), np.longdouble("nan"), np.int64(3), np.bool_(False)]), [2.5, None, 3, False])

    def test_dossier_json_with_temporal_values_is_strict(self):
        b = dict(tic_id="5", status="CANDIDATE", sde=np.float32(8.0),
                 degradations=[dict(code="X", lag=np.timedelta64(90, "m"), at=np.datetime64("NaT"))])
        with tempfile.TemporaryDirectory() as td:
            saved = json.loads(Path(dossier.build_dossier(b, td)["paths"]["json"]).read_text(encoding="utf-8"))
        self.assertEqual(saved["degradations"][0], dict(code="X", lag="90 minutes", at=None))


def item(tic, status, sde):
    return dict(tic_id=tic, status=status, sde=sde)


class ReviewTriageOrder(unittest.TestCase):
    ITEMS = [item("10", "REVIEW_VETTING_HOLD", 9.0), item("7", "REVIEW_VETTING_HOLD", None), item("3", "REVIEW_B", 5.0),
             item("9", "REVIEW_VETTING_HOLD", 9.0), item("4", "REVIEW_VETTING_HOLD", 12.0), item("5", "REVIEW_VETTING_HOLD", float("nan")),
             item("1", "REVIEW_B", 30.0), item("2", "REVIEW_B", None), item("6", "REVIEW_B", 0.0)]

    def order(self, items):
        return [(i["status"], i["tic_id"]) for i in dossier.sort_review_items(items)]

    def test_subclass_then_sde_descending_missing_last_tie_by_tic(self):
        self.assertEqual(self.order(self.ITEMS), [
            ("REVIEW_B", "1"), ("REVIEW_B", "3"), ("REVIEW_B", "6"), ("REVIEW_B", "2"),             # SDE 0 before missing
            ("REVIEW_VETTING_HOLD", "4"), ("REVIEW_VETTING_HOLD", "9"), ("REVIEW_VETTING_HOLD", "10"),   # 9 before 10: numeric
            ("REVIEW_VETTING_HOLD", "5"), ("REVIEW_VETTING_HOLD", "7")])                                 # NaN, None last

    def test_deterministic_and_input_untouched(self):
        items = [dict(i) for i in self.ITEMS]
        ref = self.order(items)
        self.assertEqual(self.order(list(reversed(items))), ref)
        self.assertEqual(items, self.ITEMS)

    def test_candidate_and_non_review_are_refused(self):
        for st in ("CANDIDATE", "NO_DETECTION"):
            with self.assertRaisesRegex(ValueError, "REVIEW_"):
                dossier.sort_review_items(self.ITEMS + [item("2", st, 50.0)])

    def test_dossier_sections(self):
        with tempfile.TemporaryDirectory() as td:
            rev = dossier.build_dossier(dict(tic_id="8", status="REVIEW_VETTING_HOLD", sde=float("nan")), td)
            md = Path(rev["paths"]["md"]).read_text(encoding="utf-8")
            html = Path(rev["paths"]["html"]).read_text(encoding="utf-8")
            cand = dossier.build_dossier(dict(tic_id="9", status="CANDIDATE", sde=20.0), td)
        tr = rev["sections"]["review_triage"]
        self.assertEqual(tr, dict(method="DETERMINISTIC_SDE_DESC_BY_SUBCLASS", subclass="REVIEW_VETTING_HOLD",
                                  display_label="REVIEW_VETTING_HOLD", sde=None, ml_ranker="DEFERRED_TO_V9_4"))
        score = rev["sections"]["review_ranker_score"]
        self.assertIsInstance(score, str)
        for word in ("REJECTED_P1_INVERTED_WEIGHTS", "deferred to v9.4", "SDE descending within each REVIEW subclass"):
            self.assertIn(word, score)
        self.assertIn("DETERMINISTIC_SDE_DESC_BY_SUBCLASS: SDE descending within subclass REVIEW_VETTING_HOLD", md)
        self.assertIn("DETERMINISTIC_SDE_DESC_BY_SUBCLASS", html)
        self.assertEqual(cand["sections"]["review_triage"], "NOT_APPLICABLE (not a REVIEW item)")
        self.assertEqual(cand["status"], "CANDIDATE")


class ReviewPanel(unittest.TestCase):
    def build(self, status):
        with tempfile.TemporaryDirectory() as td:
            return Path(dossier.build_dossier(dict(tic_id="11", status=status), td)["paths"]["html"]).read_text(encoding="utf-8")

    def test_panel_is_offline_and_complete(self):
        html = self.build("REVIEW_VETTING_HOLD")
        self.assertIn("id='review-panel'", html)
        for t in dossier.REVIEW_TAXONOMY:
            self.assertIn(f"<option value='{t}'>", html)
        for word in ("rv-start", "rv-pause", "rv-stop", "rv-notes", "rv-dl", "rv-copy", "rv-copy-msg",
                     "Clipboard API unavailable", "review_minutes", "review_seconds",
                     "recorded_utc", '"tic_id": "11"', dossier.REVIEW_LOG_DISCLAIMER):
            self.assertIn(word, html)
        for bad in ("http://", "https://", "fetch(", "XMLHttpRequest", "src=\"//", "src='//"):
            self.assertNotIn(bad, html)

    def test_context_cannot_close_the_script(self):
        html = self.build("REVIEW_</script><b>x")
        self.assertEqual(html.count("</script>"), 1)


class ReviewLog(unittest.TestCase):
    def run_cli(self, *args):
        return gd.main(list(args))

    def test_record_and_summarize(self):
        with tempfile.TemporaryDirectory() as td:
            log = str(Path(td) / "log.jsonl")
            self.run_cli("--record-review", log, "--tic", "1", "--status", "REVIEW_A", "--minutes", "6", "--taxonomy", "PLANET_LIKE")
            self.run_cli("--record-review", log, "--tic", "1", "--status", "REVIEW_A", "--minutes", "2", "--taxonomy", "NEB_OFFSET")
            entry = Path(td) / "e.json"
            entry.write_text(json.dumps(dict(tic_id="2", status="REVIEW_B", display_label="REVIEW_B", review_seconds=60.0,
                                             review_minutes=1.0, taxonomy="NEB_OFFSET", notes="n", recorded_utc="2026-11-25T00:00:00Z",
                                             disclaimer="x")))
            self.run_cli("--record-review", log, "--entry-json", str(entry))
            self.run_cli("--record-review", log, "--tic", "3", "--status", "REVIEW_A", "--minutes", "4", "--taxonomy", "OTHER")
            s = self.run_cli("--summarize-reviews", log, "--out", td)
            saved = json.loads((Path(td) / "review_summary.json").read_text(encoding="utf-8"))
            lines = Path(log).read_text(encoding="utf-8").splitlines()
        self.assertEqual(saved, s)
        self.assertEqual((s["n_entries"], s["n_targets"]), (4, 3))
        self.assertEqual(s["per_target_minutes"], {"1": 8.0, "2": 1.0, "3": 4.0})
        self.assertEqual(s["minutes_per_target"], dict(median=4.0, mean=13.0 / 3, total=13.0))
        self.assertEqual(s["taxonomy_counts"], {"NEB_OFFSET": 2, "OTHER": 1, "PLANET_LIKE": 1})
        self.assertEqual(json.loads(lines[2])["disclaimer"], dossier.REVIEW_LOG_DISCLAIMER)     # never the caller's text
        self.assertEqual(json.loads(lines[0])["review_seconds"], 360.0)

    def test_bad_entries_are_refused_and_not_written(self):
        good = dict(tic_id="1", status="REVIEW_A", review_minutes=2.0, taxonomy="OTHER")
        bad = [dict(good, taxonomy="PROMOTE_TO_CANDIDATE"), dict(good, review_minutes=-1.0), dict(good, new_status="CANDIDATE"),
               dict(good, review_seconds=500.0), dict(good, taxonomy=None), dict(good, review_minutes=float("inf")),
               dict(good, review_minutes=None, review_seconds=float("inf")),
               dict(good, review_seconds=60.0, review_minutes=float("nan"))]
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "log.jsonl"
            for e in bad:
                f = Path(td) / "e.json"
                f.write_text(json.dumps(e))
                with self.assertRaises(SystemExit, msg=e):
                    self.run_cli("--record-review", str(log), "--entry-json", str(f))
            self.assertFalse(log.exists())
            log.write_text(json.dumps(dict(good, taxonomy="BAD")) + "\n")
            with self.assertRaises(SystemExit):
                self.run_cli("--summarize-reviews", str(log))


def record(cid, tic, status, sde, holds=()):
    disp = "CANDIDATE" if status == "CANDIDATE" else "REVIEW"
    return dict(case_id=cid, tic_id=tic, status=status, peaks=[dict(peak_rank=1, disposition=disp, vetting_holds=list(holds))],
                all_gate_traces=[dict(peak_rank=1, period_days=2.0, t0_btjd=1.0, duration_days=0.1, sde=sde, gates=[])])


class TriageIndexCli(unittest.TestCase):
    def test_queue(self):
        recs = [record("a", "5", "REVIEW_VETTING_HOLD", 8.0), record("b", "6", "CANDIDATE", 30.0),
                record("c", "7", "REVIEW_VETTING_HOLD", 12.0, ["REVIEW_DIFF_IMAGE_CENTROID"]), record("d", "8", "NO_DETECTION", 3.0),
                record("e", "9", "REVIEW_SECONDARY_NOT_EVALUATED", float("nan"))]
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "q.jsonl"
            f.write_text("".join(json.dumps(r) + "\n" for r in recs))
            gd.main(["--trace-jsonl", str(f), "--out", td])
            ix = json.loads((Path(td) / "triage_index.json").read_text(encoding="utf-8"))
            md = (Path(td) / "triage_index.md").read_text(encoding="utf-8")
        self.assertEqual([(r["triage_rank"], r["case_id"], r["status"]) for r in ix["review"]],
                         [(1, "e", "REVIEW_SECONDARY_NOT_EVALUATED"), (2, "c", "REVIEW_VETTING_HOLD"), (3, "a", "REVIEW_VETTING_HOLD")])
        self.assertEqual([r["case_id"] for r in ix["candidates"]], ["b"])
        self.assertEqual(ix["not_triaged_counts"], {"NO_DETECTION": 1})
        self.assertIn("REVIEW_DIFF_IMAGE_OFFSET", ix["review"][1]["display_label"])
        self.assertIsNone(ix["review"][0]["sde"])
        self.assertEqual(ix["ml_ranker"], "DEFERRED_TO_V9_4")
        self.assertIn("| 2 | REVIEW_VETTING_HOLD | 7 | c | 12 |", md)

    def test_cli_input_rules(self):
        with tempfile.TemporaryDirectory() as td:
            b = Path(td) / "b.json"
            b.write_text(json.dumps(dict(tic_id="1", status="CANDIDATE", period_days=2.0, t0_btjd=1.0, duration_days=0.1)))
            for args in (["--bundle", str(b), "--lc-fits", "x_lc.fits"], ["--bundle", str(b), "--tic", "1"],
                         ["--tic", "1", "--status", "REVIEW_A", "--period", "2"], ["--bundle", str(b), "--ranker", "x"],
                         ["--tic", "1", "--status", "REVIEW_A", "--period", "0", "--t0", "1", "--duration", "0.1"],
                         ["--tic", "1", "--status", "REVIEW_A", "--period", "-2", "--t0", "1", "--duration", "0.1"],
                         ["--tic", "1", "--status", "REVIEW_A", "--period", "2", "--t0", "1", "--duration", "0"],
                         ["--tic", "1", "--status", "REVIEW_A", "--period", "2", "--t0", "1", "--duration", "2.0"],
                         ["--tic", "1", "--status", "REVIEW_A", "--period", "2", "--t0", "1", "--duration", "3.0"],
                         ["--tic", "1", "--status", "REVIEW_A", "--period", "2", "--t0", "1", "--duration", "0.1", "--gaia-cache", "g.json"]):
                with self.assertRaises(SystemExit, msg=args):
                    gd.main(args + ["--out", td])
            with self.assertRaises(SystemExit):
                gd.main(["--bundle", str(b)])                              # --out still required for a dossier
            res = gd.main(["--tic", "1", "--status", "REVIEW_A", "--period", "2", "--t0", "1", "--duration", "0.1",
                           "--sde", "7", "--out", td])
        self.assertEqual(res["sections"]["review_triage"]["sde"], 7.0)


def synthetic_wcs():
    from astropy.wcs import WCS
    return WCS({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 6.0, "CRPIX2": 6.0, "CRVAL1": 120.0, "CRVAL2": -30.0,
                "CUNIT1": "deg", "CUNIT2": "deg", "CDELT1": -21.0 / 3600, "CDELT2": 21.0 / 3600, "PC1_1": math.cos(0.3), "PC1_2": math.sin(0.3),
                "PC2_1": -math.sin(0.3), "PC2_2": math.cos(0.3), "NAXIS1": 11, "NAXIS2": 11})


class GaiaCacheProjection(unittest.TestCase):
    def setUp(self):
        self.wcs = synthetic_wcs()
        self.ctx = dict(wcs=self.wcs, epoch_btjd=3500.0, target_xy=[5.2, 4.9])

    def test_projection_matches_the_production_target_helper(self):
        from astropy.io import fits
        ra, dec, pmra, pmdec = 120.001, -30.002, 250.0, -400.0
        hdr = fits.Header({"PMRA": pmra, "PMDEC": pmdec})
        shim = SimpleNamespace(hdu=[SimpleNamespace(header=hdr)], wcs=self.wcs, ra=ra, dec=dec, meta={})
        ap = np.zeros((11, 11), bool)
        ap[3:8, 3:8] = True
        _xy, diag = ald._extract_tpf_target_xy(shim, ap, np.ones((11, 11)), t_tpf=np.array([3499.0, 3500.0, 3501.0]),
                                                return_diag=True)
        mine = gd.radec_to_xy(self.wcs, ra, dec, pmra, pmdec, ref_epoch_jyear=2000.0, epoch_btjd=3500.0)
        np.testing.assert_allclose(mine, diag["wcs_xy"], atol=1e-9)
        still = gd.radec_to_xy(self.wcs, ra, dec, 0.0, 0.0, ref_epoch_jyear=2000.0, epoch_btjd=3500.0)
        moved = math.hypot(mine[0] - still[0], mine[1] - still[1]) * 21.0 * 1000.0   # mas
        years = (3500.0 + 2457000.0 - 2451545.0) / 365.25
        self.assertAlmostEqual(moved / years, math.hypot(pmra, pmdec), delta=0.01 * math.hypot(pmra, pmdec))

    def test_gaia_dr3_epoch_is_2016(self):
        a = gd.radec_to_xy(self.wcs, 120.0, -30.0, 1000.0, 0.0, ref_epoch_jyear=2016.0, epoch_btjd=3500.0)
        b = gd.radec_to_xy(self.wcs, 120.0, -30.0, 1000.0, 0.0, ref_epoch_jyear=2000.0, epoch_btjd=3500.0)
        self.assertGreater(math.hypot(a[0] - b[0], a[1] - b[1]), 0.5)      # 16 yr x 1 arcsec/yr = 0.76 px

    def nb(self, **kw):
        ra, dec = (float(v) for v in self.wcs.pixel_to_world_values(8.0, 5.0))
        return dict(dict(source_id="N1", ra=ra, dec=dec, phot_g_mean_mag=13.5, sep_arcsec=60.0), **kw)

    def test_cache_formats(self):
        tgt = dict(source_id="T", is_target=True, phot_g_mean_mag=11.0, ra=0.0, dec=0.0)
        for cache in ([tgt, self.nb()], {"42": [tgt, self.nb()]}, {"stars": [tgt, self.nb()]}):
            gaia, degr = gd.gaia_for_tpf(cache, 42, self.ctx)
            self.assertEqual(degr, [])
            self.assertEqual([(g["source_id"], g["is_target"]) for g in gaia], [("T", True), ("N1", False)])
            self.assertEqual((gaia[0]["x"], gaia[0]["y"]), (5.2, 4.9))          # target on the TPF target pixel
            np.testing.assert_allclose((gaia[1]["x"], gaia[1]["y"]), (8.0, 5.0), atol=1e-9)
            self.assertAlmostEqual(gaia[1]["delta_g"], 2.5)

    def test_nan_proper_motion_and_missing_target_xy_degrade_cleanly(self):
        # Gaia DR3 2-parameter astrometric stars carry NaN pmra/pmdec; they must default to 0, not produce NaN pixel coords.
        xy_zero = gd.radec_to_xy(self.wcs, 120.0, -30.0, pmra=0.0, pmdec=0.0, epoch_btjd=3500.0)
        xy_nan = gd.radec_to_xy(self.wcs, 120.0, -30.0, pmra=float("nan"), pmdec=float("nan"), epoch_btjd=3500.0)
        np.testing.assert_allclose(xy_nan, xy_zero, atol=1e-12)
        # Missing target_xy degrades to TPF_TARGET_XY_UNAVAILABLE instead of crashing; NaN ra/dec is unprojectable.
        nb_ok = self.nb(separation_arcsec=55.0, sep_arcsec=None)
        nb_nan = dict(source_id="NAN_POS", ra=float("nan"), dec=-30.0)
        gaia, degr = gd.gaia_for_tpf([nb_ok, nb_nan], "42", dict(wcs=self.wcs, epoch_btjd=3500.0, target_xy=None))
        self.assertEqual([g["source_id"] for g in gaia], ["N1"])
        self.assertEqual(gaia[0]["sep_arcsec"], 55.0)
        codes = [d["code"] for d in degr]
        self.assertIn("TPF_TARGET_XY_UNAVAILABLE", codes)
        self.assertIn("GAIA_NEIGHBOUR_NOT_PROJECTABLE", codes)

    def test_s5_entry_neighbours_without_positions_are_reported(self):
        cache = {"hosts": {"42": dict(source_id="T5", ra_deg=120.0, dec_deg=-30.0, neighbours=[
            dict(source_id="A", separation_arcsec=10.0, delta_g=3.0), dict(source_id="B", separation_arcsec=20.0, delta_g=1.0)])}}
        gaia, degr = gd.gaia_for_tpf(cache, "42", self.ctx)
        self.assertEqual([g["source_id"] for g in gaia], ["T5"])
        self.assertEqual(degr, [dict(code="GAIA_NEIGHBOUR_NOT_PROJECTABLE", reason="no ra/dec in the cache entry", n=2,
                                     source_ids=["A", "B"])])
        self.assertEqual(gd.gaia_for_tpf(cache, "43", self.ctx)[1][0]["code"], "GAIA_CACHE_NO_ENTRY")

    @unittest.skipUnless(S5.exists(), "S5 Gaia cache not on disk")
    def test_real_s5_cache_entry(self):
        cache = json.loads(S5.read_text(encoding="utf-8"))
        tic, entry = next((k, v) for k, v in cache["hosts"].items() if v.get("neighbours") and v.get("source_id"))
        gaia, degr = gd.gaia_for_tpf(cache, tic, self.ctx)
        self.assertEqual(gaia[0]["source_id"], entry["source_id"])
        self.assertEqual(degr[0]["n"], len(entry["neighbours"]))


def host_files(tic):
    return sorted(glob.glob(str(HOSTS / tic / "*_lc.fits"))), sorted(glob.glob(str(HOSTS / tic / "*_tp.fits")))


@unittest.skipUnless(len(host_files("112997638")[0]) == 2 and host_files("105681688")[1], "local SPOC FITS not on disk")
class RealSpocFits(unittest.TestCase):
    """Real local SPOC 2-min files (inj_cal_01 hosts); nothing is downloaded and every socket connect is blocked."""

    @classmethod
    def setUpClass(cls):
        cls.lcs2, _ = host_files("112997638")
        cls.lc1, (cls.tp,) = host_files("105681688")

    def test_single_sector_equals_the_production_flat(self):
        from m_harness import prodpath
        mine = gd.lc_from_fits(self.lc1)
        t, f = prodpath.production_flat(prodpath.load_production(), prodpath.ArrayLightCurve(*prodpath.read_raw(self.lc1[0])), v93=True)
        np.testing.assert_array_equal(mine["t"], t)
        np.testing.assert_array_equal(mine["f"], f)

    def test_two_sectors_are_stitched(self):
        lc = gd.lc_from_fits(self.lcs2)
        one = [gd.lc_from_fits([p])["t"] for p in self.lcs2]
        self.assertTrue(np.all(np.diff(lc["t"]) > 0))
        self.assertGreater(lc["t"].min(), one[0].min() - 1e-9)
        self.assertEqual(lc["t"].max(), one[1].max())
        self.assertEqual(len(lc["t"]), sum(len(x) for x in one))

    def test_spoc_wcs_matches_lightkurve(self):
        import lightkurve as lk                                     # local file read, no network
        from astropy.io import fits
        tpf = lk.read(self.tp)
        with fits.open(self.tp) as h:
            mine = gd._spoc_wcs(h[1].header)
        ra, dec = tpf.ra + 0.004, tpf.dec - 0.003
        np.testing.assert_allclose(mine.world_to_pixel_values(ra, dec), tpf.wcs.world_to_pixel_values(ra, dec), atol=1e-9)

    def test_tpf_maps_use_the_bitmask_cadences(self):
        from astropy.io import fits
        P, T0, dur = 3.7, 2666.0, 0.15
        tpf, ctx, notes = gd.tpf_from_fits(self.tp, P, T0, dur)
        with fits.open(self.tp) as h:
            d = h[1].data
            t, cube, q = np.asarray(d["TIME"], float), np.asarray(d["FLUX"], float), np.asarray(d["QUALITY"], int)
        ok = np.isfinite(t) & ((q & 175) == 0) & np.any(np.isfinite(cube), axis=(1, 2))
        self.assertLess(ok.sum(), np.isfinite(t).sum())                 # the file has flagged cadences to drop
        ref = ald.vr_tpf_maps(t[ok], cube[ok], P, T0, dur)
        np.testing.assert_array_equal(tpf["dI"], ref["dI"])
        np.testing.assert_array_equal(tpf["sigma"], ref["sigma"])
        self.assertEqual(tpf["dI_convention"], "OOT_MINUS_IN")
        self.assertEqual(notes, [])
        self.assertLess(math.hypot(ctx["target_xy"][0] - tpf["ap_xy"][0], ctx["target_xy"][1] - tpf["ap_xy"][1]), 1.0)
        self.assertAlmostEqual(ctx["epoch_btjd"], float(np.median(t[ok])))

    def test_end_to_end_offline(self):
        from astropy.io import fits
        with fits.open(self.tp) as h:
            wcs = gd._spoc_wcs(h[1].header)
        ra, dec = (float(v) for v in wcs.pixel_to_world_values(2.0, 8.0))
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "g.json"
            cache.write_text(json.dumps([dict(source_id="N", ra=ra, dec=dec, phot_g_mean_mag=14.0, sep_arcsec=80.0)]))
            with mock.patch.object(socket.socket, "connect", side_effect=OSError("blocked")) as conn, \
                    mock.patch.object(socket, "getaddrinfo", side_effect=OSError("blocked")) as dns:
                res = gd.main(["--tic", "105681688", "--status", "REVIEW_VETTING_HOLD", "--period", "3.7", "--t0", "1931.4",
                               "--duration", "0.15", "--sde", "10", "--lc-fits", *self.lc1, "--tpf-fits", self.tp,
                               "--gaia-cache", str(cache), "--out", td])
            text = Path(res["paths"]["json"]).read_text(encoding="utf-8")
            saved = json.loads(text, parse_constant=lambda c: self.fail(f"non-strict JSON token {c}"))
            html = Path(res["paths"]["html"]).read_text(encoding="utf-8")
            md = Path(res["paths"]["md"]).read_text(encoding="utf-8")
        self.assertEqual((conn.call_count, dns.call_count), (0, 0))
        rk = saved["sections"]["gaussian_psf_source_rank"]
        self.assertIsInstance(rk, dict)
        self.assertNotIn("VARIANCE_FROM_BORDER_MAD", text)
        self.assertNotIn("variance_source", rk)
        self.assertEqual(len(saved["sections"]["gaia_neighbours"]), 2)
        for side in ("odd", "even"):
            self.assertGreater(saved["sections"]["odd_even"][side]["n"], 0)
        self.assertIn("snr", saved["sections"]["secondary_phase_half"])
        self.assertEqual(saved["status"], "REVIEW_VETTING_HOLD")
        self.assertIn("id='review-panel'", html)
        self.assertIn("data:image/png;base64", html)
        self.assertIn("## Local input products", md)
        self.assertEqual([p["kind"] for p in saved["sections"]["input_products"]], ["lc", "tpf"])
        self.assertTrue(all(p["tic_id"] == "105681688" for p in saved["sections"]["input_products"]))

    def test_cross_tic_fits_refused_by_cli(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SystemExit):
                gd.main(["--tic", "105681688", "--status", "REVIEW_A", "--period", "3.7", "--t0", "1931.4",
                         "--duration", "0.15", "--lc-fits", self.lcs2[0], "--out", td])

    def test_tpf_without_gaia_renders_di_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            res = gd.main(["--tic", "105681688", "--status", "REVIEW_A", "--period", "3.7", "--t0", "1931.4",
                           "--duration", "0.15", "--tpf-fits", self.tp, "--out", td])
            html = Path(res["paths"]["html"]).read_text(encoding="utf-8")
        self.assertEqual(res["sections"]["gaussian_psf_source_rank"], "NOT_AVAILABLE")
        self.assertIn("data:image/png;base64", html)
        self.assertTrue(any("without source ranking" in n for n in res["notes"]))
        self.assertFalse(any("no dI map" in n for n in res["notes"]))


def _write_synth_fits(path, kind, tic=12345, timedel=120.0 / 86400.0, bjdrefi=2457000, bjdreff=0.0,
                      timesys="TDB", timeunit="d", sector=10):
    from astropy.io import fits
    h0 = fits.PrimaryHDU()
    h0.header["TICID"] = tic
    h0.header["SECTOR"] = sector
    h0.header["RA_OBJ"] = 120.0
    h0.header["DEC_OBJ"] = -30.0
    if kind == "lc":
        cols = [fits.Column(name="TIME", format="D", array=np.array([1.0, 2.0])),
                fits.Column(name="PDCSAP_FLUX", format="E", array=np.array([100.0, 100.0])),
                fits.Column(name="QUALITY", format="J", array=np.array([0, 0]))]
        h1 = fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")
        hdus = [h0, h1]
    else:
        cols = [fits.Column(name="TIME", format="D", array=np.array([1.0, 2.0])),
                fits.Column(name="FLUX", format="121E", dim="(11,11)", array=np.ones((2, 11, 11), dtype=np.float32)),
                fits.Column(name="QUALITY", format="J", array=np.array([0, 0]))]
        h1 = fits.BinTableHDU.from_columns(cols, name="PIXELS")
        h2 = fits.ImageHDU(np.full((11, 11), 3, dtype=np.int32), name="APERTURE")
        hdus = [h0, h1, h2]
    h1.header["TIMEDEL"] = timedel
    if bjdrefi is not None:
        h1.header["BJDREFI"] = bjdrefi
    if bjdreff is not None:
        h1.header["BJDREFF"] = bjdreff
    if timesys is not None:
        h1.header["TIMESYS"] = timesys
    if timeunit is not None:
        h1.header["TIMEUNIT"] = timeunit
    fits.HDUList(hdus).writeto(path, overwrite=True)


class SolReviewRegressions(unittest.TestCase):
    """Regressions for independent review findings P2-1..P2-4 and P3-1..P3-2."""

    def test_candidate_selects_candidate_peak_not_rank1_review(self):
        # Exact m1_220040935_b4_s0 shape: CANDIDATE host with Rank 1 REVIEW and Rank 2 CANDIDATE
        rec = dict(
            case_id="m1_220040935_b4_s0", tic_id="220040935", status="CANDIDATE",
            peaks=[dict(peak_rank=1, disposition="REVIEW", vetting_holds=["REVIEW_DIFF_IMAGE_CENTROID"]),
                   dict(peak_rank=2, disposition="CANDIDATE", vetting_holds=[])],
            all_gate_traces=[
                dict(peak_rank=1, period_days=2.300644, t0_btjd=100.0, duration_days=0.12, sde=14.0,
                     gates=[dict(gate="DEPTH", metrics=dict(core_depth_ppm=800.0))]),
                dict(peak_rank=2, period_days=1.539691, t0_btjd=101.0, duration_days=0.09, sde=11.5,
                     gates=[dict(gate="DEPTH", metrics=dict(core_depth_ppm=1400.0))]),
            ])
        b = gd.bundle_from_trace_record(rec)
        self.assertAlmostEqual(b["period_days"], 1.539691)
        self.assertEqual(b["sde"], 11.5)
        self.assertEqual(b["depth_ppm"], 1400.0)
        self.assertEqual(b["degradations"], [])
        # Missing CANDIDATE peak must emit CANDIDATE_PEAK_TRACE_MISSING instead of falling back to Rank 1 REVIEW
        bad = dict(rec, peaks=[dict(peak_rank=1, disposition="REVIEW")])
        b2 = gd.bundle_from_trace_record(bad)
        self.assertTrue(math.isnan(b2["period_days"]))
        self.assertEqual([d["code"] for d in b2["degradations"]], ["CANDIDATE_PEAK_TRACE_MISSING"])
        # REVIEW_* host with Rank 1 REJECTED and Rank 2 REVIEW picks Rank 2 REVIEW
        rev = dict(rec, status="REVIEW_VETTING_HOLD",
                   peaks=[dict(peak_rank=1, disposition="REJECTED"),
                          dict(peak_rank=2, disposition="REVIEW", vetting_holds=["REVIEW_DIFF_IMAGE_CENTROID"])])
        b3 = gd.bundle_from_trace_record(rev)
        self.assertAlmostEqual(b3["period_days"], 1.539691)
        self.assertEqual(dossier.display_label(b3["status"], b3["trace"]), "REVIEW_DIFF_IMAGE_OFFSET (display label)")

    def test_di_renders_without_gaia_and_clamps_axes(self):
        img = np.zeros((11, 11), float)
        img[5, 5] = 10.0
        sig = np.ones((11, 11), float)
        with tempfile.TemporaryDirectory() as td:
            res = dossier.build_dossier(dict(tic_id="77", status="REVIEW_A", tpf=dict(dI=img, sigma=sig)), td)
            html = Path(res["paths"]["html"]).read_text(encoding="utf-8")
        self.assertEqual(res["sections"]["gaussian_psf_source_rank"], "NOT_AVAILABLE")
        self.assertIn("data:image/png;base64", html)
        self.assertTrue(any("without source ranking" in n for n in res["notes"]))
        self.assertFalse(any("no dI map" in n for n in res["notes"]))
        # Verify _plot_di clamps axes even when a far off-stamp coordinate is plotted
        seen = {}
        orig_png = dossier._png
        def spy_png(fig):
            seen["xlim"] = fig.axes[0].get_xlim()
            seen["ylim"] = fig.axes[0].get_ylim()
            return orig_png(fig)
        with mock.patch.object(dossier, "_png", side_effect=spy_png):
            dossier._plot_di(img, dict(ap_xy=[5.0, 5.0]), [dict(source_id="FAR", x=100.0, y=50.0, is_target=False)], [])
        self.assertEqual(seen["xlim"], (-0.5, 10.5))
        self.assertEqual(seen["ylim"], (-0.5, 10.5))

    def test_fits_identity_validation_refuses_wrong_tic_product_cadence_and_time(self):
        with tempfile.TemporaryDirectory() as td:
            lc = Path(td) / "a_lc.fits"
            tp = Path(td) / "a_tp.fits"
            _write_synth_fits(lc, "lc", tic=12345)
            _write_synth_fits(tp, "tpf", tic=12345)
            meta = gd._validate_spoc_fits(lc, "12345", "lc")
            self.assertEqual((meta["tic_id"], meta["sector"], meta["timedel_s"]), ("12345", 10, 120.0))
            with self.assertRaisesRegex(ValueError, "TICID mismatch"):
                gd._validate_spoc_fits(lc, "99999", "lc")
            with self.assertRaisesRegex(ValueError, "LIGHTCURVE"):
                gd._validate_spoc_fits(tp, "12345", "lc")
            with self.assertRaisesRegex(ValueError, "PIXELS"):
                gd._validate_spoc_fits(lc, "12345", "tpf")
            slow = Path(td) / "slow_lc.fits"
            _write_synth_fits(slow, "lc", tic=12345, timedel=1800.0 / 86400.0)
            with self.assertRaisesRegex(ValueError, "120 s"):
                gd._validate_spoc_fits(slow, "12345", "lc")
            bad_ref = Path(td) / "bkjd_lc.fits"
            _write_synth_fits(bad_ref, "lc", tic=12345, bjdrefi=2454833)
            with self.assertRaisesRegex(ValueError, "BTJD"):
                gd._validate_spoc_fits(bad_ref, "12345", "lc")
            bad_sys = Path(td) / "utc_lc.fits"
            _write_synth_fits(bad_sys, "lc", tic=12345, timesys="UTC")
            with self.assertRaisesRegex(ValueError, "TIMESYS"):
                gd._validate_spoc_fits(bad_sys, "12345", "lc")
            # Round 2 sol P2-1: missing TIMESYS, fractional BJDREFI (2457000.75), missing/nonzero BJDREFF, wrong/missing TIMEUNIT
            no_sys = Path(td) / "no_sys_tp.fits"
            _write_synth_fits(no_sys, "tpf", tic=12345, timesys=None)
            with self.assertRaisesRegex(ValueError, "TIMESYS"):
                gd._validate_spoc_fits(no_sys, "12345", "tpf")
            frac_ref = Path(td) / "frac_ref_tp.fits"
            _write_synth_fits(frac_ref, "tpf", tic=12345, bjdrefi=2457000.75)
            with self.assertRaisesRegex(ValueError, "BTJD"):
                gd._validate_spoc_fits(frac_ref, "12345", "tpf")
            no_reff = Path(td) / "no_reff_lc.fits"
            _write_synth_fits(no_reff, "lc", tic=12345, bjdreff=None)
            with self.assertRaisesRegex(ValueError, "BTJD"):
                gd._validate_spoc_fits(no_reff, "12345", "lc")
            bad_unit = Path(td) / "sec_unit_lc.fits"
            _write_synth_fits(bad_unit, "lc", tic=12345, timeunit="s")
            with self.assertRaisesRegex(ValueError, "TIMEUNIT"):
                gd._validate_spoc_fits(bad_unit, "12345", "lc")
            no_unit = Path(td) / "no_unit_lc.fits"
            _write_synth_fits(no_unit, "lc", tic=12345, timeunit=None)
            with self.assertRaisesRegex(ValueError, "TIMEUNIT"):
                gd._validate_spoc_fits(no_unit, "12345", "lc")

    def test_rejected_tpf_wcs_is_never_promoted_as_target_xy(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "rej_tp.fits"
            _write_synth_fits(tp, "tpf", tic=12345)
            fake_diag = dict(wcs_xy=[100.0, 50.0], ap_xy=[5.0, 5.0], sector_epoch_btjd=3000.0,
                             wcs_fallback_reason="WCS_OUTSIDE_EXPANDED_APERTURE")
            fake_maps = dict(dI=np.ones((11, 11)), sigma=np.ones((11, 11)))
            fake_ald = SimpleNamespace(
                v93_pre=SimpleNamespace(quality_valid=lambda q, v93: np.ones_like(q, dtype=bool)),
                _extract_tpf_target_xy=lambda *a, **k: (None, fake_diag),
                vr_tpf_maps=lambda *a, **k: fake_maps,
            )
            with mock.patch.object(gd, "_production", return_value=(None, fake_ald)), \
                    mock.patch.object(gd, "_spoc_wcs", return_value=synthetic_wcs()):
                tpf, ctx, notes = gd.tpf_from_fits(tp, 3.0, 1.0, 0.1, expected_tic="12345")
            self.assertIsNone(tpf["target_xy"])
            self.assertIsNone(ctx["target_xy"])
            self.assertTrue(any("TPF_TARGET_XY_REJECTED" in n for n in notes))
            gaia, degr = gd.gaia_for_tpf([dict(source_id="T", is_target=True)], "12345", ctx)
            self.assertEqual(gaia, [])
            self.assertEqual([d["code"] for d in degr], ["TPF_TARGET_XY_UNAVAILABLE"])


if __name__ == "__main__":
    unittest.main()
