"""Bug-hunt regressions for aldebaran_core/dossier.py (P2C1B-ORCH-P2-1, P2C1B-ORCH-P2-2, CARBON-P2-2, P2C1B-ORCH-P3-1 and the
OPUS-BH-DOS-* audit findings). Every bug test fails on 3d41a45dbe and passes after the fix; the three exceptions are a
fixture control (test_border_mad_alone_raises_the_false_warning) and two guards on the new sigma wiring. The
TooFewFinitePixels and JsonSafeNumpyScalars tests fail on 207098e0b8 except the boundary control
test_three_finite_pixels_are_ranked."""
import json
import math
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import aldebaran as ald                  # noqa: E402
from aldebaran_core import dossier       # noqa: E402

SIG = 0.02
TARGET = dict(source_id='t', x=5.0, y=5.0, is_target=True, sep_arcsec=0.0)
NBR = dict(source_id='n', x=8.0, y=3.0, is_target=False, sep_arcsec=75.0)


def psf(x=5.0, y=5.0, amp=10.0, shape=(11, 11)):
    return amp * dossier._prf(shape, x, y)


class BackgroundOffsetSign(unittest.TestCase):
    """P2C1B-ORCH-P2-1: the sign test must see the image as the fit does, after a constant background."""

    def test_strong_positive_transit_on_negative_offset_is_ranked(self):
        img = psf(amp=500 * SIG * 2 * math.pi) - 5 * SIG + np.random.default_rng(1).normal(0, SIG, (11, 11))
        rk = dossier.gaussian_psf_source_rank(img, [TARGET, NBR], variance=SIG ** 2)
        self.assertEqual(rk['status'], 'OK')                    # base: NO_POSITIVE_SOURCE with n_pos < n_neg
        self.assertTrue(rk['ranking'][0]['is_target'])
        self.assertGreater(rk['n_pixels_pos_neg'][0], rk['n_pixels_pos_neg'][1])

    def test_negative_blob_on_positive_offset_is_still_refused(self):
        img = -psf(amp=50 * SIG * 2 * math.pi) + 5 * SIG + np.random.default_rng(2).normal(0, SIG, (11, 11))
        rk = dossier.gaussian_psf_source_rank(img, [TARGET, NBR], variance=SIG ** 2)
        self.assertEqual((rk['status'], rk['ranking']), ('NO_POSITIVE_SOURCE', []))


class NanPixelsAreMasked(unittest.TestCase):
    """P2C1B-ORCH-P2-2: a NaN dI pixel carries no weight and no degree of freedom."""

    def test_one_nan_on_an_exact_psf_gives_a_perfect_fit(self):
        img = psf()
        img[5, 5] = np.nan
        rk = dossier.gaussian_psf_source_rank(img, [TARGET, NBR], variance=SIG ** 2)
        self.assertEqual(rk['status'], 'OK')
        self.assertLess(rk['chi2_red_best'], 1e-12)             # base: 35.8 and a false UNCATALOGUED_SOURCE_WARNING
        self.assertFalse(rk['uncatalogued_source_warning'])
        self.assertAlmostEqual(rk['ranking'][0]['amplitude'], 10.0, places=9)

    def test_dof_counts_finite_pixels_only(self):
        rng = np.random.default_rng(3)
        img = psf() + rng.normal(0, SIG, (11, 11))
        ref = dossier.gaussian_psf_source_rank(img, [TARGET], variance=SIG ** 2)
        masked = img.copy()
        masked[0, :] = np.nan                                   # 11 border pixels lost
        rk = dossier.gaussian_psf_source_rank(masked, [TARGET], variance=SIG ** 2)
        chi2 = rk['ranking'][0]['chi2']
        self.assertAlmostEqual(rk['chi2_red_best'], chi2 / (121 - 11 - 2), places=12)
        self.assertLess(abs(rk['chi2_red_best'] - ref['chi2_red_best']), 0.5)

    def test_variance_is_checked_on_finite_pixels_only(self):
        img = psf() + np.random.default_rng(4).normal(0, SIG, (11, 11))
        var = np.full((11, 11), SIG ** 2)
        img[0, 0], var[0, 0] = np.nan, np.inf                    # the masked pixel may carry any variance
        self.assertEqual(dossier.gaussian_psf_source_rank(img, [TARGET], variance=var)['status'], 'OK')
        var[1, 1] = 0.0                                          # a finite pixel may not
        with self.assertRaises(ValueError):
            dossier.gaussian_psf_source_rank(img, [TARGET], variance=var)


class BorderVariance(unittest.TestCase):
    """CARBON-P2-2 (a): each stamp corner enters the border MAD once."""

    def test_corners_are_not_double_counted(self):
        img = np.zeros((5, 5))
        img[0, 1:4] = img[-1, 1:4] = img[1:4, 0] = img[1:4, -1] = [1.0, -1.0, 2.0]
        img[[0, 0, -1, -1], [0, -1, 0, -1]] = 9.0
        img[2, 2] = 50.0
        edge = np.ones((5, 5), bool)
        edge[1:-1, 1:-1] = False
        once = img[edge]
        twice = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])

        def mad(x):
            return 1.4826 * float(np.median(np.abs(x - np.median(x))))
        self.assertNotAlmostEqual(mad(once), mad(twice))         # the fixture discriminates the two border sets
        rk = dossier.gaussian_psf_source_rank(img, [dict(source_id='c', x=2.0, y=2.0)])
        self.assertAlmostEqual(rk['border_sigma'], mad(once), places=12)

    def test_nan_border_pixels_are_ignored(self):
        img = psf() + 1.0 + np.random.default_rng(5).normal(0, SIG, (11, 11))      # sky level far from the 0.0 fill
        ref = dossier.gaussian_psf_source_rank(img, [TARGET])['border_sigma']
        img[0, :] = img[:, 0] = np.nan                                              # half the border masked
        got = dossier.gaussian_psf_source_rank(img, [TARGET])['border_sigma']
        self.assertLess(abs(got - ref), 0.3 * ref)                                  # 0.0 fills would give a MAD near 1

    def test_fallback_estimate_is_labelled_by_its_source(self):
        """Codex D4: with no finite border the estimate is the stamp scatter and says so."""
        img = psf() + np.random.default_rng(8).normal(0, SIG, (11, 11))
        img[0, :] = img[-1, :] = img[:, 0] = img[:, -1] = np.nan
        rk = dossier.gaussian_psf_source_rank(img, [TARGET])
        self.assertEqual(rk['variance_source'], 'VARIANCE_FROM_STAMP_STD')
        self.assertAlmostEqual(rk['border_sigma'], float(np.std(img[np.isfinite(img)])), places=12)
        self.assertTrue(rk['warnings'][0].startswith('VARIANCE_FROM_STAMP_STD'))
        self.assertFalse(any(w.startswith('VARIANCE_FROM_BORDER_MAD') for w in rk['warnings']))
        flat = np.zeros((11, 11))
        flat[0, :] = flat[-1, :] = flat[:, 0] = flat[:, -1] = np.nan
        self.assertEqual(dossier.gaussian_psf_source_rank(flat, [TARGET])['variance_source'], 'VARIANCE_UNIT_FALLBACK')


def bright_star_cube(seed=7, n_days=27.0, P=3.3, t0=1.2, dur=0.15, depth=3e-3, flux=2e5, jitter_px=0.03):
    """TESS-like 2-min cube of one bright on-target star with photon noise, pointing jitter and a transit."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, n_days, 2.0 / 1440.0)
    yy, xx = np.mgrid[0:11, 0:11]
    dx, dy = rng.normal(0, jitter_px, (2, t.size))
    ph = (t - t0 + 0.5 * P) % P - 0.5 * P
    scale = np.where(np.abs(ph) < 0.5 * dur, 1.0 - depth, 1.0)
    g = np.exp(-0.5 * ((xx[None] - 5.0 - dx[:, None, None]) ** 2 + (yy[None] - 5.0 - dy[:, None, None]) ** 2))
    model = flux / (2 * math.pi) * g * scale[:, None, None] + 300.0
    return t, rng.poisson(model).astype(float), P, t0, dur


class EmpiricalPerPixelVariance(unittest.TestCase):
    """CARBON-P2-2 (b): the dossier uses vr_tpf_maps sigma**2, so a bright on-target transit is not called uncatalogued."""

    @classmethod
    def setUpClass(cls):
        t, cube, P, t0, dur = bright_star_cube()
        cls.maps = ald.vr_tpf_maps(t, cube, P, t0, dur)
        cls.bundle = dict(tic_id='9', status='CANDIDATE', period_days=P, t0_btjd=t0, duration_days=dur,
                          gaia=[TARGET, NBR], tpf=dict(dI=cls.maps['dI'], sigma=cls.maps['sigma']))

    def test_border_mad_alone_raises_the_false_warning(self):           # the fixture discriminates
        rk = dossier.gaussian_psf_source_rank(self.maps['dI'], [TARGET, NBR])
        self.assertTrue(rk['uncatalogued_source_warning'])

    def test_dossier_uses_the_empirical_sigma(self):
        with tempfile.TemporaryDirectory() as td:
            rk = dossier.build_dossier(self.bundle, td)['sections']['gaussian_psf_source_rank']
        self.assertEqual(rk['status'], 'OK')
        self.assertTrue(rk['ranking'][0]['is_target'])
        self.assertFalse(rk['uncatalogued_source_warning'])
        self.assertFalse(any('VARIANCE_FROM_BORDER_MAD' in w for w in rk['warnings']))

    def test_invalid_sigma_pixels_are_masked_not_fatal(self):
        sig = np.array(self.maps['sigma'], float)
        sig[0, 0] = np.inf                                       # vr_tpf_maps marks an invalid pixel with sigma = inf
        with tempfile.TemporaryDirectory() as td:
            rk = dossier.build_dossier(dict(self.bundle, tpf=dict(dI=self.maps['dI'], sigma=sig)), td)
        self.assertEqual(rk['sections']['gaussian_psf_source_rank']['status'], 'OK')

    def test_signal_bearing_invalid_pixel_is_masked_like_an_explicit_nan(self):
        """Codex D2: the invalid pixel must leave the fit, not stay in it with a placeholder variance."""
        sig = np.array(self.maps['sigma'], float)
        dI = np.asarray(self.maps['dI'], float)
        peak = np.unravel_index(int(np.argmax(dI)), dI.shape)
        sig[peak] = np.inf
        with tempfile.TemporaryDirectory() as td:
            got = dossier.build_dossier(dict(self.bundle, tpf=dict(dI=dI, sigma=sig)), td)['sections']['gaussian_psf_source_rank']
        ref_dI = dI.copy()
        ref_dI[peak] = np.nan
        ok = np.isfinite(sig)
        ref = dossier.gaussian_psf_source_rank(ref_dI, [TARGET, NBR], variance=np.where(ok, sig, 1.0) ** 2)
        self.assertAlmostEqual(got['chi2_red_best'], ref['chi2_red_best'], places=9)
        self.assertAlmostEqual(got['ranking'][0]['amplitude'], ref['ranking'][0]['amplitude'], places=6)

    def test_mismatched_sigma_shape_is_ignored_and_reported(self):
        """Codex D3: sigma must be one value per dI pixel; a malformed optional field never aborts the dossier."""
        for bad in (np.full((2, 2), 1.0), np.full((1, 11), 1.0)):
            with tempfile.TemporaryDirectory() as td:
                res = dossier.build_dossier(dict(self.bundle, tpf=dict(dI=self.maps['dI'], sigma=bad)), td)
            self.assertTrue(any('TPF_SIGMA_SHAPE_MISMATCH' in n for n in res['notes']))
            self.assertEqual(res['sections']['gaussian_psf_source_rank']['variance_source'], 'VARIANCE_FROM_BORDER_MAD')

    def test_explicit_variance_wins_over_sigma(self):
        b = dict(self.bundle, tpf=dict(dI=self.maps['dI'], sigma=self.maps['sigma'], variance=1e12))
        with tempfile.TemporaryDirectory() as td:
            rk = dossier.build_dossier(b, td)['sections']['gaussian_psf_source_rank']
        self.assertEqual(rk['status'], 'NO_POSITIVE_SOURCE')       # the huge supplied variance is used as given


class PrfUnderflow(unittest.TestCase):
    """P2C1B-ORCH-P3-1: a star far outside the stamp is dropped without a divide warning."""

    def test_no_runtime_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self.assertFalse(np.any(dossier._prf((11, 11), 80.0, 5.0)))
            rk = dossier.gaussian_psf_source_rank(psf(), [TARGET, dict(source_id='far', x=80.0, y=5.0)], variance=SIG ** 2)
        self.assertEqual(rk['out_of_stamp'], ['far'])


class BuildDossierEdgeCases(unittest.TestCase):
    """OPUS-BH-DOS-1..3: build_dossier must not raise on an optional part and must write strict JSON."""

    def test_numpy_aperture_centre_does_not_crash(self):
        b = dict(tic_id='1', status='CANDIDATE', gaia=[TARGET, NBR],
                 tpf=dict(dI=psf() + np.random.default_rng(6).normal(0, SIG, (11, 11)), ap_xy=np.array([5.0, 5.0]), variance=SIG ** 2))
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(dossier.build_dossier(b, td)['sections']['gaussian_psf_source_rank']['status'], 'OK')

    def test_none_ephemeris_reads_as_missing(self):
        with tempfile.TemporaryDirectory() as td:
            res = dossier.build_dossier(dict(tic_id='2', status='CANDIDATE', period_days=None, t0_btjd=None,
                                             duration_days=None, lc=dict(t=[1.0], f=[1.0])), td)
        self.assertTrue(math.isnan(res['period_days']))
        self.assertTrue(any('light curve NOT_AVAILABLE' in n for n in res['notes']))

    def test_json_is_strict(self):
        def refuse(token):
            raise ValueError(token)
        with tempfile.TemporaryDirectory() as td:
            res = dossier.build_dossier(dict(tic_id='3', status='CANDIDATE'), td)
            saved = json.loads(Path(res['paths']['json']).read_text(encoding='utf-8'), parse_constant=refuse)
        self.assertIsNone(saved['period_days'])
        self.assertTrue(math.isnan(res['period_days']))          # the returned dict keeps the float


class TooFewFinitePixels(unittest.TestCase):
    """Orchestrator P3: (a, b) leave no degree of freedom on 2 finite pixels; such a stamp is NO_DATA, not a ranking."""

    def test_two_finite_pixels_are_no_data(self):
        img = np.full((11, 11), np.nan)
        img[5, 5], img[5, 6] = psf()[5, 5], psf()[5, 6]
        rk = dossier.gaussian_psf_source_rank(img, [TARGET, NBR], variance=SIG ** 2)
        self.assertEqual((rk['status'], rk['ranking']), ('NO_DATA', []))      # base: OK with chi2_red 0 on dof 0

    def test_three_finite_pixels_are_ranked(self):                          # boundary control
        img = np.full((11, 11), np.nan)
        for j in (4, 5, 6):
            img[5, j] = psf()[5, j]
        self.assertEqual(dossier.gaussian_psf_source_rank(img, [TARGET, NBR], variance=SIG ** 2)['status'], 'OK')


class JsonSafeNumpyScalars(unittest.TestCase):
    """Orchestrator P3: NumPy scalars become Python values before the finiteness check, not strings via default=str."""

    def test_numpy_scalars_round_trip_as_json_values(self):
        x = dict(a=np.float32('nan'), b=np.float64(1.5), c=np.int64(3), d=np.bool_(True), e=np.float32(2.5),
                 f=[np.float32('inf'), np.int32(-1)])
        text = json.dumps(dossier._json_safe(x), allow_nan=False, default=str)
        self.assertEqual(json.loads(text), dict(a=None, b=1.5, c=3, d=True, e=2.5, f=[None, -1]))

    def test_longdouble_values(self):
        # Codex review of b5ebf10b41 (P3): np.longdouble.item() returns np.longdouble on x86-64 Linux, so .item()
        # alone left it to default=str ("nan", "inf", "1.25")
        x = [np.longdouble("nan"), np.longdouble("inf"), np.longdouble("1.25")]
        text = json.dumps(dossier._json_safe(x), allow_nan=False, default=str)
        self.assertEqual(json.loads(text), [None, None, 1.25])

    def test_dossier_json_holds_numpy_values_as_numbers(self):
        b = dict(tic_id='4', status='CANDIDATE', sde=np.float32(9.5), depth_ppm=np.float32('nan'))   # passed through as given
        with tempfile.TemporaryDirectory() as td:
            res = dossier.build_dossier(b, td)
            saved = json.loads(Path(res['paths']['json']).read_text(encoding='utf-8'))
        self.assertEqual(saved['sde'], 9.5)                                  # base: the string "9.5"
        self.assertIsNone(saved['depth_ppm'])                               # base: the string "nan"


def gauss(n, x, y, amp):
    yy, xx = np.mgrid[0:n, 0:n]
    return amp * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2))


class SignedFitSignRule(unittest.TestCase):
    """Carbon item 63.1 (CODEX-D1): the sign is decided by the signed fit over the stars and a template grid."""

    def rank(self, img, stars):
        return dossier.gaussian_psf_source_rank(img, stars, variance=1.0)

    def test_small_stamp_exact_psf_signs(self):
        star = [dict(source_id='t', x=1.0, y=1.0, is_target=True)]
        pos = self.rank(gauss(3, 1, 1, 40.0), star)
        self.assertEqual(pos['status'], 'OK')                               # 12c610ff27: NO_POSITIVE_SOURCE [1, 4]
        self.assertAlmostEqual(pos['ranking'][0]['amplitude_snr'], 23.5847, places=3)
        self.assertEqual(pos['n_pixels_pos_neg'], [1, 4])                   # kept, diagnostic only
        self.assertEqual(self.rank(gauss(3, 1, 1, -40.0), star)['status'], 'NO_POSITIVE_SOURCE')

    def test_uncatalogued_negative_blob_with_a_distant_gaia_star_is_refused(self):
        for n, far in ((3, (4.0, 4.0)), (5, (5.0, 5.0)), (11, (8.0, 8.0)), (11, (13.0, 13.0))):
            c = (n - 1) / 2
            img = gauss(n, c, c, -80.0)
            with self.subTest(n=n, far=far):
                # the distant star alone fits a positive amplitude above 3 sigma (conditions 1 and 2 hold)
                self.assertGreater(dossier._signed_snr(dossier._prf((n, n), *far), np.ones((n, n)), img), 3.0)
                rk = self.rank(img, [dict(source_id='far', x=far[0], y=far[1])])
                self.assertEqual((rk['status'], rk['ranking']), ('NO_POSITIVE_SOURCE', []))
                z_pos, z_neg = rk['grid_pos_neg_max_snr']
                self.assertGreater(z_neg, z_pos)

    def test_positive_source_with_negative_residual_is_ok_and_warned(self):
        img = gauss(11, 5, 5, 200.0) + gauss(11, 1.5, 8.5, -20.0) + np.random.default_rng(0).normal(0, 1, (11, 11))
        rk = self.rank(img, [dict(source_id='t', x=5.0, y=5.0, is_target=True)])
        self.assertEqual(rk['status'], 'OK')
        warn = [w for w in rk['warnings'] if w.startswith('SIGNIFICANT_NEGATIVE_RESIDUAL_WARNING')]
        self.assertEqual(len(warn), 1)
        self.assertGreater(rk['residual_grid_neg_max_snr'], 3.0)
        self.assertIn(f"{rk['residual_grid_neg_max_snr']:.1f} sigma fits the residual", warn[0])

    def test_small_isolated_source_is_not_warned(self):
        rk = self.rank(gauss(3, 1, 1, 40.0), [dict(source_id='t', x=1.0, y=1.0)])
        self.assertFalse(any('NEGATIVE_RESIDUAL' in w for w in rk['warnings']))

    def test_clean_bright_source_is_not_warned(self):
        # Carbon item 64: the warning reads the residual grid; on the raw grid an isolated exact PSF alone gives a
        # negative signed SNR of 0.22 (5x5) and 0.11 (11x11) times its own, which warned on b5ebf10b41
        for n in (5, 11):
            c = (n - 1) / 2
            rk = self.rank(gauss(n, c, c, 40.0), [dict(source_id='t', x=c, y=c)])
            with self.subTest(n=n):
                self.assertEqual(rk['status'], 'OK')
                self.assertGreater(rk['grid_pos_neg_max_snr'][1], 3.0)          # raw grid unchanged (item 63.1)
                self.assertLess(rk['residual_grid_neg_max_snr'], 1e-6)
                self.assertFalse(any('NEGATIVE_RESIDUAL' in w for w in rk['warnings']))

    def test_background_offset_invariance(self):
        for n in (3, 5, 11):
            c = (n - 1) / 2
            star = [dict(source_id='t', x=c, y=c), dict(source_id='n', x=c + 1.3, y=c - 0.7)]
            ref = self.rank(gauss(n, c, c, 40.0), star)
            for off in (1000.0, -1000.0):
                with self.subTest(n=n, off=off):
                    rk = self.rank(gauss(n, c, c, 40.0) + off, star)
                    self.assertEqual((rk['status'], rk['warnings']), (ref['status'], ref['warnings']))
                    np.testing.assert_allclose(rk['grid_pos_neg_max_snr'], ref['grid_pos_neg_max_snr'], rtol=1e-6, atol=1e-9)
                    self.assertEqual([r['source_id'] for r in rk['ranking']], [r['source_id'] for r in ref['ranking']])
                    np.testing.assert_allclose([r['amplitude_snr'] for r in rk['ranking']],
                                               [r['amplitude_snr'] for r in ref['ranking']], rtol=1e-6)

    def test_condition_1_weak_positive_is_refused(self):
        rk = self.rank(gauss(11, 5, 5, 1.0), [dict(source_id='t', x=5.0, y=5.0)])   # signed SNR 1.68, grid [1.68, 0.18]
        self.assertEqual(rk['status'], 'NO_POSITIVE_SOURCE')

    def test_condition_2_best_gaia_model_negative_is_refused(self):
        # uncatalogued strong positive at (2, 2): the grid is positive; star A sits on a -30 blob (-69 sigma), star B
        # off the positive source fits +12 sigma. The best Gaia model is negative, so nothing is ranked.
        img = gauss(11, 2, 2, 100.0) + gauss(11, 8, 8, -30.0)
        rk = self.rank(img, [dict(source_id='A', x=8.0, y=8.0), dict(source_id='B', x=4.0, y=4.0)])
        self.assertGreater(rk['grid_pos_neg_max_snr'][0], rk['grid_pos_neg_max_snr'][1])
        self.assertEqual(rk['status'], 'NO_POSITIVE_SOURCE')

    def test_signed_fit_fields_are_reported(self):
        img = gauss(11, 5, 5, 40.0) + 7.0
        rk = self.rank(img, [dict(source_id='t', x=5.0, y=5.0), dict(source_id='n', x=9.5, y=0.5)])
        self.assertEqual(rk['status'], 'OK')
        by_id = {r['source_id']: r for r in rk['ranking']}
        self.assertAlmostEqual(by_id['t']['background_free'], 7.0, places=9)
        self.assertLess(by_id['t']['chi2_signed'], 1e-12)
        self.assertLess(by_id['n']['amplitude_free'], 0.0)                     # the clipped and signed fits differ here
        for r in rk['ranking']:                                                # independent unweighted least squares
            T = dossier._prf(img.shape, r['x'], r['y'])
            A = np.column_stack([np.ones(img.size), T.ravel()])
            (b, a), *_ = np.linalg.lstsq(A, img.ravel(), rcond=None)
            self.assertAlmostEqual(r['background_free'], b, places=8)
            self.assertAlmostEqual(r['chi2_signed'], float(np.sum((img.ravel() - A @ [b, a]) ** 2)), places=6)


if __name__ == '__main__':
    unittest.main()
