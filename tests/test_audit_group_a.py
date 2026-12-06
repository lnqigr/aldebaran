import hashlib
import json
import os
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from aldebaran_core import pixel_gaia as pg


def _worker_append(args):
    jsonl_path, csv_path, worker_id, n_writes = args
    import aldebaran as ald
    blob = "x" * 12000  # >8 KB per line to expose non-atomic OS append races
    for i in range(n_writes):
        rec = {"worker": worker_id, "seq": i, "payload": blob}
        ald._locked_append_text(jsonl_path, json.dumps(rec) + "\n")
        ald._locked_append_csv_rows(csv_path, [{"worker": worker_id, "seq": i, "tag": f"w{worker_id}_{i}"}])
    return worker_id


class AuditGroupAFixesTests(unittest.TestCase):
    def test_gaia_cache_supports_generic_cohort_and_s5_tics(self):
        entry = dict(ipd_frac_multi_peak=0.0, astrometric_excess_noise_sig=0.0, ruwe=1.0, neighbours=[])
        with tempfile.TemporaryDirectory() as td:
            # Generic cohort cache without s5_tics (PILOT-01 / P4 / P5)
            p1 = Path(td) / "pilot_gaia.json"
            raw1 = json.dumps({"cohort": "PILOT-01", "hosts": {"999": entry}}).encode("utf-8")
            p1.write_bytes(raw1)
            h1 = hashlib.sha256(raw1).hexdigest()
            self.assertEqual(pg.read_gaia_cache(p1, h1, "999")["status"], "ASSESSED")
            self.assertEqual(pg.read_gaia_cache(p1, h1, "888")["reason"], "CACHE_SCOPE_MISMATCH")

            # Explicit allowed_tics allowlist
            p2 = Path(td) / "p4_gaia.json"
            raw2 = json.dumps({"allowed_tics": ["42"], "hosts": {"42": entry}}).encode("utf-8")
            p2.write_bytes(raw2)
            h2 = hashlib.sha256(raw2).hexdigest()
            self.assertEqual(pg.read_gaia_cache(p2, h2, "42")["status"], "ASSESSED")
            self.assertEqual(pg.read_gaia_cache(p2, h2, "43")["reason"], "CACHE_SCOPE_MISMATCH")

            # Legacy s5_tics still strictly enforced
            p3 = Path(td) / "s5_gaia.json"
            raw3 = json.dumps({"s5_tics": ["1"], "hosts": {"1": entry, "2": entry}}).encode("utf-8")
            p3.write_bytes(raw3)
            h3 = hashlib.sha256(raw3).hexdigest()
            self.assertEqual(pg.read_gaia_cache(p3, h3, "1")["reason"], "CACHE_SCOPE_MISMATCH")

    def test_requirements_and_pbs_stage_aldebaran_core_and_wotan(self):
        root = Path(__file__).resolve().parents[1]
        req = (root / "requirements.txt").read_text(encoding="utf-8")
        cons = (root / "constraints-linux-py311.txt").read_text(encoding="utf-8")
        pbs = (root / "cluster" / "run_aldebaran.pbs").read_text(encoding="utf-8")
        self.assertIn("wotan", req)
        self.assertNotIn("triceratops==1.0.21", req)
        self.assertIn("wotan==2.1.1", cons)
        self.assertNotIn("triceratops==1.0.21", cons)
        self.assertIn("aldebaran_core", pbs)
        self.assertIn("ALDEBARAN_V93_PROFILE", pbs)

    def test_multiprocess_locked_jsonl_and_csv_no_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            jsonl_path = os.path.join(td, "rc2_all_gates.jsonl")
            csv_path = os.path.join(td, "experimental_v2_vetting.csv")
            n_workers, n_writes = 8, 12
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                list(ex.map(_worker_append, [(jsonl_path, csv_path, w, n_writes) for w in range(n_workers)]))
            lines = Path(jsonl_path).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), n_workers * n_writes)
            parsed = [json.loads(line) for line in lines]
            self.assertEqual(len({(r["worker"], r["seq"]) for r in parsed}), n_workers * n_writes)
            csv_lines = Path(csv_path).read_text(encoding="utf-8").splitlines()
            self.assertEqual(csv_lines[0], "worker,seq,tag")
            self.assertEqual(csv_lines.count("worker,seq,tag"), 1)
            self.assertEqual(len(csv_lines), 1 + n_workers * n_writes)


if __name__ == "__main__":
    unittest.main()
