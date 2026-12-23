"""Reference results, invalid inputs and offline rendering. Run from the repo root."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import json
import subprocess
import sys
import xml.etree.ElementTree as ET

import draw_threads
import replay

ROOT = Path(__file__).resolve().parents[1]


class ReferenceResults(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = replay.analyze()

    def test_nearest_rank(self):
        self.assertEqual(replay.p95(list(range(100, 0, -1))), 95)
        self.assertEqual(replay.p95(list(range(1, 121))), 114)
        with self.assertRaises(ValueError):
            replay.p95([])

    def test_equal_output_does_not_imply_correctness(self):
        p = self.report["prefix"]
        self.assertEqual(p["matched_pairs"], 64)
        self.assertEqual(p["correct_per_policy"], 48)
        self.assertAlmostEqual(p["rebuild"]["mean_ms"], 948.2, places=1)
        self.assertAlmostEqual(p["reuse"]["mean_ms"], 221.5, places=1)
        self.assertAlmostEqual(p["change_pct"], -76.64, places=2)
        self.assertAlmostEqual(p["sensitivity_pct"], -73.85, places=2)

    def test_trace_pairing(self):
        s = self.report["scheduling"]
        self.assertEqual((s["higher_ready_share"], s["pairs"]), (25, 28))
        self.assertAlmostEqual(s["examples"]["112"]["max_other_wait_ms"], 484.29, places=2)

    def test_worker_decision_uses_all_five_conditions(self):
        first, repeat = self.report["workers"]
        self.assertEqual(sum(first["checks"].values()), 5)
        self.assertEqual({k for k, v in repeat["checks"].items() if not v},
                         {"median_within_5pct", "both_rounds_lower"})
        self.assertAlmostEqual(repeat["p95_change_pct"], -10.67, places=2)
        self.assertAlmostEqual(repeat["median_change_pct"], 6.32, places=2)
        self.assertEqual(self.report["selected_threads"], 8)

    def test_initial_load_is_not_a_serial_sample(self):
        for run, p95, slow in zip(self.report["response"], [673.0, 245.06], [8, 1]):
            self.assertEqual(run["serial"]["n"], 100)
            self.assertAlmostEqual(run["serial"]["p95_ms"], p95, places=2)
            self.assertEqual((run["slow_500ms"], run["correct"]), (slow, 69))

    def test_tail_event_includes_wait_but_is_counted_only_once(self):
        r = self.report["response"][1]["peak"]
        self.assertEqual((r["case"], r["major_faults"]), ("T092", 0))
        self.assertAlmostEqual(r["total_ms"], 5855.73, places=2)
        self.assertAlmostEqual(r["forward_pct"], 99.74, places=2)

    def test_cli_works_outside_repo(self):
        with TemporaryDirectory() as work:
            p = subprocess.run([sys.executable, "-B", str(ROOT / "replay.py"), "--json", "--verify"],
                               cwd=work, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(p.stdout), self.report)

    def test_figures_are_reproducible(self):
        with TemporaryDirectory() as work, mock.patch.object(draw_threads, "ROOT", Path(work)):
            draw_threads.create_plot()
            draw_threads.latency_plot()
            for name in ["perfetto.svg", "latency.svg"]:
                src = Path("figures") / name
                actual = (Path(work) / src).read_text(encoding="utf-8").strip()
                ET.fromstring(actual)
                self.assertEqual(actual, (ROOT / src).read_text(encoding="utf-8").strip())


class InvalidInputs(TestCase):
    def test_shifted_pair(self):
        rows = replay.read("prefix.csv", 128)
        rows[17], rows[18] = rows[18], rows[17]
        with self.assertRaises(ValueError):
            replay.prefix(rows, {})

    def test_changed_output(self):
        rows = replay.read("prefix.csv", 128)
        for field, bad in (("prediction", "4"), ("feature_sha256", "0" * 64),
                           ("score_sha256", "1" * 64)):
            with self.subTest(field=field), mock.patch.dict(rows[0], {field: bad}):
                with self.assertRaisesRegex(ValueError, "paired"):
                    replay.prefix(rows, {})

    def test_invalid_time(self):
        for value in ("-1", "NaN", "inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replay.number({"t": value}, "t")

    def test_incorrect_hit_flag(self):
        rows = replay.read("workers.csv", 512)[:256]
        rows[0]["hit"] = "1"
        with self.assertRaisesRegex(ValueError, "hit flag"):
            replay.workers(rows)

    def test_forward_cannot_exceed_parent_interval(self):
        rows = replay.read("response.csv", 202)[:101]
        rows[1]["call_ns"] = "1"
        with self.assertRaisesRegex(ValueError, "outside"):
            replay.responses(rows, {})

    def test_truncated_csv(self):
        with TemporaryDirectory() as work:
            (Path(work) / "bad.csv").write_text("row,value\n1,4\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected 2"):
                replay.read("bad.csv", 2, Path(work))
