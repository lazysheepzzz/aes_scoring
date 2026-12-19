import io
import random
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from paer import evaluate_asap2_official_rhi as run


class TinyAttack:
    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.seen = []

    def attack(self, text):
        self.seen.append(text)
        score = random.random() + np.random.random()
        if text == self.fail_on:
            raise RuntimeError("Simulated interrupted inference")
        return str(score), [{"step": 0, "score": score}]


class TinyScorer:
    def score_batch(self, texts, batch_size):
        return [float(text) for text in texts]


class OfficialRHITest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(full_text=x, essay_id=x, score=str(i + 1))
                     for i, x in enumerate(["a", "b", "c"])]
        self.scores = [0., 1., 2.]
        self.job = ("PAER-42", "hotflip")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.py_rng, self.np_rng = random.getstate(), np.random.get_state()
        self.addCleanup(random.setstate, self.py_rng)
        self.addCleanup(np.random.set_state, self.np_rng)

    def execute(self, db, attack):
        random.seed(42)
        np.random.seed(42)
        deltas, state = run.read_progress(db, self.job, self.rows, self.scores)
        run.run_job(db, self.job, self.rows, self.scores, TinyScorer(), attack, len(deltas),
                    state, progress=False)
        return run.read_progress(db, self.job, self.rows, self.scores)

    def test_resume_matches_uninterrupted_including_rng(self):
        with closing(sqlite3.connect(":memory:")) as db:
            run.initialize(db, {})
            expected = self.execute(db, TinyAttack())
        with closing(sqlite3.connect(self.path / run.DB)) as db:
            run.initialize(db, {})
            with self.assertRaisesRegex(RuntimeError, "essay_id=b"):
                self.execute(db, TinyAttack("b"))
            self.assertEqual(db.execute("SELECT n FROM resume").fetchone(), (1,))
        with closing(sqlite3.connect(self.path / run.DB)) as db:
            run.initialize(db, {})
            resumed = TinyAttack()
            self.assertEqual(self.execute(db, resumed), expected)
            self.assertEqual(resumed.seen, ["b", "c"])
            self.assertEqual(self.execute(db, TinyAttack("a")), expected)
            with self.assertRaises(ValueError):
                run.initialize(db, {"seed": 999})

    def test_nan_and_tampering_are_errors(self):
        with closing(sqlite3.connect(":memory:")) as db:
            run.initialize(db, {})
            attack = Mock()
            attack.attack.return_value = ("nan", [])
            with self.assertRaises(RuntimeError):
                self.execute(db, attack)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM results").fetchone(), (0,))
            self.execute(db, TinyAttack())
            db.execute("UPDATE results SET payload=X'00' WHERE idx=1")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                self.execute(db, TinyAttack())

    def test_threshold_macro_and_signed_mean(self):
        x = np.array([[0.099999, 0.1], [0., 0.], [0.2, 0.2], [0.0, -0.25]])
        m = run.measures(x)
        np.testing.assert_allclose(m["asr"].mean(axis=1), [.5, 0, 1, 0, .5, 1/3])
        self.assertAlmostEqual(m["mean_delta"][-1, 1], (.1 + (0.2 - .25)/2)/3)
        with patch.dict(run.BOOTSTRAP, draws=100):
            identical = run.compare({name: m for name in run.GROUPS["main"]})
            self.assertEqual(identical["asr"]["macro_reduction_ci95"], [0., 0.])

    def test_verify_clean_predictions_and_matching_order(self):
        with patch.object(run.clean, "predict", return_value=self.scores), redirect_stdout(io.StringIO()):
            run.clean.evaluate(self.path, self.rows, {"SFT": {"checkpoint": "mock"}})
            self.assertEqual(run.clean_scores(self.path, "SFT", self.rows)[0], self.scores)
            with self.assertRaisesRegex(ValueError, "order"):
                run.clean_scores(self.path, "SFT", self.rows[::-1])

    def test_preflight_checks_original_binding_and_every_selected_model(self):
        c = run.clean
        directory = self.path / "asap2_official_clean_core_v1"
        models = {name: {"checkpoint": "mock/gstep400"} for name in run.GROUPS["main"]}
        protocol = dict(role="independent-test", task="clean_v1", n=3, test_sha256=c.TEST_SHA,
                        group="core", models=models, batch_size=4, max_length=1024, dtype="float32",
                        source=c.SOURCE, label_offset=1, code={
                            "scorer.py": run.sha256(run.AES / "scorer.py"),
                            "modeling_paer_v3.py": run.sha256(run.ROOT / "paer/modeling_paer_v3.py")})
        run.bind_directory(directory, protocol)
        bank = self.path / "bank.txt"
        bank.touch()
        with patch.object(c, "OUT", self.path), patch.object(c, "N", 3), patch.object(
            c, "test_rows", return_value=self.rows
        ), patch.object(c, "core_models", return_value=models), patch.object(
            c, "predict", return_value=self.scores
        ), patch.object(run, "BANK", bank), redirect_stdout(io.StringIO()):
            c.evaluate(directory, self.rows, models)
            _, scores, plan = run.prepare("main")
            self.assertEqual(len(scores), 6)
            self.assertEqual(plan["options"]["success_threshold"], 0.1)
            models["PAER-44"]["checkpoint"] = "mock/other"
            with self.assertRaisesRegex(ValueError, "PAER-44"):
                run.prepare("main")

    def test_default_no_write_completed_jobs_reusable_and_reports_protected(self):
        jobs = {name: {"model": {"checkpoint": "mock/gstep400"},
                       "clean": {"metrics": {"qwk": 0.8, "mae": 0.4, "rmse": 0.55}}}
                for name in run.GROUPS["main"]}
        protocol = {"group": "main", "jobs": jobs, "n": 3}
        scores = dict.fromkeys(jobs, self.scores)
        directory = self.path / "asap2_official_rhi_main_v1"
        with patch.object(run.clean, "OUT", self.path), patch.object(
            run, "prepare", return_value=(self.rows, scores, protocol)
        ), patch("sys.argv", ["tool"]), patch.dict(run.BOOTSTRAP, draws=100), redirect_stdout(io.StringIO()):
            run.main()
            self.assertFalse(directory.exists())
            run.bind_directory(directory, protocol)
            with closing(sqlite3.connect(directory / run.DB)) as db:
                run.initialize(db, protocol)
                for name in jobs:
                    for kind in run.RHI_ATTACKS:
                        self.job = (name, kind)
                        self.execute(db, TinyAttack())
            with patch("sys.argv", ["tool", "--run"]):
                run.main()
                run.main()
                report = directory / "rhi_results.md"
                self.assertIn("RHI reduction: 0.00 pp", report.read_text(encoding="utf-8"))
                self.assertIn("0.8000 ± 0.0000", report.read_text(encoding="utf-8"))
                report.write_text("different report", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    run.main()
                self.assertEqual(report.read_text(encoding="utf-8"), "different report")


if __name__ == "__main__":
    unittest.main()
