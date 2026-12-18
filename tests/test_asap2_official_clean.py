import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from paer import evaluate_asap2_official_clean as clean


class CleanTest(unittest.TestCase):
    def test_errors_are_not_clipped_or_rounded(self):
        result = clean.metrics([0, 1, 5], [-0.2, 0.6, 5.2])
        self.assertEqual(result["qwk"], 1)
        self.assertAlmostEqual(result["mae"], 0.8 / 3)
        self.assertAlmostEqual(result["rmse"], 0.08 ** 0.5)
        with self.assertRaises(ValueError):
            clean.metrics([0, 1], [0, float("nan")])
        with self.assertRaises(ValueError):
            clean.metrics([0, 1], [1])

    def test_resume_and_detect_tampering(self):
        rows = [{"essay_id": "a", "score": "1"}, {"essay_id": "b", "score": "6"}]
        models = {"example": {"checkpoint": "mock/step"}}
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            out = Path(temp)
            with patch.object(clean, "predict", return_value=[0., 5.]) as predict:
                clean.evaluate(out, rows, models)
                clean.evaluate(out, rows, models)
                predict.assert_called_once()
                self.assertEqual(clean.read_json(out / "example/completed.json")["metrics"]["mae"], 0)
                with self.assertRaises(ValueError):
                    clean.evaluate(out, rows[::-1], models)
                with (out / "example/predictions.csv").open("a") as f:
                    f.write("extra")
                with self.assertRaises(ValueError):
                    clean.evaluate(out, rows, models)

    def test_default_preflight_no_output(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            with patch.object(clean, "test_rows", return_value=[]), patch.object(
                clean, "core_models", return_value={"SFT": {"checkpoint": "mock"}}
            ), patch.object(clean, "predict") as predict, patch(
                "sys.argv", ["eval", "--output-dir", temp]
            ):
                clean.main()
                predict.assert_not_called()
                self.assertFalse(list(Path(temp).iterdir()))

    def test_core_verifies_all_seeds(self):
        def frozen(seed):
            paths = {"mixed_at_rhi": Path(f"mixed{seed}/step")}
            ids = {"mixed_at_rhi": {"checkpoint": f"mixed{seed}/step"},
                   "paer_rhi_v3": {"checkpoint": f"paer{seed}/step"}}
            return paths, ids

        inputs = {"train_sha256": clean.FOLDS["train"], "valid_sha256": clean.FOLDS["valid"],
                  "checkpoint": {"hash": "mock"}, "c0_weights": {"hash": "mock"}}
        with patch.object(clean, "frozen_inputs", side_effect=frozen), patch.object(
            clean, "checkpoint_identity", return_value={"hash": "mock"}
        ), patch.object(clean, "read_json", return_value=inputs):
            models = clean.core_models()
            self.assertEqual(len(models), 8)
            self.assertEqual(models["PAER-44"]["checkpoint"], "paer44/step")
            inputs["train_sha256"] = "wrong"
            with self.assertRaises(ValueError):
                clean.core_models()
