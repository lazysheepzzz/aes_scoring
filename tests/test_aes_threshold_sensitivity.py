import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from paer import evaluate_aes_rhi_threshold_sensitivity as evaluation
from paer.evaluate_aes_rhi_threshold_sensitivity import counts, rhi_macro
from paer.rhi_experiment_utils import checkpoint_identity, read_json, save_json, sha256


class Thresholds(unittest.TestCase):
    def setUp(self):
        self.ids = list("abcd")
        self.rows = [
            dict(essay_id=i, perturbed_text="retained", delta=d, original_score=0.,
                 perturbed_score=d, success=d >= .3)
            for i, d in zip(self.ids, [.1999999, .2, .2999999, .3])
        ]
        self.payload = dict(summary=dict(attack="hotflip", success_threshold=.3, asr=.25),
                            details=self.rows)

    def test_inclusive_cutoffs_without_rounding(self):
        self.assertEqual(counts(self.payload, self.ids, "hotflip"), [3, 1])

    def test_reject_mixed_protocols_or_unpaired_samples(self):
        with self.assertRaises(ValueError):
            counts(self.payload, self.ids[::-1], "hotflip")
        self.payload["summary"]["success_threshold"] = .1
        with self.assertRaises(ValueError):
            counts(self.payload, self.ids, "hotflip")

    def test_attack_failure_not_counted_as_unsuccessful(self):
        self.rows[0]["perturbed_text"] = None
        with self.assertRaises(ValueError):
            counts(self.payload, self.ids, "hotflip")

    def test_macro_gives_injection_one_family_weight(self):
        self.assertAlmostEqual(rhi_macro(1., 0., 1., 0.), .5)


class MultiSeedThresholds(unittest.TestCase):
    """Use temporary metadata and mock child outputs only, never an actual model."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.out = root / "outputs"
        data, bank = root / "valid.csv", root / "bank.txt"
        data.write_text("essay_id\n" + "".join(f"{i}\n" for i in range(1154)))
        bank.touch()
        for f in ("whitebox/eval_hotflip_defended.py", "paer/modeling_paer.py",
                  "paer/modeling_paer_v3.py", "paer/rhi_experiment_utils.py"):
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).touch()
        changes = patch.multiple(evaluation, ROOT=root, __file__=str(root / "test.py"),
                                 DATA=data, BANK=bank, ENTRY=root / "entry.py")
        changes.start()
        self.addCleanup(changes.stop)
        Path(evaluation.__file__).touch()
        evaluation.ENTRY.touch()
        main = dict(checkpoints={}, selection_hashes={}, seed=42, steps=30, n_essays=1154,
                    smoke=False, success_threshold=.1, data_sha256=sha256(data), bank_sha256=sha256(bank))
        for seed in (43, 44):
            for key, model in (("mixed", "mixed_at_rhi"), ("paer", "paer_rhi_v3")):
                suffix = "_run02" if seed == 44 and key == "paer" else ""
                run = self.out / f"aes_{model}_seed{seed}{suffix}"
                sel = self.out / f"aes_{model}_checkpoint_selection_uniform30_seed{seed}{suffix}"
                cp = run / ("gstep1000" if seed == 43 else "gstep600")
                cp.mkdir(parents=True)
                (cp / "model.safetensors").write_bytes(f"{seed}/{key}".encode())
                weights = checkpoint_identity(cp)
                inputs = dict(valid_sha256=sha256(data), train_sha256="t", trace_sha256="r",
                              checkpoint={}, essay_counts_by_attack={})
                save_json(run / "rhi_training_inputs.json", inputs)
                save_json(run / "launcher_config.json", dict(seed=seed, experiment_name=model))
                save_json(sel / "best_checkpoint.json", dict(checkpoint_name=cp.name, checkpoint_path=str(cp),
                                                             eligible=True, mlm_used_for_selection=False))
                save_json(sel / "subset_ids.json", dict(essay_ids=list(range(256))))
                args = dict(selection_steps=30, rudimentary_selection_steps=30, injection_selection_steps=30,
                            seed=42, subset_seed=42, subset_size=256, max_checkpoint_step=1400, success_threshold=.1)
                save_json(sel / "rhi_run_binding.json", dict(arguments=args, training_inputs=inputs,
                          candidate_weights={cp.name: weights}, valid_sha256=sha256(data),
                          bank_sha256=sha256(bank), c0_weights={}))
                if seed == 44:
                    main["checkpoints"][key] = dict(files=weights, path=str(cp))
                    main["selection_hashes"][key] = sha256(sel / "best_checkpoint.json")
        self.binding = self.out / "aes_rhi_uniform30_full_evaluation_development_trainseed44_attackseed42_run02/rhi_run_binding.json"
        save_json(self.binding, main)
        self.cli = ["test", "--train-seeds", "43", "44"]

    def test_preflight_both_before_running(self):
        with patch.object(evaluation.subprocess, "run") as child:
            with patch("sys.argv", self.cli + ["--dry-run"]):
                evaluation.main()
            self.assertFalse(list(self.out.glob("*thresholds*")))
            main = read_json(self.binding)
            main["checkpoints"]["paer"]["files"] = {}
            save_json(self.binding, main)
            with patch("sys.argv", self.cli), self.assertRaisesRegex(ValueError, "seed-44 main"):
                evaluation.main()
            child.assert_not_called()

    def test_serial_smoke_cutoffs_and_resume(self):
        def fake_child(cmd, check):
            def flag(k):
                return cmd[cmd.index("--" + k) + 1]
            self.assertTrue(check)
            self.assertEqual([flag(k) for k in ("seed", "n-steps", "success-threshold", "n-essays")],
                             ["42", "30", "0.3", "2"])
            folder, attack = Path(flag("out")), flag("attack")
            save_json(folder / "run_manifest.json", dict(attack=attack, n_essays=2, seed=42,
                      success_threshold=.3, victim=flag("checkpoint"), data=flag("valid")))
            rows = [dict(essay_id=i, original_score=0, perturbed_score=d, delta=d,
                         perturbed_text="fixture", success=d >= .3) for i, d in enumerate((.2, .3))]
            summary = dict(attack=attack, asr=.5, success_threshold=.3)
            save_json(folder / f"{attack}_details.json", dict(summary=summary, details=rows))
            save_json(folder / "asr_summary.json", [summary])

        with patch("sys.argv", self.cli + ["--smoke"]), patch.object(
                evaluation.subprocess, "run", side_effect=fake_child) as child:
            evaluation.main()
            self.assertEqual(child.call_count, 16)
            evaluation.main()
            self.assertEqual(child.call_count, 16)
        for suffix in ("trainseed43_attackseed42", "trainseed44_attackseed42_run02"):
            folder = self.out / f"smoke_aes_rhi_thresholds_020_030_{suffix}"
            data = read_json(folder / "threshold_counts.json")
            self.assertEqual(data["counts"]["paer_rhi_v3"]["hotflip"], [2, 1])
            self.assertEqual(data["attack_seed"], 42)
        self.assertFalse((self.out / "aes_rhi_thresholds_020_030_seed42").exists())
