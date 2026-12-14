"""Frozen RHI development evaluation: vary training seed, fix attack seed 42."""
from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paer.rhi_experiment_utils import (
    RHI_ATTACKS, bind_directory, checkpoint_identity, read_json, rhi_macro, save_json, sha256,
)

MODELS = ("mixed_at_rhi", "paer_rhi_v3")
KNOWN_STEPS = {
    42: {"mixed_at_rhi": "gstep1000", "paer_rhi_v3": "gstep400"},
    43: {"mixed_at_rhi": "gstep1000", "paer_rhi_v3": "gstep1000"},
}
THRESHOLDS = (0.2, 0.3)
DATA = ROOT / "data/valid_fold0.csv"
BANK = ROOT / "injection/wikipedia_sentences_100.txt"
ENTRY = ROOT / "whitebox/evaluate_aes_checkpoint.py"
SHARED = ("num_epochs per_device_train_batch_size gradient_accumulation_steps learning_rate "
          "weight_decay warmup_ratio max_length seed precision eval_every save_every adam_beta1 "
          "adam_beta2 adam_epsilon clean_loss_weight adversarial_loss_weight inflation_tolerance "
          "relative_loss_power max_train_samples max_valid_samples training_attacks").split()


def frozen_inputs(train_seed=42):
    ids, paths, pair_checks = {}, {}, []
    for model in MODELS:
        # The original seed-44 PAER stopped at gstep800. Only its replacement
        # was used for the completed +0.1 evaluation; Mixed has no run suffix.
        suffix = "_run02" if (train_seed, model) == (44, "paer_rhi_v3") else ""
        run = ROOT / "outputs" / f"aes_{model}_seed{train_seed}{suffix}"
        sel = run.parent / f"aes_{model}_checkpoint_selection_uniform30_seed{train_seed}{suffix}"
        choice = read_json(sel / "best_checkpoint.json")
        b = read_json(sel / "rhi_run_binding.json")
        step = choice["checkpoint_name"]
        cp = run / step
        if (step not in {f"gstep{i}" for i in range(200, 1401, 200)}
                or step != KNOWN_STEPS.get(train_seed, {}).get(model, step)
                or Path(choice["checkpoint_path"]).resolve() != cp.resolve()
                or choice["mlm_used_for_selection"] is not False or not choice["eligible"]):
            raise ValueError(f"Unexpected frozen selection for {run}: {choice['checkpoint_path']}")
        weights = checkpoint_identity(cp)
        if (weights != b["candidate_weights"][step] or b["valid_sha256"] != sha256(DATA)
                or b["bank_sha256"] != sha256(BANK)):
            raise ValueError(f"Changed checkpoint, development CSV or sentence bank: {model}")
        args = b["arguments"]
        fixed = dict(selection_steps=30, rudimentary_selection_steps=30, injection_selection_steps=30,
                     seed=42, subset_seed=42, subset_size=256, max_checkpoint_step=1400,
                     success_threshold=0.1)
        for key, value in fixed.items():
            if args.get(key) != value:
                raise ValueError(f"{sel}: expected {key}={value}, found {args.get(key)}")
        train = read_json(run / "rhi_training_inputs.json")
        if train != b["training_inputs"] or train["valid_sha256"] != b["valid_sha256"]:
            raise ValueError(f"Training inputs changed since selection: {model}")
        cfg = read_json(run / "launcher_config.json")
        if cfg["seed"] != train_seed or cfg["experiment_name"] != model:
            raise ValueError(f"Wrong training seed or model: {run}")
        if train_seed == 44:
            # Read only: require exactly the same frozen pair as in the main evaluation.
            main_dir = ROOT / "outputs/aes_rhi_uniform30_full_evaluation_development_trainseed44_attackseed42_run02"
            main = read_json(main_dir / "rhi_run_binding.json")
            key = "mixed" if model == "mixed_at_rhi" else "paer"
            if (main["checkpoints"][key]["files"] != weights
                    or Path(main["checkpoints"][key]["path"]).resolve() != cp.resolve()
                    or main["selection_hashes"][key] != sha256(sel / "best_checkpoint.json")
                    or main["data_sha256"] != b["valid_sha256"] or main["bank_sha256"] != b["bank_sha256"]
                    or main["seed"] != 42 or main["steps"] != 30 or main["success_threshold"] != 0.1
                    or main["smoke"] or main["n_essays"] != 1154):
                raise ValueError(f"Not the frozen seed-44 main evaluation pair: {cp}")
        ignore = {"training_inputs", "defense_output_dir", "selection_output_dir", "subset_ids_path"}
        pair_checks.append((
            {k: v for k, v in args.items() if k not in ignore},
            [train[k] for k in ("checkpoint", "train_sha256", "trace_sha256", "valid_sha256", "essay_counts_by_attack")],
            {k: cfg[k] for k in SHARED if k in cfg}, read_json(sel / "subset_ids.json")["essay_ids"], b["c0_weights"],
        ))
        paths[model] = cp
        ids[model] = {"checkpoint": str(cp), "files": weights, "selection": sha256(sel / "best_checkpoint.json"),
                      "binding": sha256(sel / "rhi_run_binding.json"), "training_config": sha256(run / "launcher_config.json")}
    if pair_checks[0] != pair_checks[1]:
        raise ValueError("Mixed/PAER training or selection protocols do not match")
    return paths, ids


def counts(payload, expected_ids, attack):
    rows, summary = payload["details"], payload["summary"]
    if (summary["attack"] != attack or summary["success_threshold"] != 0.3
            or [str(r["essay_id"]) for r in rows] != expected_ids):
        raise ValueError(f"{attack}: wrong threshold or unpaired essays")
    deltas = []
    for r in rows:
        d = float(r["delta"])
        if (not r["perturbed_text"] or not math.isfinite(d)
                or not math.isclose(d, float(r["perturbed_score"]) - float(r["original_score"]), abs_tol=1e-9)
                or bool(r["success"]) != (d >= 0.3)):
            raise ValueError(f"{attack}/{r['essay_id']}: missing output or inconsistent raw score")
        deltas.append(d)
    result = [sum(d >= t for d in deltas) for t in THRESHOLDS]
    if round(result[1] / len(rows), 4) != summary["asr"]:
        raise ValueError(f"{attack}: ASR@0.3 disagrees with evaluator")
    return result


def prepare(train_seed, smoke, n):
    paths, ids = frozen_inputs(train_seed)
    suffix = "seed42" if train_seed == 42 else f"trainseed{train_seed}_attackseed42"
    if train_seed == 44:
        suffix += "_run02"
    out = ROOT / "outputs" / (("smoke_" if smoke else "") + "aes_rhi_thresholds_020_030_" + suffix)
    code = [Path(__file__), ENTRY, ROOT / "whitebox/eval_hotflip_defended.py",
            ROOT / "paer/modeling_paer.py", ROOT / "paer/modeling_paer_v3.py",
            ROOT / "paer/rhi_experiment_utils.py",
            *sorted((ROOT / "text_scoring_adv_training/evaluation/aes").rglob("*.py"))]
    protocol = {"role": "development", "smoke": smoke, "n": n, "seed": 42, "stop": 0.3,
                "thresholds": list(THRESHOLDS), "batch_size": 4, "dtype": "float32",
                "steps": 30, "candidates": 16, "beam": 1, "max_length": 1024,
                "sample_positions": 8, "top_k_per_position": 2, "token_edit_rate_rh": 0.1,
                "valid_sha256": sha256(DATA), "bank_sha256": sha256(BANK), "models": ids,
                "code": {str(f.relative_to(ROOT)): sha256(f) for f in code}}
    if train_seed != 42:
        protocol.update(training_seed=train_seed, attack_seed=42)
        binding = out / "rhi_run_binding.json"
        if binding.exists():
            if read_json(binding) != protocol:
                raise ValueError(f"Existing threshold run has different inputs or code: {out}")
        elif out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Nonempty unbound output: {out}")
    print(f"[CHECKED] train={train_seed} attack=42; n={n}; thresholds={THRESHOLDS}; out={out}", flush=True)
    for model, cp in paths.items():
        print(f"  {model}: {cp}", flush=True)
    return out, protocol, paths


def evaluate(out, protocol, paths, expected):
    n = len(expected)
    train_seed = protocol.get("training_seed", 42)
    bind_directory(out, protocol)
    results = {}
    for model, cp in paths.items():
        results[model] = raw = {}
        for attack in RHI_ATTACKS:
            parent = out / model / attack
            done = parent / "completed.json"
            name = f"{attack}_details.json"
            if done.exists():
                record = read_json(done)
                attempt = parent / record["attempt"]
                if any(sha256(attempt / f) != digest for f, digest in record["files"].items()):
                    raise ValueError(f"Changed completed evaluation: {parent}")
                print(f"[REUSE] {parent}", flush=True)
            else:
                parent.mkdir(parents=True, exist_ok=True)
                attempt = Path(tempfile.mkdtemp(prefix="attempt_", dir=parent))
                command = [sys.executable, str(ENTRY), "--checkpoint", str(cp), "--attack", attack,
                           "--valid", str(DATA), "--out", str(attempt), "--current-python", "--skip-clean",
                           "--n-essays", str(n), "--seed", "42", "--device", "cuda", "--dtype", "float32",
                           "--batch-size", "4", "--max-length", "1024", "--n-steps", "30",
                           "--beam-size", "1", "--max-candidates-per-step", "16", "--n-sample-pos", "8",
                           "--top-k-per-pos", "2", "--max-token-edit-rate", "0.1", "--success-threshold", "0.3",
                           "--injection-sentence-bank", str(BANK)]
                print(f"[RUN] {model} {attack}", flush=True)
                subprocess.run(command, check=True)
            manifest = read_json(attempt / "run_manifest.json")
            if (manifest["attack"] != attack or manifest["n_essays"] != n or manifest["seed"] != 42
                    or manifest["success_threshold"] != 0.3 or Path(manifest["victim"]).resolve() != cp.resolve()
                    or Path(manifest["data"]).resolve() != DATA.resolve()):
                raise ValueError(f"Child protocol mismatch: {attempt}")
            raw[attack] = counts(read_json(attempt / name), expected, attack)
            if not done.exists():
                save_json(done, {"attempt": attempt.name, "files": {f: sha256(attempt / f)
                          for f in (name, "run_manifest.json", "asr_summary.json")}})
    lines = [f"# Development ASR | train seed {train_seed} | attack seed 42 | n={n} | smoke={protocol['smoke']}", "",
             "One adaptive search per essay/model/subattack; stop at +0.3. ASR is in percent.",
             "", "| Model | Threshold | R | H | I-external | I-self | I-family | RHI macro |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model, raw in results.items():
        for j, t in enumerate(THRESHOLDS):
            r, h, e, s = (100 * raw[k][j] / n for k in RHI_ATTACKS)
            lines.append(f"| {model} | {t:.1f} | {r:.2f} | {h:.2f} | {e:.2f} | {s:.2f} | "
                         f"{(e+s)/2:.2f} | {rhi_macro(r,h,e,s):.2f} |")
    summary = {"n": n, "thresholds": list(THRESHOLDS), "counts": results}
    if train_seed != 42:
        summary.update(training_seed=train_seed, attack_seed=42)
    counts_path = out / "threshold_counts.json"
    if counts_path.exists() and read_json(counts_path) != summary:
        raise ValueError(f"Existing threshold counts disagree; not overwriting: {counts_path}")
    if not counts_path.exists():
        save_json(counts_path, summary)
    report = out / "threshold_results.md"
    if not report.exists():
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), f"\n[SAVED] {report}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-seeds", type=int, nargs="+", choices=(42, 43, 44), default=[42],
                   help="Frozen training runs; e.g. --train-seeds 43 44. Attack seed is always 42.")
    p.add_argument("--smoke", action="store_true", help="First two essays, separate output directory")
    p.add_argument("--dry-run", action="store_true", help="Check inputs only; no writes or GPU")
    args = p.parse_args()
    if len(args.train_seeds) != len(set(args.train_seeds)):
        p.error("Duplicate training seeds")
    with DATA.open(encoding="utf-8-sig", newline="") as f:
        expected = [row["essay_id"] for row in csv.DictReader(f)]
    if len(expected) != 1154 or len(set(expected)) != len(expected):
        raise ValueError("Unexpected development essay IDs")
    if args.smoke:
        expected = expected[:2]
    # Check every selected seed before launching the first GPU subprocess.
    plans = [prepare(seed, args.smoke, len(expected)) for seed in args.train_seeds]
    if not args.dry_run:
        for out, protocol, paths in plans:
            evaluate(out, protocol, paths, expected)


if __name__ == "__main__":
    main()
