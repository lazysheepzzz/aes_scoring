"""Clean-only ASAP 2.0 evaluation. Default: offline preflight, no inference."""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paer.evaluate_aes_rhi_threshold_sensitivity import frozen_inputs
from paer.prepare_asap2_official_test import FOLDS, SOURCE
from paer.rhi_experiment_utils import (
    bind_directory, checkpoint_identity, read_json, save_json, sha256,
)

OUT = ROOT / "outputs"
TEST = ROOT / "artifacts/asap2_official_v1/asap2_official_test.csv"
TEST_SHA = "5e54f896985c62cef439837b20f8ba90d275562bcc00dd4668a3696bfa8c0e40"
N = 7421


def test_rows():
    report = read_json(TEST.with_name("split_audit.json"))
    if (report["source"] != SOURCE or not report["official_train_partition_verified"]
            or report["test_csv_sha256"] != TEST_SHA or sha256(TEST) != TEST_SHA
            or report["local_fold_sha256_crlf"] != FOLDS):
        raise ValueError("Expected verified official CSV and original development split")
    with TEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != N or any(r["set"] != "test" for r in rows):
        raise ValueError("Wrong official split or sample count")
    return rows


def core_models():
    base = ROOT / "deberta_checkpoints/fold0_best"
    cft = OUT / "aes_clean_continuation_seed42/best"
    models = {name: {"checkpoint": str(p), "files": checkpoint_identity(p)}
              for name, p in (("SFT", base), ("CFT", cft))}
    for seed in (42, 43, 44):
        paths, ids = frozen_inputs(seed)
        inputs = read_json(paths["mixed_at_rhi"].parent / "rhi_training_inputs.json")
        selection = OUT / f"aes_mixed_at_rhi_checkpoint_selection_uniform30_seed{seed}"
        binding = read_json(selection / "rhi_run_binding.json")
        if (models["SFT"]["files"] != inputs["checkpoint"]
                or models["CFT"]["files"] != binding["c0_weights"]
                or inputs["train_sha256"] != FOLDS["train"]
                or inputs["valid_sha256"] != FOLDS["valid"]):
            raise ValueError(f"Baseline weights or split differs from seed {seed} training/selection")
        models[f"Mixed-AT-{seed}"] = ids["mixed_at_rhi"]
        models[f"PAER-{seed}"] = ids["paer_rhi_v3"]
    return models


def ablations():
    models = {}
    for name, step in (("without_token_localization", "gstep400"), ("without_routing", "gstep1000")):
        prefix = f"aes_paer_rhi_v3_{name}"
        directory = OUT / f"{prefix}_checkpoint_selection_uniform30_seed42"
        selection = directory / "best_checkpoint.json"
        choice = read_json(selection)
        binding = read_json(directory / "rhi_run_binding.json")
        checkpoint = OUT / f"{prefix}_seed42" / step
        files = checkpoint_identity(checkpoint)
        if (choice["checkpoint_name"] != step or not choice["eligible"]
                or Path(choice["checkpoint_path"]).resolve() != checkpoint.resolve()
                or choice["mlm_used_for_selection"] or binding["mlm_used_for_selection"]
                or binding["valid_sha256"] != FOLDS["valid"]
                or binding["training_inputs"]["train_sha256"] != FOLDS["train"]
                or binding["candidate_weights"][step] != files
                or any(binding["arguments"][k] != 30 for k in
                       ("selection_steps", "rudimentary_selection_steps", "injection_selection_steps"))):
            raise ValueError(f"Unexpected ablation selection: {selection}")
        models[name] = {"checkpoint": str(checkpoint), "files": files, "selection": sha256(selection)}
    return models


def specialists():
    # Reuse the three frozen specialist selections. The old transfer job records
    # their file hashes before evaluation; no MLM or test metric selects weights.
    from mlm_guided.evaluate_aes_seed42_missing_transfers import selection_paths

    choices = selection_paths(OUT, OUT / "aes_paer_rhi_v3_retrained_ablations_seed42_run02")
    binding = OUT / "aes_seed42_missing_mlm_transfers/rhi_run_binding.json"
    history = read_json(binding)
    ref = history["reference"]
    if (history["smoke"] or history["mlm_used_for_selection"] or history["n_essays"] != 1154
            or ref["seed"] != 42 or ref["data_sha256"] != FOLDS["valid"]
            or ref["evaluation_role"] != "development" or sha256(ROOT / ref["data"]) != FOLDS["valid"]):
        raise ValueError(f"Unexpected specialist development record: {binding}")

    models = {}
    for name, legacy, qwk in (("AT-R", "D-Rudimentary-v2", .8196),
                              ("AT-H", "D-HotFlip", .8216),
                              ("AT-I", "D-Injection", .8288)):
        path, step = choices[legacy]
        selected = read_json(path)
        job = history["jobs"][legacy]
        cp = (ROOT / selected["checkpoint_path"]).resolve()
        if (not cp.is_relative_to(OUT.resolve()) or cp.name != step
                or selected["checkpoint_name"] != step or round(selected["clean_qwk"], 4) != qwk
                or cp != (ROOT / job["checkpoint"]).resolve() or sha256(path) != job["selection_sha256"]):
            raise ValueError(f"{name}: selection differs from the frozen {step} record: {path}")
        files = checkpoint_identity(cp)
        if files != job["files"]:
            raise ValueError(f"{name}: checkpoint changed since the historical evaluation: {cp}")
        models[name] = {"checkpoint": str(cp), "files": files, "selection": sha256(path),
                        "historical_binding": sha256(binding)}
    return models


def metrics(labels, predictions):
    import numpy as np
    from sklearn.metrics import cohen_kappa_score

    y, p = np.asarray(labels, dtype=float), np.asarray(predictions, dtype=float)
    if y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Incomplete or non-finite predictions")
    # Same primary QWK and raw continuous errors as whitebox/eval_hotflip_defended.py.
    qwk = cohen_kappa_score(y.astype(int), np.clip(np.round(p), 0, 5).astype(int),
                            weights="quadratic")
    return {"n": len(y), "qwk": float(qwk), "mae": float(np.abs(p-y).mean()),
            "rmse": float(np.sqrt(np.mean((p-y)**2)))}


def predict(cp, rows):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from tqdm import trange
    from text_scoring_adv_training.evaluation.aes.scorer import AESScorer

    scorer = AESScorer(cp, device="cuda", dtype=torch.float32)
    scores = []
    for i in trange(0, len(rows), 4, desc=cp.parent.name):
        scores.extend(scorer.score_batch([r["full_text"] for r in rows[i:i+4]], batch_size=4))
    return scores


def evaluate(directory, rows, models):
    labels = [int(r["score"]) - 1 for r in rows]
    lines = ["# ASAP 2.0 official test | clean essays", "",
             "| Model | Checkpoint | N | QWK | MAE | RMSE |",
             "|---|---|---:|---:|---:|---:|"]
    for name, info in models.items():
        cp = Path(info["checkpoint"])
        done = directory / name / "completed.json"
        if done.is_file():
            record = read_json(done)
            if record["predictions_sha256"] != sha256(done.with_name("predictions.csv")):
                raise ValueError(f"Changed predictions: {name}")
            with done.with_name("predictions.csv").open(encoding="utf-8", newline="") as stream:
                saved = list(csv.DictReader(stream))
            if [r["essay_id"] for r in saved] != [r["essay_id"] for r in rows]:
                raise ValueError(f"Changed essay order: {name}")
            result = metrics(labels, [float(r["prediction"]) for r in saved])
            if result != record["metrics"]:
                raise ValueError(f"Changed metrics: {name}")
            print("[REUSE]", name, flush=True)
        else:
            print("[SCORE]", name, cp, flush=True)
            scores = predict(cp, rows)
            result = metrics(labels, scores)
            done.parent.mkdir(parents=True, exist_ok=True)
            path = done.with_name("predictions.csv")
            if path.exists():
                raise FileExistsError(f"Unverified partial output: {path}; use --output-dir with a new path")
            with path.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["essay_id", "label_0_to_5", "prediction"])
                writer.writerows((r["essay_id"], y, s) for r, y, s in zip(rows, labels, scores))
            save_json(done, {"metrics": result, "predictions_sha256": sha256(path)})
        lines.append(f"| {name} | {cp.name} | {result['n']} | {result['qwk']:.4f} | "
                     f"{result['mae']:.4f} | {result['rmse']:.4f} |")
        print(lines[-1], flush=True)
    report = directory / "clean_results.md"
    body = "\n".join(lines)+"\n"
    if report.exists():
        if report.read_text(encoding="utf-8") != body:
            raise ValueError(f"Changed report: {report}")
    else:
        with report.open("x", encoding="utf-8") as handle:
            handle.write(body)
    print("[DONE]", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=("core", "ablations", "specialists"), default="core")
    p.add_argument("--output-dir", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run clean GPU inference only")
    mode.add_argument("--dry-run", action="store_true", help="Verify without inference (default)")
    args = p.parse_args()
    rows = test_rows()
    models = {"core": core_models, "ablations": ablations, "specialists": specialists}[args.group]()
    directory = args.output_dir or OUT / f"asap2_official_clean_{args.group}_v1"
    protocol = {"role": "independent-test", "task": "clean_v1", "n": N, "test_sha256": TEST_SHA,
                "group": args.group, "models": models, "batch_size": 4, "max_length": 1024,
                "dtype": "float32", "source": SOURCE, "label_offset": 1,
                "code": {p.name: sha256(p) for p in (Path(__file__), ROOT / "paer/modeling_paer_v3.py",
                         ROOT / "text_scoring_adv_training/evaluation/aes/scorer.py")}}
    for name, info in models.items():
        print(name, info["checkpoint"])
        if name.startswith(("PAER-", "without_")) and not {"paer_config.json", "paer_heads.pt"} <= info["files"].keys():
            raise ValueError(f"Missing PAER parameters: {name}")
    if directory.exists() and any(directory.iterdir()):
        if read_json(directory / "rhi_run_binding.json") != protocol:
            raise ValueError(f"Not the same experiment: {directory}")
    print(f"[PASS] group={args.group} models={len(models)} n={N} out={directory}", flush=True)
    if args.run:
        bind_directory(directory, protocol)
        evaluate(directory, rows, models)


if __name__ == "__main__":
    main()
