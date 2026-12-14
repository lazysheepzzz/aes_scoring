"""Isolated ASAP 2.0 DeBERTa-v3-large B0. No adversarial training or evaluation."""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paer.rhi_experiment_utils import read_json, save_json, sha256
from paer.train_longformer_aes_baseline import checked_resume, read_fold

MODEL = "microsoft/deberta-v3-large"


def directory(smoke):
    return ROOT / "outputs" / (("smoke_" if smoke else "") + "deberta_v3_large_asap2_b0_seed42")


def training_options(out, smoke):
    interval = 1 if smoke else 72
    return dict(output_dir=str(out / "intermediate"), eval_strategy="no" if smoke else "steps",
                save_strategy="no" if smoke else "steps", eval_steps=interval, save_steps=interval,
                logging_steps=interval, save_total_limit=2, load_best_model_at_end=not smoke,
                metric_for_best_model="qwk", greater_is_better=True, learning_rate=2e-5,
                weight_decay=.01, lr_scheduler_type="linear", optim="adamw_torch",
                num_train_epochs=3, per_device_train_batch_size=1, per_device_eval_batch_size=1,
                gradient_accumulation_steps=1 if smoke else 16, max_steps=2 if smoke else -1,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                bf16=True, seed=42, data_seed=42, report_to="none", remove_unused_columns=False,
                dataloader_num_workers=0, dataloader_pin_memory=False, skip_memory_metrics=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, help="Official Large weights or their local directory")
    parser.add_argument("--online", action="store_true", help="Allow Hub downloads; default: local cache only")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="CPU: check folds and print plan only")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    out = directory(args.smoke)
    train, valid = [ROOT / f"data/{s}_fold0.csv" for s in ("train", "valid")]
    tr, va = read_fold(train), read_fold(valid)
    if (len(tr), len(va)) != (16153, 1154):
        raise ValueError(f"Unexpected ASAP 2.0 fold sizes: {len(tr)}, {len(va)}")
    if ({i for i, _, _ in tr} & {i for i, _, _ in va} or
            {" ".join(t.split()) for _, t, _ in tr} & {" ".join(t.split()) for _, t, _ in va}):
        raise ValueError("Train and development overlap")
    source = str(Path(args.model).resolve()) if Path(args.model).is_dir() else args.model
    shared = dict(model=source, train_sha256=sha256(train), valid_sha256=sha256(valid),
                  max_length=1024, label_offset=1)
    if args.smoke:
        tr = sorted(tr, key=lambda row: -len(row[1]))[:2]
        va = va[:32]
    opts = training_options(out, args.smoke)
    run = dict(**shared, train_n=len(tr), dev_n=len(va), smoke=args.smoke, training=opts)
    print(json.dumps(run, indent=2), flush=True)
    if args.resume_from_checkpoint is None and out.exists():
        raise FileExistsError(f"Preserving existing run: {out}. For an interrupted run use its latest checkpoint.")
    resume = checked_resume(out, args.resume_from_checkpoint, run) if args.resume_from_checkpoint else None
    if args.dry_run:
        return
    receipt = directory(True) / "best_clean_metrics.json"
    smoke_result = None
    if not args.smoke:
        if not receipt.is_file():
            raise ValueError("Run --smoke first; full training starts from pretrained weights, not the smoke model.")
        smoke_result = read_json(receipt)
        if smoke_result["inputs"] != shared or smoke_result["optimizer_steps"] != 2:
            raise ValueError("Smoke inputs or completed updates do not match this run")

    import numpy as np
    import torch
    from sklearn.metrics import cohen_kappa_score
    from tokenizers import AddedToken
    from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
                              Trainer, TrainingArguments, set_seed)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA device with bfloat16 support is required")
    set_seed(42)
    ta = TrainingArguments(**opts)
    if ta.world_size != 1 or ta.n_gpu != 1:
        raise RuntimeError("Single GPU protocol: expose one device via CUDA_VISIBLE_DEVICES.")
    kw = dict(local_files_only=not args.online)
    cfg = AutoConfig.from_pretrained(source, **kw)
    if (cfg.model_type, cfg.hidden_size, cfg.num_hidden_layers) != ("deberta-v2", 1024, 24):
        raise ValueError("Expected DeBERTa-v3-large architecture; not a Base or Longformer checkpoint.")
    revision = getattr(cfg, "_commit_hash", None)
    if smoke_result is not None and smoke_result.get("hub_revision") != revision:
        raise ValueError("Pretrained Hub revision differs from the smoke run")
    cfg.num_labels = 1
    cfg.problem_type = "regression"
    for key in ("attention_probs_dropout_prob", "hidden_dropout_prob", "classifier_dropout",
                "pooler_dropout", "hidden_act_dropout_prob"):
        setattr(cfg, key, 0.)
    tok = AutoTokenizer.from_pretrained(source, use_fast=True, **kw)
    if not tok.is_fast:
        raise ValueError("Subsequent trajectory alignment needs a fast tokenizer with offsets")
    tok.padding_side = "right"
    tok.add_tokens([AddedToken(t, normalized=False, special=False) for t in ("\n", "  ")])
    if args.smoke and not all(len(tok(row[1], truncation=True, max_length=1024)["input_ids"]) == 1024 for row in tr):
        raise ValueError("Smoke training needs two actual 1024-token essays")
    net = AutoModelForSequenceClassification.from_pretrained(source, config=cfg, **kw)
    net.resize_token_embeddings(len(tok))

    def collate(rows):
        batch = tok([r[1] for r in rows], truncation=True, padding=True, max_length=1024, return_tensors="pt")
        batch["labels"] = torch.tensor([r[2]-1 for r in rows], dtype=torch.float32)
        return batch

    def metrics(pred):
        raw = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        raw, labels = raw.reshape(-1), pred.label_ids.reshape(-1)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite dev scores")
        return dict(qwk=float(cohen_kappa_score(labels, np.rint(raw).clip(0, 5), weights="quadratic")),
                    mae=float(np.abs(raw-labels).mean()), rmse=float(np.sqrt(((raw-labels)**2).mean())))

    if not resume:
        out.mkdir(parents=True, exist_ok=False)
        save_json(out / "run_config.json", run)
    torch.cuda.reset_peak_memory_stats()
    trainer = Trainer(model=net, args=ta, train_dataset=tr, eval_dataset=va,
                      data_collator=collate, compute_metrics=metrics)
    result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    scores = trainer.evaluate()
    if args.smoke and trainer.state.global_step != 2:
        raise RuntimeError("Smoke did not perform exactly two training steps")
    if not all(math.isfinite(float(v)) for v in (result.training_loss, scores["eval_loss"], scores["eval_qwk"])):
        raise ValueError("Nonfinite training/evaluation result")
    trainer.save_model(str(out/"best"))
    tok.save_pretrained(out/"best")
    report = dict(inputs=shared, hub_revision=revision, optimizer_steps=trainer.state.global_step,
                  best_source=trainer.state.best_model_checkpoint, metrics=scores,
                  peak_allocated_gib=round(torch.cuda.max_memory_allocated()/2**30, 3),
                  peak_reserved_gib=round(torch.cuda.max_memory_reserved()/2**30, 3))
    save_json(out/"best_clean_metrics.json", report)
    print(f"[SAVED] {out/'best_clean_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
