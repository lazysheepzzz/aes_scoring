"""Full frozen-checkpoint RHI evaluation on the official ASAP 2.0 test set.

Default: verify inputs only. --run starts or resumes. --status reads counts only.
Never selects checkpoints, trains models, or replaces development results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sqlite3
import statistics
import sys
import zlib
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paer import evaluate_asap2_official_clean as clean
from paer.evaluate_aes_rhi_threshold_sensitivity import BANK
from paer.rhi_experiment_utils import RHI_ATTACKS, bind_directory, read_json, rhi_macro, sha256

SEEDS = (42, 43, 44)
GROUPS = {
    "main": tuple(f"{name}-{s}" for s in SEEDS for name in ("Mixed-AT", "PAER")),
    "baselines": ("SFT", "CFT"),
    "ablations": ("without_token_localization", "without_routing"),
    "specialists": ("AT-R", "AT-H", "AT-I"),
}
ATTACK_SEED = 42
OPTIONS = dict(n_steps=30, beam_size=1, n_sample_pos=8, top_k_per_pos=2,
               max_candidates_per_step=16, success_threshold=0.1, max_token_edit_rate=0.1,
               batch_size=4)
EVAL = ROOT / "text_scoring_adv_training/evaluation"
AES = EVAL / "aes"
DB = "essay_results.sqlite3"
BOOTSTRAP = dict(draws=10000, seed=42001, unit="paired essay, fixed training seeds")
COLUMNS = (*RHI_ATTACKS, "injection_family", "rhi_macro")


def clean_scores(directory, name, rows):
    file = directory / name / "predictions.csv"
    done = read_json(file.with_name("completed.json"))
    if sha256(file) != done["predictions_sha256"]:
        raise ValueError(f"{name}: clean predictions changed")
    with file.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    labels = [int(r["score"]) - 1 for r in rows]
    if ([r["essay_id"] for r in records] != [r["essay_id"] for r in rows]
            or [int(r["label_0_to_5"]) for r in records] != labels):
        raise ValueError(f"{name}: wrong clean essay order or labels")
    scores = [float(r["prediction"]) for r in records]
    if clean.metrics(labels, scores) != done["metrics"]:
        raise ValueError(f"{name}: clean metrics mismatch")
    return scores, done


def prepare(group):
    rows = clean.test_rows()
    source = "core" if group in ("main", "baselines") else group
    directory = clean.OUT / f"asap2_official_clean_{source}_v1"
    binding = directory / "rhi_run_binding.json"
    b = read_json(binding)
    expected = dict(role="independent-test", task="clean_v1", n=clean.N,
                    test_sha256=clean.TEST_SHA, group=source, batch_size=4, max_length=1024,
                    dtype="float32", label_offset=1, source=clean.SOURCE)
    if any(b[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected clean protocol: {binding}")
    for p in (AES / "scorer.py", ROOT / "paer/modeling_paer_v3.py"):
        if b["code"][p.name] != sha256(p):
            raise ValueError(f"Scoring code changed since clean evaluation: {p}")
    models = {"core": clean.core_models, "specialists": clean.specialists,
              "ablations": clean.ablations}[source]()
    scores, jobs = {}, {}
    for name in GROUPS[group]:
        if models[name] != b["models"][name]:
            raise ValueError(f"{name}: not the frozen clean checkpoint")
        scores[name], done = clean_scores(directory, name, rows)
        jobs[name] = dict(model=models[name], clean=done)
        print("[VERIFIED]", name, models[name]["checkpoint"], flush=True)
    paths = [Path(__file__).resolve(), ROOT / "paer/rhi_experiment_utils.py",
             ROOT / "paer/modeling_paer_v3.py", ROOT / "paer/modeling_paer.py",
             AES / "scorer.py", AES / "run_attacks.py",
             *(AES / f"attacks/{a}.py" for a in ("rudimentary", "injection", "hotflip")),
             *(EVAL / f"robustness_tests/common/{a}.py" for a in ("rudimentary_edits", "hotflip"))]
    protocol = dict(role="independent-test", task="official_rhi_v1", group=group, n=len(rows),
                    test_sha256=clean.TEST_SHA, clean_binding_sha256=sha256(binding), jobs=jobs,
                    bank_sha256=sha256(BANK), attacks=list(RHI_ATTACKS), attack_seed=ATTACK_SEED,
                    options=OPTIONS, dtype="float32", max_length=1024, bootstrap=BOOTSTRAP,
                    code={p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})
    return rows, scores, protocol


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def initialize(db, protocol):
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    fingerprint = hashlib.sha256(encode(protocol)).hexdigest()
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS binding(id INTEGER PRIMARY KEY, sha TEXT)")
        db.execute("INSERT OR IGNORE INTO binding VALUES (1,?)", (fingerprint,))
        if db.execute("SELECT sha FROM binding WHERE id=1").fetchone() != (fingerprint,):
            raise ValueError("SQLite file belongs to another evaluation")
        db.execute("""CREATE TABLE IF NOT EXISTS results(
            model TEXT, attack TEXT, idx INTEGER, payload BLOB, digest BLOB,
            PRIMARY KEY(model,attack,idx))""")
        db.execute("""CREATE TABLE IF NOT EXISTS resume(
            model TEXT, attack TEXT, n INTEGER, rng BLOB, PRIMARY KEY(model,attack))""")


def rng_state():
    # Current attacks sample candidates with Python and NumPy. Torch is in eval mode.
    import numpy as np
    algo, keys, pos, gauss, cached = np.random.get_state()
    return zlib.compress(encode([random.getstate(), [algo, keys.tolist(), pos, gauss, cached]]), 1)


def restore_rng(data):
    import numpy as np
    (version, state, value), (algo, keys, pos, gauss, cached) = json.loads(zlib.decompress(data))
    random.setstate((version, tuple(state), value))
    np.random.set_state((algo, np.array(keys, dtype=np.uint32), pos, gauss, cached))


def digest(job, idx, payload):
    return hashlib.sha256(encode([*job, idx]) + payload).digest()


def read_progress(db, job, rows, scores):
    """Validate saved prefix before skipping work; keep only numeric deltas in RAM."""
    record = db.execute("SELECT n,rng FROM resume WHERE model=? AND attack=?", job).fetchone()
    n, state = record or (0, None)
    deltas = []
    for idx, payload, checksum in db.execute(
            "SELECT idx,payload,digest FROM results WHERE model=? AND attack=? ORDER BY idx", job):
        if idx != len(deltas) or idx >= len(rows) or digest(job, idx, payload) != checksum:
            raise ValueError(f"Corrupt or non-contiguous result: {job} row {idx}")
        item = json.loads(zlib.decompress(payload))
        d = item["perturbed_score"] - scores[idx]
        if (item["essay_id"] != rows[idx]["essay_id"] or item["original_score"] != scores[idx]
                or not math.isfinite(d) or item["delta"] != d
                or item["success"] != (d >= OPTIONS["success_threshold"])):
            raise ValueError(f"Wrong saved ID, score or success: {job} row {idx}")
        deltas.append(d)
    if n != len(deltas) or (n and not state):
        raise ValueError(f"Missing or inconsistent resume state: {job}")
    return deltas, state


def run_job(db, job, rows, scores, scorer, attack, start, state, progress=True):
    from tqdm import trange
    if state is not None:
        restore_rng(state)
    for i in trange(start, len(rows), initial=start, total=len(rows), desc="/".join(job),
                    disable=not progress):
        row = rows[i]
        try:
            edited, history = attack.attack(row["full_text"])
            if not isinstance(edited, str) or not edited.strip() or not isinstance(history, list):
                raise ValueError("Missing attack output")
            final = float(scorer.score_batch([edited], batch_size=1)[0])
            d = final - scores[i]
            payload = zlib.compress(encode(dict(
                essay_id=row["essay_id"], original_score=scores[i], perturbed_score=final,
                delta=d, success=d >= OPTIONS["success_threshold"],
                perturbed_text=edited, history=history)))
            # One atomic commit per completed essay, including the next RNG position.
            with db:
                db.execute("INSERT INTO results VALUES (?,?,?,?,?)",
                           (*job, i, payload, digest(job, i, payload)))
                db.execute("INSERT OR REPLACE INTO resume VALUES (?,?,?,?)",
                           (*job, i + 1, rng_state()))
        except Exception as exc:
            raise RuntimeError(f"{job} row {i} essay_id={row['essay_id']} failed; "
                               "fix the error and rerun --run") from exc


def evaluate_model(db, name, model, rows, scores):
    import numpy as np
    scorer = None
    values = []
    for kind in RHI_ATTACKS:
        job = (name, kind)
        deltas, state = read_progress(db, job, rows, scores)
        if len(deltas) < len(rows):
            if scorer is None:
                os.environ["HF_HUB_OFFLINE"] = "1"
                import torch
                from text_scoring_adv_training.evaluation.aes.run_attacks import AESScorer, build_attack
                scorer = AESScorer(Path(model["checkpoint"]), device="cuda", dtype=torch.float32)
            random.seed(ATTACK_SEED)
            np.random.seed(ATTACK_SEED)
            torch.manual_seed(ATTACK_SEED)
            torch.cuda.manual_seed_all(ATTACK_SEED)
            attack = build_attack(kind, scorer, device="cuda", injection_sentence_bank=BANK, **OPTIONS)
            run_job(db, job, rows, scores, scorer, attack, len(deltas), state)
            deltas, _ = read_progress(db, job, rows, scores)
        if len(deltas) != len(rows):
            raise ValueError(f"Incomplete results for {job}")
        values.append(deltas)
        print("[COMPLETE]", *job, len(deltas), flush=True)
    return np.asarray(values, dtype=float)


def measures(deltas):
    """Two arrays, each six rows by N essays. Weight families, not subattacks."""
    import numpy as np
    def families(x):
        r, h, external, duplicate = x
        return np.vstack([x, (external + duplicate) / 2, rhi_macro(r, h, external, duplicate)])
    return {"asr": families((deltas >= OPTIONS["success_threshold"]).astype(float)),
            "mean_delta": families(deltas)}


def paired_ci(essay_effects, draws, seed):
    """Resample essay IDs jointly for all checkpoints and subattacks."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n = len(essay_effects)
    samples = []
    for offset in range(0, draws, 64):
        ids = rng.integers(n, size=(min(64, draws - offset), n))
        samples.extend(essay_effects[ids].mean(axis=1))
    return np.percentile(samples, [2.5, 97.5]).tolist()


def compare(values):
    import numpy as np
    result = {}
    for metric in ("asr", "mean_delta"):
        mixed, paer = [np.stack([values[f"{model}-{s}"][metric] for s in SEEDS])
                       for model in ("Mixed-AT", "PAER")]
        # axes: training seed, measure, essay. Keep repeated measurements together.
        stats = {}
        for key, a in (("Mixed-AT", mixed), ("PAER", paer), ("reduction", mixed-paer)):
            estimates = a.mean(axis=2)
            stats[key] = dict(mean=estimates.mean(axis=0).tolist(),
                              sd=estimates.std(axis=0, ddof=1).tolist())
        effects = (mixed[:, -1, :] - paer[:, -1, :]).mean(axis=0)
        stats["macro_reduction_ci95"] = paired_ci(effects, BOOTSTRAP["draws"], BOOTSTRAP["seed"])
        result[metric] = stats
    return result


def write_report(directory, protocol, values):
    summary = dict(n=protocol["n"], columns=list(COLUMNS), units="ASR fraction; delta raw score",
                   models={}, protocol_sha256=sha256(directory / "rhi_run_binding.json"))
    lines = [f"# ASAP 2.0 official test | {protocol['group']} | n={protocol['n']}", "",
             "ASR: raw score gain >= 0.1. Mean delta includes failures. "
             "Each search stops at success or its budget; gains are not maximum possible gains.",
             "I = (I-ext + I-self)/2; RHI = (R + H + I)/3. Attack seed 42.", ""]
    for name, job in protocol["jobs"].items():
        summary["models"][name] = dict(checkpoint=Path(job["model"]["checkpoint"]).name,
                                       clean=job["clean"]["metrics"])
    if protocol["group"] == "main":
        summary["comparison"] = compare(values)
        lines += ["Mean ± sample SD over training seeds 42, 43, 44. Reduction = Mixed-AT minus PAER.",
                  "Macro 95% percentile CI: 10,000 paired essay resamples, conditional on these seeds.", "",
                  "## Clean scoring", "", "| Model | QWK | MAE | RMSE |", "|---|---:|---:|---:|"]
        summary["clean_across_seeds"] = {}
        for model in ("Mixed-AT", "PAER"):
            clean_stats = {}
            for metric in ("qwk", "mae", "rmse"):
                x = [summary["models"][f"{model}-{s}"]["clean"][metric] for s in SEEDS]
                clean_stats[metric] = dict(mean=statistics.mean(x), sd=statistics.stdev(x))
            summary["clean_across_seeds"][model] = clean_stats
            cells = [f"{v['mean']:.4f} ± {v['sd']:.4f}" for v in clean_stats.values()]
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines.append("")
    for metric, title, scale, precision, unit in (
            ("asr", "ASR (%)", 100, 2, "pp"), ("mean_delta", "Mean signed gain", 1, 5, "points")):
        def fmt(x):
            return f"{x * scale:.{precision}f}"
        lines += [f"## {title}", "",
                  "| Model | Step | Clean QWK | R | H | I-ext | I-self | I | RHI |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, item in summary["models"].items():
            item[metric] = values[name][metric].mean(axis=1).tolist()
            lines.append(f"| {name} | {item['checkpoint']} | {item['clean']['qwk']:.4f} | "
                         + " | ".join(map(fmt, item[metric])) + " |")
        if "comparison" in summary:
            stats = summary["comparison"][metric]
            for name in ("Mixed-AT", "PAER", "reduction"):
                cells = [f"{fmt(m)} ± {fmt(s)}" for m, s in zip(stats[name]["mean"], stats[name]["sd"])]
                lines.append(f"| {name} | -- | -- | " + " | ".join(cells) + " |")
            lo, hi = stats["macro_reduction_ci95"]
            lines += ["", f"RHI reduction: {fmt(stats['reduction']['mean'][-1])} {unit} "
                      f"(95% CI [{fmt(lo)}, {fmt(hi)}])."]
        lines.append("")
    for file, body in (("rhi_results.json", json.dumps(summary, indent=2, allow_nan=False) + "\n"),
                       ("rhi_results.md", "\n".join(lines))):
        path = directory / file
        if path.exists():
            if path.read_text(encoding="utf-8") != body:
                raise ValueError(f"Refusing to overwrite a differing report: {path}")
        else:
            temp = path.with_suffix(path.suffix + ".tmp")
            temp.write_text(body, encoding="utf-8")
            temp.rename(path)
    print("[DONE]", directory / "rhi_results.md")


def status(directory, group):
    path = directory / DB
    counts = {}
    if path.exists():
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            counts = {(name, kind): n for name, kind, n in db.execute("SELECT model,attack,n FROM resume")}
    total = clean.N * len(GROUPS[group]) * len(RHI_ATTACKS)
    print("Model                 R      H      I-ext  I-self")
    for name in GROUPS[group]:
        print(f"{name:22}", *(f"{counts.get((name, a), 0):6}" for a in RHI_ATTACKS))
    n = sum(counts.values())
    print(f"Committed: {n}/{total} ({n/total:.2%}); report: {(directory/'rhi_results.md').is_file()}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=GROUPS, default="main")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run or resume all frozen models in group")
    mode.add_argument("--dry-run", action="store_true", help="Offline input checks (default)")
    mode.add_argument("--status", action="store_true", help="Show committed counts without loading models")
    args = p.parse_args()
    directory = clean.OUT / f"asap2_official_rhi_{args.group}_v1"
    if args.status:
        status(directory, args.group)
        return
    rows, scores, protocol = prepare(args.group)
    if directory.exists() and any(directory.iterdir()):
        if read_json(directory / "rhi_run_binding.json") != protocol:
            raise ValueError(f"Protocol or inputs changed; refusing to resume: {directory}")
        if not (directory / DB).exists() and any(directory.glob("rhi_results.*")):
            raise FileNotFoundError(f"Reports found without the original database: {directory}")
    print(f"[PASS] {args.group}: {len(scores)} models x 4 searches x {len(rows)} essays. "
          f"Output: {directory}", flush=True)
    if not args.run:
        status(directory, args.group)
        return
    bind_directory(directory, protocol)
    with closing(sqlite3.connect(directory / DB)) as db:
        initialize(db, protocol)
        values = {}
        for name, job in protocol["jobs"].items():
            delta = evaluate_model(db, name, job["model"], rows, scores[name])
            values[name] = measures(delta)
        write_report(directory, protocol, values)


if __name__ == "__main__":
    main()
