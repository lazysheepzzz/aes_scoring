"""Verify the published ASAP 2.0 split and prepare a separate test CSV.

Data: Crossley et al., https://github.com/scrosseye/ASAP_2.0 (CC BY 4.0).
Use --download to acquire missing archives. No model loads or attack searches.
"""
import argparse
import csv
import hashlib
import io
import json
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://github.com/scrosseye/ASAP_2.0"
DIGESTS = {
    "train": "aec01e98eb16cc3bc3828010ca053a09daecc2821dd2105f8a7333089271beb4",
    "test": "1a88bebe7a0777eca6f8243eae6457e72a9270cfca1da0cd35131e03043ec285",
}
# Recorded training inputs, canonicalized to CRLF to tolerate a Git checkout.
FOLDS = {
    "train": "6708828b22ec5ed16c742c3e33b0091b5b661f83723acf1a093a243054fef375",
    "valid": "119b68d63af34682820905a8a1e131a8f758727c80a235660f8ab370543142cf",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace a different file: {path}")
        return
    with path.open("xb") as f:
        f.write(data)


def official(directory, part, download):
    stem = f"ASAP_2_Final_github_{part}"
    path = directory / (stem + ".zip")
    if path.exists():
        raw = path.read_bytes()
    elif download:
        url = "https://raw.githubusercontent.com/scrosseye/ASAP_2.0/main/" + path.name
        print("Downloading", url, flush=True)
        with urllib.request.urlopen(url, timeout=90) as response:
            raw = response.read(16_000_000)
    else:
        raise FileNotFoundError(f"Missing {path}; use --download or copy both official archives")
    if digest(raw) != DIGESTS[part]:
        raise ValueError(f"Unexpected archive version or corrupted download: {path}")
    save_once(path, raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        # Public distribution password provided by the dataset authors in README.md.
        data = archive.read(stem + ".csv", pwd=b"asap2_test")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    if not rows or any(r["set"] != part for r in rows):
        raise ValueError(f"Unexpected split in {path}")
    return rows


def identity(row):
    return row["essay_id"], row["score"], " ".join(row["full_text"].split()), row["prompt_name"]


def audit(groups):
    seen_ids, seen_texts = set(), set()
    counts = {}
    for part, rows in groups.items():
        for row in rows:
            eid, score, text, prompt = identity(row)
            key = "".join(unicodedata.normalize("NFKC", text).casefold().split())
            if not eid.strip() or not key or not prompt or score not in {"1","2","3","4","5","6"}:
                raise ValueError(f"Invalid ID, text, prompt or score in {part}")
            if eid in seen_ids or key in seen_texts:
                raise ValueError(f"Duplicate ID or normalized text within/across splits: {part} {eid}")
            seen_ids.add(eid)
            seen_texts.add(key)
        counts[part] = {"n": len(rows), "by_prompt": Counter(r["prompt_name"] for r in rows),
                        "by_score": Counter(r["score"] for r in rows)}
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--directory", type=Path, default=ROOT / "artifacts/asap2_official_v1")
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    groups = {}
    for part, expected in FOLDS.items():
        path = ROOT / "data" / f"{part}_fold0.csv"
        raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if digest(raw) != expected:
            raise ValueError(f"Split differs from the original experiment: {path}")
        groups[part] = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    reference = official(directory, "train", args.download)
    if Counter(map(identity, reference)) != Counter(map(identity, groups["train"] + groups["valid"])):
        raise ValueError("Local train and development folds do not partition the official training data")
    groups["test"] = official(directory, "test", args.download)
    counts = audit(groups)
    # Preserve file order and original scores (1-6). The evaluator shifts the labels.
    stream = io.StringIO(newline="")
    fields = ["essay_id", "full_text", "score", "prompt_name", "set", "pubpriv"]
    writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(groups["test"])
    data = stream.getvalue().encode("utf-8")
    path = directory / "asap2_official_test.csv"
    save_once(path, data)
    report = {"source": SOURCE, "license": "CC BY 4.0", "archive_sha256": DIGESTS,
              "local_fold_sha256_crlf": FOLDS, "official_train_partition_verified": True,
              "duplicate_ids": 0, "duplicate_texts_nfkc_casefold_no_whitespace": 0,
              "splits": counts, "test_csv": path.name, "test_csv_sha256": digest(data),
              "test_subsets": Counter(r["pubpriv"] for r in groups["test"]),
              "transformation": "Only columns retained: " + ", ".join(fields),
              "scope": "Split audit only; no model evaluation or prior exposure certification."}
    save_once(directory / "split_audit.json", (json.dumps(report, sort_keys=True, indent=2)+"\n").encode())
    print("Verified:", {k: v["n"] for k, v in counts.items()})
    print("Duplicate IDs / normalized texts: 0 / 0")
    print("Test CSV:", path)
    print("SHA256:", digest(data))


if __name__ == "__main__":
    main()
