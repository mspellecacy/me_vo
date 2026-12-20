"""Inspect prepared audio without modifying the dataset."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import soundfile as sf

from mevo import audio, config, quality


def audit(dataset, verify=False, lexicon=None):
    rules = quality.load_rules(lexicon or config.lexicon()) if verify else ()
    seen = {}
    rows = []
    rates = []
    for line in (dataset / "train_raw.jsonl").read_text().splitlines():
        item = json.loads(line)
        path = Path(item["audio"])
        y, sr = sf.read(path, dtype="float32")
        row = dict(audio=str(path), **audio.analyze(y, sr, item["text"]))
        row.setdefault("dur_s", round(len(y) / sr, 3))
        digest = hashlib.sha256(y.tobytes()).digest()
        if digest in seen:
            row["issues"].append(f"duplicate of {seen[digest]}")
        seen[digest] = path.name
        if row["dur_s"]:
            rates.append(60 * len(item["text"].split()) / row["dur_s"])
        if verify and row.get("speech_s"):
            row["transcript"] = quality.evaluate(item["text"], y, sr, rules=rules)
            if not row["transcript"]["passed"]:
                row["issues"].append("review transcript")
        rows.append(row)
    return dict(clips=len(rows), seconds=round(sum(r["dur_s"] for r in rows), 2),
                median_wpm=round(median(rates)) if rates else None,
                over_10s=sum(r["dur_s"] > 10 for r in rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--lexicon", type=Path, help="the lexicon the dataset was prepared with (default: configured)")
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset, args.verify, args.lexicon), indent=2))
