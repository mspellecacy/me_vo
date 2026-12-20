"""Score existing narration manifests and write a local listening report."""
import argparse
import json
import os
from html import escape
from pathlib import Path
from statistics import mean, pstdev
from urllib.parse import quote

import numpy as np
import soundfile as sf

from mevo import config
from mevo.audio import silences
from mevo.quality import evaluate, load_rules


def pitch_range(y, sr):
    """Rough voiced-frame F0 percentiles for comparison, excluding weak periodicity."""
    size = int(.05 * sr)
    if len(y) < size:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(y, size)[::int(.02 * sr)]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = frames[frames.std(axis=1) > .005]
    if not len(frames):
        return None
    power = abs(np.fft.rfft(frames, n=2*size)) ** 2
    ac = np.fft.irfft(power, axis=1)
    low = sr // 400
    lag = low + ac[:, low:sr//65].argmax(axis=1)
    voiced = ac[np.arange(len(lag)), lag] > .5 * ac[:, 0]
    if not voiced.any():
        return None
    return np.percentile(sr / lag[voiced], [10, 50, 90]).round(1).tolist()


def recordings(manifest):
    for take in manifest["takes"]:
        if "file" in take:
            yield take["file"], " ".join(p["spoken"] for p in take["pieces"])
        else:
            for piece in take["pieces"]:
                yield piece["file"], piece["spoken"]


def report(paths, out, similarity=None):
    out.parent.mkdir(parents=True, exist_ok=True)
    html = ['<!doctype html><meta charset="utf-8"><title>Voice auditions</title>',
            '<style>body{font:16px system-ui;max-width:960px;margin:auto}article{padding:1em;border-top:1px solid #ccc}</style>']
    results = []
    for path in paths:
        manifest = json.loads(path.read_text())
        rules = load_rules(manifest.get("plan", {}).get("lexicon") or config.lexicon())
        rows = []
        durations = {}
        for name, text in recordings(manifest):
            wav = path.parent / name
            y, sr = sf.read(wav, dtype="float32")
            row = dict(file=str(wav), expected=text, seconds=len(y)/sr,
                       pitch_hz=pitch_range(y, sr), pauses=len(silences(y, sr, min_s=.25)), **evaluate(text, y, sr, rules=rules))
            if similarity:
                row["similarity"] = similarity(y, sr)
            durations.setdefault(text, []).append(row["seconds"])
            rows.append(row)
        if not rows:
            continue
        summary = dict(pass_rate=mean(r["passed"] for r in rows), mean_wer=mean(r["wer"] for r in rows),
                       mean_duration_sd=mean(pstdev(d) for d in durations.values()))
        results.append(dict(manifest=str(path), summary=summary, clips=rows))
        html.append(f'<h2>{escape(str(path.parent))}</h2><p>Pass {summary["pass_rate"]:.0%} · '
                    f'Mean WER {summary["mean_wer"]:.1%} · Duration SD {summary["mean_duration_sd"]:.2f}s</p>')
        for row in rows:
            src = quote(os.path.relpath(row["file"], out.parent))
            sim = f' · Similarity {row["similarity"]:.3f}' if similarity else ""
            html.append(f'<article><audio controls preload="none" src="{src}"></audio> '
                        f'WER {row["wer"]:.1%} · {row["wpm"]} wpm · {row["pauses"]} pauses{sim}'
                        f' · Pitch (Hz) {row["pitch_hz"]}'
                        f'<p>{escape(row["expected"])}</p>Heard {escape(row["heard"])}</article>')
    out.write_text("\n".join(html))
    out.with_suffix(".json").write_text(json.dumps(results, indent=2))


def speaker_metric(base, reference):
    import soxr
    import torch
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(str(base), device_map="cpu", dtype=torch.float32).model

    @torch.inference_mode()
    def embedding(y, sr):
        audio = soxr.resample(y, sr, 24000) if sr != 24000 else y
        return model.extract_speaker_embedding(audio, 24000).flatten()

    target = embedding(*sf.read(reference, dtype="float32"))
    return lambda y, sr: float(torch.cosine_similarity(target, embedding(y, sr), dim=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("out/report.html"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--base", default="models/Qwen3-TTS-12Hz-0.6B-Base")
    args = parser.parse_args()
    report(args.manifests, args.out, speaker_metric(args.base, args.reference) if args.reference else None)
