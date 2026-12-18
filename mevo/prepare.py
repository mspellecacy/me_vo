"""Build the Qwen3-TTS training set from accepted takes.

  uv run python -m mevo.prepare            # -> data/dataset/{wavs/*.wav, ref.wav, ref.txt, train_raw.jsonl}
  uv run python -m mevo.prepare --profile alex    # -> data/profiles/alex/dataset/...

Each take is trimmed to speech (plus a little margin), level-matched, and resampled to 24 kHz mono.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from mevo.audio import db, speech_bounds
from mevo.profile import ROOT
from mevo.profile import add_argument as add_profile_argument
from mevo.profile import from_args as profile_from_args
from mevo.record import load_prompts, load_takes

TARGET_SR = 24000


def process(path: Path, target_rms_db: float, peak_limit_db: float, pre: float, post: float):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    b = speech_bounds(y, sr)
    if b is None:
        return None
    s, e = b
    voiced_rms = float(db(np.sqrt(np.mean(y[s:e].astype(np.float64) ** 2))))
    y = y[max(0, s - int(pre * sr)): min(len(y), e + int(post * sr))]
    y = y * 10 ** ((target_rms_db - voiced_rms) / 20)
    peak = float(np.abs(y).max())
    limit = 10 ** (peak_limit_db / 20)
    if peak > limit:
        y = y * (limit / peak)
    y = soxr.resample(y, sr, TARGET_SR, quality="VHQ").astype(np.float32)
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_profile_argument(ap)
    ap.add_argument("--recordings", type=Path, default=None, help="default: the profile's recordings")
    ap.add_argument("--prompts", type=Path, default=ROOT / "prompts/script.tsv")
    ap.add_argument("--out", type=Path, default=None, help="default: the profile's dataset dir")
    ap.add_argument("--extra", type=Path, nargs="*", default=[],
                    help="extra take dirs to include (e.g. <profile data>/sources/<name> from mevo.ingest)")
    ap.add_argument("--ref-id", default="ref_0001", help="take used as the fixed reference speaker clip")
    ap.add_argument("--language", default="English")
    ap.add_argument("--target-rms", type=float, default=-20.0)
    ap.add_argument("--peak-limit", type=float, default=-1.0)
    ap.add_argument("--margin-pre", type=float, default=0.15)
    ap.add_argument("--margin-post", type=float, default=0.25)
    ap.add_argument("--min-s", type=float, default=0.8)
    ap.add_argument("--max-s", type=float, default=25.0)
    ap.add_argument("--lexicon", default=None,
                    help="respell training text the way mevo.narrate does at inference ('' to keep it raw)")
    ap.add_argument("--overrides", type=Path, default=None,
                    help="id<TAB>text for takes read differently from the script (used verbatim; default: the "
                         "profile's)")
    args = ap.parse_args()
    prof = profile_from_args(args.profile)
    args.recordings = args.recordings or prof.recordings
    args.out = args.out or prof.dataset
    args.overrides = args.overrides or prof.overrides
    if args.lexicon is None:
        from mevo import config

        args.lexicon = str(config.lexicon())
    print(f"profile: {prof.name} ({prof.id}): {args.recordings} -> {args.out}")

    takes = load_takes(args.recordings / "takes.jsonl")
    order = [pid for pid, _ in load_prompts(args.prompts)]
    order += sorted(set(takes) - set(order))  # takes from other prompt files (e.g. prompts/<source>.tsv)
    ok = [dict(takes[p], _dir=args.recordings) for p in order if takes.get(p, {}).get("status") == "ok"]
    for d in args.extra:
        extra = load_takes(d / "takes.jsonl")
        ok += [dict(t, _dir=d) for _, t in sorted(extra.items()) if t.get("status") == "ok"]
    if args.ref_id not in {t["id"] for t in ok}:
        raise SystemExit(f"Reference take '{args.ref_id}' not recorded yet. Record it first (it is the first prompt).")

    lexicon = []
    if args.lexicon:
        from mevo.narrate import load_lexicon, respell

        lexicon = load_lexicon(Path(args.lexicon))
    overrides = dict(load_prompts(args.overrides)) if args.overrides and args.overrides.exists() else {}
    (args.out / "wavs").mkdir(parents=True, exist_ok=True)
    kw = dict(target_rms_db=args.target_rms, peak_limit_db=args.peak_limit, pre=args.margin_pre, post=args.margin_post)

    ref_take = takes[args.ref_id]
    ref = process(args.recordings / ref_take["file"], **kw)  # always from your own recordings
    ref_wav = (args.out / "ref.wav").resolve()
    sf.write(ref_wav, ref, TARGET_SR, subtype="PCM_16")
    (args.out / "ref.txt").write_text(ref_take["text"] + "\n", encoding="utf-8")

    lines, total, dropped = [], 0.0, []
    for t in ok:
        y = process(t["_dir"] / t["file"], **kw)
        if y is None:
            dropped.append((t["id"], "no speech"))
            continue
        dur = len(y) / TARGET_SR
        if not (args.min_s <= dur <= args.max_s):
            dropped.append((t["id"], f"{dur:.1f}s out of range"))
            continue
        out = (args.out / "wavs" / f"{t['id']}.wav").resolve()
        sf.write(out, y, TARGET_SR, subtype="PCM_16")
        if t["id"] in overrides:
            text = overrides[t["id"]]
        else:
            text = respell(t["text"], lexicon) if lexicon else t["text"]
        lines.append({"audio": str(out), "text": text, "ref_audio": str(ref_wav), "language": args.language})
        total += dur

    with (args.out / "train_raw.jsonl").open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"{len(lines)} utterances, {total / 60:.1f} min -> {args.out / 'train_raw.jsonl'}")
    print(f"reference: {ref_wav} ({len(ref) / TARGET_SR:.1f}s)")
    for pid, why in dropped:
        print(f"  dropped {pid}: {why}")


if __name__ == "__main__":
    main()
