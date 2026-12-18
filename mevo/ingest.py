"""Turn a single-speaker recording (YouTube URL or audio file) into training takes + a reading script.

  uv run python -m mevo.ingest --url "https://www.youtube.com/watch?v=..." --vocab "YourProduct, API, SDK"
  uv run python -m mevo.ingest --audio talk.wav --name my_talk

Writes <sources>/<name>/ (data/sources by default; --profile <id> for someone else's recordings):
  source.wav        48 kHz mono copy of the input
  transcript.json   Whisper words with timestamps and confidences (cached; --retranscribe to redo)
  wavs/*.wav        one clip per accepted utterance (cut at natural pauses)
  takes.jsonl       recorder-format takes (status ok / rejected + reasons)
and <prompts_dir>/<name>.tsv (mevo.config): cleaned sentences to re-read in the studio with
  uv run python -m mevo.record --prompts <prompts_dir>/<name>.tsv

Include the clips in training with: uv run python -m mevo.prepare --extra <sources>/<name> [--profile <id>]
Only for audio where you are the only speaker.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from mevo.audio import db, frame_rms_db
from mevo.profile import ROOT
from mevo.profile import add_argument as add_profile_argument
from mevo.profile import from_args as profile_from_args
SR = 48000
FILLERS = re.compile(r"\b(u+m+|u+h+|e+r+m*|hmm+|mm+)\b[,.]?\s*", re.I)
# Whisper drops fillers unless the prompt shows them; keeping them makes text match audio.
FILLER_PROMPT = "Umm, so, uh, let me show you, like, how this works. Hmm, okay."


def fetch(url: str, out_dir: Path) -> Path:
    # yt-dlp is a project dependency (keep it fresh: uv lock --upgrade-package yt-dlp); YouTube breaks old ones.
    subprocess.run([sys.executable, "-m", "yt_dlp", "--no-warnings", "-f", "251/bestaudio",
                    "-o", str(out_dir / "download.%(ext)s"), url], check=True)
    return next(out_dir.glob("download.*"))


def to_wav(src: Path, dst: Path):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR),
                    "-c:a", "pcm_s24le", str(dst)], check=True)


def transcribe(wav: Path, model_name: str, vocab: str) -> list[dict]:
    from faster_whisper import WhisperModel

    import soxr

    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    prompt = (vocab.strip() + ". " if vocab.strip() else "") + FILLER_PROMPT
    # Decode ourselves: faster-whisper 1.2.1's own decoder breaks on PyAV 19.
    y, sr = sf.read(wav, dtype="float32")
    y16 = soxr.resample(y, sr, 16000).astype(np.float32)
    segments, info = model.transcribe(y16, language="en", word_timestamps=True, vad_filter=True,
                                      beam_size=5, condition_on_previous_text=False, initial_prompt=prompt)
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append({"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word,
                          "p": round(w.probability, 4)})
        print(f"  {seg.end / 60:5.1f} min  {seg.text.strip()[:90]}", flush=True)
    return words


def clipped(y: np.ndarray, level: float = 0.99, run: int = 3) -> bool:
    """True if >= run consecutive samples sit at full scale (real clipping, not single limiter peaks)."""
    hot = np.abs(y) >= level
    if not hot.any():
        return False
    edges = np.diff(np.concatenate(([0], hot.astype(np.int8), [0])))
    return bool(((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) >= run).any())


def segment(words: list[dict], max_s: float, min_s: float):
    """Group words into utterances split at pauses / sentence ends. Returns lists of word indices."""
    utts, cur, forced = [], [0], []
    for i in range(1, len(words)):
        prev, w = words[i - 1], words[i]
        gap = w["start"] - prev["end"]
        dur = prev["end"] - words[cur[0]]["start"]
        tail = prev["word"].strip()[-1:]
        split = ((tail in ".?!" and gap >= 0.2 and dur >= min_s) or gap >= 0.7
                 or (dur >= 0.7 * max_s and (gap >= 0.3 or (tail in ",;:" and gap >= 0.15))))
        if not split and w["end"] - words[cur[0]]["start"] > max_s:
            split = True
            forced.append(len(utts))  # this utterance ends mid-phrase
            forced.append(len(utts) + 1)  # and the next one starts mid-phrase
        if split:
            utts.append(cur)
            cur = [i]
        else:
            cur.append(i)
    utts.append(cur)
    return utts, set(forced)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url")
    src.add_argument("--audio", type=Path)
    add_profile_argument(ap)
    ap.add_argument("--name", help="source name (default: YouTube id or audio file stem)")
    ap.add_argument("--vocab", default="", help="domain words to bias Whisper's spelling")
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--retranscribe", action="store_true")
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--max-s", type=float, default=15.0)
    ap.add_argument("--min-prob", type=float, default=0.80, help="min mean word confidence")
    args = ap.parse_args()

    if args.url:
        m = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", args.url)
        name = args.name or f"yt_{m.group(1) if m else 'video'}"
    else:
        name = args.name or args.audio.stem
    out = profile_from_args(args.profile).sources / name
    (out / "wavs").mkdir(parents=True, exist_ok=True)

    wav_path = out / "source.wav"
    if not wav_path.exists():
        raw = fetch(args.url, out) if args.url else args.audio
        to_wav(raw, wav_path)
    audio, sr = sf.read(wav_path, dtype="float32")
    print(f"source: {len(audio) / sr / 60:.1f} min")

    tr_path = out / "transcript.json"
    if tr_path.exists() and not args.retranscribe:
        words = json.loads(tr_path.read_text())
    else:
        print(f"transcribing with {args.whisper} (CPU int8)...")
        words = transcribe(wav_path, args.whisper, args.vocab)
        tr_path.write_text(json.dumps(words))
    if not words:
        raise SystemExit("no words transcribed")

    utts, forced = segment(words, args.max_s, args.min_s)
    for f in (out / "wavs").glob("*.wav"):
        f.unlink()
    takes, kept_s = [], 0.0
    for k, idx in enumerate(utts):
        ws = [words[i] for i in idx]
        text = "".join(w["word"] for w in ws).strip()
        first, last = idx[0], idx[-1]
        gap_before = ws[0]["start"] - words[first - 1]["end"] if first > 0 else 9.0
        gap_after = words[last + 1]["start"] - ws[-1]["end"] if last + 1 < len(words) else 9.0
        start = max(0.0, ws[0]["start"] - min(0.15, max(gap_before, 0) / 2))
        end = min(len(audio) / sr, ws[-1]["end"] + min(0.25, max(gap_after, 0) / 2))
        dur = end - start
        probs = [w["p"] for w in ws]
        longest = max(w["end"] - w["start"] for w in ws)
        cps = len(text) / max(ws[-1]["end"] - ws[0]["start"], 1e-3)
        reasons = []
        if k in forced:
            reasons.append("cut mid-phrase")
        if dur < args.min_s or dur > args.max_s + 0.5:
            reasons.append(f"duration {dur:.1f}s")
        if len(ws) < 3:
            reasons.append("too few words")
        if np.mean(probs) < args.min_prob or min(probs) < 0.3:
            reasons.append(f"low ASR confidence ({np.mean(probs):.2f} mean, {min(probs):.2f} min)")
        if longest > 1.2:
            reasons.append(f"stretched word ({longest:.1f}s): hesitation or filler hidden")
        if gap_before < 0.12 or gap_after < 0.12:
            reasons.append("no pause at boundary")
        if not 8 <= cps <= 22:
            reasons.append(f"{cps:.0f} chars/s")
        if FILLERS.search(text):
            reasons.append("contains filler")
        if text.startswith("-") or text.endswith("-"):
            reasons.append("starts or ends mid-word")
        clip = audio[int(start * sr): int(end * sr)]
        if clipped(clip):
            reasons.append("clipped")
        tid = f"{name}_{k:04d}"
        rec = {"id": tid, "text": text, "sr": sr, "start": round(start, 3), "end": round(end, 3),
               "mean_p": round(float(np.mean(probs)), 3), "status": "rejected" if reasons else "ok", "issues": reasons}
        if not reasons:
            sf.write(out / "wavs" / f"{tid}.wav", clip, sr, subtype="PCM_24")
            rms = frame_rms_db(clip, sr)
            rec.update(file=f"wavs/{tid}.wav", speech_s=round(dur, 2), peak_db=round(float(db(np.abs(clip).max())), 1),
                       noise_db=round(float(np.percentile(rms, 10)), 1))
            kept_s += dur
        takes.append(rec)
    with (out / "takes.jsonl").open("w", encoding="utf-8") as f:
        for t in takes:
            f.write(json.dumps(t) + "\n")

    # Reading script: whole sentences from the transcript, fillers removed.
    full = "".join(w["word"] for w in words)
    sents = [FILLERS.sub("", s).strip() for s in re.split(r"(?<=[.?!])\s+", full)]
    seen, rows = set(), []
    for s in sents:
        s = re.sub(r"\s+", " ", s).strip(" ,")
        if s and s[0].islower():
            s = s[0].upper() + s[1:]
        n = len(s.split())
        if 4 <= n <= 35 and s.lower() not in seen:
            seen.add(s.lower())
            rows.append(f"{name}_r{len(rows) + 1:03d}\t{s}")
    from mevo import config

    script = config.prompts_dir() / f"{name}.tsv"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(f"# sentences from {args.url or args.audio} (Whisper transcript; fix typos before reading)\n"
                      + "\n".join(rows) + "\n", encoding="utf-8")

    n_ok = sum(t["status"] == "ok" for t in takes)
    print(f"\n{len(words)} words, {len(takes)} utterances: {n_ok} kept ({kept_s / 60:.1f} min), "
          f"{len(takes) - n_ok} rejected")
    reasons = {}
    for t in takes:
        for r in t["issues"]:
            key = r.split(" (")[0].split(" 0")[0] if "(" in r else re.sub(r"[\d.]+", "N", r)
            reasons[key] = reasons.get(key, 0) + 1
    for r, c in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  rejected for {r}: {c}")
    print(f"clips: {out / 'wavs'}\nreading script: {script} ({len(rows)} sentences)")


if __name__ == "__main__":
    main()
