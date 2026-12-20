"""Terminal recorder for building a personal TTS dataset.

  uv run python -m mevo.record --check     # live level meter: pick mic channel, set gain
  uv run python -m mevo.record             # read prompts/script.tsv, resumable
  uv run python -m mevo.record --redo arctic_a0042
  uv run python -m mevo.record --profile alex --check    # someone else's voice: their own profile (mevo.profile)

Takes land in <recordings>/wavs/<id>.wav (48 kHz, 24-bit mono) and <recordings>/takes.jsonl (latest line per id
wins), where <recordings> is the profile's: data/recordings by default, data/profiles/<id>/recordings for others.
"""
import argparse
import json
import shutil
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from mevo.audio import analyze, db
from mevo.profile import add_argument as add_profile_argument
from mevo.profile import from_args as profile_from_args

ROOT = Path(__file__).resolve().parents[1]
HEAD_DROP_S = 0.10  # Enter-key click at start
TAIL_DROP_S = 0.15  # Enter-key click at stop


def _prompt_rows(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        pid, text, *note = line.split("\t")
        yield pid.strip(), text.strip(), note[0].strip() if note else ""


def load_prompts(path: Path):
    """[(id, text)]. An optional third tab-separated column is a reading note (shown by the recorder, never part of
    the text)."""
    return [(pid, text) for pid, text, _ in _prompt_rows(path)]


def load_notes(path: Path) -> dict:
    return {pid: note for pid, _, note in _prompt_rows(path) if note}


def load_takes(path: Path) -> dict:
    takes = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                takes[r["id"]] = r
    return takes


def record_until_enter(device, sr: int, channels: int) -> np.ndarray:
    import sounddevice as sd

    chunks = []

    def cb(indata, frames, t, status):
        chunks.append(indata.copy())

    with sd.InputStream(device=device, samplerate=sr, channels=channels, dtype="float32", callback=cb):
        input()
    return np.concatenate(chunks) if chunks else np.zeros((0, channels), np.float32)


def meter(device, sr: int, channels: int, seconds: float):
    import sounddevice as sd

    print(f"Speak at your normal VO volume for {seconds:.0f}s. Aim for peaks between -12 and -6 dBFS.")
    held = np.full(channels, -120.0)
    cur = np.full(channels, -120.0)

    def cb(indata, frames, t, status):
        p = db(np.abs(indata).max(axis=0))
        cur[:] = p
        np.maximum(held, p, out=held)

    with sd.InputStream(device=device, samplerate=sr, channels=channels, dtype="float32", callback=cb):
        t0 = time.time()
        while time.time() - t0 < seconds:
            bars = []
            for c in range(channels):
                n = int(max(0, min(40, (cur[c] + 60) / 60 * 40)))
                bars.append(f"ch{c} {'#' * n:<40} {cur[c]:6.1f} (max {held[c]:6.1f})")
            print("\r" + " | ".join(bars), end="", flush=True)
            time.sleep(0.1)
    print()
    best = int(np.argmax(held))
    print(f"Loudest channel: {best}. Max peak {held[best]:.1f} dBFS.")
    if held[best] > -1:
        print("-> Too hot: lower the input gain.")
    elif held[best] < -18:
        print("-> Too quiet: raise the input gain.")
    else:
        print("-> Level looks good.")
    return best


def main():
    import sounddevice as sd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, default=ROOT / "prompts/script.tsv")
    add_profile_argument(ap)
    ap.add_argument("--out", type=Path, default=None, help="take dir (default: the profile's recordings)")
    ap.add_argument("--episodes", action="store_true",
                    help="put the takes in the profile's episodes dir instead (kept out of training)")
    ap.add_argument("--device", default=None, help="sounddevice input (default: system default = PipeWire source)")
    ap.add_argument("--channel", type=int, default=-1, help="input channel holding the mic; -1 = auto/remembered")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--check", nargs="?", const=15.0, type=float, metavar="SECONDS", help="run the level meter")
    ap.add_argument("--redo", nargs="+", default=[], metavar="ID", help="re-record these ids")
    args = ap.parse_args()
    prof = profile_from_args(args.profile)
    if args.out and args.episodes:
        raise SystemExit("give --out or --episodes, not both")
    args.out = args.out or (prof.episodes if args.episodes else prof.recordings)
    print(f"Profile: {prof.name} ({prof.id})  ->  {args.out}")

    dev = sd.query_devices(args.device, "input")
    channels = max(1, min(2, int(dev["max_input_channels"])))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "wavs").mkdir(exist_ok=True)
    cfg_path = args.out / "session.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    if args.check is not None:
        print(f"Input: {dev['name']} ({channels} ch @ {args.sr} Hz)")
        best = meter(args.device, args.sr, channels, args.check)
        if args.channel < 0:
            cfg["channel"] = best
            cfg_path.write_text(json.dumps(cfg, indent=2))
            print(f"Saved mic channel {best} to {cfg_path}")
        return

    channel = args.channel if args.channel >= 0 else cfg.get("channel")
    prompts = load_prompts(args.prompts)
    notes = load_notes(args.prompts)
    takes_path = args.out / "takes.jsonl"
    takes = load_takes(takes_path)
    if args.redo:
        want = set(args.redo)
        todo = [p for p in prompts if p[0] in want]
    else:
        todo = [p for p in prompts if p[0] not in takes]

    prompt_ids = {p[0] for p in prompts}

    def recorded_minutes():
        return sum(t.get("speech_s", 0) for t in takes.values() if t.get("status") == "ok") / 60

    def done_in_file():
        # takes.jsonl is shared by every prompt file; only count this file's prompts
        return sum(1 for k, t in takes.items() if k in prompt_ids and t.get("status") == "ok")

    print(textwrap.dedent(f"""
        Input: {dev['name']}  |  mic channel: {channel if channel is not None else 'auto'}
        Tips: same mic position and distance every session; natural VO delivery; wait a beat
        after pressing Enter before speaking, and pause before pressing Enter to stop.
        Read numbers and abbreviations as you would naturally say them.
        """))
    width = min(100, shutil.get_terminal_size().columns - 4)

    for pid, text in todo:
        while True:
            print(f"\n[{done_in_file()}/{len(prompts)} done in {args.prompts.name} | "
                  f"{recorded_minutes():.1f} min speech total]  {pid}")
            print(textwrap.indent(textwrap.fill(text, width), "    "))
            if pid in notes:
                print(textwrap.indent(textwrap.fill(f"({notes[pid]})", width), "    "))
            cmd = input("[Enter] record  [s] skip  [q] quit > ").strip().lower()
            if cmd == "q":
                return
            if cmd == "s":
                rec = {"id": pid, "text": text, "status": "skipped", "ts": time.time()}
                takes[pid] = rec
                with takes_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                break
            print("  * REC (press Enter when done)")
            raw = record_until_enter(args.device, args.sr, channels)
            h, t = int(HEAD_DROP_S * args.sr), int(TAIL_DROP_S * args.sr)
            if len(raw) > h + t:
                raw = raw[h: len(raw) - t]
            if len(raw) < int(0.3 * args.sr):
                print("  ! too short, nothing saved. Try again.")
                continue
            if channel is None:
                rms = np.sqrt((raw.astype(np.float64) ** 2).mean(axis=0))
                channel = int(np.argmax(rms))
                cfg["channel"] = channel
                cfg_path.write_text(json.dumps(cfg, indent=2))
                print(f"  (auto-picked mic channel {channel}; saved)")
            y = raw[:, channel] if raw.ndim == 2 else raw
            st = analyze(y, args.sr, text)
            print(f"  {st.get('speech_s', 0):.1f}s speech | peak {st.get('peak_db', -120):.1f} dBFS | "
                  f"rms {st.get('rms_db', -120):.1f} | floor {st.get('noise_db', -120):.1f} | "
                  f"{st.get('chars_per_s', 0)} chars/s")
            for issue in st["issues"]:
                print(f"  ! {issue}")
            while True:
                c = input("[Enter] keep  [r] retake  [p] play  [q] keep+quit > ").strip().lower()
                if c == "p":
                    sd.play(y, args.sr)
                    sd.wait()
                    continue
                break
            if c == "r":
                continue
            wav = args.out / "wavs" / f"{pid}.wav"
            if wav.exists():                        # --redo: keep the earlier take next to the new one
                wav.rename(wav.with_name(f"{pid}.prev-{int(time.time())}.wav"))
            sf.write(wav, y, args.sr, subtype="PCM_24")
            rec = {"id": pid, "text": text, "file": str(wav.relative_to(args.out)), "sr": args.sr,
                   "status": "ok", "ts": time.time(), **st}
            takes[pid] = rec
            with takes_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if c == "q":
                return
            break
    print(f"\nAll prompts done. {recorded_minutes():.1f} min of speech recorded.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Progress is saved; rerun to resume.")
        sys.exit(130)
