"""Voice-over finishing pass: high-pass, gentle compression, lookahead limiting, loudness to -16 LUFS.

  uv run python -m mevo.polish in.wav out.wav [--preset gentle|firm] [--lufs -16] [--tp -1.5]

Made for close-miked spoken reads. Consonant bursts (p, t, k, b releases) can peak 18-22 dB above the speech, so
plain peak normalisation leaves the take quiet, and a single-pass loudnorm later on would limit hard. The chain:

  1. gain so the speech sits at -20 dBFS (active level)
  2. highpass 80 Hz (rumble only; the bursts are broadband, not low-frequency thumps)
  3. a fast peak compressor aimed at the bursts (an RMS compressor alone misses 1-5 ms bursts)
  4. a gentle RMS compressor that evens the lines out
  5. gain to the loudness target, then alimiter (5 ms lookahead, delay compensated) for what is left

Presets: "gentle" (peak comp 6:1 above -14 dB) and "firm" (8:1 above -17 dB; the limiter then barely acts).

The output lands at about -16 LUFS / -1.5 dBTP, a common loudness target for online video.
"""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from mevo.audio import active_level_db

SPEECH_DB = -20.0
PRESETS = {
    "gentle": "highpass=f=80,acompressor=threshold=-14dB:ratio=6:attack=0.5:release=40:detection=peak:knee=4,"
              "acompressor=threshold=-24dB:ratio=2.5:attack=8:release=150",
    "firm": "highpass=f=80,acompressor=threshold=-17dB:ratio=8:attack=0.3:release=30:detection=peak:knee=4,"
            "acompressor=threshold=-24dB:ratio=2.5:attack=8:release=150",
}


def ffmpeg_af(y: np.ndarray, sr: int, af: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.wav", Path(d) / "out.wav"
        sf.write(src, y, sr, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", af, "-c:a", "pcm_f32le", str(dst)],
                       check=True)
        out, _ = sf.read(dst, dtype="float32")
    return out


def measure(y: np.ndarray, sr: int) -> dict:
    """Integrated loudness (LUFS) and true peak (dBTP), via ffmpeg loudnorm's analysis pass."""
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in.wav"
        sf.write(src, y, sr, subtype="FLOAT")
        r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(src), "-af", "loudnorm=print_format=json",
                            "-f", "null", "-"], capture_output=True, text=True, check=True)
    j = json.loads(re.search(r"\{[^{}]*\}\s*$", r.stderr).group(0))
    return {"lufs": float(j["input_i"]), "tp": float(j["input_tp"])}


def polish(y: np.ndarray, sr: int, lufs: float = -16.0, tp: float = -1.5, preset: str = "gentle") -> np.ndarray:
    y = y.astype(np.float32) * np.float32(10 ** ((SPEECH_DB - active_level_db(y, sr)) / 20))
    c = ffmpeg_af(y, sr, PRESETS[preset])
    limit = 10 ** ((tp - 0.5) / 20)                        # sample-peak ceiling with room for inter-sample peaks
    gain = lufs - measure(c, sr)["lufs"]
    for _ in range(2):                                     # the limiter costs a little loudness; correct once
        out = ffmpeg_af(c, sr, f"volume={gain:.3f}dB,alimiter=limit={limit:.4f}:attack=5:release=50:level=false:latency=true")
        miss = lufs - measure(out, sr)["lufs"]
        if abs(miss) < 0.2:
            break
        gain += miss
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--lufs", type=float, default=-16.0)
    ap.add_argument("--tp", type=float, default=-1.5)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="gentle")
    args = ap.parse_args()
    from mevo.narrate import finalize

    y, sr = sf.read(args.src, dtype="float32")
    if y.ndim == 2:
        y = y.mean(axis=1)
    before = measure(y, sr)
    out = polish(y, sr, args.lufs, args.tp, args.preset)
    finalize(out, sr, args.out, level="none")
    o, osr = sf.read(args.out, dtype="float32")
    after = measure(o, osr)
    print(f"{args.src.name}: {before['lufs']:.1f} LUFS / {before['tp']:.1f} dBTP -> "
          f"{after['lufs']:.1f} LUFS / {after['tp']:.1f} dBTP -> {args.out}")


if __name__ == "__main__":
    main()
