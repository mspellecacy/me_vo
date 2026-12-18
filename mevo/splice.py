"""Replace one phrase inside a take with a separately generated clip, cutting at real silences.

  uv run python -m mevo.splice take.wav --from Thanks --to watching --insert outro.wav --out take_fixed.wav

Words are located with Whisper word timestamps; the cuts snap to the silent gaps on either side
(energy-based), the original gap lengths are kept, and the inserted clip is level-matched to the speech
it replaces. Output: 24 kHz mono s16, peak at -1.5 dBFS, no limiter.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from mevo.audio import active_level_db, silences, speech_bounds

_ASR = None


def asr():
    global _ASR
    if _ASR is None:
        from faster_whisper import WhisperModel

        _ASR = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=4)
    return _ASR


def norm_words(s: str):
    return re.sub(r"[^a-z0-9' ]", " ", s.lower().replace("&", " and ")).split()


def heard_words(y: np.ndarray, sr: int):
    """[(word, start_s, end_s)] from Whisper, normalised like norm_words."""
    import soxr

    segs, _ = asr().transcribe(soxr.resample(y, sr, 16000).astype(np.float32), language="en",
                               word_timestamps=True, beam_size=5)
    out = []
    for s in segs:
        for w in s.words:
            out += [(t, w.start, w.end) for t in norm_words(w.word)]
    return out


def locate_lines(y: np.ndarray, sr: int, lines):
    """Align [(id, spoken_text), ...] (in order) to what Whisper hears in y.

    Returns {id: (start_s, end_s) or None}. A line is located only when both its first and last
    words align exactly, so a mis-hearing fails loudly instead of cutting in the wrong place."""
    hyp = heard_words(y, sr)
    ref = [(t, li) for li, (_, sp) in enumerate(lines) for t in norm_words(sp)]
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1][0] != hyp[j - 1][0]))
    amap, i, j = {}, n, m
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (ref[i - 1][0] != hyp[j - 1][0]):
            amap[i - 1] = (j - 1, ref[i - 1][0] == hyp[j - 1][0])
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    spans = {}
    for li, (lid, _) in enumerate(lines):
        idx = [k for k, (_, l) in enumerate(ref) if l == li]
        a, b = (amap.get(idx[0]), amap.get(idx[-1])) if idx else (None, None)
        spans[lid] = (hyp[a[0]][1], hyp[b[0]][2]) if a and b and a[1] and b[1] else None
    spans["_heard"] = " ".join(w for w, _, _ in hyp)
    return spans


class NoCleanCut(ValueError):
    """No real pause on one side of the phrase; .side is "before" or "after"."""

    def __init__(self, side: str, t0: float, t1: float):
        super().__init__(f"no clean silence {side} {t0:.2f}-{t1:.2f}s")
        self.side = side


def cut_points(y: np.ndarray, sr: int, t0: float, t1: float, tol: float = 0.6):
    """(keep_until, resume_from) samples: the silences that end nearest t0 and start nearest t1.

    The start and end of y count as silence when the phrase is within tol of them. Raises NoCleanCut
    when one side has no real pause (words run together); quiet dips inside words are not trusted."""
    gaps = silences(y, sr)
    before = [g for g in gaps if abs(g[1] / sr - t0) <= tol]
    after = [g for g in gaps if abs(g[0] / sr - t1) <= tol]
    if not before and t0 <= tol:
        before = [(0, 0)]
    if not after and len(y) / sr - t1 <= tol:
        after = [(len(y), len(y))]
    if not before:
        raise NoCleanCut("before", t0, t1)
    if not after:
        raise NoCleanCut("after", t0, t1)
    b = min(before, key=lambda g: abs(g[1] / sr - t0))
    a = min(after, key=lambda g: abs(g[0] / sr - t1))
    if b[1] >= a[0]:
        raise ValueError(f"silences overlap around {t0:.2f}-{t1:.2f}s")
    return b[1], a[0]


def replace_segment(y: np.ndarray, sr: int, keep_until: int, resume_from: int, ins: np.ndarray) -> np.ndarray:
    """y[:keep_until] + ins (trimmed, level-matched to the replaced speech, 8 ms fades) + y[resume_from:]."""
    ins = ins.astype(np.float32).copy()
    b = speech_bounds(ins, sr)
    if b:
        ins = ins[b[0]: b[1]]
    ins *= np.float32(10 ** ((active_level_db(y[keep_until:resume_from], sr) - active_level_db(ins, sr)) / 20))
    fade = min(len(ins) // 4, int(0.008 * sr))
    if fade:
        ins[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        ins[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return np.concatenate([y[:keep_until], ins, y[resume_from:]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take", type=Path)
    ap.add_argument("--from", dest="first", required=True, help="first word of the phrase to replace")
    ap.add_argument("--to", dest="last", required=True, help="last word of the phrase to replace")
    ap.add_argument("--insert", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import soxr

    from mevo.narrate import finalize

    y, sr = sf.read(args.take, dtype="float32")
    words = heard_words(y, sr)
    first, last = norm_words(args.first)[0], norm_words(args.last)[-1]
    i0 = next(k for k, w in enumerate(words) if w[0] == first)
    i1 = next(k for k in range(i0, len(words)) if words[k][0] == last)
    keep, resume = cut_points(y, sr, words[i0][1], words[i1][2])
    ins, isr = sf.read(args.insert, dtype="float32")
    if isr != sr:
        ins = soxr.resample(ins, isr, sr).astype(np.float32)
    out = replace_segment(y, sr, keep, resume, ins)
    d = finalize(out, sr, args.out, -16.0, "peak")
    print(f"replaced {keep / sr:.2f}-{resume / sr:.2f}s -> {args.out} ({d:.1f}s)")


if __name__ == "__main__":
    main()
