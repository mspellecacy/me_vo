"""Small numpy audio helpers shared by the recorder and dataset prep."""
import numpy as np

FRAME_MS = 20


def db(x):
    return 20 * np.log10(np.maximum(np.asarray(x, dtype=np.float64), 1e-10))


def frame_rms_db(y: np.ndarray, sr: int, frame_ms: int = FRAME_MS) -> np.ndarray:
    n = max(1, int(sr * frame_ms / 1000))
    k = len(y) // n
    if k == 0:
        return np.array([-200.0])
    f = y[: k * n].astype(np.float64).reshape(k, n)
    return db(np.sqrt((f ** 2).mean(axis=1)))


def speech_bounds(y: np.ndarray, sr: int, rel_db: float = 40.0, abs_floor_db: float = -55.0):
    """(start, end) sample indices of the region above max(loudest frame - rel_db, abs_floor_db)."""
    r = frame_rms_db(y, sr)
    thr = max(r.max() - rel_db, abs_floor_db)
    idx = np.flatnonzero(r > thr)
    if idx.size == 0:
        return None
    n = max(1, int(sr * FRAME_MS / 1000))
    return int(idx[0] * n), int(min(len(y), (idx[-1] + 1) * n))


def active_level_db(y: np.ndarray, sr: int) -> float:
    """RMS (dB) over the speech frames only (within 30 dB of the loudest frame)."""
    r = frame_rms_db(y, sr)
    act = r[r > r.max() - 30]
    return float(10 * np.log10(np.mean(10 ** (act / 10)))) if act.size else -120.0


def silences(y: np.ndarray, sr: int, min_s: float = 0.10, rel_db: float = 35.0, frame_ms: int = 10):
    """[(start, end)] sample ranges quieter than (loudest frame - rel_db) for at least min_s."""
    r = frame_rms_db(y, sr, frame_ms)
    quiet = r < r.max() - rel_db
    n = max(1, int(sr * frame_ms / 1000))
    runs, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * frame_ms / 1000 >= min_s:
                runs.append((start * n, min(len(y), i * n)))
            start = None
    return runs


def analyze(y: np.ndarray, sr: int, text: str) -> dict:
    """Level / timing stats for one take plus a list of human-readable problems."""
    if y.size == 0:
        return {"issues": ["empty recording"]}
    peak = float(db(np.abs(y).max()))
    b = speech_bounds(y, sr)
    if b is None:
        return {"peak_db": peak, "issues": ["no speech detected"]}
    s, e = b
    speech_s = (e - s) / sr
    rms = float(db(np.sqrt(np.mean(y[s:e].astype(np.float64) ** 2))))
    noise = float(np.percentile(frame_rms_db(y, sr), 10))
    cps = len(text) / max(speech_s, 1e-3)
    issues = []
    if np.abs(y).max() >= 0.99:
        issues.append("CLIPPED: lower the interface gain")
    elif peak < -24:
        issues.append("too quiet: raise gain or move closer")
    if noise > -50:
        issues.append(f"noisy background (floor {noise:.0f} dBFS)")
    if s / sr < 0.05:
        issues.append("speech starts at the very beginning: wait a beat after Enter")
    if (len(y) - e) / sr < 0.05:
        issues.append("speech runs to the very end: pause before pressing Enter")
    if cps > 24:
        issues.append("very fast, or words cut off?")
    elif cps < 7 and len(text) > 20:
        issues.append("very slow: long pauses or extra words?")
    return {
        "dur_s": round(len(y) / sr, 2),
        "speech_s": round(speech_s, 2),
        "peak_db": round(peak, 1),
        "rms_db": round(rms, 1),
        "noise_db": round(noise, 1),
        "chars_per_s": round(cps, 1),
        "issues": issues,
    }


def trim(y: np.ndarray, sr: int) -> np.ndarray:
    """Cut leading/trailing silence (30 ms pad) with 10 ms fades."""
    b = speech_bounds(y, sr)
    if b:
        pad = int(0.03 * sr)
        y = y[max(0, b[0] - pad): min(len(y), b[1] + pad)]
    y = y.astype(np.float32).copy()
    fade = min(len(y) // 4, int(0.01 * sr))
    if fade:
        y[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        y[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return y
