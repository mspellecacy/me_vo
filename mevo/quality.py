"""Optional English ASR checks and phrase-aware generation."""

import re
from pathlib import Path

import numpy as np

from mevo import config
from mevo.audio import active_level_db, trim
from mevo.splice import asr

PRESETS = {
    "tutorial": dict(temperature=.7, top_p=.85, top_k=40, repetition_penalty=1.05),
    "conversational": dict(temperature=.85, top_p=.9, top_k=50, repetition_penalty=1.05),
    "energetic": dict(temperature=.95, top_p=.95, top_k=50, repetition_penalty=1.03),
}


def normalise(s):
    """Lowercase words, with the configured ASR rewrites (episodes.asr_normalise) applied."""
    s = s.lower().replace("&", " and ")
    for a, b in config.get("episodes", "asr_normalise", default=[]):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9' ]", " ", s).split()


def load_rules(path):
    """Lexicon entries (written -> spoken) as normalised word sequences, longest first."""
    rules = set()
    path = Path(path) if path else None
    if path and path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#") and "\t" in line:
                written, spoken = (tuple(normalise(part)) for part in line.split("\t", 1))
                if written and written != spoken:
                    rules.add((written, spoken))
    return tuple(sorted(rules, key=lambda r: (-len(r[0]), r)))


def canonical(text, rules=()):
    """Words in their spoken form. The script is respelled before synthesis, but Whisper may write a
    term either way ("SQL" or "sequel"), so both sides go through the lexicon, case-insensitively."""
    words, out, i = normalise(text), [], 0
    while i < len(words):
        for written, spoken in rules:
            if tuple(words[i:i + len(written)]) == written:
                out += spoken
                i += len(written)
                break
        else:
            out.append(words[i])
            i += 1
    return out


def score(text, heard, seconds, tolerance=.15, rules=()):
    expected = canonical(text, rules)
    words = canonical(heard, rules)
    # A recognizer may collapse a spoken domain into a single name and suffix.
    # Expand only an exact match, before both scoring and checking the ending.
    if len(expected) >= 3 and expected[-2] == "dot" and len(words) >= 2 and words[-1] == expected[-1]:
        for count in range(1, min(4, len(expected) - 2) + 1):
            if "".join(expected[-count-2:-2]) == words[-2]:
                words[-2:] = expected[-count-2:]
                break
    # Word-level Levenshtein distance with one row of working memory.
    row = list(range(len(words) + 1))
    for i, word in enumerate(expected, 1):
        prev, row = row, [i]
        for j, other in enumerate(words, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j-1] + (word != other)))
    wer = row[-1] / max(1, len(expected))
    ending = bool(expected) and words[-2:] == expected[-2:]
    return dict(heard=heard, wer=wer, ending=ending, passed=ending and wer <= tolerance,
                wpm=round(60 * len(normalise(heard)) / max(seconds, .001), 1))


def transcribe(y, sr):
    """Whisper's text as written (punctuation kept, so rewrites like ".co" -> " dot co" can apply)."""
    import soxr

    segs, _ = asr().transcribe(soxr.resample(y, sr, 16000).astype(np.float32), language="en", beam_size=5)
    return " ".join(s.text.strip() for s in segs)


def evaluate(text, y, sr, tolerance=.15, rules=None):
    """Score audio against text. rules: from load_rules (default: the configured lexicon)."""
    if rules is None:
        rules = load_rules(config.lexicon())
    return score(text, transcribe(y, sr), len(y) / sr, tolerance, rules)


def phrases(text, limit):
    """Prefer sentence boundaries, then clauses, then whitespace."""
    if limit <= 0:
        raise ValueError("phrase limit must be positive")
    words = text.split()
    while len(words) > limit:
        end = next((i for marks in (".?!", ",:;") for i in range(limit, 0, -1)
                    if words[i-1].rstrip('"”').endswith(tuple(marks))), limit)
        # Keep the name and spoken suffix together when the word budget permits it.
        if limit >= 3:
            for i in (end - 1, end):
                if words[i].lower() == "dot" and 0 < i < len(words) - 1:
                    end = max(1, i - (2 if limit >= 4 else 1))
                    break
        yield " ".join(words[:end])
        words = words[end:]
    if words:
        yield " ".join(words)


def pause(text, default, adaptive):
    if not adaptive:
        return default
    return {"?": .40, "!": .32, ".": .28, ",": .14}.get(text.rstrip('"”')[-1:], .20)


def generate(voice, text, ref, seed, plan, log):
    """Return raw audio and a record of every candidate, including rejected parents."""
    limit = plan.get("max_words", 0)
    attempts = plan.get("attempts", 3) if plan.get("verify") else 1
    # The same lexicon run_plan respelled the text with.
    rules = load_rules(plan.get("lexicon") or config.lexicon()) if plan.get("verify") else ()
    history = []
    elapsed = 0.

    def render(part):
        nonlocal elapsed
        for index in range(attempts):
            actual = seed + index * plan["variants"]
            y, sr, took = voice.say(part, ref, actual)
            elapsed += took
            if not plan.get("verify"):
                if limit:
                    history.append(dict(text=part, seed=actual, ref=ref))
                return y, sr
            result = evaluate(part, y, sr, plan.get("max_wer", .15), rules)
            history.append(dict(text=part, seed=actual, ref=ref, **result))
            if result["passed"]:
                return y, sr
            log(f"Rejected seed {actual}, WER {result['wer']:.2f}, heard {result['heard']!r}")
        if len(part.split()) <= 8:
            raise ValueError(f"Verification failed for {part!r} after {attempts} attempts")
        return join(list(phrases(part, (len(part.split()) + 1) // 2)))

    def join(parts):
        chunks = []
        for part in parts:
            y, sr = render(part)
            if len(parts) > 1:
                # Separate generations come out at different levels: match them before joining.
                y = trim(y, sr)
                level = active_level_db(y, sr)
                if level > -90:
                    y = y * np.float32(10 ** ((-20.0 - level) / 20))
            chunks.extend((y, np.zeros(round(sr * pause(part, plan["gap"], plan.get("adaptive"))),
                                       dtype=np.float32)))
        return np.concatenate(chunks[:-1]), sr

    parts = list(phrases(text, limit)) if limit else [text]
    y, sr = join(parts) if len(parts) > 1 else render(text)
    return y, sr, elapsed, history
