"""Render a narration script in a cloned voice.

  # Short-video recipe: the opening question alone, the body in one pass, the punchline swapped for a punchier read
  uv run python -m mevo.narrate narration.json --out out/ep01 --mode stitched \
      --ref-id ref_casual --solo intro --replace punchline \
      --ref-for punchline=ref_shorts --seed-for punchline=2

  # Tutorial: one take per line
  uv run python -m mevo.narrate narration.json --out out/tutorial01 --mode lines --ref-id ref_tutorial

  # Everything from a plan file (what mevo.worker uses)
  uv run python -m mevo.narrate --plan plan.json --out out/worker/<id>

  # Another speaker's references: --profile alex (in a plan: "profile": "alex")

narration.json is a list of {"id", "text", ["cut": true], ...}; other keys are ignored. Lines may also
carry per-line options (the plan format): "solo", "replace", "ref", "seed".

Modes (lines marked "cut" are skipped):
  lines     every line on its own -> <out>/<id>.wav
  full      one continuous pass of all lines -> <out>/<name>.wav
  stitched  consecutive lines share one pass; a "solo" line, or a change of reference or seed, starts a new
            piece. Pieces are trimmed, level-matched and joined with --gap seconds -> <out>/<name>.wav

Per-line options:
  solo      generate the line on its own (e.g. an opening question, so it ends as a question)
  replace   keep the line in the pass, then swap that phrase (cut at real silences) for a separate take
            with the line's own ref/seed (e.g. a punchy line read with ref_shorts)
  ref, seed reference / seed for that line (for replace lines: of the replacement take)

--variants N renders N complete takes (every seed + v-1): <name>_v1.wav ... Pick by ear.
Output: 24 kHz mono pcm_s16le, plain header, peak at -1.5 dBFS (no limiter). Text is respelled with the
lexicon first (mevo.config; e.g. SQL -> sequel). manifest.json records every piece, seed and reference.
"""
import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from mevo.audio import active_level_db, trim
from mevo import config, presets, quality
from mevo.clone import ROOT, ref_from_take
from mevo.profile import add_argument as add_profile_argument
from mevo.profile import from_args as profile_from_args

MODELS = {
    "base-1.7B": ROOT / "models/Qwen3-TTS-12Hz-1.7B-Base",
    "base-0.6B": ROOT / "models/Qwen3-TTS-12Hz-0.6B-Base",
}


def load_lexicon(path: Path):
    pairs = []
    if path and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#") and "\t" in line:
                w, s = line.split("\t", 1)
                pairs.append((w.strip(), s.strip()))
    pairs.sort(key=lambda p: -len(p[0]))
    out = []
    for w, s in pairs:
        left = r"(?<![\w-])" if w[0].isalnum() else ""
        right = r"(?![\w-])" if w[-1].isalnum() else ""
        out.append((re.compile(left + re.escape(w) + right), s))
    return out


def respell(text: str, lexicon) -> str:
    for rx, spoken in lexicon:
        text = rx.sub(spoken, text)
    return re.sub(r"\s+", " ", text).strip()


def finalize(y: np.ndarray, sr: int, out: Path, lufs: float = -16.0, level: str = "peak"):
    """Write 24 kHz mono s16 with a plain 44-byte header (same ffmpeg flags as voice-audition.mjs).

    level="peak": one linear gain so the peak sits at -1.5 dBFS. No limiter, so no crackle.
    level="loudnorm": ffmpeg loudnorm to <lufs> LUFS / -1.5 dBTP. The clone's raw output is peaky
    (about 23 dB crest), so this limits hard; avoid it."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        raw = Path(tmp.name)
    try:
        sf.write(raw, y, sr, subtype="FLOAT")
        if level == "loudnorm":
            af = f"loudnorm=I={lufs}:TP=-1.5:LRA=11"
        elif level == "none":                                       # already finished (mevo.polish)
            af = "anull"
        else:
            pk = float(np.abs(y).max()) or 1.0
            af = f"volume={-1.5 - 20 * np.log10(pk):.3f}dB"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af", af, "-ar", "24000", "-ac", "1",
                        "-c:a", "pcm_s16le", "-map_metadata", "-1", "-fflags", "+bitexact",
                        "-flags:a", "+bitexact", str(out)], check=True)
    finally:
        raw.unlink(missing_ok=True)
    return sf.info(out).duration


class Voice:
    """One loaded model; a clone prompt is built once per reference."""

    def __init__(self, model, device="auto", temperature=None, speaker=None, profile=None):
        import torch
        from qwen_tts import Qwen3TTSModel

        from mevo.gpu import pick_device, pick_dtype

        self.torch = torch
        self.profile = profile
        dev = pick_device(device)
        dtype = pick_dtype(dev)
        t0 = time.time()
        self.tts = Qwen3TTSModel.from_pretrained(str(model), device_map=dev, dtype=dtype, attn_implementation="sdpa")
        self.custom = self.tts.model.tts_model_type == "custom_voice"
        print(f"model {Path(str(model)).name} on {dev} ({dtype}) loaded in {time.time() - t0:.1f}s", flush=True)
        if self.custom and not speaker:
            raise SystemExit("a fine-tuned custom_voice checkpoint needs --speaker")
        self.speaker = speaker.lower() if speaker else None
        self.kw = {} if temperature is None else {"temperature": temperature}
        self.prompts = {}
        self.memo = {}                  # (text, ref, seed) -> audio; generation is deterministic per seed

    def prompt(self, ref_id):
        if ref_id not in self.prompts:
            if ref_id is None:          # no style reference named: the profile's main clip, as mevo.clone uses
                wav = self.profile.dataset / "ref.wav"
                if not (wav.is_file() and wav.with_suffix(".txt").is_file()):
                    raise SystemExit(f"{self.profile.name} has no {wav} (+ .txt): run mevo.prepare, or name a "
                                     f"reference with --ref-id")
                ref, ref_text = str(wav), wav.with_suffix(".txt").read_text(encoding="utf-8").strip()
            else:
                ref, ref_text = ref_from_take(ref_id, self.profile)
            self.prompts[ref_id] = self.tts.create_voice_clone_prompt(ref_audio=ref, ref_text=ref_text)
        return self.prompts[ref_id]

    def say(self, text: str, ref_id: str, seed: int):
        key = (text, ref_id, seed)
        if key in self.memo:
            y, sr = self.memo[key]
            return y.copy(), sr, 0.0
        if not self.custom:
            prompt = self.prompt(ref_id)
        self.torch.manual_seed(seed)
        t = time.time()
        if self.custom:
            wavs, sr = self.tts.generate_custom_voice(text=text, speaker=self.speaker, language="Auto", **self.kw)
        else:
            wavs, sr = self.tts.generate_voice_clone(text=text, language="English",
                                                     voice_clone_prompt=prompt, **self.kw)
        y = np.asarray(wavs[0], dtype=np.float32)
        self.memo[key] = (y, sr)
        return y.copy(), sr, time.time() - t


def groups_for(lines, mode, ref, seed):
    """Split lines into generation passes. Replace lines ride along with their neighbours."""
    if mode == "lines":
        return [[l] for l in lines]
    if mode == "full":
        groups = []
        for l in lines:
            if not groups or l.get("_split"):
                groups.append([l])
            else:
                groups[-1].append(l)
        return groups
    groups, key = [], None
    for l in lines:
        k = None if l.get("replace") else (l.get("ref", ref), l.get("seed", seed))
        new = (not groups or l.get("solo") or l.get("_split") or groups[-1][-1].get("solo")
               or (k is not None and key is not None and k != key))
        if new:
            groups.append([l])
            key = k
        else:
            groups[-1].append(l)
            key = key if key is not None else k
    return groups


def group_ref_seed(g, ref, seed):
    base = next((l for l in g if not l.get("replace")), g[0])
    if len(g) == 1:
        base = g[0]
    return base.get("ref", ref), base.get("seed", seed)


def assemble(voice, lines, plan, lexicon, ref, gap, v, log):
    """Generate the passes for one variant and join them. Returns (take, sr, pieces)."""
    chunks, pieces, sr = [], [], None
    groups = groups_for(lines, plan["mode"], ref, plan["seed"])
    for i, g in enumerate(groups, 1):
        r, s = group_ref_seed(g, ref, plan["seed"])
        s += v - 1
        spoken = " ".join(respell(l["text"], lexicon) for l in g)
        y, sr, took, checks = quality.generate(voice, spoken, r, s, plan, log)
        y = trim(y, sr)
        if len(groups) > 1 or plan["level"] != "peak":
            y *= np.float32(10 ** ((-20.0 - active_level_db(y, sr)) / 20))
        gid = "+".join(l["id"] for l in g)
        log(f"[v{v}] piece {i}: {gid}: {len(y) / sr:.1f}s ({r}, seed {s}, {took:.0f}s)")
        pieces.append((gid, y, r, s, spoken, [l["id"] for l in g], checks))
        chunks += [y, np.zeros(int(quality.pause(spoken, gap, plan.get("adaptive")) * sr), dtype=np.float32)]
    return np.concatenate(chunks[:-1]), sr, pieces


def render_take(voice, plan, lexicon, v, out_dir: Path, stem: str, log):
    """One complete take (variant v). Returns its manifest entry."""
    ref, seed, gap = plan["ref"], plan["seed"] + v - 1, plan["gap"]
    lines = [l for l in plan["lines"] if not l.get("cut")]
    entry = {"variant": v, "pieces": [], "replacements": []}

    if plan["mode"] == "lines":
        vdir = out_dir if plan["variants"] == 1 else out_dir / f"v{v}"
        vdir.mkdir(parents=True, exist_ok=True)
        for l in lines:
            r, s = l.get("ref", ref), l.get("seed", plan["seed"]) + v - 1
            spoken = respell(l["text"], lexicon)
            y, sr, took, checks = quality.generate(voice, spoken, r, s, plan, log)
            d = finalize(trim(y, sr), sr, vdir / f"{l['id']}.wav", plan["lufs"], plan["level"])
            log(f"[v{v}] {l['id']}: {d:.1f}s ({r}, seed {s}, {took:.0f}s)")
            entry["pieces"].append({"file": str((vdir / f"{l['id']}.wav").relative_to(out_dir)), "ids": [l["id"]],
                                    "ref": r, "seed": s, "text": l["text"], "spoken": spoken, "checks": checks, "duration": round(d, 3)})
        return entry

    swaps, cuts = [], []
    for _ in range(len(lines) + 1):
        take, sr, pieces = assemble(voice, lines, plan, lexicon, ref, gap, v, log)
        swaps = [l for l in lines if l.get("replace") and not l.get("solo") and len(lines) > 1]
        if not swaps:
            break
        from mevo.splice import NoCleanCut, cut_points, locate_lines, replace_segment

        spans = locate_lines(take, sr, [(l["id"], respell(l["text"], lexicon)) for l in lines])
        cuts, split = [], []
        for l in swaps:
            if not spans.get(l["id"]):
                raise SystemExit(f"replace {l['id']}: could not find it in the take. Heard: {spans['_heard']}")
            try:
                cuts.append((l, *cut_points(take, sr, *spans[l["id"]])))
            except NoCleanCut as e:
                # The words run together, so there is no clean place to cut. Start a new pass at that
                # boundary instead: pieces are joined with a real gap, and the passes before it are reused.
                k = lines.index(l) + (1 if e.side == "after" else 0)
                if not 0 < k < len(lines) or lines[k].get("_split"):
                    raise SystemExit(f"replace {l['id']}: {e}")
                split.append(lines[k]["id"])
                log(f"[v{v}] replace {l['id']}: {e}; starting a new pass at {lines[k]['id']}")
        if not split:
            break
        entry.setdefault("split_at", []).extend(split)
        lines = [dict(l, _split=True) if l["id"] in split else l for l in lines]
    else:
        raise SystemExit("could not find clean cuts for the replaced lines")

    pieces_dir = out_dir / f"{stem}_pieces"
    pieces_dir.mkdir(parents=True, exist_ok=True)
    for i, (gid, y, r, s, spoken, ids, checks) in enumerate(pieces, 1):
        d = finalize(y, sr, pieces_dir / f"{i:02d}_{gid}.wav", plan["lufs"], plan["level"])
        entry["pieces"].append({"ids": ids, "ref": r, "seed": s, "spoken": spoken, "checks": checks, "duration": round(d, 3)})
    for l, keep, resume in sorted(cuts, key=lambda c: -c[1]):                   # last first: offsets stay valid
        r, s = l.get("ref", ref), l.get("seed", plan["seed"]) + v - 1
        spoken = respell(l["text"], lexicon)
        ins, isr, took, checks = quality.generate(voice, spoken, r, s, plan, log)
        finalize(trim(ins, isr), isr, pieces_dir / f"replace_{l['id']}.wav", plan["lufs"], plan["level"])
        take = replace_segment(take, sr, keep, resume, ins)
        log(f"[v{v}] replaced {l['id']} at {keep / sr:.2f}-{resume / sr:.2f}s ({r}, seed {s}, {took:.0f}s)")
        entry["replacements"].append({"id": l["id"], "ref": r, "seed": s, "spoken": spoken, "checks": checks,
                                      "cut": [round(keep / sr, 3), round(resume / sr, 3)]})
    name = f"{stem}.wav" if plan["variants"] == 1 else f"{stem}_v{v}.wav"
    d = finalize(take, sr, out_dir / name, plan["lufs"], plan["level"])
    log(f"[v{v}] take {d:.1f}s -> {out_dir / name}")
    entry.update(file=name, duration=round(d, 3))
    return entry


def run_plan(plan: dict, out_dir: Path, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    if plan.get("max_words", 0) < 0 or plan.get("attempts", 3) < 1 or not 0 <= plan.get("max_wer", .15) <= 1:
        raise ValueError("Expected nonnegative max_words, positive attempts and max_wer in [0,1]")
    model = MODELS.get(plan["model"], plan["model"])
    voice = Voice(model, plan.get("device", "auto"), plan.get("temperature"), plan.get("speaker"),
                  profile_from_args(plan.get("profile")))
    lexicon = load_lexicon(Path(plan.get("lexicon") or config.lexicon()))
    if plan.get("preset"):
        voice.kw = {**quality.PRESETS[plan["preset"]], **voice.kw}
    if "max_new_tokens" in plan:
        voice.kw["max_new_tokens"] = plan["max_new_tokens"]
    if voice.custom:
        log("Custom voice uses the checkpoint speaker. Reference IDs only affect grouping.")
    stem = plan["name"]
    manifest = {"plan": plan, "takes": []}
    for v in range(1, plan["variants"] + 1):
        manifest["takes"].append(render_take(voice, plan, lexicon, v, out_dir, stem, log))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    log(f"wrote {out_dir / 'manifest.json'}")
    return manifest


def kv(items, cast=str):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected ID=VALUE, got {it!r}")
        out[k] = cast(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("narration", type=Path, nargs="?")
    ap.add_argument("--plan", type=Path, help="JSON plan with inline lines and options. Quality flags and temperature override plan values.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["full", "lines", "stitched"], default=None)
    add_profile_argument(ap)
    ap.add_argument("--name", default=None, help="output stem (default: <profile>-<ref-id>)")
    ap.add_argument("--only", nargs="+", default=[], metavar="ID", help="render just these ids")
    ap.add_argument("--model", default=None, help="base-1.7B | base-0.6B | path to a checkpoint")
    ap.add_argument("--ref-id", default=None, help="default style reference (prompts/refs.tsv)")
    ap.add_argument("--speaker", default=None, help="fine-tuned custom_voice checkpoints")
    ap.add_argument("--variants", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--gap", type=float, default=0.45, help="stitched: seconds of silence between pieces")
    ap.add_argument("--solo", nargs="+", default=[], metavar="ID", help="stitched: generate these lines alone")
    ap.add_argument("--replace", nargs="+", default=[], metavar="ID",
                    help="keep these lines in the pass, then swap in a separate take (use with --ref-for/--seed-for)")
    ap.add_argument("--ref-for", nargs="+", default=[], metavar="ID=REF", help="per-line reference, e.g. punchline=ref_shorts")
    ap.add_argument("--seed-for", nargs="+", default=[], metavar="ID=N", help="per-line seed")
    ap.add_argument("--every-line-solo", action="store_true", help="stitched: every line alone")
    ap.add_argument("--lexicon", type=Path, default=None, help="default: the configured lexicon (mevo.config)")
    ap.add_argument("--level", choices=["peak", "loudnorm"], default=None)
    ap.add_argument("--lufs", type=float, default=-16.0, help="only with --level loudnorm")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--verify", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--adaptive", action="store_true", default=None, help="punctuation-based pauses")
    ap.add_argument("--preset", help="profile preset, sampling preset, or none")
    ap.add_argument("--max-words", type=int, help="maximum whitespace-separated words per pass")
    ap.add_argument("--attempts", type=int)
    ap.add_argument("--max-wer", type=float)
    args = ap.parse_args()

    if args.plan:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        # Resolved plans (including worker jobs) must replay without inheriting new defaults.
        name = args.preset if args.preset is not None else plan.get("preset")
        if name is not None:
            plan.pop("preset", None)
            profile = profile_from_args(plan.get("profile"))
            plan = {"profile": profile.id, "model": "base-1.7B", "mode": "lines", "ref": "ref_tutorial",
                    "variants": 1, "seed": 1, "gap": .45, "name": "take",
                    **presets.settings(profile.id, name), **plan}
    else:
        profile = profile_from_args(args.profile)
        name = args.preset
        if name is None and (args.speaker or (args.model and args.model not in MODELS)):
            name = "none"
        options = presets.settings(profile.id, name)
        if not args.narration:
            raise SystemExit("give a narration.json or --plan")
        lines = json.loads(args.narration.read_text(encoding="utf-8"))
        if args.only:
            lines = [dict(l, cut=False) for l in lines if l["id"] in set(args.only)]
        refs, seeds = kv(args.ref_for), kv(args.seed_for, int)
        ids = {l["id"] for l in lines}
        for k in [*args.solo, *args.replace, *refs, *seeds]:
            if k not in ids:
                raise SystemExit(f"unknown line id {k!r}; ids: {', '.join(sorted(ids))}")
        for l in lines:
            if l["id"] in args.solo or args.every_line_solo:
                l["solo"] = True
            if l["id"] in args.replace:
                l["replace"] = True
            if l["id"] in refs:
                l["ref"] = refs[l["id"]]
            if l["id"] in seeds:
                l["seed"] = seeds[l["id"]]
        plan = {"mode": "lines", "ref": "ref_tutorial", "seed": 1, "model": "base-1.7B",
                **options, "lines": lines, "profile": profile.id, "speaker": args.speaker,
                "variants": args.variants, "gap": args.gap, "lufs": args.lufs,
                "lexicon": str(args.lexicon or config.lexicon()), "device": args.device}
        for key, value in (("mode", args.mode), ("ref", args.ref_id), ("seed", args.seed),
                           ("model", args.model), ("level", args.level)):
            if value is not None:
                plan[key] = value
        plan["name"] = args.name or f"{profile.id}-{(args.speaker or plan['ref']).replace('_', '-')}"
    for key in ("verify", "adaptive", "max_words", "attempts", "max_wer", "temperature"):
        if getattr(args, key) is not None:
            plan[key] = getattr(args, key)
    plan.setdefault("lufs", -16.0)
    plan.setdefault("level", "peak")
    run_plan(plan, args.out, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
