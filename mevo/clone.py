"""Synthesize speech in your voice with Qwen3-TTS.

Zero-shot (Base model + your reference clip):
  uv run python -m mevo.clone --text "Roll for initiative."
  uv run python -m mevo.clone --ref-id ref_tutorial --text-file script.txt --variants 3   # style ref, 3 takes
  uv run python -m mevo.clone --text-file script.txt --out out/narration.wav

Fine-tuned checkpoint (custom_voice):
  uv run python -m mevo.clone --model out/ft/checkpoint-epoch-2 --speaker me --text "..."

Another speaker: --profile alex (references, the default reference clip and the output dir are that profile's).

--text-file: one line or paragraph per generation; results are joined with a short gap.
"""
import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from mevo.gpu import pick_device, pick_dtype
from mevo.profile import ROOT, Profile, resolve
from mevo.profile import add_argument as add_profile_argument
from mevo.profile import from_args as profile_from_args


def find_ref(ref_id: str, profile: Profile | None = None) -> tuple[Path, str] | None:
    """(audio, text) for one profile's reference: a recorded take wins, else a clip assembled from other takes
    in <data>/refs (<ref_id>.wav + <ref_id>.txt). Never falls back to another profile."""
    from mevo.record import load_takes

    p = profile or resolve()
    take = load_takes(p.recordings / "takes.jsonl").get(ref_id)
    if take and take.get("status") == "ok":
        return p.recordings / take["file"], take["text"]
    wav, txt = p.refs / f"{ref_id}.wav", p.refs / f"{ref_id}.txt"
    if wav.is_file() and txt.is_file():
        return wav, txt.read_text(encoding="utf-8").strip()
    return None


def available_refs(profile: Profile | None = None) -> set[str]:
    from mevo.record import load_takes

    p = profile or resolve()
    recorded = {k for k, t in load_takes(p.recordings / "takes.jsonl").items()
                if k.startswith("ref_") and t.get("status") == "ok"}
    made = {f.stem for f in p.refs.glob("ref_*.wav") if f.with_suffix(".txt").is_file()}
    return recorded | made


def ref_from_take(ref_id: str, profile: Profile | None = None) -> tuple[str, str]:
    """Turn one profile's reference (a recorded take like ref_tutorial, or a clip in <data>/refs) into a trimmed,
    level-matched 24 kHz reference clip, cached in <out>/refs."""
    from mevo.prepare import TARGET_SR, process

    p = profile or resolve()
    found = find_ref(ref_id, p)
    if not found:
        raise SystemExit(f"{p.name} has no reference '{ref_id}' (record it: mevo.record --profile {p.id} "
                         f"--prompts prompts/refs.tsv, or put {ref_id}.wav + {ref_id}.txt in "
                         f"{p.refs.relative_to(ROOT)})")
    src, text = found
    y = process(src, target_rms_db=-20.0, peak_limit_db=-1.0, pre=0.15, post=0.25)
    ref_path = p.ref_cache / f"{ref_id}.wav"
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(ref_path, y, TARGET_SR, subtype="PCM_16")
    ref_path.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    print(f"reference: {ref_id} ({len(y) / TARGET_SR:.1f}s)")
    return str(ref_path), text


def load_synth(model, ref=None, ref_text=None, speaker=None, language=None, device="auto",
               xvec_only=False, temperature=None):
    """Load a Qwen3-TTS model and return (synth(text) -> (wavs, sr), tts)."""
    from qwen_tts import Qwen3TTSModel

    device = pick_device(device)
    dtype = pick_dtype(device)
    print(f"device={device} dtype={dtype}")
    t0 = time.time()
    tts = Qwen3TTSModel.from_pretrained(model, device_map=device, dtype=dtype, attn_implementation="sdpa")
    print(f"model loaded in {time.time() - t0:.1f}s ({tts.model.tts_model_type})")
    gen_kw = {} if temperature is None else {"temperature": temperature}
    custom = tts.model.tts_model_type == "custom_voice"
    language = language or ("Auto" if custom else "English")
    if custom:
        if not speaker:
            raise SystemExit("--speaker is required for a fine-tuned custom_voice checkpoint")
        spk = speaker.lower()
        return (lambda t: tts.generate_custom_voice(text=t, speaker=spk, language=language, **gen_kw)), tts
    ref = ref or str(resolve().dataset / "ref.wav")
    if not xvec_only:
        ref_text = ref_text or Path(ref).with_suffix(".txt").read_text(encoding="utf-8").strip()
    else:
        ref_text = None
    prompt = tts.create_voice_clone_prompt(ref_audio=ref, ref_text=ref_text, x_vector_only_mode=xvec_only)
    return (lambda t: tts.generate_voice_clone(text=t, language=language, voice_clone_prompt=prompt, **gen_kw)), tts


def render_preset(args, prof, options):
    """Use the same generation and verification path as narration, keeping clone output names."""
    from mevo.narrate import run_plan

    text = args.text_file.read_text(encoding="utf-8") if args.text_file else args.text
    if not text.strip():
        raise SystemExit("empty text")
    # No ref in the preset or --ref-id: keep raw cloning's reference, the profile's dataset ref.wav (ref None).
    plan = {"model": "base-1.7B", "ref": None, "level": "peak", "seed": 1,
            **options, "profile": prof.id, "mode": "full", "name": "take", "device": args.device,
            "lines": [{"id": "text", "text": text}], "gap": args.gap, "variants": args.variants,
            "lufs": -16.0}
    for key, value in (("ref", args.ref_id), ("seed", args.seed), ("temperature", args.temperature)):
        if value is not None:
            plan[key] = value
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        result = run_plan(plan, Path(tmp))
        for take in result["takes"]:
            dest = args.out
            if args.variants > 1:
                dest = dest.with_name(f"{dest.stem}_v{take['variant']}{dest.suffix}")
            source = Path(tmp) / take["file"]
            if dest.suffix.lower() == ".wav":
                shutil.copyfile(source, dest)
            else:
                sf.write(dest, *sf.read(source))
            print(f"wrote {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--preset", help="profile preset, sampling preset, or none")
    add_profile_argument(ap)
    ap.add_argument("--ref", default=None, help="reference clip (any sr; default: the profile's dataset ref.wav)")
    ap.add_argument("--ref-text", default=None, help="transcript of --ref (default: <ref>.txt next to it)")
    ap.add_argument("--ref-id", default=None,
                    help="use a recorded take as the reference (e.g. ref_tutorial from prompts/refs.tsv); "
                         "trimmed and level-matched like training data")
    ap.add_argument("--variants", type=int, default=1,
                    help="render N takes with different seeds (<out>_v1.wav ...) to pick the best by ear")
    ap.add_argument("--xvec-only", action="store_true", help="speaker embedding only (no transcript needed, weaker)")
    ap.add_argument("--speaker", default=None, help="speaker name, for fine-tuned custom_voice checkpoints")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--text-file", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <profile out>/clone.wav")
    ap.add_argument("--language", default=None,
                    help="default: English for zero-shot; Auto for fine-tuned checkpoints (matches training)")
    ap.add_argument("--device", default="auto", help="auto | xpu:0 | cuda:0 | cpu")
    ap.add_argument("--gap", type=float, default=0.35, help="seconds of silence between text-file segments")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    args = ap.parse_args()

    from mevo import presets

    prof = profile_from_args(args.profile)
    args.out = args.out or prof.out / "clone.wav"
    raw = args.model or args.ref or args.ref_text or args.speaker or args.xvec_only or args.language
    if raw and args.preset not in (None, "none"):
        ap.error("use --ref-id with presets. Explicit model, reference file and language use raw cloning")
    if not raw:
        options = presets.settings(prof.id, args.preset)
        if options:
            return render_preset(args, prof, options)

    import torch

    args.model = args.model or str(ROOT / "models/Qwen3-TTS-12Hz-1.7B-Base")
    if args.ref_id:
        args.ref, args.ref_text = ref_from_take(args.ref_id, prof)
    args.ref = args.ref or str(prof.dataset / "ref.wav")
    synth, _ = load_synth(args.model, args.ref, args.ref_text, args.speaker, args.language,
                          args.device, args.xvec_only, args.temperature)

    if args.text_file:
        raw = args.text_file.read_text(encoding="utf-8")
        parts = [p.strip() for p in raw.replace("\r", "").split("\n") if p.strip()]
    else:
        parts = [args.text]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    base_seed = args.seed if args.seed is not None else 1
    for v in range(1, args.variants + 1):
        if args.seed is not None or args.variants > 1:
            torch.manual_seed(base_seed + v - 1)
        pieces, sr = [], None
        for i, t in enumerate(parts, 1):
            t1 = time.time()
            wavs, sr = synth(t)
            w = np.asarray(wavs[0], dtype=np.float32)
            took = time.time() - t1
            print(f"[{i}/{len(parts)}] {len(w) / sr:.1f}s audio in {took:.1f}s (RTF {took / max(len(w) / sr, 1e-3):.2f})")
            pieces.append(w)
            if i < len(parts):
                pieces.append(np.zeros(int(args.gap * sr), dtype=np.float32))
        out = args.out if args.variants == 1 else args.out.with_name(f"{args.out.stem}_v{v}{args.out.suffix}")
        sf.write(out, np.concatenate(pieces), sr)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
