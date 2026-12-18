# Adapted from QwenLM/Qwen3-TTS finetuning/prepare_data.py (Apache-2.0): device auto-pick, local tokenizer.
"""Add 12 Hz audio codes to a training JSONL.

  uv run python -m mevo.finetune.prepare_codes        # <profile dataset>/train_raw.jsonl -> train_codes.jsonl
  uv run python -m mevo.finetune.prepare_codes --profile alex
"""
import argparse
import json
from pathlib import Path

from mevo.gpu import pick_device
from mevo.profile import ROOT
from mevo.profile import add_argument as add_profile_argument
from mevo.profile import from_args as profile_from_args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tokenizer", default=str(ROOT / "models/Qwen3-TTS-Tokenizer-12Hz"))
    add_profile_argument(ap)
    ap.add_argument("--input", type=Path, default=None, help="default: <profile dataset>/train_raw.jsonl")
    ap.add_argument("--output", type=Path, default=None, help="default: <profile dataset>/train_codes.jsonl")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    prof = profile_from_args(args.profile)
    args.input = args.input or prof.dataset / "train_raw.jsonl"
    args.output = args.output or prof.dataset / "train_codes.jsonl"

    from qwen_tts import Qwen3TTSTokenizer

    device = pick_device(args.device)
    print(f"device={device}")
    tok = Qwen3TTSTokenizer.from_pretrained(args.tokenizer, device_map=device)
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    with args.output.open("w", encoding="utf-8") as f:
        for i in range(0, len(rows), args.batch):
            chunk = rows[i: i + args.batch]
            enc = tok.encode([r["audio"] for r in chunk])
            for code, r in zip(enc.audio_codes, chunk):
                r["audio_codes"] = code.cpu().tolist()
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"  {min(i + args.batch, len(rows))}/{len(rows)}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
