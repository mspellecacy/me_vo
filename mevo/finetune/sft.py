# coding=utf-8
# Adapted from QwenLM/Qwen3-TTS finetuning/sft_12hz.py
# Copyright 2026 The Alibaba Qwen team. SPDX-License-Identifier: Apache-2.0
#
# Changes vs upstream:
#  * train/generate alignment fixes from QwenLM/Qwen3-TTS #371 / #278 / #406 (verified there to match
#    generate() to <=1e-6): text_projection applied to text embeddings; talker loss computed without the
#    extra ForCausalLMLoss shift; sub-talker fed the previous position's hidden state (codec_mask[:, 1:]);
#    sub-talker loss against codebooks 1..15 without the internal shift.
#  * device-agnostic (Intel XPU / CUDA / CPU), sdpa attention instead of flash-attn; plain single-device
#    PyTorch loop (upstream's Accelerator was bypassed anyway by direct submodule calls, and it probes XPU).
#  * real mixed precision: fp32 master weights + bf16 autocast (or pure bf16 to save memory).
#  * speaker_encoder frozen + no_grad; text embedding (311M params) frozen by default.
#  * optimizer choice, grad-accum flag, --max-steps smoke test, memory/throughput logging.
#  * speaker name lowercased (generate() looks it up lowercased). Checkpoints use the 5-slot "Auto"
#    language header, so synthesize fine-tuned checkpoints with language="Auto".
"""Single-speaker SFT of Qwen3-TTS-12Hz Base -> custom_voice checkpoint.

  uv run python -m mevo.finetune.sft --speaker me                       # full run (0.6B, validated config)
  uv run python -m mevo.finetune.sft --profile alex                     # another speaker: their dataset, out dir, name
  uv run python -m mevo.finetune.sft --max-steps 2 --out out/smoke      # smoke test
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import AutoConfig

from mevo.finetune import lora
from mevo.finetune.dataset import TTSDataset
from mevo.gpu import pick_device
from mevo.profile import ROOT
from mevo.profile import add_argument as add_profile_argument
from mevo.profile import from_args as profile_from_args
SPK_SLOT = 3000


def build_optimizer(name, params, lr):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    if name == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(params, lr=lr, scale_parameter=False, relative_step=False, warmup_init=False,
                         weight_decay=0.01)
    raise ValueError(name)


def peak_mem(device: str) -> str:
    if device.startswith("xpu"):
        return f"{torch.xpu.max_memory_allocated() / 2**30:.1f} GiB"
    if device.startswith("cuda"):
        return f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
    return "n/a"


def save_checkpoint(model, init_path, out_dir, speaker, spk_emb):
    shutil.copytree(init_path, out_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".cache"))
    with open(os.path.join(init_path, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["tts_model_type"] = "custom_voice"
    tc = cfg.get("talker_config", {})
    tc["spk_id"] = {speaker: SPK_SLOT}
    tc["spk_is_dialect"] = {speaker: False}
    cfg["talker_config"] = tc
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    state = lora.checkpoint_state(model)
    w = state["talker.model.codec_embedding.weight"]
    w[SPK_SLOT] = spk_emb[0].detach().to("cpu").to(w.dtype)
    save_file(state, os.path.join(out_dir, "model.safetensors"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=str(ROOT / "models/Qwen3-TTS-12Hz-0.6B-Base"), help="local Base model dir")
    add_profile_argument(ap)
    ap.add_argument("--train", type=Path, default=None, help="default: <profile dataset>/train_codes.jsonl")
    ap.add_argument("--out", type=Path, default=None, help="default: the profile's out/ft")
    ap.add_argument("--speaker", default=None, help="speaker name in the checkpoint (default: the profile's)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adafactor")
    ap.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto",
                    help="fp32 = fp32 master weights + bf16 autocast; bf16 = pure bf16 (less memory, "
                         "small updates can round away). auto: fp32 for 0.6B, bf16 for 1.7B")
    ap.add_argument("--train-text-emb", action="store_true", help="also train the 311M-param text embedding")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--save-every", type=int, default=1, help="save a checkpoint every N epochs (and the last)")
    ap.add_argument("--check-masks", action="store_true",
                    help="assert device-side boolean-mask counts match the CPU ones (XPU runtime sanity check)")
    ap.add_argument("--report-updates", action="store_true",
                    help="after training, report the fraction of trainable weights that actually changed")
    ap.add_argument("--lora-rank", type=int, default=0, help="experimental attention adapters (0 disables)")
    args = ap.parse_args()
    if args.lora_rank < 0 or (args.lora_rank and args.train_text_emb):
        ap.error("LoRA requires a positive rank and frozen text embeddings")

    prof = profile_from_args(args.profile)
    args.train = args.train or prof.dataset / "train_codes.jsonl"
    args.out = args.out or prof.ft
    args.speaker = args.speaker or prof.speaker
    if not Path(args.init, "config.json").exists():
        raise SystemExit(f"--init must be a local model dir (got {args.init})")
    args.speaker = args.speaker.lower()
    device = pick_device(args.device)
    on_cpu = device == "cpu"
    raw_cfg = json.loads(Path(args.init, "config.json").read_text(encoding="utf-8"))
    precision = args.precision
    if precision == "auto":
        precision = "fp32" if raw_cfg["talker_config"]["hidden_size"] <= 1024 else "bf16"
    if on_cpu:
        precision = "fp32"
    autocast_on = precision == "fp32" and not on_cpu
    dev_type = device.split(":")[0]
    print(f"device={device} precision={precision} optimizer={args.optimizer} "
                      f"bs={args.batch_size}x{args.grad_accum}")

    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    qwen3tts = Qwen3TTSModel.from_pretrained(
        args.init, dtype=torch.float32 if precision == "fp32" else torch.bfloat16, attn_implementation="sdpa")
    config = AutoConfig.from_pretrained(args.init)  # qwen3_tts type is registered by from_pretrained above
    qwen3tts.model.speaker_encoder.requires_grad_(False)
    qwen3tts.model.speaker_encoder.eval()
    if not args.train_text_emb:
        qwen3tts.model.talker.model.text_embedding.requires_grad_(False)
    if args.lora_rank:
        print(f"LoRA projections: {lora.install(qwen3tts.model, args.lora_rank)}")
    n_train = sum(p.numel() for p in qwen3tts.model.parameters() if p.requires_grad)
    print(f"trainable params: {n_train / 1e6:.0f}M")

    rows = [json.loads(line) for line in args.train.read_text(encoding="utf-8").splitlines() if line.strip()]
    dataset = TTSDataset(rows, qwen3tts.processor, config)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset.collate_fn)
    params = [p for p in qwen3tts.model.parameters() if p.requires_grad]
    optimizer = build_optimizer(args.optimizer, params, args.lr)
    model = qwen3tts.model.to(device)
    model.train()
    snapshot = None
    if args.report_updates:
        snapshot = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}
    model.speaker_encoder.eval()

    spk_emb = None
    opt_steps = 0
    t_last = time.time()
    done = False
    for epoch in range(args.epochs):
        n_batches = len(loader)
        for step, batch in enumerate(loader):
            # Frame positions from the CPU-side mask (avoids device nonzero(); see mevo/__init__.py).
            fb, ft = batch["codec_mask"].nonzero(as_tuple=True)
            fb, ft = fb.to(device), ft.to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            input_ids = batch["input_ids"]
            codec_ids = batch["codec_ids"]
            codec_mask = batch["codec_mask"]
            codec_0_labels = batch["codec_0_labels"]

            with torch.no_grad():
                speaker_embedding = model.speaker_encoder(batch["ref_mels"].to(model.dtype)).detach()
            if spk_emb is None:
                spk_emb = speaker_embedding

            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=autocast_on):
                emb = model.talker.text_projection(
                    model.talker.model.text_embedding(input_ids[:, :, 0])) * batch["text_embedding_mask"]
                cemb = model.talker.model.codec_embedding(input_ids[:, :, 1]) * batch["codec_embedding_mask"]
                cemb[:, 6, :] = speaker_embedding.to(cemb.dtype)
                emb = emb + cemb
                for i in range(1, 16):
                    ci = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                    emb = emb + ci * codec_mask.unsqueeze(-1)

                # logit at p predicts frame p+1: labels already shifted by [:, 1:], so no internal shift.
                out = model.talker(inputs_embeds=emb[:, :-1, :], attention_mask=batch["attention_mask"][:, :-1],
                                   output_hidden_states=True)
                talker_loss = F.cross_entropy(out.logits.flatten(0, 1).float(),
                                              codec_0_labels[:, 1:].flatten(), ignore_index=-100)
                hidden = out.hidden_states[0][-1]
                if args.check_masks:
                    n_dev = (int(codec_ids[codec_mask].shape[0]), int(hidden[codec_mask[:, 1:]].shape[0]))
                    if n_dev != (fb.numel(), fb.numel()):
                        raise RuntimeError(f"XPU mask count mismatch: device {n_dev} vs cpu {fb.numel()}")
                frame_codes = codec_ids[fb, ft]
                # sub-talker sees the hidden that predicted the frame's codebook 0 (position p-1).
                sub_logits, _ = model.talker.forward_sub_talker_finetune(frame_codes, hidden[fb, ft - 1])
                sub_loss = F.cross_entropy(sub_logits.flatten(0, 1).float(), frame_codes[:, 1:].flatten())
                loss = talker_loss + 0.3 * sub_loss

            (loss / args.grad_accum).backward()
            if (step + 1) % args.grad_accum == 0 or step + 1 == n_batches:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1
                if opt_steps % 10 == 0 or args.max_steps:
                    dt = time.time() - t_last
                    t_last = time.time()
                    print(f"epoch {epoch} step {opt_steps} loss {loss.item():.4f} "
                          f"(talker {talker_loss.item():.3f}, sub {sub_loss.item():.3f}) "
                          f"| {dt:.1f}s | peak mem {peak_mem(device)}", flush=True)
                if args.max_steps and opt_steps >= args.max_steps:
                    done = True
                    break
        last = done or epoch == args.epochs - 1
        if not args.no_save and ((epoch + 1) % args.save_every == 0 or last):
            ckpt = args.out / f"checkpoint-epoch-{epoch}"
            save_checkpoint(model, args.init, str(ckpt), args.speaker, spk_emb)
            print(f"saved {ckpt}", flush=True)
        if done:
            break

    if snapshot is not None:
        changed = total = 0
        for n, p in model.named_parameters():
            if n in snapshot:
                diff = p.detach().to("cpu") != snapshot[n]
                changed += int(diff.sum())
                total += diff.numel()
        print(f"weights changed: {changed / max(total, 1):.1%} of {total / 1e6:.0f}M trainable", flush=True)

if __name__ == "__main__":
    main()
