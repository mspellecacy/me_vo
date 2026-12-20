# me_vo: your own voice as a TTS voice

A local pipeline for turning your voice into a text-to-speech voice for narration (tutorials, short videos,
voice-over):

**record yourself → zero-shot clone → optionally fine-tune [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) →
render scripts in your voice.**

Everything runs on your own machine.

- A terminal recorder with per-take QC (clipping, level, noise, cut-offs), resumable, with an optional reading
  note per prompt.
- Zero-shot cloning from short style reference clips (calm tutorial, punchy short-video, casual).
- Fine-tuning of the 0.6B model into a single-speaker checkpoint. It uses a patched copy of the upstream SFT
  script (see [Fine-tune](#3-fine-tune)).
- Narration rendering with control over how lines share a generation pass, per-line references and seeds,
  swapping in a punchier read for one line, and seeds you pick by ear.
- Several speakers ("profiles"), each with their own recordings, references and checkpoints.
- An optional render worker, so a machine without a GPU can queue voice-over jobs over ssh.

Only clone your own voice, or the voice of someone who has agreed to it.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. `ffmpeg` is needed for `mevo.ingest` and `mevo.polish`.

```sh
uv sync
uv run hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir models/Qwen3-TTS-12Hz-1.7B-Base
uv run hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/Qwen3-TTS-12Hz-0.6B-Base
uv run hf download Qwen/Qwen3-TTS-Tokenizer-12Hz --local-dir models/Qwen3-TTS-Tokenizer-12Hz   # for fine-tuning
```

**Hardware.** `pyproject.toml` installs PyTorch's Intel XPU wheels (Intel Arc GPUs).
- **NVIDIA:** point `torch` and `torchaudio` at a CUDA index (e.g. `https://download.pytorch.org/whl/cu128`)
  and drop `triton-xpu`.
- **Device choice:** `mevo/gpu.py` picks XPU, then CUDA, then CPU. CPU works for everything except practical
  fine-tuning; it's several times slower than real time.

**Intel Arc notes.**
- `mevo/__init__.py` sets two environment defaults (set them yourself to override):
  - `SYCL_UR_USE_LEVEL_ZERO_V2=1`: works around a Level Zero race that makes the first boolean-mask index on a
    fresh XPU tensor return a wrong size.
  - `CXX=g++`: Triton's JIT helper fails with some clang/libstdc++ combinations.
- If the Intel compute runtime is broken, `scripts/cpu-only <command>` hides it so torch runs on the CPU.
- `uv run python scripts/xpu_check.py` checks the GPU.

The "SoX could not be found" and "flash-attn is not installed" warnings are harmless.

## 1. Record

```sh
uv run python -m mevo.record --check                          # level meter: set the gain so peaks land at -12..-6 dBFS
uv run python -m mevo.record --prompts prompts/refs.tsv       # 3 style references: enough for a first clone
uv run python -m mevo.record                                  # prompts/script.tsv, resumable; q to quit
```

- **`ref_0001`:** the first prompt of `script.tsv` is the main reference clip, about 20 s of natural delivery.
  Make it your best take. It's the fixed speaker reference for fine-tuning.
- **Consistency:** use the same room, mic position and distance, and delivery every session. Wait a beat after
  Enter, and pause before pressing Enter to stop.
- **Redoing a take:** `--redo <id>` re-records it and keeps the previous take next to it.
- **Prompt files:** `id<TAB>text[<TAB>note]`. The optional note is shown under the prompt ("warmer", "a touch
  slower") and is never part of the training text.

Recommended order for narration work:
1. **`prompts/refs.tsv`:** style reference clips (tutorial, short-video, casual).
2. **`prompts/tutorial.tsv`:** multi-sentence passages: walkthroughs, concepts, short-video hooks, intros and
   outros, numbers, tone shifts. Rewrite them in your own subject matter; training text should sound like your output.
3. **Your own lines:** a TSV of your domain's phrasing, product names and acronyms.
4. **`prompts/script.tsv`:** more lines for phonetic coverage (CMU ARCTIC plus VO-style lines). Its short
   read-aloud sentences teach a choppy cadence if they dominate the data.

About 20-30 minutes of speech is a good first fine-tuning set. Zero-shot cloning works from the reference clips
alone.

## 2. Zero-shot clone

```sh
uv run python -m mevo.clone --ref-id ref_casual --text "Welcome back. Let's pick up where we left off."
uv run python -m mevo.clone --ref-id ref_tutorial --text-file script.txt --variants 3   # 3 seeds; pick by ear
```

The voice's delivery comes from the reference clip; there's no style prompt. The default model is 1.7B
(`--model models/Qwen3-TTS-12Hz-0.6B-Base` is faster). Generation is deterministic per seed, but a seed only
reproduces with the same text in the same piece.

## 3. Fine-tune

```sh
uv run python -m mevo.prepare                       # trim, level-match, 24 kHz -> data/dataset/
uv run python -m mevo.finetune.prepare_codes        # add audio codes
uv run python -m mevo.finetune.sft --max-steps 2 --no-save          # smoke test
uv run python -m mevo.finetune.sft --epochs 6 --save-every 1        # 0.6B, one checkpoint per epoch
uv run python -m mevo.clone --model out/ft/checkpoint-epoch-3 --speaker me --text "..."
```

- **Patched SFT script:** `mevo/finetune/sft.py` is a patched copy of upstream `finetuning/sft_12hz.py`. Upstream
  has train-vs-generate misalignments: labels shifted twice, the sub-talker fed the wrong hidden state, and
  `text_projection` skipped. This copy aligns training with `generate()`. As a sanity check, step-1 loss on the
  stock model is about `talker ≈ 1, sub ≈ 4.5`.
- **Model size:** start with 0.6B (fp32 master weights, bf16 autocast, Adafactor), where every weight updates.
  Pure-bf16 training of 1.7B fits in 16 GB, but most updates round away at lr 2e-5. Use LoRA or fp32 on a bigger
  GPU for 1.7B.
- **Training text:** it goes through the same lexicon as narration. Takes you read differently from the script go
  in the profile's spoken-overrides file (`id<TAB>what you actually said`).
- **Picking a checkpoint:** listen to every epoch on lines you care about, at several seeds. Fine-tuned
  checkpoints can stop early on long passes; judge completeness, not just timbre. Speaker similarity and WER
  are only sanity checks: they can't rank cadence.

## Narration

`mevo.narrate` renders a `narration.json`: a list of `{"id", "text", ["cut": true]}` with optional per-line
options.

```sh
# short video: the opening question alone, the body in one pass, the punchline swapped for a punchier read
uv run python -m mevo.narrate narration.json --out out/ep01 --mode stitched --ref-id ref_casual \
    --solo intro --replace punchline --ref-for punchline=ref_shorts --seed-for punchline=2 --variants 3
# tutorial: one file per line
uv run python -m mevo.narrate narration.json --out out/tutorial01 --mode lines --ref-id ref_tutorial
```

- **`stitched`:** lines share one generation pass, which keeps the flow. A question rendered inside a shared
  pass tends to run into the next line, so render it `--solo` and it ends as a question.
- **`replace`:** keeps the line in the pass, then swaps the phrase for a separate take, cut at real silences.
  This gives a punchy line its own reference. If there's no real pause to cut at, a new pass starts at that
  boundary instead.
- **Lexicon:** text is respelled first with `prompts/lexicon.tsv` (`SQL` → `sequel`). Add your product names and
  acronyms there.
- **Output:** 24 kHz mono 16-bit, peak at -1.5 dBFS, no limiter. Cloned speech is peaky, so a later loudness pass
  will limit hard; `mevo.polish` is an optional gentler chain (compare by ear before adopting it).
- **Fixing one phrase:** `mevo.splice` swaps a phrase in a finished take for a separately generated clip.

## Profile presets

Add the following keys **inside an existing profile** in the ignored `local/mevo.json`.
Use a reference ID that belongs to that profile. Omit `default_preset` to select the
preset only when requested.

```json
{
  "default_preset": "guide",
  "presets": {
    "guide": {
      "model": "base-0.6B",
      "ref": "ref_guide",
      "mode": "full",
      "max_words": 50,
      "max_new_tokens": 450,
      "verify": true
    }
  }
}
```

```sh
uv run python -m mevo.narrate narration.json --preset guide --out out/guide
uv run python -m mevo.clone --preset guide --text "Welcome to the museum."
uv run python -m mevo.narrate narration.json --preset none --out out/plain
```

Explicit CLI settings and worker request fields override the selected preset. A profile
without a default keeps the original behavior. Reserve `none` to bypass presets and
`tutorial`, `conversational`, and `energetic` for the built-in sampling settings.
In `mevo.clone`, a preset without a `ref` keeps clone's usual reference, the profile's `dataset/ref.wav`.
Use `--no-verify` to disable verification on a single narration job. Other supported
local fields are `seed`, `level`, `temperature`, `adaptive`, `attempts` and `max_wer`.
The token cap applies to each generation. For line-level reference changes, use
`--mode stitched`. Single-pass peak output skips intermediate level matching. Passes split by
`--max-words` or by a failed check are level-matched before they are joined.

Preset cloning produces one file per variant, treating a text file as one passage
before any length limits or retries. Raw clone options such as a model path, reference
file, speaker or language bypass the profile default. Narration with a custom checkpoint
or speaker also bypasses the implicit default. Saved plans without a preset replay
their recorded options independently of the current profile default.

Worker requests may include a preset name, for example
`{"id":"tour","preset":"guide","lines":[{"id":"intro","text":"Welcome to the museum."}]}`.
The worker resolves the name locally within the selected profile and validates the
result against its supported models and available references. Requests cannot supply
preset definitions or paths. Resolved render options and transcripts can appear in
worker results and logs. Keep recordings, private configuration, checkpoints and
reports in ignored storage. Only share reports with intended recipients.

## Quality tools

All generation changes are opt-in. Start with a short held-out script and keep the original
render for comparison. The commands below use the local CLI.

```sh
mkdir -p out
uv run python -m mevo.audit data/dataset > out/audit.json
uv run python -m mevo.narrate narration.json --mode stitched --out out/test \
    --verify --max-words 30 --adaptive --preset tutorial
uv run python -m mevo.evaluate out/test/manifest.json --out out/review.html
```

- The audit reads prepared mono WAVs listed in train_raw.jsonl. It reports duplicate samples,
  recording warnings, duration distribution and median speaking rate. Add `--verify` to compare
  transcripts too (`--lexicon` if the dataset was prepared with a non-default one). Review
  warnings before excluding clips, since trimming and leveling change the recorder's measurements. For longer narration, record more 10–20 second passages with
  natural transitions. Keep some real reads out of training for comparison.
- `--max-words` limits each generation after pronunciation substitutions. Start around the
  median words per minute divided by six for ten-second passes. Splits prefer sentences,
  then clauses, then spaces. `--adaptive` chooses pauses by punctuation in seconds
  (question 0.40, statement 0.28, exclamation 0.32, comma 0.14, other 0.20), overriding the fixed gap.
- `--verify` uses the same English Whisper model as splicing. First use may download weights.
  Each generated passage must match the last two normalized words and meet `--max-wer`
  (default 0.15). A compact spelling of a spoken domain is allowed at the end. Script and
  transcript both go through the lexicon and the `episodes.asr_normalise` rewrites first, so
  Whisper writing "SQL" for a spoken "sequel" still matches. Numbers and terms missing from the
  lexicon can still cause false rejections. Retries advance by the variant count.
  After `--attempts` (default 3), longer passages split again. Failed passages of eight
  words or fewer stop the render. Check the log for failures and the manifest's checks
  for candidate seeds. Evaluate final WAVs separately to check splices.
- Experimental presets are tutorial, conversational and energetic. Explicit temperature
  wins over a preset. Custom checkpoints use their saved speaker regardless of reference ID.
  Quality flags also work as plan fields using underscores. Configure verification and
  length limits on the worker through local profile presets.

Compare checkpoints on the same plan or existing manifest. The benchmark disables verification
and clears temperature overrides to measure raw preset performance. Use a fresh output directory.

```sh
uv run python -m mevo.benchmark out/custom/manifest.json --models out/ft/checkpoint-epoch-{1,2} \
    --presets default tutorial --variants 3 --out out/comparison
uv run python -m mevo.evaluate out/comparison/*/manifest.json --reference data/dataset/ref.wav \
    --out out/comparison/voices.html
```

Use a plan with a speaker for custom checkpoints. Reports link local audio and save JSON alongside
the HTML. They include transcription error, completion checks, speech rate, pauses of at least
250 ms, rough pitch percentiles (10/50/90) and duration variability across repeats of identical text.
Optional speaker cosine similarity uses a local 0.6B Base model on CPU and a mono reference.
Listen for cadence and emphasis even when scores are good. Reports contain transcripts and local paths.

For experimental LoRA, pass `--lora-rank 16` to `mevo.finetune.sft` with a separate
`--out out/ft-lora` and the desired Base model via `--init`. Only talker attention projections
get trainable FP32 adapters (scale 2, dropout 0.05). Checkpoints merge updates into ordinary
custom voice weights, saved in fp32. GPU rendering loads them in bf16, which rounds small updates
away: each save prints how much of the update a bf16 load keeps, with a warning when most of it is
lost. Compare against `--device cpu`, which renders in fp32. Checkpoints still need full disk space.
Test with `--max-steps 1 --no-save` before a long run. No adapter-only resume is provided.

Run tests with `uv run python -m unittest discover -s tests`.

## Profiles: more than one voice

Each speaker is a profile. Without a config there's one profile, `me`, whose files live in `data/` and `out/`.

```sh
uv run python -m mevo.profile add alex --name Alex   # files in data/profiles/alex/ and out/profiles/alex/
uv run python -m mevo.profile                        # who has what recorded
export MEVO_PROFILE=alex                             # or --profile alex on any command
uv run python -m mevo.record --check
```

- **Shared:** prompt files and the lexicon.
- **Per profile:** takes, references, datasets, checkpoints and spoken overrides.
- **No borrowing:** a profile never falls back to another's references.
- **Startup check:** the recorder prints whose voice it's recording when it starts.

## Local settings (`local/mevo.json`)

Anything specific to your setup goes in `local/`, which git ignores: profiles, the ssh host of a remote machine,
your own lexicon and prompt files. See `mevo/config.py` for every key.

```json
{
  "default_profile": "me",
  "lexicon": "local/prompts/lexicon.tsv",
  "prompts_dir": "local/prompts",
  "remote": {"host": "my-nas", "root": "mevo-out"},
  "episodes": {"repo": "projects/videos", "take_name": "{profile}-rec-{key}.wav"}
}
```

## Render worker (for a machine without a GPU)

`mevo.worker` polls `<host>:~/<root>/requests/` over ssh. It renders each JSON request with `mevo.narrate` and
uploads the takes to `~/<root>/results/<id>/`; each result directory appears complete or not at all. Nothing
connects to the GPU machine. The request format is in the module docstring.

```sh
uv run python -m mevo.worker            # keep running; Ctrl-C to stop
uv run python -m mevo.worker --once     # handle the queue once
```

A render may take `--render-timeout` seconds (default 3600; plans that verify get `attempts` times that). One that
runs over is stopped and its request goes to `requests/failed/` with the end of its log.

## Reading real voice-over line by line (`mevo.episodes`)

For your own recorded reads instead of the clone, `mevo.episodes` turns narration scripts into short prompts,
one line (or sentence group) each, which are far easier to read well than long takes. It then joins your takes
back up: one continuous take per short video, or one file per line for a tutorial. Each take is Whisper-checked
against the script, and results are uploaded to the remote. `takes` delivers a set of separate takes, such as
several reads of one line.

```sh
uv run python -m mevo.episodes prompts ep01=videos/ep01 tut01=tutorials/ep01:lines
uv run python -m mevo.record --prompts local/prompts/episodes.tsv --episodes   # --episodes: kept out of training
uv run python -m mevo.episodes build ep01 tut01
uv run python -m mevo.episodes send ep01 tut01
```

## Extra sources: your existing videos (`mevo.ingest`)

```sh
uv run python -m mevo.ingest --url "https://www.youtube.com/watch?v=..." --vocab "YourProduct, API"
uv run python -m mevo.prepare --extra data/sources/yt_<id>      # opt in: add accepted clips to training
```

It downloads the audio with yt-dlp, transcribes it with faster-whisper, and cuts it at natural pauses.
- **Rejected clips:** fillers, hesitations, low ASR confidence, mid-phrase cuts and clipping.
- **Re-reading:** it also writes the cleaned sentences as a prompt file to read in the studio. Studio reads beat
  video clips: same mic and room, no codec, and text that matches the audio exactly.
- **Single speaker only:** use it only on audio where you're the only one talking.

## Layout

```
mevo/record.py        terminal recorder with QC            -> data/recordings/
mevo/prepare.py       trim / level-match / 24 kHz            -> data/dataset/
mevo/clone.py         synthesis CLI (zero-shot or fine-tuned)
mevo/narrate.py       narration.json -> takes (stitched / full / lines, replace, variants)
mevo/splice.py        replace one phrase in a take
mevo/finetune/        audio codes + patched single-speaker SFT
mevo/profile.py       speakers;  mevo/config.py  local settings (local/mevo.json)
mevo/worker.py        render worker for a remote queue over ssh
mevo/episodes.py      line-by-line prompts from narration scripts, and delivery of your recorded reads
mevo/ingest.py        training clips + reading script from existing recordings
mevo/polish.py        optional finishing chain (compressors, limiter, -16 LUFS)
prompts/              reading scripts (script.tsv, refs.tsv, tutorial.tsv) and an example lexicon
models/ data/ out/ local/   downloaded weights, recordings, outputs, your settings (all gitignored)
```

## License

Apache License 2.0; see `LICENSE`. `NOTICE` covers the code adapted from Qwen3-TTS (Apache-2.0) and the CMU
ARCTIC prompt sentences in `prompts/script.tsv`. The model weights are downloaded separately and are under
their own license.
