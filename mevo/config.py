"""Local settings. Everything specific to one setup lives in local/mevo.json (gitignored), not in the code.

Without the file, every setting has a default and there is one profile, "me", on data/ and out/.

  {
    "default_profile": "me",
    "profiles": {"me": {...}, "alex": {...}},        # managed by mevo.profile (see there)
    "lexicon": "prompts/lexicon.tsv",                 # spoken respellings for narration and training text
    "prompts_dir": "prompts",                         # where generated prompt files go (episodes, ingest)
    "remote": {"host": "my-nas", "root": "mevo-out"}, # ssh host and directory for mevo.worker / episodes send
    "episodes": {
      "repo": "projects/videos",                     # where narration.json files live on the remote, under ~
      "lines_if_path_contains": "tutorials",          # such episodes default to one file per line
      "take_name": "{profile}-rec-{key}.wav",         # name of a joined take
      "asr_normalise": [["acme.io", "acme dot io"]]   # rewrites before comparing Whisper with the script
    }
  }

Paths are relative to the repo root. MEVO_CONFIG=<file> uses another file.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def path() -> Path:
    return Path(os.environ.get("MEVO_CONFIG") or ROOT / "local/mevo.json")


def load() -> dict:
    p = path()
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save(cfg: dict):
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def get(*keys, default=None):
    cur = load()
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def lexicon() -> Path:
    return ROOT / get("lexicon", default="prompts/lexicon.tsv")


def prompts_dir() -> Path:
    return ROOT / get("prompts_dir", default="prompts")
