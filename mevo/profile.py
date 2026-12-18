"""Voice profiles: whose recordings, references, datasets and checkpoints a command works on.

Every speaker is a profile. Pick one with --profile <id> on any command, or set MEVO_PROFILE=<id>.
Without a config there is one profile, "me", whose files live in data/ and out/:
  data/recordings  data/episodes  data/refs  data/sources  data/dataset   out/refs  out/episodes  out/ft
Profiles added later get their own trees:
  data/profiles/<id>/{recordings,episodes,refs,sources,dataset}           out/profiles/<id>/{refs,episodes,ft}

  uv run python -m mevo.profile                       # list profiles and what each has recorded
  uv run python -m mevo.profile add alex --name Alex  # new profile (then: mevo.record --profile alex --check)

Profiles are kept in local/mevo.json (see mevo.config), which also names the default. Prompt files and the
lexicon are shared; spoken overrides (takes read differently from the script) are per profile.
"""
import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

from mevo import config
from mevo.config import ROOT

ID = re.compile(r"^[a-z][a-z0-9]{0,23}$")
BUILTIN_ID = "me"
BUILTIN = {BUILTIN_ID: {"name": "Me", "data": "data", "out": "out", "overrides": "prompts/spoken_overrides.tsv",
                        "speaker": "me", "results_prefix": "rec-"}}


@dataclass(frozen=True)
class Profile:
    id: str
    name: str
    data: Path
    out: Path
    overrides: Path
    speaker: str            # speaker name baked into fine-tuned checkpoints
    results_prefix: str     # remote result ids for recorded takes: <prefix><key>

    @property
    def recordings(self) -> Path:
        return self.data / "recordings"

    @property
    def episodes(self) -> Path:
        return self.data / "episodes"

    @property
    def refs(self) -> Path:
        return self.data / "refs"

    @property
    def sources(self) -> Path:
        return self.data / "sources"

    @property
    def dataset(self) -> Path:
        return self.data / "dataset"

    @property
    def ref_cache(self) -> Path:
        return self.out / "refs"

    @property
    def episodes_out(self) -> Path:
        return self.out / "episodes"

    @property
    def ft(self) -> Path:
        return self.out / "ft"


def registry() -> dict:
    return config.get("profiles") or dict(BUILTIN)


def default_profile() -> str:
    """The configured default; deliberately not $MEVO_PROFILE (requests from elsewhere must not depend on it)."""
    return config.get("default_profile") or BUILTIN_ID


def resolve(pid: str | None = None) -> Profile:
    """The profile named pid, else $MEVO_PROFILE, else the default. Unknown names are an error, never a new tree."""
    pid = pid or os.environ.get("MEVO_PROFILE") or default_profile()
    reg = registry()
    if not isinstance(pid, str) or not ID.match(pid) or pid not in reg:
        raise ValueError(f"unknown profile {pid!r}; profiles: {', '.join(sorted(reg))} "
                         f"(add one with: mevo.profile add <id> --name <Name>)")
    e = reg[pid]
    return Profile(id=pid, name=e["name"], data=ROOT / e["data"], out=ROOT / e["out"],
                   overrides=ROOT / e["overrides"], speaker=e["speaker"], results_prefix=e["results_prefix"])


def from_args(pid: str | None) -> Profile:
    try:
        return resolve(pid)
    except ValueError as e:
        raise SystemExit(str(e))


def add_argument(ap: argparse.ArgumentParser):
    ap.add_argument("--profile", default=None,
                    help="whose voice: a profile id (default: $MEVO_PROFILE, else the configured default)")


def add(pid: str, name: str) -> Profile:
    if not ID.match(pid):
        raise SystemExit("profile id: lowercase letters and digits, starting with a letter (e.g. alex)")
    cfg = config.load()
    reg = cfg.get("profiles") or dict(BUILTIN)
    if pid in reg:
        raise SystemExit(f"profile {pid!r} already exists")
    prompts = config.prompts_dir().relative_to(ROOT)
    reg[pid] = {"name": name, "data": f"data/profiles/{pid}", "out": f"out/profiles/{pid}",
                "overrides": f"{prompts}/spoken_overrides.{pid}.tsv", "speaker": pid, "results_prefix": f"rec-{pid}-"}
    cfg["profiles"] = reg
    cfg.setdefault("default_profile", default_profile())
    config.save(cfg)
    p = resolve(pid)
    for d in (p.recordings, p.refs, p.out):
        d.mkdir(parents=True, exist_ok=True)
    return p


def summary(p: Profile) -> str:
    from mevo.clone import available_refs
    from mevo.record import load_takes

    takes = load_takes(p.recordings / "takes.jsonl")
    ok = [t for t in takes.values() if t.get("status") == "ok"]
    mins = sum(t.get("speech_s", 0) for t in ok) / 60
    refs = sorted(available_refs(p))
    mark = "*" if p.id == default_profile() else " "
    return (f"{mark}{p.id:10s} {p.name:10s} {len(ok):5d} takes, {mins:5.1f} min speech   refs: {', '.join(refs) or '-'}\n"
            f" {'':10s} data {p.data.relative_to(ROOT)}   out {p.out.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    a = sub.add_parser("add", help="register a new profile")
    a.add_argument("id")
    a.add_argument("--name", required=True, help="display name, e.g. Alex")
    args = ap.parse_args()
    if args.cmd == "add":
        p = add(args.id, args.name)
        print(f"added {p.id}: recordings go to {p.recordings.relative_to(ROOT)}")
        print(f"next: uv run python -m mevo.record --profile {p.id} --check")
        return
    for pid in sorted(registry()):
        print(summary(resolve(pid)))


if __name__ == "__main__":
    main()
