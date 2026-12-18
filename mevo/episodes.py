"""Turn narration scripts into short recording prompts, so real voice-over can be read a line at a time.

  uv run python -m mevo.episodes prompts ep01=videos/ep01 tut01=tutorials/ep01:lines
  uv run python -m mevo.record --prompts prompts/episodes.tsv --episodes   # --episodes: kept out of training
  uv run python -m mevo.episodes build ep01 tut01     # join the takes -> out/episodes/<key>/, Whisper check
  uv run python -m mevo.episodes send ep01 tut01      # upload to ~/<root>/results/<prefix><key>/ on the remote
  uv run python -m mevo.episodes takes set01 --prompts my_lines.tsv --send   # one wav per take, not joined

The scripts are narration.json files (a list of {"id", "text", ["cut"], ["follows"]}) in a project on the remote
host (episodes.repo and remote.host in local/mevo.json), read over ssh and never changed.

Every narration line (cut lines skipped) becomes one prompt. A line longer than about 20 words is split into parts
at sentence ends; a single sentence over 24 words is split after a colon or semicolon. episodes.json (next to
episodes.tsv, in the configured prompts_dir) records which prompt belongs to which line, so delivery can join the
takes back up: one continuous take per short video (kind "short"), one file per line for a tutorial ("lines").

build, send and takes take --profile <id> for someone else's reads: their takes, out/ dir, file names
(episodes.take_name, default <profile>-rec-<key>.wav) and result ids (the profile's results_prefix).
"""
import argparse
import datetime
import hashlib
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from mevo.audio import speech_bounds
from mevo import config
from mevo.clone import ROOT
from mevo.profile import Profile, default_profile
from mevo.profile import add_argument as add_profile_argument
from mevo.profile import from_args as profile_from_args
from mevo.record import load_notes, load_prompts, load_takes
from mevo.worker import NAME, Remote

MAX_WORDS = 20
LONG_SENTENCE = 24          # a single sentence longer than this is split after a colon or semicolon
SAFE_PATH = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
GAP_LINE, GAP_FOLLOWS = 0.45, 0.25          # seconds between lines of a Short (a video build may re-space them)
GAP_SENTENCE, GAP_CLAUSE = 0.30, 0.12        # between parts of one line
PAD_PRE, PAD_POST = 0.08, 0.12               # room kept around the speech of each take


def words(s: str) -> int:
    return len(s.split())


def sentences(text: str):
    return [s for s in re.split(r"(?<=[.?!])\s+(?=[A-Z0-9\"'])", text.strip()) if s]


def clauses(sentence: str):
    """Split an over-long sentence after ':' or ';' into pieces of at most MAX_WORDS where possible."""
    out, cur = [], ""
    for p in re.split(r"(?<=[:;])\s+", sentence):
        if cur and words(cur + " " + p) > MAX_WORDS:
            out.append(cur)
            cur = p
        else:
            cur = (cur + " " + p).strip()
    return out + [cur] if cur else out


def parts_of(text: str):
    """[{text, join}]. A line of at most MAX_WORDS stays whole (e.g. "Plan it. Do it. Enjoy it.").
    Longer lines are packed sentence by sentence into parts of at most MAX_WORDS; a sentence that is longer on
    its own (over LONG_SENTENCE words) is split after ':' or ';'. join says how a part attaches to the one before it ("sentence" or
    "clause"), which sets the pause when the takes are joined."""
    if words(text) <= MAX_WORDS:
        return [{"text": text.strip(), "join": "sentence"}]
    out, open_ = [], False
    for s in sentences(text):
        if words(s) > LONG_SENTENCE:
            out += [{"text": c, "join": "clause" if i else "sentence"} for i, c in enumerate(clauses(s))]
            open_ = False
        elif open_ and words(out[-1]["text"] + " " + s) <= MAX_WORDS:
            out[-1]["text"] += " " + s
        else:
            out.append({"text": s, "join": "sentence"})
            open_ = True
    return out


def remote(host: str | None = None) -> Remote:
    host = host or config.get("remote", "host")
    if not host:
        raise SystemExit("no remote host: pass --host or set remote.host in local/mevo.json")
    return Remote(host, config.get("remote", "root", default="mevo-out"))


def repo_dir() -> str:
    repo = config.get("episodes", "repo")
    if not repo or not SAFE_PATH.match(repo) or ".." in repo:
        raise SystemExit("set episodes.repo in local/mevo.json: the project directory on the remote, under ~")
    return repo


def fetch(host: str, repo: str, path: str) -> str:
    if not SAFE_PATH.match(path) or ".." in path:
        raise SystemExit(f"unsafe episode path: {path!r}")
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"cat {shlex.quote(f'{repo}/{path}/narration.json')}"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit(f"could not read {path}/narration.json on {host}: {r.stderr.strip()}")
    return r.stdout


def build(specs, host: str, repo: str):
    eps = {}
    for spec in specs:
        key, _, rest = spec.partition("=")
        path, _, kind = rest.partition(":")
        if not NAME.match(key) or not path:
            raise SystemExit(f"expected KEY=PATH[:short|lines], got {spec!r}")
        lines_hint = config.get("episodes", "lines_if_path_contains")
        kind = kind or ("lines" if lines_hint and lines_hint in path else "short")
        if kind not in ("short", "lines"):
            raise SystemExit(f"{key}: kind must be short or lines")
        raw = fetch(host, repo, path)
        lines = []
        for l in json.loads(raw):
            if l.get("cut"):
                continue
            parts = parts_of(l["text"])
            for k, p in enumerate(parts, 1):
                p["prompt"] = f"{key}_{l['id']}" + (f"_{k}" if len(parts) > 1 else "")
                if not NAME.match(p["prompt"]):
                    raise SystemExit(f"prompt id {p['prompt']!r} is not a safe name")
            lines.append({"id": l["id"], "text": l["text"], "follows": bool(l.get("follows")), "parts": parts})
        eps[key] = {"path": path, "kind": kind, "sha256": hashlib.sha256(raw.encode()).hexdigest(), "lines": lines}
    return eps


def write_prompts(eps, host: str, repo: str):
    when = datetime.datetime.now().astimezone().isoformat(timespec="minutes")
    meta = {"snapshot": when, "host": host, "repo": repo, "max_words": MAX_WORDS, "episodes": eps}
    d = config.prompts_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "episodes.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    rows = [f"{p['prompt']}\t{p['text']}" for e in eps.values() for l in e["lines"] for p in l["parts"]]
    src = "\n".join(f"#   {k}: {e['path']} ({e['kind']})" for k, e in eps.items())
    (d / "episodes.tsv").write_text(
        f"# Voice-over for narration scripts, one line (or part of a line) per prompt.\n"
        f"# Snapshot {when} of narration.json on {host}:~/{repo} (written by mevo.episodes; regenerate, don't edit):\n"
        f"{src}\n"
        f"# Record with (add --profile <id> for someone else's voice):\n"
        f"#   uv run python -m mevo.record --prompts {(d / 'episodes.tsv').relative_to(ROOT)} --episodes\n"
        + "\n".join(rows) + "\n", encoding="utf-8")
    return rows


def load_meta():
    p = config.prompts_dir() / "episodes.json"
    if not p.exists():
        raise SystemExit(f"no {p.relative_to(ROOT)}: run 'mevo.episodes prompts ...' first")
    return json.loads(p.read_text())


def find_take(pid: str, prof: Profile):
    for d in (prof.episodes, prof.recordings):     # first one holding an ok take wins
        t = load_takes(d / "takes.jsonl").get(pid)
        if t and t.get("status") == "ok":
            return d / t["file"], t
    return None, None


def load_part(path: Path, pre: float = PAD_PRE, post: float = PAD_POST):
    """The take, cut to its speech plus a little room, with 10 ms fades. No gain or other processing."""
    y, sr = sf.read(path, dtype="float32")
    if y.ndim == 2:
        y = y.mean(axis=1)
    b = speech_bounds(y, sr)
    if b:
        y = y[max(0, b[0] - int(pre * sr)): min(len(y), b[1] + int(post * sr))].copy()
    fade = min(len(y) // 4, int(0.01 * sr))
    if fade:
        y[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        y[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return y, sr


def join(chunks, sr):
    """chunks: [(audio, gap_before_seconds)]."""
    out = []
    for i, (y, gap) in enumerate(chunks):
        if i:
            out.append(np.zeros(int(gap * sr), dtype=np.float32))
        out.append(y)
    return np.concatenate(out)


def norm_words(s: str):
    s = s.lower().replace("&", " and ")
    for a, b in config.get("episodes", "asr_normalise", default=[]):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9' ]", " ", s.replace("-", " ")).split()


def wer(ref: str, hyp: str) -> float:
    r, h = norm_words(ref), norm_words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


def heard(path: Path) -> str:
    import soxr

    from mevo.splice import asr

    y, sr = sf.read(path, dtype="float32")
    segs, _ = asr().transcribe(soxr.resample(y, sr, 16000).astype(np.float32), language="en", beam_size=5)
    return " ".join(s.text.strip() for s in segs)


def build_episode(key: str, e: dict, prof: Profile, check: bool = True):
    from mevo.narrate import finalize

    missing = [p["prompt"] for l in e["lines"] for p in l["parts"] if not find_take(p["prompt"], prof)[0]]
    if missing:
        raise SystemExit(f"{key}: {prof.name} has no ok take yet for {', '.join(missing)}")
    out = prof.episodes_out / key
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    manifest = {"episode": key, "profile": prof.id, "speaker": prof.name, "path": e["path"], "kind": e["kind"],
                "script_sha256": e["sha256"], "lines": []}
    line_audio, sr = [], None
    for l in e["lines"]:
        chunks, parts = [], []
        for k, p in enumerate(l["parts"]):
            path, take = find_take(p["prompt"], prof)
            y, sr = load_part(path)
            chunks.append((y, GAP_CLAUSE if p["join"] == "clause" else GAP_SENTENCE))
            parts.append({"prompt": p["prompt"], "take": str(path.relative_to(ROOT)), "recorded": take.get("ts"),
                          "qc_issues": take.get("issues", []), "seconds": round(len(y) / sr, 3)})
        y = join(chunks, sr)
        line_audio.append((y, GAP_FOLLOWS if l["follows"] else GAP_LINE))
        manifest["lines"].append({"id": l["id"], "text": l["text"], "parts": parts})
    files = []
    if e["kind"] == "short":
        name = config.get("episodes", "take_name", default="{profile}-rec-{key}.wav").format(profile=prof.id, key=key)
        if not NAME.match(name):
            raise SystemExit(f"episodes.take_name gives an unsafe file name: {name!r}")
        d = finalize(join(line_audio, sr), sr, out / name)
        files.append({"file": name, "duration": round(d, 3), "text": " ".join(l["text"] for l in e["lines"])})
    else:
        for l, (y, _) in zip(e["lines"], line_audio):
            d = finalize(y, sr, out / f"{l['id']}.wav")
            files.append({"file": f"{l['id']}.wav", "duration": round(d, 3), "text": l["text"]})
    manifest["files"] = files
    if check:
        for fl in files:
            h = heard(out / fl["file"])
            fl["whisper_wer"] = round(wer(fl["text"], h), 3)
            fl["heard"] = h
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out, manifest


def send_episode(key: str, e: dict, meta: dict, remote: Remote, prof: Profile, force: bool = False):
    out = prof.episodes_out / key
    if not (out / "manifest.json").exists():
        raise SystemExit(f"{key}: build it first (mevo.episodes build {key})")
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest.get("profile", default_profile()) != prof.id:
        raise SystemExit(f"{key}: out/ holds another profile's build; rebuild it")
    if manifest["script_sha256"] != e["sha256"]:
        raise SystemExit(f"{key}: built from an older snapshot; rebuild it")
    now = json.loads(fetch(meta["host"], meta["repo"], e["path"]))
    spoken = {l["id"]: l["text"] for l in now if not l.get("cut")}
    ours = {l["id"]: l["text"] for l in e["lines"]}
    if spoken != ours and not force:
        diff = sorted(set(spoken.items()) ^ set(ours.items()))
        raise SystemExit(f"{key}: the script on the remote changed since the snapshot; affected lines: "
                         f"{sorted({i for i, _ in diff})}. Regenerate the prompts and re-record those lines.")
    return upload(out, key, manifest, remote, prof, {"episode": key, "path": e["path"]})


def upload(out: Path, key: str, manifest: dict, remote: Remote, prof: Profile, extra: dict):
    """Upload out/ to results/<prefix><key>/ (…-2, -3 ... if taken), complete or not at all. The prefix is the
    profile's results_prefix: rec- for the built-in profile, rec-<id>- for added ones."""
    taken = set(remote.sh(f"ls -1 {remote.path('results')}").split())
    base = f"{prof.results_prefix}{key}"
    rid, n = base, 2
    while rid in taken or f"{rid}.partial" in taken:
        rid, n = f"{base}-{n}", n + 1
    result = {"status": "ok", "kind": "recorded", "id": rid, "profile": prof.id, "speaker": prof.name, **extra,
              "files": [f["file"] for f in manifest["files"]],
              "takes": [{k: f[k] for k in ("file", "duration")} for f in manifest["files"]],
              "sent": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    remote.upload_dir(out, f"results/{rid}.partial")
    remote.sh(f"mv {remote.path('results/' + rid + '.partial')} {remote.path('results/' + rid)}")
    return rid


def build_takes(key: str, prompts: Path, pad: float, prof: Profile, check: bool = True):
    """One file per recorded prompt (<prompt-id>.wav, e.g. cta-02-warm_b.wav), trimmed to the speech plus up to
    `pad` seconds of the recorded room tone, peak-normalised. Prompts without an ok take are listed, not fatal."""
    from mevo.narrate import finalize

    if not NAME.match(key):
        raise SystemExit(f"unsafe key {key!r}")
    rows, notes = load_prompts(prompts), load_notes(prompts)
    out = prof.episodes_out / key
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    raw = prompts.read_bytes()
    manifest = {"set": key, "profile": prof.id, "speaker": prof.name, "prompts": str(prompts.relative_to(ROOT)) if prompts.is_relative_to(ROOT) else str(prompts),
                "prompts_sha256": hashlib.sha256(raw).hexdigest(), "pad_s": pad, "files": [], "missing": []}
    for pid, text in rows:
        if not NAME.match(pid):
            raise SystemExit(f"prompt id {pid!r} is not a safe file name")
        path, take = find_take(pid, prof)
        if not path:
            manifest["missing"].append(pid)
            continue
        y, sr = load_part(path, pad, pad)
        line, _, letter = pid.rpartition("_") if re.search(r"_[a-z]$", pid) else (pid, "", "")
        d = finalize(y, sr, out / f"{pid}.wav")
        fl = {"file": f"{pid}.wav", "line": line, "take": letter or None, "text": text, "direction": notes.get(pid),
              "duration": round(d, 3), "source": str(path.relative_to(ROOT)), "recorded": take.get("ts"),
              "qc_issues": take.get("issues", [])}
        if check:
            fl["heard"] = heard(out / fl["file"])
            fl["whisper_wer"] = round(wer(text, fl["heard"]), 3)
        manifest["files"].append(fl)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out, manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts", help="fetch episode scripts and write episodes.{tsv,json} to the prompts dir")
    p.add_argument("episodes", nargs="+", metavar="KEY=PATH[:short|lines]")
    p.add_argument("--host", default=None, help="default: remote.host in local/mevo.json")
    common = argparse.ArgumentParser(add_help=False)
    add_profile_argument(common)
    b = sub.add_parser("build", parents=[common], help="join the recorded takes of episodes into out/episodes/<key>/")
    b.add_argument("keys", nargs="*", help="episode keys (default: all)")
    b.add_argument("--no-check", action="store_true", help="skip the whisper check")
    sd = sub.add_parser("send", parents=[common], help="upload built episodes to the remote's results/")
    sd.add_argument("keys", nargs="+")
    sd.add_argument("--force", action="store_true", help="send even if the script on the remote changed")
    t = sub.add_parser("takes", parents=[common], help="separate takes (one wav per recorded prompt) -> out/episodes/<key>/, "
                                     "optionally sent to the remote's results/")
    t.add_argument("key", help="e.g. cta01")
    t.add_argument("--prompts", type=Path, required=True)
    t.add_argument("--pad", type=float, default=0.5, help="room tone kept around the speech, where recorded (s)")
    t.add_argument("--no-check", action="store_true", help="skip the whisper check")
    t.add_argument("--send", action="store_true", help="upload after building")
    t.add_argument("--host", default=None, help="default: remote.host in local/mevo.json")
    args = ap.parse_args()
    prof = profile_from_args(getattr(args, "profile", None))
    if args.cmd == "takes":
        out, m = build_takes(args.key, args.prompts.resolve(), args.pad, prof, check=not args.no_check)
        for fl in m["files"]:
            w = fl.get("whisper_wer")
            flag = "" if w is None or w <= 0.1 else "   <- check by ear"
            print(f"{fl['file']}: {fl['duration']:.1f}s" + ("" if w is None else f", whisper WER {w:.0%}") + flag)
            if flag:
                print(f"    script: {fl['text']}\n    heard:  {fl['heard']}")
        if m["missing"]:
            print(f"no ok take (not included): {', '.join(m['missing'])}")
        if args.send:
            rem = remote(args.host)
            rid = upload(out, args.key, m, rem, prof,
                         {"set": args.key, "prompts": m["prompts"]})
            print(f"{args.key} -> {rem.host}:~/{rem.root}/results/{rid}/")
        return
    if args.cmd in ("build", "send"):
        meta = load_meta()
        keys = getattr(args, "keys", None) or list(meta["episodes"])
        unknown = [k for k in keys if k not in meta["episodes"]]
        if unknown:
            raise SystemExit(f"unknown episode keys {unknown}; known: {list(meta['episodes'])}")
    if args.cmd == "build":
        for k in keys:
            out, m = build_episode(k, meta["episodes"][k], prof, check=not args.no_check)
            for fl in m["files"]:
                w = fl.get("whisper_wer")
                flag = "" if w is None or w <= 0.1 else "   <- check by ear"
                print(f"{k}/{fl['file']}: {fl['duration']:.1f}s" + ("" if w is None else f", whisper WER {w:.0%}") + flag)
                if flag:
                    print(f"    script: {fl['text']}\n    heard:  {fl['heard']}")
            qc = [(p["prompt"], p["qc_issues"]) for l in m["lines"] for p in l["parts"] if p["qc_issues"]]
            for pid, iss in qc:
                print(f"    recorder flagged {pid}: {'; '.join(iss)}")
        return
    if args.cmd == "send":
        rem = remote(meta["host"])
        for k in keys:
            rid = send_episode(k, meta["episodes"][k], meta, rem, prof, args.force)
            print(f"{k} -> {rem.host}:~/{rem.root}/results/{rid}/")
        return
    if args.cmd == "prompts":
        host = remote(args.host).host
        eps = build(args.episodes, host, repo_dir())
        rows = write_prompts(eps, host, repo_dir())
        longest = max(words(r.split("\t", 1)[1]) for r in rows)
        print(f"{len(rows)} prompts from {len(eps)} episodes (longest {longest} words) -> "
              f"{(config.prompts_dir() / 'episodes.tsv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
