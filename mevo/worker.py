"""Render worker: picks up voice-over requests from a machine without a GPU (a NAS, say), renders them here,
and sends the takes back.

  uv run python -m mevo.worker              # poll every 60 s until Ctrl-C
  uv run python -m mevo.worker --once       # handle what is queued now, then exit

Nothing on the remote side connects to this machine: the worker polls over ssh (remote.host in local/mevo.json,
or --host) and only reads and writes under ~/<root>/ there (remote.root, default mevo-out).

  ~/mevo-out/requests/<id>.json         a request (write <id>.json.tmp, then rename: half-written files are ignored)
  ~/mevo-out/requests/processing/       claimed by the worker
  ~/mevo-out/requests/done/ | failed/   finished; a failure leaves <id>.error.txt next to it
  ~/mevo-out/results/<id>/              takes + manifest.json + result.json (the directory appears all at once)
  ~/mevo-out/worker-status.json         heartbeat: when the worker last looked, and what it is doing

Request (JSON, lines inline; extra keys on a line, like "caption" or "window", are ignored):
  {"id": "ep01-r2", "mode": "stitched", "ref": "ref_casual", "seed": 1, "variants": 2,
   "lines": [{"id": "intro", "text": "Ever wondered where your weekend went?", "solo": true},
             {"id": "body", "text": "Here's a simple way to find out, in three steps."},
             {"id": "punchline", "text": "Plan it. Do it. Enjoy it.",
              "replace": true, "ref": "ref_shorts", "seed": 2}]}
"profile" picks whose voice (default: the configured default profile); refs are looked up in that profile only.
An optional "preset" selects a local profile preset. Explicit request fields take precedence.
Each request is tried once. Re-send under a new id to try again; a result id is never overwritten.
"""
import argparse
import datetime
import fcntl
import json
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from mevo.clone import ROOT, available_refs
from mevo import config, presets
from mevo.profile import default_profile
from mevo.profile import resolve as resolve_profile

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}\.json$")
REF = re.compile(r"^ref_[a-z0-9_]{1,40}$")
TOP_KEYS = {"preset", "id", "lines", "mode", "ref", "seed", "variants", "gap", "name", "model", "level", "note", "profile"}
MODELS = {"base-1.7B", "base-0.6B"}
LOCAL = ROOT / "out/worker"     # scratch for every profile's requests (ids are unique)


def log(msg):
    print(f"{datetime.datetime.now():%H:%M:%S} {msg}", flush=True)


class Remote:
    def __init__(self, host: str, root: str):
        self.host, self.root = host, root

    def path(self, rel: str) -> str:
        return shlex.quote(f"{self.root}/{rel}")

    def sh(self, cmd: str, stdin: str | None = None, timeout: int = 60) -> str:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.host, cmd],
                           input=stdin, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"ssh failed ({r.returncode}): {r.stderr.strip()[:300]}")
        return r.stdout

    def put_text(self, rel: str, text: str):
        tmp = self.path(rel + ".tmp")
        self.sh(f"cat > {tmp} && mv {tmp} {self.path(rel)}", stdin=text)

    def upload_dir(self, local: Path, rel: str):
        r = subprocess.run(["scp", "-q", "-r", "-o", "BatchMode=yes", str(local), f"{self.host}:{self.root}/{rel}"],
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"scp failed: {r.stderr.strip()[:300]}")


def validate(req, stem: str) -> dict:
    """Return a clean narrate plan, or raise ValueError with a message the requesting side can act on."""
    if not isinstance(req, dict):
        raise ValueError("request must be a JSON object")
    unknown = set(req) - TOP_KEYS
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)}; allowed: {sorted(TOP_KEYS)}")
    pv = req.get("profile", default_profile())
    if not isinstance(pv, str) or not pv:
        raise ValueError('profile must be a profile name, e.g. "me"')
    profile = resolve_profile(pv)   # ValueError for unknown or unsafe names
    options = presets.settings(profile.id, req.get("preset"))
    req = {**options, **req}
    refs_ok = available_refs(profile)
    rid = req.get("id", stem)
    if not isinstance(rid, str) or not NAME.match(rid):
        raise ValueError("id must match [A-Za-z0-9][A-Za-z0-9._-]{0,79}")
    mode = req.get("mode", "stitched")
    if mode not in ("stitched", "full", "lines"):
        raise ValueError("mode must be stitched, full or lines")

    def ref_of(v, where):
        if not isinstance(v, str) or not REF.match(v):
            raise ValueError(f"{where}: ref must look like ref_casual")
        if v not in refs_ok:
            raise ValueError(f"{where}: {profile.name} has no reference {v!r}; available: "
                             f"{', '.join(sorted(refs_ok)) or 'none yet'}")
        return v

    def int_of(v, where, lo, hi):
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            raise ValueError(f"{where} must be an integer {lo}..{hi}")
        return v

    ref = ref_of(req.get("ref", "ref_casual"), "ref")
    seed = int_of(req.get("seed", 1), "seed", 0, 2**31 - 1)
    variants = int_of(req.get("variants", 1), "variants", 1, 5)
    gap = req.get("gap", 0.45)
    if isinstance(gap, bool) or not isinstance(gap, (int, float)) or not 0 <= gap <= 3:
        raise ValueError("gap must be a number of seconds 0..3")
    name = req.get("name", f"{profile.id}-{rid}")
    if not isinstance(name, str) or not NAME.match(name):
        raise ValueError("name must match [A-Za-z0-9][A-Za-z0-9._-]{0,79}")
    model = req.get("model", "base-1.7B")
    if model not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}")
    level = req.get("level", "peak")
    if level not in ("peak", "loudnorm"):
        raise ValueError("level must be peak or loudnorm")

    raw = req.get("lines")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 200:
        raise ValueError("lines must be a list of 1..200 {id, text} objects")
    lines, seen = [], set()
    for k, l in enumerate(raw):
        where = f"lines[{k}]"
        if not isinstance(l, dict):
            raise ValueError(f"{where} must be an object")
        lid, text = l.get("id"), l.get("text")
        if not isinstance(lid, str) or not NAME.match(lid):
            raise ValueError(f"{where}.id must match [A-Za-z0-9][A-Za-z0-9._-]{{0,79}}")
        if lid in seen:
            raise ValueError(f"duplicate line id {lid!r}")
        seen.add(lid)
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ValueError(f"{where}.text must be 1..2000 characters")
        line = {"id": lid, "text": text.strip()}
        for flag in ("cut", "solo", "replace"):
            if flag in l:
                if not isinstance(l[flag], bool):
                    raise ValueError(f"{where}.{flag} must be true or false")
                line[flag] = l[flag]
        if "ref" in l:
            line["ref"] = ref_of(l["ref"], f"{where}.ref")
        if "seed" in l:
            line["seed"] = int_of(l["seed"], f"{where}.seed", 0, 2**31 - 1)
        lines.append(line)
    if not [l for l in lines if not l.get("cut")]:
        raise ValueError("every line is cut")
    return {**options, "id": rid, "profile": profile.id, "lines": lines, "mode": mode, "ref": ref, "seed": seed, "variants": variants,
            "gap": float(gap), "name": name, "model": model, "level": level, "lufs": -16.0}


class Worker:
    def __init__(self, remote: Remote, interval: int, render_timeout: int = 3600):
        self.r, self.interval, self.render_timeout = remote, interval, render_timeout
        self.state = "idle"

    def heartbeat(self):
        st = {"host": socket.gethostname(), "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              "state": self.state, "poll_seconds": self.interval}
        self.r.put_text("worker-status.json", json.dumps(st, indent=2) + "\n")

    def setup(self):
        q = self.r.path
        self.r.sh(f"mkdir -p {q('requests/processing')} {q('requests/done')} {q('requests/failed')} {q('results')}")
        stuck = self.r.sh(f"ls -1 {q('requests/processing')}").split()
        if stuck:
            log(f"left in requests/processing from an earlier run (not retried): {', '.join(stuck)}")

    def fail(self, fname: str, stem: str, msg: str):
        log(f"FAILED {fname}: {msg.splitlines()[0] if msg else ''}")
        q = self.r.path
        self.r.put_text(f"requests/failed/{stem}.error.txt", msg.rstrip() + "\n")
        self.r.sh(f"mv {q('requests/processing/' + fname)} {q('requests/failed/' + fname)}")

    def handle(self, fname: str):
        q, stem = self.r.path, fname[:-5]
        try:
            text = self.r.sh(f"[ ! -e {q('requests/processing/' + fname)} ] && "
                             f"mv {q('requests/' + fname)} {q('requests/processing/' + fname)} && "
                             f"cat {q('requests/processing/' + fname)}")
        except RuntimeError as e:
            log(f"could not claim {fname}: {e}")
            return
        log(f"claimed {fname}")
        try:
            plan = validate(json.loads(text), stem)
        except (ValueError, json.JSONDecodeError) as e:
            self.fail(fname, stem, f"invalid request: {e}")
            return
        rid = plan["id"]
        if self.r.sh(f"ls -d {q('results/' + rid)} {q('results/' + rid + '.partial')} 2>/dev/null || true").strip():
            self.fail(fname, stem, f"results/{rid} already exists; send the request again under a new id")
            return
        local = LOCAL / rid
        if local.exists():
            shutil.rmtree(local)
        local.mkdir(parents=True)
        (local / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        self.state = f"rendering {rid}"
        self.heartbeat()
        try:
            self.render(fname, stem, plan, local)
        finally:
            self.state = "idle"

    def render(self, fname: str, stem: str, plan: dict, local: Path):
        q, rid = self.r.path, plan["id"]
        # Verification may render each passage up to `attempts` times, so it gets that many budgets.
        limit = self.render_timeout * (plan.get("attempts", 3) if plan.get("verify") else 1)
        t0 = time.time()
        try:
            with open(local / "render.log", "w") as lf:
                rc = subprocess.run([sys.executable, "-m", "mevo.narrate", "--plan", str(local / "plan.json"),
                                     "--out", str(local)], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                                    timeout=limit).returncode
        except subprocess.TimeoutExpired:
            rc = None
        logtext = (local / "render.log").read_text(errors="replace")
        if rc != 0:
            tail = "\n".join(l for l in logtext.splitlines()[-25:])
            why = (f"render failed (exit {rc})" if rc is not None else
                   f"render timed out after {limit}s (worker --render-timeout {self.render_timeout})")
            self.fail(fname, stem, f"{why}. Last lines of the log:\n{tail}")
            return
        manifest = json.loads((local / "manifest.json").read_text())
        files = sorted(str(p.relative_to(local)) for p in local.rglob("*.wav") if "_pieces" not in str(p))
        result = {"status": "ok", "id": rid, "files": files, "render_seconds": round(time.time() - t0),
                  "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                  "takes": [{k: t.get(k) for k in ("variant", "file", "duration", "split_at") if k in t} for t in manifest["takes"]]}
        (local / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        try:
            self.r.upload_dir(local, f"results/{rid}.partial")
            self.r.sh(f"mv {q('results/' + rid + '.partial')} {q('results/' + rid)} && "
                      f"mv {q('requests/processing/' + fname)} {q('requests/done/' + fname)}")
        except RuntimeError as e:
            log(f"upload of {rid} failed ({e}); the takes are in {local}, the request stays in processing/")
            return
        log(f"done {rid}: {', '.join(files)} ({result['render_seconds']}s)")

    def poll(self):
        self.heartbeat()
        names = self.r.sh(f"ls -1p {self.r.path('requests')}").split("\n")
        for n in sorted(n for n in names if n.endswith(".json")):
            if FILE.match(n):
                self.handle(n)
                self.heartbeat()
            else:
                log(f"ignoring request with an unsafe file name: {n!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=None, help="ssh host to poll (default: remote.host in local/mevo.json)")
    ap.add_argument("--root", default=None, help="directory under the remote home (default: remote.root or mevo-out)")
    ap.add_argument("--interval", type=int, default=60, help="seconds between polls")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--render-timeout", type=int, default=3600,
                    help="seconds one render may take; plans that verify get `attempts` times this")
    args = ap.parse_args()
    if args.render_timeout < 1:
        ap.error("--render-timeout must be positive")
    args.host = args.host or config.get("remote", "host")
    args.root = args.root or config.get("remote", "root", default="mevo-out")
    if not args.host:
        raise SystemExit("no remote host: pass --host or set remote.host in local/mevo.json")
    if not NAME.match(args.root):
        raise SystemExit("--root must be a plain directory name")

    LOCAL.mkdir(parents=True, exist_ok=True)
    lock = open(LOCAL / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another mevo.worker is already running")

    w = Worker(Remote(args.host, args.root), args.interval, args.render_timeout)
    log(f"worker up: {args.host}:~/{args.root}, polling every {args.interval}s")
    ready = False
    try:
        while True:
            try:
                if not ready:
                    w.setup()
                    ready = True
                w.poll()
            except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
                log(f"remote not reachable or ssh error, will retry: {e}")
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        log("stopped (a request being rendered stays in requests/processing/)")
        try:
            w.state = "stopped"
            w.heartbeat()
        except Exception:
            pass


if __name__ == "__main__":
    main()
