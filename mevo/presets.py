"""Resolve named voice settings from one local profile, never from a caller-supplied file."""
import re

from mevo import config
from mevo.quality import PRESETS

# Only scalar render controls may enter a worker plan through a local preset.
OPTIONS = {"model", "ref", "mode", "seed", "level", "verify", "max_words",
           "max_new_tokens", "max_wer", "attempts", "adaptive", "temperature"}


def settings(profile_id, name=None):
    profile = config.get("profiles", profile_id, default={})
    if name is None:
        name = profile.get("default_preset")
    if name is None or name == "none":
        return {}
    if not isinstance(name, str) or not name:
        raise ValueError("preset must be a nonempty name")
    if name in PRESETS:
        return {"preset": name}
    options = profile.get("presets", {}).get(name)
    if not isinstance(options, dict) or not options:
        raise ValueError(f"unknown or empty preset {name!r} for profile {profile_id}")
    unknown = set(options) - OPTIONS
    if unknown:
        raise ValueError(f"unsupported preset fields: {sorted(unknown)}")
    if "ref" in options and (not isinstance(options["ref"], str)
                             or not re.fullmatch(r"ref_[a-z0-9_]{1,40}", options["ref"])):
        raise ValueError("preset ref must be a reference ID")
    for key in ("verify", "adaptive"):
        if key in options and not isinstance(options[key], bool):
            raise ValueError(f"{key} must be boolean")
    for key, lo, hi in (("max_words", 0, 10000), ("max_new_tokens", 1, 8192),
                        ("attempts", 1, 10), ("seed", 0, 2**31 - 1)):
        if key in options and (type(options[key]) is not int or not lo <= options[key] <= hi):
            raise ValueError(f"{key} must be an integer in {lo}..{hi}")
    for key, choices in (("mode", ("full", "lines", "stitched")), ("level", ("peak", "loudnorm")),
                         ("model", ("base-1.7B", "base-0.6B"))):
        if key in options and options[key] not in choices:
            raise ValueError(f"invalid {key} in preset {name!r}")
    for key, lo, hi in (("max_wer", 0, 1), ("temperature", .01, 5)):
        if key in options and (type(options[key]) not in (float, int) or not lo <= options[key] <= hi):
            raise ValueError(f"invalid {key} in preset {name!r}")
    return options
