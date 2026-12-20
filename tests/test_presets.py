import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mevo import clone, config, narrate, presets, quality, worker
from mevo.profile import BUILTIN


class PresetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, MEVO_CONFIG=str(self.root / "config.json"), MEVO_PROFILE="")
        env.start()
        self.addCleanup(env.stop)
        self.lines = [{"id": "intro", "text": "Welcome to the tour."}]
        self.script = self.root / "script.json"
        self.script.write_text(json.dumps(self.lines))
        self.options = dict(mode="full", ref="ref_guide", model="base-0.6B",
                            max_new_tokens=400, seed=7, verify=True, max_words=60)
        self.profile = dict(BUILTIN["me"], presets={"guide": self.options}, default_preset="guide")
        config.save({"profiles": {"me": self.profile, "alex": BUILTIN["me"]}})

    def cli(self, *args):
        with patch.object(sys, "argv", ["narrate", *map(str, args), "--out", str(self.root)]), \
                patch.object(narrate, "run_plan") as run:
            narrate.main()
            return run.call_args.args[0]

    def test_profile_default(self):
        plan = self.cli(self.script)
        self.assertEqual({k: plan[k] for k in self.options}, self.options)
        self.assertEqual(plan["name"], "me-ref-guide")
        self.assertEqual(self.cli(self.script, "--profile", "alex")["mode"], "lines")
        with self.assertRaises(ValueError):
            presets.settings("alex", "guide")

    def test_overrides_and_escape_hatch(self):
        plan = self.cli(self.script, "--mode", "lines", "--seed", 0, "--no-verify", "--ref-id", "ref_other")
        self.assertEqual((plan["mode"], plan["seed"], plan["verify"], plan["ref"]),
                         ("lines", 0, False, "ref_other"))
        for flags in (("--preset", "none"), ("--model", "custom", "--speaker", "sam")):
            self.assertNotIn("max_words", self.cli(self.script, *flags))
        self.assertEqual(self.cli(self.script, "--preset", "tutorial")["preset"], "tutorial")

    def test_plan_replay(self):
        plan = self.cli(self.script, "--preset", "none")
        self.script.write_text(json.dumps(plan))
        self.assertEqual(self.cli("--plan", self.script), plan)
        self.script.write_text(json.dumps(dict(plan, preset="guide", seed=3)))
        resolved = self.cli("--plan", self.script)
        self.assertTrue(resolved["verify"])
        self.assertEqual(resolved["seed"], 3)

    @patch("mevo.worker.available_refs", return_value={"ref_guide", "ref_casual"})
    def test_worker(self, refs):
        req = dict(lines=self.lines)
        plan = worker.validate(req, "job")
        self.assertEqual({k: plan[k] for k in self.options}, self.options)
        self.assertEqual(worker.validate(dict(req, preset="guide", seed=0), "job")["seed"], 0)
        self.assertEqual(worker.validate(dict(req, preset="none"), "job")["mode"], "stitched")
        for change in (dict(preset=["guide"]), dict(preset="missing"), dict(max_new_tokens=900),
                       dict(ref="ref_missing"), dict(model="/tmp/invalid")):
            with self.assertRaises(ValueError):
                worker.validate(dict(req, **change), "job")

    def test_option_validation(self):
        for option in (dict(profile="other"), dict(lexicon="elsewhere"), dict(attempts=0),
                       dict(max_words=True), dict(max_new_tokens=-1), dict(verify="yes")):
            with patch.object(config, "get", return_value={"presets": {"bad": option}}):
                with self.assertRaises(ValueError):
                    presets.settings("me", "bad")

    def test_clone(self):
        out = self.root / "clip.wav"

        def render(plan, dest):
            self.assertTrue(plan["verify"])
            self.assertEqual(plan["max_new_tokens"], 400)
            self.assertEqual(plan["seed"], 0)
            (dest / "sample.wav").write_bytes(b"test")
            return {"takes": [{"variant": 1, "file": "sample.wav"}]}

        with patch.object(sys, "argv", ["clone", "--text", "Hello.", "--seed", "0", "--out", str(out)]), \
                patch.object(narrate, "run_plan", side_effect=render):
            clone.main()
        self.assertEqual(out.read_bytes(), b"test")

    def test_clone_reference_without_preset_ref(self):
        def clone_plan(*flags):
            with patch.object(sys, "argv", ["clone", "--text", "Hello.", "--out", str(self.root / "c.wav"), *flags]), \
                    patch.object(narrate, "run_plan", return_value={"takes": []}) as run:
                clone.main()
            return run.call_args.args[0]

        # A preset without a ref keeps raw cloning's reference (the dataset ref.wav), not ref_tutorial.
        self.assertIsNone(clone_plan("--preset", "tutorial")["ref"])
        self.assertEqual(clone_plan("--preset", "tutorial", "--ref-id", "ref_other")["ref"], "ref_other")
        self.assertEqual(clone_plan()["ref"], "ref_guide")
        config.save({"profiles": {"me": dict(BUILTIN["me"], presets={"quick": {"verify": True}},
                                             default_preset="quick")}})
        self.assertIsNone(clone_plan()["ref"])

    def test_custom_reference_and_temperature(self):
        plan = self.cli(self.script, "--ref-id", "ref_other", "--temperature", "0.8")
        with patch.object(narrate, "Voice") as voice, patch.object(narrate, "render_take", return_value={}):
            voice.return_value.kw = {"temperature": .8}
            voice.return_value.custom = False
            narrate.run_plan(plan, self.root, log=lambda _: None)
            self.assertEqual(voice.return_value.kw, {"temperature": .8, "max_new_tokens": 400})
            self.assertEqual(voice.call_args.args[2], .8)

    def test_no_profile_configuration(self):
        config.save({})
        plan = self.cli(self.script)
        self.assertEqual((plan["mode"], plan["seed"], plan["model"]), ("lines", 1, "base-1.7B"))
        self.assertNotIn("verify", plan)

    def test_short_domain(self):
        text = "Visit example shop dot com"
        self.assertTrue(quality.score(text, "Visit exampleshop.com", 2)["passed"])
        self.assertFalse(quality.score(text, "Visit exampleshop.org", 2)["passed"])
        parts = list(quality.phrases("For a tour visit example shop dot com", 7))
        self.assertTrue(parts[-1].endswith("example shop dot com"))
