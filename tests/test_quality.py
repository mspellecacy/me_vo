import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

from mevo import audit, config, evaluate, narrate, quality
from mevo.audio import active_level_db
from mevo.finetune import lora

LEXICON = Path(__file__).resolve().parents[1] / "prompts/lexicon.tsv"


class QualityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Path(tmp.name) / "config.json"
        env = patch.dict(os.environ, MEVO_CONFIG=str(self.config))
        env.start()
        self.addCleanup(env.stop)
        self.voice = Mock()
        self.voice.say.return_value = (np.ones(2400, dtype=np.float32) * .1, 24000, .1)
        self.plan = dict(variants=3, gap=.45, verify=True)

    def test_score(self):
        self.assertTrue(quality.score("Hi!", "hi", 1)["passed"])
        self.assertFalse(quality.score("hello world", "hello", 1, 1)["passed"])
        self.assertFalse(quality.score("a b c", "a a b c", 1)["passed"])
        self.assertAlmostEqual(quality.score("a b c", "a c", 1)["wer"], 1/3)

    def test_domain_ending(self):
        text = "you can see our latest products by visiting example shop dot com"
        heard = "you can see our latest products by visiting exampleshop.com"
        self.assertTrue(quality.score(text, heard, 5)["ending"])
        self.assertFalse(quality.score(text, "you can see our latest products", 5)["ending"])

    def test_boundaries(self):
        text = "One. Two three four, five six seven eight nine ten"
        parts = list(quality.phrases(text, 4))
        self.assertEqual(parts, ["One.", "Two three four,", "five six seven eight", "nine ten"])
        self.assertEqual(quality.pause("Why?", .45, True), .4)

    @patch("mevo.quality.transcribe", side_effect=["", "OK."])
    def test_retry(self, heard):
        *_, history = quality.generate(self.voice, "ok", "ref", 2, self.plan, Mock())
        self.assertEqual([c["seed"] for c in history], [2, 5])

    @patch("mevo.quality.transcribe", return_value="")
    def test_exhaustion(self, heard):
        with self.assertRaises(ValueError):
            quality.generate(self.voice, "ok", "ref", 1, self.plan, Mock())
        self.assertEqual(heard.call_count, 3)

    @patch("mevo.quality.evaluate", side_effect=[dict(passed=False, wer=1, heard=""),
                                                dict(passed=True), dict(passed=True)])
    def test_subdivide(self, check):
        text = "one two three four five six seven eight nine ten"
        *_, history = quality.generate(self.voice, text, "ref", 1, dict(self.plan, attempts=1), Mock())
        self.assertEqual(" ".join(c["text"] for c in history if c["passed"]), text)

    def test_default_and_chunked(self):
        plan = dict(self.plan, verify=False, ref="ref", seed=5, mode="stitched",
                    lines=[dict(id="a", text="one two three")], lufs=-16, level="peak")
        with tempfile.TemporaryDirectory() as folder:
            for limit in (0, 2):
                plan["max_words"] = limit
                take = narrate.render_take(self.voice, plan, [], 1, Path(folder), "demo", Mock())
                self.assertTrue((Path(folder) / take["file"]).exists())
                self.assertEqual(len(take["pieces"][0]["checks"]), limit)

    def test_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            sf.write(path/"a.wav", np.zeros(2400), 24000)
            line = json.dumps(dict(audio=str(path/"a.wav"), text="a"))
            (path/"train_raw.jsonl").write_text((line + "\n") * 2)
            self.assertIn("duplicate", audit.audit(path)["rows"][1]["issues"][-1])

    def test_pitch(self):
        self.assertIsNone(evaluate.pitch_range(np.zeros(24000), 24000))
        tone = np.sin(np.arange(24000) * 2 * np.pi * 150 / 24000)
        self.assertAlmostEqual(evaluate.pitch_range(tone, 24000)[1], 150, delta=2)

    def test_lines(self):
        pieces = [dict(file="a.wav", spoken="a"), dict(file="b.wav", spoken="b")]
        self.assertEqual(list(evaluate.recordings(dict(takes=[dict(pieces=pieces)]))),
                         [("a.wav", "a"), ("b.wav", "b")])

    def test_lexicon_terms(self):
        # The script is respelled before synthesis; Whisper may write either form.
        rules = quality.load_rules(LEXICON)
        for spoken, heard in (("Open the C L I", "open the cli"), ("Open the C L I", "open the c l i"),
                              ("Now run this query in sequel", "now run this query in sql"),
                              ("Now run this query in sequel", "now run this query in sequel"),
                              ("Copy both U R Ls and the A P I key", "copy both urls and the api key")):
            self.assertTrue(quality.score(spoken, heard, 2, rules=rules)["passed"], (spoken, heard))
            self.assertTrue(quality.score(heard, spoken, 2, rules=rules)["passed"], (heard, spoken))
        self.assertFalse(quality.score("Open the C L I", "open the cli", 2)["passed"])
        self.assertFalse(quality.score("Open the C L I", "open the gooey", 2, rules=rules)["passed"])

    @patch("mevo.quality.transcribe", return_value="Now open the CLI.")
    def test_verify_with_lexicon(self, heard):
        plan = dict(self.plan, lexicon=str(LEXICON))
        *_, history = quality.generate(self.voice, "Now open the C L I.", "ref", 1, plan, Mock())
        self.assertEqual([c["passed"] for c in history], [True])

    @patch("mevo.quality.transcribe", return_value="Visit ExampleCorp.io today.")
    def test_asr_rewrites(self, heard):
        config.save({"episodes": {"asr_normalise": [["examplecorp", "example corp"], [".io", " dot io"]]}})
        y = np.zeros(2400, dtype=np.float32)
        self.assertTrue(quality.evaluate("Visit Example Corp dot io today.", y, 24000, rules=())["passed"])
        config.save({})
        self.assertFalse(quality.evaluate("Visit Example Corp dot io today.", y, 24000, rules=())["passed"])

    def test_split_levels_matched(self):
        rng = np.random.default_rng(0)
        quiet, loud = (rng.uniform(-a, a, 4800).astype(np.float32) for a in (.05, .4))
        self.voice.say.side_effect = [(quiet, 24000, .1), (loud, 24000, .1)]
        plan = dict(self.plan, verify=False, max_words=2)
        y, sr, *_ = quality.generate(self.voice, "one two three four", "ref", 1, plan, Mock())
        first, last = active_level_db(y[500:4000], sr), active_level_db(y[-4000:-500], sr)
        self.assertAlmostEqual(first, last, delta=.5)

    def test_unsplit_untouched(self):
        y, *_ = quality.generate(self.voice, "one two three", "ref", 1, dict(self.plan, verify=False), Mock())
        np.testing.assert_array_equal(y, self.voice.say.return_value[0])

    def test_dataset_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            voice = object.__new__(narrate.Voice)
            voice.profile, voice.prompts, voice.tts = SimpleNamespace(dataset=Path(folder), name="Alex"), {}, Mock()
            with self.assertRaises(SystemExit):
                voice.prompt(None)
            sf.write(Path(folder) / "ref.wav", np.zeros(2400), 24000)
            (Path(folder) / "ref.txt").write_text("Hello there.\n")
            voice.prompt(None)
            voice.tts.create_voice_clone_prompt.assert_called_once_with(
                ref_audio=str(Path(folder) / "ref.wav"), ref_text="Hello there.")

    def test_bf16_merge(self):
        base = torch.nn.Linear(64, 32).to(torch.bfloat16)
        model = torch.nn.Sequential(lora.Adapter(base, 2))
        torch.nn.init.normal_(model[0].up.weight, std=1e-3)
        torch.nn.init.normal_(model[0].down.weight, std=1e-3)
        notes = []
        state = lora.checkpoint_state(model, log=notes.append)
        delta = 2 * model[0].up.weight.float() @ model[0].down.weight.float()
        self.assertEqual(state["0.weight"].dtype, torch.float32)
        torch.testing.assert_close(state["0.weight"], base.weight.float() + delta)
        self.assertEqual(state["0.bias"].dtype, torch.bfloat16)
        self.assertIn("WARNING", notes[0])

    def test_merged_weights(self):
        model = torch.nn.Sequential(lora.Adapter(torch.nn.Linear(8, 4), 2)).eval()
        x = torch.randn(3, 8)
        torch.nn.init.normal_(model[0].up.weight)
        merged = torch.nn.Sequential(torch.nn.Linear(8, 4))
        merged.load_state_dict(lora.checkpoint_state(model))
        torch.testing.assert_close(merged(x), model(x))
