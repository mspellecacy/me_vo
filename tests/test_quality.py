import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
import torch

from mevo import audit, evaluate, narrate, quality
from mevo.finetune import lora


class QualityTests(unittest.TestCase):
    def setUp(self):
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

    @patch("mevo.quality.heard_words", side_effect=[[], [("ok", 0, 1)]])
    def test_retry(self, heard):
        *_, history = quality.generate(self.voice, "ok", "ref", 2, self.plan, Mock())
        self.assertEqual([c["seed"] for c in history], [2, 5])

    @patch("mevo.quality.heard_words", return_value=[])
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

    def test_merged_weights(self):
        model = torch.nn.Sequential(lora.Adapter(torch.nn.Linear(8, 4), 2)).eval()
        x = torch.randn(3, 8)
        torch.nn.init.normal_(model[0].up.weight)
        merged = torch.nn.Sequential(torch.nn.Linear(8, 4))
        merged.load_state_dict(lora.checkpoint_state(model))
        torch.testing.assert_close(merged(x), model(x))
