import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from mevo import worker


class WorkerTests(unittest.TestCase):
    def test_render_timeout_fails_request(self):
        remote = Mock()
        remote.path = lambda p: p
        remote.sh.side_effect = lambda cmd, *a, **k: json.dumps({"lines": []}) if "cat " in cmd else ""
        w = worker.Worker(remote, 60, render_timeout=10)
        plan = {"id": "job", "verify": True, "attempts": 2}
        states = []
        remote.put_text.side_effect = lambda name, text: states.append(json.loads(text)["state"]) \
            if name == "worker-status.json" else None
        with tempfile.TemporaryDirectory() as folder, patch.object(worker, "LOCAL", Path(folder)), \
                patch.object(worker, "validate", return_value=plan), \
                patch.object(worker.subprocess, "run", side_effect=subprocess.TimeoutExpired("narrate", 20)) as run:
            w.handle("job.json")
        self.assertEqual(run.call_args.kwargs["timeout"], 20)          # verification: attempts x budget
        failed = [c.args for c in remote.put_text.call_args_list if c.args[0].startswith("requests/failed/")]
        self.assertEqual(failed[0][0], "requests/failed/job.error.txt")
        self.assertIn("timed out after 20s", failed[0][1])
        self.assertTrue(any("requests/failed/job.json" in c.args[0] for c in remote.sh.call_args_list))
        self.assertEqual(states, ["rendering job"])
        self.assertEqual(w.state, "idle")


if __name__ == "__main__":
    unittest.main()
