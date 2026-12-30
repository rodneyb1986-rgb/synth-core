import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).parent

class RuntimeTests(unittest.TestCase):
    def run_isolated(self, script):
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env.update(SYNTH_DATA_DIR=tmp, SYNTH_DATABASE_URL="", SYNTH_REQUIRE_POSTGRES="",
                       SYNTH_ADMIN_TOKEN="test-only-credential-123456789")
            result = subprocess.run([sys.executable, "-c", textwrap.dedent(script)],
                                    cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_full_app_lab_does_not_import_torch(self):
        self.run_isolated("""
            import sys
            from fastapi.testclient import TestClient
            import app
            from pathlib import Path
            from os import environ
            c = TestClient(app.app)
            headers = {"Authorization": "Bearer " + environ["SYNTH_ADMIN_TOKEN"]}
            assert c.get("/api/status").status_code == 200
            assert c.get("/api/status").json()["legacy_loaded"] is False
            assert c.get("/lab").status_code == 200
            assert c.get("/api/v2/status", headers=headers).status_code == 200
            assert c.post("/api/v2/cycle", json={}, headers=headers).json()["accepted"]
            assert c.post("/api/train", json={"text": "ab" * 100, "steps": 1}).status_code == 401
            assert c.post("/api/generate", json={"prompt": "ab"}, headers=headers).status_code == 400
            assert "torch" not in sys.modules
            assert not (Path(environ["SYNTH_DATA_DIR"]) / "synth_checkpoint.pt").exists()
        """)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable in this environment")
    def test_legacy_train_generate_and_reload_checkpoint(self):
        self.run_isolated("""
            import os, sys
            from fastapi.testclient import TestClient
            import app
            from pathlib import Path
            c = TestClient(app.app)
            h = {"Authorization": "Bearer " + os.environ["SYNTH_ADMIN_TOKEN"]}
            assert "torch" not in sys.modules
            data = "abc abc " * 40
            first = c.post("/api/train", json={"text": data, "steps": 2}, headers=h)
            assert first.status_code == 200, first.text
            assert first.json()["steps_total"] == 2
            status = c.get("/api/status").json()
            assert status["model_initialized"] and status["checkpoint_available"]
            assert status["legacy_loaded"]
            from legacy_model import Synth
            saved = Path(os.environ["SYNTH_DATA_DIR"]) / "synth_checkpoint.pt"
            before = saved.read_bytes()
            restored = Synth(saved)
            assert restored.steps == 2 and not restored.checkpoint_error
            app.synth = None
            generated = c.post("/api/generate", json={"prompt": "abc", "max_chars": 3}, headers=h)
            assert generated.status_code == 200, generated.text
            assert len(generated.json()["text"]) == 6
            assert c.get("/api/status").json()["training_steps"] == 2
            invalid = c.post("/api/train", json={"text": data + "z", "steps": 1}, headers=h)
            assert invalid.status_code == 400
            assert saved.read_bytes() == before
        """)

if __name__ == "__main__":
    unittest.main()
