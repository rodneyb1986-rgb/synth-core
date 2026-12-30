import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
import learning_lab as ll
from lab_api import make_router

class LabTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/"lab.sqlite"
        self.lab = ll.Lab(self.path)
    def tearDown(self):
        self.tmp.cleanup()
    def test_partition_disjoint(self):
        for level in (1,2,3):
            sets = [set(ll.dataset(level, split, 48, 123)) for split in ("train","validation","test","audit")]
            for i,a in enumerate(sets):
                for b in sets[i+1:]:
                    self.assertFalse(a & b)
    def test_training_improvement_curriculum_and_reopen(self):
        baseline = self.lab.status()
        results = [self.lab.cycle() for _ in range(8)]
        current = ll.Lab(self.path).status()
        self.assertEqual(current["rounds"], 8)
        self.assertEqual(current["level"], 3)
        self.assertLess(current["metrics"]["audit"]["loss"], baseline["metrics"]["audit"]["loss"])
        self.assertTrue(results[0]["accepted"])
        self.assertEqual(current["active"], results[-1]["active"])
        print("Observed audit loss: %.6f -> %.6f" % (baseline["metrics"]["audit"]["loss"],current["metrics"]["audit"]["loss"]))
    def test_checkpoint_rollback_retains_history_and_memory(self):
        initial = self.lab.status()
        self.lab.remember("blue square","operator")
        self.lab.cycle()
        newer = self.lab.status()
        self.lab.rollback(initial["active"])
        self.assertEqual(self.lab.status()["metrics"], initial["metrics"])
        self.assertEqual(len(self.lab.status()["checkpoints"]), len(newer["checkpoints"]))
        self.assertEqual(ll.Lab(self.path).recall("blue")[0]["source"],"operator")
        self.lab.rollback(newer["active"])
        self.assertEqual(self.lab.status()["metrics"],newer["metrics"])
    def test_reject_without_mutating_active_checkpoint(self):
        old = self.lab.status()
        with patch.object(ll,"fit",return_value=None):
            result = self.lab.cycle()
        self.assertFalse(result["accepted"])
        self.assertEqual(self.lab.status()["active"],old["active"])
        self.assertEqual(self.lab.status()["metrics"],old["metrics"])
        self.assertEqual(self.lab.status()["rounds"],1)
    def test_limits_and_invalid_checkpoint(self):
        with patch.object(ll,"MAX_ROUNDS",1):
            self.lab.cycle()
            with self.assertRaises(ValueError): self.lab.cycle()
        with self.assertRaises(ValueError): self.lab.rollback(999)
        with patch.object(ll,"MAX_MEMORIES",1):
            self.lab.remember("note","source")
            with self.assertRaises(ValueError): self.lab.remember("more","source")
    def test_generation(self):
        self.lab.cycle()
        self.assertIsInstance(self.lab.generate("the blue"),str)

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        app=FastAPI()
        app.include_router(make_router(self.tmp.name))
        self.client=TestClient(app)
        self.token="test-only-credential-123456789"
        self.env=patch.dict(os.environ,{"SYNTH_ADMIN_TOKEN":self.token,"SYNTH_DATABASE_URL":"","SYNTH_REQUIRE_POSTGRES":""})
        self.env.start()
        self.headers={"Authorization":"Bearer "+self.token}
    def tearDown(self):
        self.client.close()
        self.env.stop()
        self.tmp.cleanup()
    def test_auth_and_dashboard(self):
        self.assertEqual(self.client.get("/lab").status_code,200)
        self.assertIn("Run one learning cycle",self.client.get("/lab").text)
        self.assertEqual(self.client.get("/api/v2/status").status_code,401)
        self.assertEqual(self.client.post("/api/v2/cycle",json={}).status_code,401)
        with patch.dict(os.environ,{"SYNTH_ADMIN_TOKEN":""}):
            self.assertEqual(self.client.post("/api/v2/cycle",headers=self.headers).status_code,503)
        self.assertEqual(self.client.get("/api/v2/status",headers=self.headers).status_code,200)
    def test_private_responses_are_not_cacheable(self):
        for method, path, payload in (
            ("GET", "status", None),
            ("POST", "generate", {"prompt": "the blue"}),
            ("POST", "recall", {"query": "blue"}),
        ):
            args = {"headers": self.headers}
            if payload is not None:
                args["json"] = payload
            response = self.client.request(method, "/api/v2/" + path, **args)
            self.assertEqual(response.status_code, 200)
            self.assertIn("no-store", response.headers["Cache-Control"])
            self.assertIn("private", response.headers["Cache-Control"])
            self.assertIn("Authorization", response.headers["Vary"])

    def test_api_end_to_end(self):
        def post(path,data):
            r=self.client.post("/api/v2/"+path,json=data,headers=self.headers)
            self.assertEqual(r.status_code,200,r.text)
            return r.json()
        start=self.client.get("/api/v2/status",headers=self.headers).json()["active"]
        result=post("cycle",{})
        self.assertTrue(result["accepted"])
        post("memory",{"note":"blue triangle","source":"test operator"})
        self.assertEqual(len(post("recall",{"query":"triangle"})["matches"]),1)
        self.assertIn("continuation",post("generate",{"prompt":"the blue"}))
        self.assertEqual(post("rollback",{"version":start})["active"],start)
        self.assertEqual(len(post("recall",{"query":"triangle"})["matches"]),1)
    def test_required_postgres_fails_closed(self):
        with patch.dict(os.environ, {"SYNTH_REQUIRE_POSTGRES":"1"}):
            response = self.client.get("/api/v2/status",headers=self.headers)
        self.assertEqual(response.status_code,503)
        self.assertFalse((Path(self.tmp.name)/"synth_lab_v2.sqlite3").exists())

    def test_postgres_connection_failure_fails_closed(self):
        with patch.dict(os.environ, {"SYNTH_DATABASE_URL":"postgresql://invalid:dummy@localhost:1/db"}):
            response = self.client.get("/api/v2/status",headers=self.headers)
        self.assertEqual(response.status_code,503)
        self.assertNotIn("dummy",response.text)
        self.assertFalse((Path(self.tmp.name)/"synth_lab_v2.sqlite3").exists())

    def test_invalid_inputs(self):
        for path,data in [("memory",{"note":" ","source":"test"}),("recall",{"query":""}),("rollback",{"version":0}),("generate",{"prompt":"x"*301})]:
            self.assertEqual(self.client.post("/api/v2/"+path,json=data,headers=self.headers).status_code,422)
        self.assertEqual(self.client.post("/api/v2/rollback",json={"version":999},headers=self.headers).status_code,404)

if __name__=="__main__":
    unittest.main()

