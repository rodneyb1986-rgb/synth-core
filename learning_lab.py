"""Bounded, original CPU-only statistical learner. Independent of legacy GRU."""
import hashlib
import json
import math
import random
import sqlite3
from contextlib import contextmanager
from pathlib import Path

WORDS = ["amber", "blue", "green", "red", "silver", "white"]
SHAPES = ["circle", "square", "triangle", "star", "cube", "ring"]
VERBS = ["follows", "precedes", "matches", "crosses"]
MAX_ROUNDS = 60
MAX_MEMORIES = 250
BATCH = 96
ORDERS = (1, 2, 3)
VOCAB = set(WORDS + SHAPES + VERBS + ["<s>", "</s>", "the", "when", "then", "and", "moves", "stays", "near", "far", "if", "is", "not"])
BENCHMARK_VERSION = "synthetic-patterns-v1"


def dataset(level, split, count, seed):
    """Hash partitions complete examples, not individual tokens."""
    rng = random.Random(seed)
    result, seen = [], set()
    wanted = {"train": range(0, 6), "validation": range(6, 8), "test": range(8, 9), "audit": range(9, 10)}[split]
    for _ in range(count * 200):
        a, b, c = rng.choices(WORDS, k=3)
        x, y, z = rng.choices(SHAPES, k=3)
        v = rng.choice(VERBS)
        if level == 1:
            line = f"the {a} {x} {v} the {b} {y}"
        elif level == 2:
            line = f"when the {a} {x} moves then the {b} {y} stays near the {c} {z}"
        else:
            line = f"if the {a} {x} is near the {b} {y} then the {c} {z} is not far"
        bucket = int(hashlib.sha256(line.encode()).hexdigest(), 16) % 10
        if bucket in wanted and line not in seen:
            seen.add(line)
            result.append(line)
            if len(result) == count:
                return result
    raise RuntimeError("Could not construct disjoint benchmark partition")


def blank():
    return {"counts": {}, "order": 1, "level": 1, "round": 0}


def contexts(tokens, order):
    history = ["<s>"] * 3
    for token in tokens + ["</s>"]:
        yield [" ".join(history[-k:]) if k else "" for k in range(order + 1)], token
        history.append(token)


def fit(model, lines):
    for line in lines:
        for keys, token in contexts(line.split(), 3):
            for key in keys:
                row = model["counts"].setdefault(key, {})
                row[token] = row.get(token, 0) + 1


def distribution(model, keys):
    # Backoff; smoothing prevents undefined loss on unseen sequences.
    counts = model["counts"]
    row = next((counts[k] for k in reversed(keys) if k in counts), {})
    total = sum(row.values()) + 0.5 * len(VOCAB)
    return {word: (row.get(word, 0) + 0.5) / total for word in sorted(VOCAB)}


def evaluate(model, split):
    per_level = {}
    for level in (1, 2, 3):
        n = good = 0
        loss = 0.0
        for line in dataset(level, split, 48, 8123 + level):
            for keys, token in contexts(line.split(), model["order"]):
                p = distribution(model, keys)
                loss -= math.log(p[token])
                good += max(p, key=p.get) == token
                n += 1
        per_level[str(level)] = {"loss": round(loss / n, 6), "accuracy": round(good / n, 6), "tokens": n}
    return {"version": BENCHMARK_VERSION, "split": split, "levels": per_level,
            "loss": round(sum(v["loss"]*v["tokens"] for v in per_level.values())/sum(v["tokens"] for v in per_level.values()), 6)}


def generate(model, prompt, n=24):
    words = prompt.lower().split()[-30:]
    history = ["<s>"] * 3 + words
    output = []
    for _ in range(n):
        keys = [""] + [" ".join(history[-k:]) for k in range(1, model["order"]+1)]
        p = distribution(model, keys)
        token = max(p, key=p.get)
        if token in ("</s>", "<s>"):
            break
        output.append(token)
        history.append(token)
    return " ".join(output)


class Lab:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def initialize(self):
        with self.connect() as db:
            self.create_schema(db)
            self.lock(db)
            if not db.execute("SELECT 1 FROM state WHERE key='active'").fetchone():
                model = blank()
                metrics = {"validation": evaluate(model, "validation"), "test": evaluate(model, "test"), "audit": evaluate(model, "audit")}
                version = db.execute("INSERT INTO versions(model,metrics) VALUES(?,?) RETURNING id", (json.dumps(model), json.dumps(metrics))).fetchone()["id"]
                db.execute("INSERT INTO state VALUES('active',?)", (version,))

    def create_schema(self, db):
        db.executescript("""
            CREATE TABLE IF NOT EXISTS versions(id INTEGER PRIMARY KEY, parent INTEGER, model TEXT NOT NULL, metrics TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS trials(id INTEGER PRIMARY KEY, parent INTEGER NOT NULL, accepted INTEGER NOT NULL, report TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS memory(id INTEGER PRIMARY KEY, note TEXT NOT NULL, source TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
            """)
    def lock(self, db):
        db.execute("BEGIN IMMEDIATE")

    def match_sql(self):
        return "instr(lower(note),lower(?))>0"

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def active(self, db):
        row = db.execute("SELECT versions.* FROM versions JOIN state ON versions.id=state.value WHERE state.key='active'").fetchone()
        return row["id"], json.loads(row["model"]), json.loads(row["metrics"])

    def status(self):
        with self.connect() as db:
            version, model, metrics = self.active(db)
            history = [dict(r) for r in db.execute("SELECT id,parent,created,metrics FROM versions ORDER BY id DESC LIMIT 60")]
            for row in history:
                row["metrics"] = json.loads(row["metrics"])
            recent = [dict(r) for r in db.execute("SELECT id,parent,accepted,created,report FROM trials ORDER BY id DESC LIMIT 10")]
            for row in recent:
                row["report"] = json.loads(row["report"])
            return {"active": version, "level": model["level"], "order": model["order"], "metrics": metrics,
                    "rounds": db.execute("SELECT count(*) AS n FROM trials").fetchone()["n"], "max_rounds": MAX_ROUNDS,
                    "memory_count": db.execute("SELECT count(*) AS n FROM memory").fetchone()["n"],
                    "checkpoints": history, "recent_trials": recent}

    def cycle(self):
        with self.connect() as db:
            self.lock(db)
            trial = db.execute("SELECT count(*) AS n FROM trials").fetchone()["n"]
            if trial >= MAX_ROUNDS:
                raise ValueError("Training budget exhausted; review existing results.")
            parent, model, metrics = self.active(db)
            level = model["level"]
            train = [line for tier in range(1, level+1) for line in dataset(tier, "train", BATCH, 20000 + trial)]
            fit(model, train)
            candidates = []
            for order in ORDERS:
                model["order"] = order
                candidates.append((evaluate(model, "validation"), order))
            validation, order = min(candidates, key=lambda c: (c[0]["loss"], c[1]))
            model["order"] = order
            test = evaluate(model, "test")
            old_v, old_t = metrics["validation"], metrics["test"]
            # Strict aggregate improvement plus bounded per-level regression.
            accepted = validation["loss"] < old_v["loss"] - 0.0001 and test["loss"] < old_t["loss"] - 0.0001
            accepted = accepted and all(test["levels"][k]["loss"] <= old_t["levels"][k]["loss"] + 0.15 for k in ("1","2","3"))
            model["round"] = trial + 1
            # Difficulty follows prior validation, not the held-out test accuracy.
            if validation["levels"][str(level)]["accuracy"] >= 0.40:
                model["level"] = min(3, level + 1)
            report = {"accepted": accepted, "trained_level": level, "examples": len(train), "selected_order": order,
                      "candidates": [{"order": o, "validation_loss": m["loss"]} for m,o in candidates],
                      "before": metrics, "after": {"validation": validation, "test": test, "audit": evaluate(model, "audit")}, "active": parent}
            if accepted:
                version = db.execute("INSERT INTO versions(parent,model,metrics) VALUES(?,?,?) RETURNING id",
                                    (parent, json.dumps(model), json.dumps(report["after"]))).fetchone()["id"]
                report["active"] = version
                db.execute("UPDATE state SET value=? WHERE key='active'", (version,))
            db.execute("INSERT INTO trials(parent,accepted,report) VALUES(?,?,?)", (parent,int(accepted),json.dumps(report)))
            return report

    def rollback(self, version):
        with self.connect() as db:
            self.lock(db)
            if not db.execute("SELECT 1 FROM versions WHERE id=?", (version,)).fetchone():
                raise ValueError("Unknown checkpoint")
            db.execute("UPDATE state SET value=? WHERE key='active'", (version,))
            return {"active": version}

    def remember(self, note, source):
        with self.connect() as db:
            self.lock(db)
            if db.execute("SELECT count(*) AS n FROM memory").fetchone()["n"] >= MAX_MEMORIES:
                raise ValueError("Memory capacity reached")
            version = db.execute("INSERT INTO memory(note,source) VALUES(?,?) RETURNING id", (note,source)).fetchone()["id"]
            return {"id": version, "verification": "user-supplied, unverified"}

    def recall(self, query):
        with self.connect() as db:
            return [dict(r) for r in db.execute(f"SELECT id,note,source,created FROM memory WHERE {self.match_sql()} ORDER BY id DESC LIMIT 20", (query,))]

    def generate(self, prompt):
        with self.connect() as db:
            _, model, _ = self.active(db)
            return generate(model, prompt)
