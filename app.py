import os
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends
from lab_api import make_router, require_admin
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).parent
DATA_DIR = Path(os.getenv("SYNTH_DATA_DIR", APP_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT = DATA_DIR / "synth_checkpoint.pt"
CORPUS = DATA_DIR / "training.txt"
TRAIN_LOCK = threading.Lock()

app = FastAPI(title="SYNTH Core 2.0", description="Legacy GRU and separate bounded learning lab.")
app.include_router(make_router(DATA_DIR))

# Health checks and the statistical lab never need to import PyTorch.
# Keep the same legacy checkpoint path and load it on the first authorized request.
synth = None

def get_synth():
    """Must be called while holding TRAIN_LOCK."""
    global synth
    if synth is None:
        from legacy_model import Synth
        synth = Synth(CHECKPOINT)
    return synth

class TrainRequest(BaseModel):
    text: Optional[str] = Field(default=None, max_length=100000)
    steps: int = Field(default=100, ge=1, le=500)

class GenerateRequest(BaseModel):
    prompt: str = Field(default="SYNTH: ", max_length=1000)
    max_chars: int = Field(default=250, ge=1, le=1000)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)

@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse("""
<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SYNTH Core</title><style>
body{font-family:system-ui;background:#0b1020;color:#eef2ff;max-width:850px;margin:30px auto;padding:18px}
.card{background:#151d32;border:1px solid #283553;border-radius:14px;padding:18px;margin:14px 0}
textarea,input{box-sizing:border-box;width:100%;background:#0b1020;color:#fff;border:1px solid #394967;border-radius:8px;padding:12px}
button{background:#4d8dff;color:white;border:0;border-radius:8px;padding:12px 18px;margin-top:10px;font-weight:700}
pre{white-space:pre-wrap;overflow-wrap:anywhere}.muted{color:#aab8d4}
</style></head><body><h1>SYNTH Core — Legacy GRU</h1><p><a style="color:#9fe7bc" href="/lab">Open 2.0 learning lab</a></p><label>Administrator token</label><input id="token" type="password" autocomplete="off">
<p class="muted">Original character-level neural network. Random initialization; no pretrained model.</p>
<div class="card"><h2>Train</h2><p>Paste a text corpus (at least a few hundred characters).</p>
<textarea id="corpus" rows="8" placeholder="Training text goes here..."></textarea>
<label>Training steps (100–500; existing vocabulary only)</label><input id="steps" type="number" value="100" min="1" max="500">
<button onclick="train()">Train SYNTH</button><pre id="trainout"></pre></div>
<div class="card"><h2>Generate</h2><input id="prompt" value="SYNTH: "><button onclick="generate()">Generate text</button><pre id="out"></pre></div>
<div class="card"><h2>Status</h2><button onclick="status()">Refresh status</button><pre id="status"></pre></div>
<script>
async function train(){let t=document.getElementById('corpus').value;let s=Number(document.getElementById('steps').value);
document.getElementById('trainout').textContent='Training…';
let r=await fetch('/api/train',{method:'POST',headers:{'Content-Type':'application/json','Authorization':'Bearer '+document.getElementById('token').value},body:JSON.stringify({text:t,steps:s})});
document.getElementById('trainout').textContent=await r.text();}
async function generate(){let p=document.getElementById('prompt').value;let r=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json','Authorization':'Bearer '+document.getElementById('token').value},body:JSON.stringify({prompt:p,max_chars:300})});let j=await r.json();document.getElementById('out').textContent=j.text||j.detail;}
async function status(){let r=await fetch('/api/status');document.getElementById('status').textContent=JSON.stringify(await r.json(),null,2);}
status();
</script></body></html>
""")

@app.get("/api/status")
def status():
    current = synth
    # Do not load or train a model in a public liveness request.
    return {"name":"SYNTH Core 0.1","model_initialized":current is not None and current.model is not None,
            "vocabulary_size":len(current.vocab) if current is not None else 0,
            "training_steps":current.steps if current is not None else 0,
            "last_loss":current.loss if current is not None else None,
            "checkpoint_load_failed":current.checkpoint_error if current is not None else False,
            "legacy_loaded":current is not None, "checkpoint_available":CHECKPOINT.is_file(),
            "device":"CPU","pretrained_weights":False}

@app.post("/api/train", dependencies=[Depends(require_admin)])
def train(req: TrainRequest):
    text = req.text
    if not text and CORPUS.exists():
        text = CORPUS.read_text(encoding="utf-8")
    if not text:
        raise HTTPException(400, "Provide training text in the request.")
    with TRAIN_LOCK:
        try:
            current = get_synth()
            loss = current.train(text, steps=req.steps)
            CORPUS.with_suffix(".tmp").write_text(text, encoding="utf-8")
            os.replace(CORPUS.with_suffix(".tmp"), CORPUS)
            return {"status":"trained","steps_total":current.steps,"last_loss":loss,"checkpoint_saved":True}
        except Exception as exc:
            raise HTTPException(400, str(exc))

@app.post("/api/generate", dependencies=[Depends(require_admin)])
def generate(req: GenerateRequest):
    try:
        with TRAIN_LOCK:
            if synth is None and not CHECKPOINT.is_file():
                raise ValueError("SYNTH has not been trained yet.")
            return {"text":get_synth().generate(req.prompt, req.max_chars, req.temperature)}
    except Exception as exc:
        raise HTTPException(400, str(exc))


