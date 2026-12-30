"""Admin-only endpoints and dashboard for the bounded learning lab."""
import hmac
import os
from pathlib import Path
from threading import Lock
from fastapi import APIRouter, Depends, Header, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from learning_lab import Lab
from postgres_lab import PostgresLab, StorageUnavailable

def require_admin(response: Response, authorization: str = Header(default="")):
    secret = os.getenv("SYNTH_ADMIN_TOKEN", "")
    if len(secret) < 24:
        raise HTTPException(503, "Configure a SYNTH_ADMIN_TOKEN of at least 24 characters.")
    if not hmac.compare_digest(authorization.encode(), ("Bearer " + secret).encode()):
        raise HTTPException(401, "Administrator token required.")
    # Do not allow an edge cache to store operator-only data.
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["Vary"] = "Authorization"

class MemoryInput(BaseModel):
    note: str = Field(min_length=1, max_length=2000)
    source: str = Field(min_length=1, max_length=200)

class RecallInput(BaseModel):
    query: str = Field(min_length=1, max_length=200)

class PromptInput(BaseModel):
    prompt: str = Field(default="", max_length=300)

class RollbackInput(BaseModel):
    version: int = Field(ge=1)

def make_router(data_dir):
    router = APIRouter()
    lab = None
    init_lock = Lock()
    run_lock = Lock()

    def get_lab():
        nonlocal lab
        with init_lock:
            if lab is None:
                dsn = os.getenv("SYNTH_DATABASE_URL", "").strip()
                if dsn:
                    try:
                        lab = PostgresLab(dsn)
                    except Exception:
                        # Never leak connection credentials or silently use an ephemeral DB.
                        raise HTTPException(503, "PostgreSQL storage unavailable; verify configuration.") from None
                elif os.getenv("SYNTH_REQUIRE_POSTGRES", "").lower() in ("1", "true", "yes"):
                    raise HTTPException(503, "Configure SYNTH_DATABASE_URL for persistent storage.")
                else:
                    lab = Lab(Path(data_dir)/"synth_lab_v2.sqlite3")
        return lab

    def invoke(method, *args):
        try:
            return getattr(get_lab(), method)(*args)
        except StorageUnavailable:
            raise HTTPException(503, "PostgreSQL storage unavailable; retry later.") from None

    @router.get("/lab", response_class=HTMLResponse)
    def dashboard():
        return (Path(__file__).parent/"lab.html").read_text(encoding="utf-8")

    @router.get("/api/v2/status", dependencies=[Depends(require_admin)])
    def status():
        store = get_lab()
        result = invoke("status")
        result["storage"] = "postgresql" if isinstance(store, PostgresLab) else "sqlite"
        return result

    @router.post("/api/v2/cycle", dependencies=[Depends(require_admin)])
    def cycle():
        if not run_lock.acquire(blocking=False):
            raise HTTPException(409, "A training cycle is already active.")
        try:
            return invoke("cycle")
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            run_lock.release()

    @router.post("/api/v2/rollback", dependencies=[Depends(require_admin)])
    def rollback(req: RollbackInput):
        if not run_lock.acquire(blocking=False):
            raise HTTPException(409, "Training is active.")
        try:
            return invoke("rollback", req.version)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        finally:
            run_lock.release()

    @router.post("/api/v2/memory", dependencies=[Depends(require_admin)])
    def remember(req: MemoryInput):
        if not req.note.strip() or not req.source.strip():
            raise HTTPException(422, "Note and source must not be blank.")
        try:
            return invoke("remember", req.note.strip(), req.source.strip())
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/api/v2/recall", dependencies=[Depends(require_admin)])
    def recall(req: RecallInput):
        if not req.query.strip():
            raise HTTPException(422, "Query must not be blank.")
        return {"matches": invoke("recall", req.query.strip())}

    @router.post("/api/v2/generate", dependencies=[Depends(require_admin)])
    def generate(req: PromptInput):
        return {"continuation": invoke("generate", req.prompt)}

    return router

