# SYNTH Core 0.1

An experimental, original character-level neural learner initialized from random weights. It does **not** use pretrained model weights or an external LLM.

## Important
This is a tiny language-pattern experiment, not general intelligence or a capable chatbot. It learns character sequences from text and generates continuations. It does not currently have semantic understanding, broad reasoning, or human-like self-awareness.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```
Open http://127.0.0.1:8000

## Train
Paste a text corpus into the Train box. Start with 100 steps. The model saves its checkpoint in `data/synth_checkpoint.pt`.

## Render
1. Create a GitHub repository and upload these files.
2. Create a Render Web Service from the repository.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. For persistent model weights, configure a persistent disk and set `SYNTH_DATA_DIR` to its mount path.

Render free services may sleep and do not guarantee persistent local files. Verify current Render pricing and disk availability before choosing a paid plan.

## API
- `GET /api/status`
- `POST /api/train` with `{ "text": "...", "steps": 100 }`
- `POST /api/generate` with `{ "prompt": "SYNTH: ", "max_chars": 250 }`

## Safety and deployment
Do not expose an unrestricted training endpoint publicly in a production deployment. Add authentication, request limits, and secure storage before public use.


## SYNTH Core 2.0 — isolated learning lab

Open `/lab` for an additional CPU-only, original statistical learner. The legacy GRU and its checkpoint/corpus paths remain in place. The lab does **not** train or promote the GRU; it learns word-level transition counts from synthetic examples and tests three context lengths. It is not an LLM or general intelligence. No external model or API is used.

- Three curriculum levels; promotion uses validation accuracy (40% next-token accuracy on the current synthetic tier).
- Disjoint whole-example hash partitions for training, validation, regression gate (called "test" in API), and audit. Candidate selection uses validation loss; promotion requires lower aggregate validation and gate loss and limits per-tier gate regression. The audit set is reported only, not used for acceptance. Repeated benchmarks should not be interpreted as unbiased real-world intelligence scores.
- One manually triggered cycle compares three bounded candidate orders, with up to 288 training examples. A hard lifetime limit of 60 trials avoids unbounded resource use; retraining cannot reset this budget.
- SQLite transactions store accepted checkpoint snapshots, trial results, active version, and sourced user notes; rejected trials do not alter the active model. Rollback changes the active pointer only; no history is deleted. Notes are unverified and searchable, not injected into the model or used as benchmark examples.
- Admin access: set a strong random `SYNTH_ADMIN_TOKEN` (minimum 24 characters) as a secret. The UI asks for it in memory only. Missing token disables protected operations; wrong tokens fail. Legacy train/generate now also require the bearer token, legacy training is capped at 500 steps, and incompatible vocabulary changes are refused instead of silently resetting weights. The legacy checkpoint is replaced atomically; a failed legacy checkpoint load blocks retraining.
- Existing data: `SYNTH_DATA_DIR` defaults to the repository's data directory, unchanged from v0.1. The new `synth_lab_v2.sqlite3` is separate from `synth_checkpoint.pt` and `training.txt`. SQLite survives process restarts **only when the same files survive**. Render persistence across deploys is not guaranteed without an existing persistent volume. Before approval/deployment, verify the mount and securely copy existing files off the service. Stop if backup/persistent storage cannot be verified; do not provision paid storage without explicit authorization.

### Development tests
```
pip install -r requirements.txt
pip install httpx
python -m unittest -v test_learning_lab
```
The standard-library test suite exercises real FastAPI requests using the test-only httpx dependency, authorization, data validation, partition isolation, 8 learning cycles, checkpoint rollback, restart persistence and rejection. It does not require torch. The legacy GRU requires torch and needs a separate full-app smoke test with a temporary data folder before deployment.

### Deployment review checklist
1. Keep the branch isolated from the Render main branch and do not enable paid previews.
2. Verify existing checkpoint/corpus and storage mount; make a secure offline backup before any restart.
3. Reproduce tests with production dependency versions, smoke-test full app and legacy GRU on disposable data, verify the dashboard in browser.
4. Set the admin secret privately; check the SQLite data directory is the confirmed durable mount. Do not change or create hosting resources without approval.
5. Only after owner approval, merge the reviewed branch; confirm Render rollout, verify status and check data preservation. Roll back code deploy if the service fails; preserve the SQLite and legacy files independently.

### Optional PostgreSQL persistence (Neon)
For a new lab installation, set **SYNTH_DATABASE_URL** privately in Render to the PostgreSQL connection string from the intended Neon branch. Set **SYNTH_REQUIRE_POSTGRES=1** to prevent an unintended fallback to ephemeral SQLite. Keep **SYNTH_ADMIN_TOKEN** configured as a strong secret. Do not commit any of these credentials. The database role needs privileges to create the isolated `synth_core_v2` schema and its tables. Connections use TLS and bounded timeouts. The learning lab initializes its own schema on first authenticated use and never drops or overwrites unrelated tables.

When the lab connects, the dashboard reports PostgreSQL as its storage backend. Test one learning cycle, memory storage/recall, checkpoint rollback, and persistence through a service restart before declaring the integration live. The PostgreSQL implementation shares the tested learning algorithm and uses transaction-scoped advisory locks to serialize writes. Local SQLite is still supported for development. There is no automatic migration of a previously populated SQLite lab or of legacy GRU checkpoints/corpus; these remain separate files. PostgreSQL persistently stores the v2 learning model and its memory/checkpoint history, not the old GRU. Do not configure a live database until its branch and role are verified. Stay within the free plan's limits and do not enable paid features.
