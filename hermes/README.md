# Hermes

Ask questions about your research library in plain language. Hermes connects
**R Discovery → Zotero → Claude**: papers you save in R Discovery sync into
your Zotero library, Hermes ingests their PDFs into a local vector database,
and Claude answers your questions grounded in — and cited against — the
actual text of your papers.

```text
R Discovery ──sync──▶ Zotero library ──Hermes sync──▶ ChromaDB (local)
                                                          │
                        your question ──▶ retrieval ──▶ Claude ──▶ cited answer
```

Everything except the AI provider's API call runs locally: PDFs, embeddings,
and the search index never leave your machine.

## Setup

Requires Python 3.10+.

```bash
cd hermes
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env            # then fill in your keys
```

You need Zotero credentials plus one AI-provider key in `.env`:

- `ZOTERO_API_KEY` / `ZOTERO_USER_ID` — from
  [zotero.org/settings/keys](https://www.zotero.org/settings/keys)
  (read access is enough)
- `ANTHROPIC_API_KEY` — required with `AI_PROVIDER=claude` (the default); from
  the [Anthropic Console](https://platform.claude.com/)
- `OPENAI_API_KEY` — required only with `AI_PROVIDER=openai` (also uncomment
  `openai` in `requirements.txt`)

In R Discovery, enable Zotero sync (Profile → Integrations) so saved papers
land in your Zotero library automatically. Zotero must be set to store PDF
attachments (the default) — linked-file attachments on your own disk can't be
fetched through the API.

## Usage

**1. Ingest your library** (run any time; it only processes new or changed
items, tracked by Zotero library version — no papers are ever missed between
runs):

```bash
python scripts/process_new_papers.py
```

Re-ingest everything after changing chunking/embedding settings:

```bash
python scripts/process_new_papers.py --rebuild
```

**2. Ask questions:**

```bash
python scripts/ask_question.py "What evidence links X to Y?"
```

Answers cite numbered excerpts, and each source is listed with paper title,
section, and page.

**3. Or run the API:**

```bash
uvicorn app.api:app --reload
```

| Endpoint | Method | Description |
|---|---|---|
| `/ask` | POST | `{"question": "...", "top_k": 5}` → answer + cited sources |
| `/sync` | POST | Start a background sync (`?rebuild=true` to re-ingest everything); returns 409 if one is already running |
| `/sync/status` | GET | Whether a sync is running, plus the last sync report |
| `/papers` | GET | All ingested papers |
| `/health` | GET | Liveness check |

Interactive docs at `http://127.0.0.1:8000/docs` once running.

## How it works

| Stage | Module | Notes |
|---|---|---|
| Sync | `app/services/zotero.py` | Version-based incremental sync; downloads stored PDF attachments via the Zotero API |
| Parse | `app/services/pdf_engine.py` | Heading-aware section extraction with page numbers; drops references/acknowledgements |
| Chunk | `app/services/chunker.py` | 150-word chunks with 30-word overlap (sized to the embedding model's 256-token limit at ~1.3–1.6 tokens/word) |
| Index | `app/services/vector_store.py` | ChromaDB (cosine) with sentence-transformers embeddings; upserts so updated papers replace their old chunks |
| Answer | `app/providers/` | Claude by default (`claude-opus-4-8`); pluggable — set `AI_PROVIDER=openai` for OpenAI |

State lives in a small SQLite database (`hermes.db`): which papers were
processed at which Zotero version, plus the library sync cursor. If some
papers fail during a sync, the cursor is not advanced — the next run retries
only the failures.

## Roadmap

- Web UI on top of the API
- Scheduled background sync
- Smarter section parsing (GROBID)
- Local LLM provider
