# Country Information AI Agent

A production-grade AI agent that answers natural language questions about countries using [LangGraph](https://github.com/langchain-ai/langgraph) and the [REST Countries API](https://restcountries.com).

## Architecture

```
User Query
    │
    ▼
[Node 1: Intent Identification]
  └─ LLM extracts country name + requested fields
  └─ Detects ambiguity (e.g. "Congo", "Korea")
    │
    ├─── No country / off-topic ───► [Node 3: Synthesize]
    │                                        │
    ▼                                        │
[Node 2: Tool Invocation]                    │
  └─ Calls REST Countries API                │
  └─ Maps response to typed schema           │
  └─ Handles 404, timeouts, partial data     │
    │                                        │
    └────────────────────────────────────────┘
                        │
                        ▼
              [Node 3: Answer Synthesis]
                └─ LLM generates grounded answer
                └─ Handles all error states
                        │
                        ▼
                   Final Answer
```

## Agent Flow

Three mandatory LangGraph nodes with conditional routing:

| Node | Responsibility |
|------|---------------|
| `intent` | Extract country + data fields from free-text query using structured LLM output |
| `tool_invoke` | Fetch country data from REST Countries API with retry and timeout handling |
| `synthesize` | Generate a grounded natural language answer (handles all terminal paths including errors) |

**Conditional edges:**
- If `intent` finds no country or an off-topic query → skip API, go directly to `synthesize`
- If `intent` finds an ambiguous country → proceed to API with best guess, note ambiguity in answer
- `tool_invoke` → `synthesize` unconditionally (synthesizer reads error state to tailor response)

## Graceful Error Handling

| Scenario | Behavior |
|----------|----------|
| Misspelled country | "I couldn't find a country named X. Did you mean Y?" |
| Partial data (no capital/currency for territory) | Answers with available fields, notes what's missing |
| Ambiguous name ("Congo", "Korea") | Answers for most likely interpretation, acknowledges ambiguity |
| API timeout / unavailable | "I'm having trouble reaching the data source. Please try again." |
| Off-topic question | Explains what kinds of questions the agent can answer |

## Tech Stack

- **Agent framework**: LangGraph 1.x
- **LLM**: Gemini 2.0 Flash (via Google AI) — used for intent extraction and answer synthesis
- **Data source**: [REST Countries API v3.1](https://restcountries.com) (no auth required)
- **Web framework**: FastAPI with async/await throughout
- **HTTP client**: httpx with connection pooling and tenacity retry
- **Configuration**: pydantic-settings (env-driven, 12-factor)
- **Logging**: structlog with JSON renderer for production, console renderer for development

## Quick Start

### Prerequisites

- Python 3.11+
- A [Google AI API key](https://aistudio.google.com/apikey)

### Run locally

```bash
# 1. Clone and enter the repo
git clone <repo-url>
cd country-info-ai-agent

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your API key
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=your-key-here

# 5. Start the server
uvicorn app.main:app --reload

# 6. Open the chat UI
open http://localhost:8000
```

The interactive chat UI is available at `http://localhost:8000`.
API docs (Swagger) are at `http://localhost:8000/docs`.

### Run with Docker

```bash
docker build -t country-info-agent .
docker run -p 8000:8000 -e GOOGLE_API_KEY=your-key country-info-agent
```

## API

### `POST /api/chat`

```json
// Request
{ "query": "What languages are spoken in Switzerland?" }

// Response
{
  "answer": "Switzerland has four official languages: German (~63%), French (~23%), Italian (~8%), and Romansh (~0.5%).",
  "country": "Switzerland",
  "had_error": false,
  "request_id": "a1b2c3d4-..."
}
```

### `GET /health` — liveness probe (no external calls)
### `GET /health/ready` — readiness probe (checks upstream API)

## Configuration

All settings are environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_API_KEY` | required | Your Google AI API key |
| `MODEL_ID` | `gemini-2.0-flash` | Gemini model to use |
| `LOG_FORMAT` | `console` | `json` for production, `console` for development |
| `COUNTRIES_API_TIMEOUT_READ` | `10.0` | Read timeout in seconds |
| `COUNTRIES_API_MAX_RETRIES` | `2` | Retry attempts on network errors |

## Deploy to Render

1. Fork this repository
2. Create a new Web Service on [Render](https://render.com)
3. Connect your GitHub repo — Render auto-detects `render.yaml`
4. Set `GOOGLE_API_KEY` in the Render environment variables dashboard
5. Deploy

## Running Tests

```bash
pip install pytest pytest-asyncio pytest-httpx
pytest tests/ -v
```

## Known Limitations and Trade-offs

**Limitations:**
- Country name normalization depends on the LLM — unusual spellings or very obscure territories may not resolve
- REST Countries API data may lag for very recent geopolitical changes
- No conversation history — each question is answered independently (stateless by design)
- Ambiguous names like "Congo" are handled by best-guess, not interactive clarification

**Design trade-offs:**
- **Stateless**: No session storage keeps the service horizontally scalable; trade-off is no conversation context across turns
- **Two LLM calls per request**: Intent extraction + synthesis are separate, making each step independently testable and debuggable; a single call would be cheaper but harder to reason about
- **haiku over sonnet**: Fast and cheap enough for this structured task; intent extraction uses `with_structured_output` which is deterministic regardless of model size
- **No streaming**: The endpoint returns a complete response for simplicity; SSE streaming would improve perceived latency but complicates the client contract
