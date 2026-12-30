# OpenOps AI

OpenOps AI is an early-stage, open-source multi-model AI orchestration API built with FastAPI.

It routes prompts to configured AI providers and returns available provider responses.

## Current capabilities

- FastAPI health, routing, and chat endpoints.
- Groq integration, the only provider that is active now.
- OpenAI and Anthropic adapters, included but not switched on.
- Basic prompt classification and provider selection.
- Optional multi-provider comparison requests.
- Asynchronous provider requests.
- Configurable request and provider concurrency limits.
- Bounded retries for selected provider failures.
- Provider response metadata, including token usage when supplied.
- Automated tests.

## Important limitations

OpenOps AI is an early-stage MVP, not a production-ready autonomous agent.

- Response selection uses the first successful non-empty provider response. It does not independently assess semantic quality.
- Responses are not independently fact-checked or verified.
- Cost calculation is unavailable because no verified pricing table is configured.
- Concurrency limits apply within one application process, not across distributed instances.
- Provider calls require valid API credentials and configured model names.
- Provider availability, rate limits, and model behavior depend on external providers.

Do not treat selected responses as guaranteed to be correct.

## Requirements

- Python 3.12 or newer.
- Credentials for whichever provider or providers you intend to use.

## Installation

Clone the repository:

    git clone https://github.com/kenivans/openops-ai.git
    cd openops-ai

Create a virtual environment:

    py -3.12 -m venv .venv

Activate it in PowerShell:

    .\.venv\Scripts\Activate.ps1

Install the project and development dependencies:

    python -m pip install -e ".[dev]"

## Configuration

Copy the example environment file:

    Copy-Item .env.example .env

Add your provider credentials and model identifiers to `.env`.

Never commit `.env` or expose API keys.

## Run the API

    uvicorn openops.main:app --reload

API documentation:

    http://127.0.0.1:8000/docs

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Health check |
| POST | `/v1/route` | Classify a prompt and suggest providers |
| POST | `/v1/chat` | Execute configured provider requests |

## Run tests

    python -m pytest -q
    python -m ruff check src tests
    python -m pip check

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Empty | Groq API credential. Required for `/v1/chat` |
| `GROQ_MODEL` | Empty | Groq model identifier. Required for `/v1/chat` |
| `OPENOPS_API_KEYS` | Empty | Comma-separated keys that callers must send. Required in production |
| `OPENAI_API_KEY` | Empty | OpenAI API credential |
| `OPENAI_MODEL` | Empty | OpenAI model identifier |
| `ANTHROPIC_API_KEY` | Empty | Anthropic API credential |
| `ANTHROPIC_MODEL` | Empty | Anthropic model identifier |
| `OPENOPS_MAX_PARALLEL_MODELS` | 2 | Provider concurrency limit |
| `OPENOPS_MAX_REQUESTS` | 10 | Concurrent request limit |

## Security and production readiness

Keep credentials outside source control. Before production deployment, the project needs an independent security review, deployment hardening, authentication, rate limiting, observability, and appropriate operational controls.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
