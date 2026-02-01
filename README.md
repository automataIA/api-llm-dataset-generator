# Synthetic Dataset Generation Service for FunctionGemma

A comprehensive service for extracting API schemas from online sources and generating synthetic training datasets for FunctionGemma function calling.

## Features

### Core Features
- **API Schema Extraction**: Automatically extract OpenAPI/Swagger schemas from API URLs
- **2-Phase LLM Generation**: LLM generates realistic parameter pools, then template engine creates queries
- **Contextual Value Generation**: Values match API domain (Pet Store → "Whiskers", E-commerce → "electronics")
- **FastAPI REST API**: Full-featured REST API for all operations
- **CLI Interface**: Command-line interface for batch processing

### Resilience & Reliability (NEW ✨)
- **Connection Pooling**: Shared HTTP client with configurable connection limits (100 max, 20 keepalive)
- **Retry Logic**: Automatic retry with exponential backoff (3 attempts, 1-10s)
- **Circuit Breaker**: Fail-fast pattern to prevent cascading failures (opens after 5 failures, 60s recovery)
- **Smart Timeouts**: Configurable timeouts for connect, read, write, and pool operations

### 2-Phase Generation Architecture (NEW ✨)
- **Phase 1: Parameter Pool**: LLM analyzes API context and generates realistic parameter values
- **Phase 2: Template Engine**: Combines patterns with pool values to create diverse queries
- **Contextual Values**: Generated values match API domain (e.g., "Whiskers", "Max" for Pet Store)
- **No Hardcoded Fallbacks**: LLM required for generation (blocks with clear error if unavailable)

### Quality & Observability (NEW ✨)
- **Prometheus Metrics**: `/metrics` endpoint for monitoring with Prometheus/Grafana
- **Structured Logging**: JSON logging with structlog for production environments
- **BFCL Evaluation**: Berkeley Function Calling Leaderboard style quality metrics
- **Generator-Critic Pattern**: LLM-based quality assurance for generated function calls

### Security & Data Quality (NEW ✨)
- **API Key Authentication**: Optional `X-API-Key` header auth (configurable, disabled by default)
- **Rate Limiting**: Configurable request rate limiting via slowapi (default: 10/minute)
- **CORS from Config**: CORS origins configurable via environment variable
- **Input Bounds**: `num_samples` validated with min/max bounds (1–10000)
- **Deduplication**: Automatic dedup of generated samples before writing
- **Provenance Metadata**: Each sample includes `_provenance` with source, model, and timestamp
- **Atomic File Writing**: JSONL files written atomically (temp file + rename) to prevent corruption
- **Validation Before Write**: Each sample validated against required fields before writing

### Template System for Multiple Output Formats (NEW ✨)
- **External Templates**: YAML/JSON templates for defining output formats
- **Pydantic Validation**: Type-safe template loading and validation
- **Multiple Formats**: FunctionGemma, Simple, OpenAI, Custom formats
- **Pluggable Architecture**: Add new formats without code changes
- **CLI Converter**: Convert existing datasets to any format
- **Built-in Templates**: FunctionGemma (Google), Simple (flat), Custom examples
- **See**: [Template System Documentation](TEMPLATE_SYSTEM.md)

## Architecture

```mermaid
---
config:
  theme: neutral
  look: classic
---
flowchart TD
    %% Nodes
    Input[INPUT: OpenAPI Schema<br/>Endpoint: GET /weather<br/>Params: city, country, unit]
    
    subgraph Phase1 [STEP 1: LLM Parameter Pool Generation]
        P1_Script[utility/templates/parameter_pool.py]
        P1_Action[Analyzes API context<br/>Generates realistic values]
        P1_Example[Example: Pet Store → 'Whiskers', 'Max']
        P1_Script --- P1_Action --- P1_Example
    end

    subgraph Phase2 [STEP 2: Template-based Query Generation]
        P2_Script[utility/templates/generator.py]
        P2_Action[Combines templates with pool values]
        P2_Logic[Deduplication & Validation<br/>Provenance Metadata]
        P2_Script --- P2_Action --- P2_Logic
    end

    Output[OUTPUT: Dataset JSONL<br/>original_query, api_spec, expected_json, _provenance]

    %% Edges
    Input --> Phase1
    Phase1 --> Phase2
    Phase2 --> Output

    %% Styles
    %% Styles
    style Input fill:#ebf5fb,stroke:#2874a6,stroke-width:2px,color:#1b4f72
    style Output fill:#e9f7ef,stroke:#1e8449,stroke-width:2px,color:#145a32
    style Phase1 fill:#fbfcfc,stroke:#99a3a4,stroke-width:2px,stroke-dasharray: 5 5,color:#333
    style Phase2 fill:#fbfcfc,stroke:#99a3a4,stroke-width:2px,stroke-dasharray: 5 5,color:#333
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd traningdata-llm-generator

# Install dependencies
uv sync

# Install Ollama (REQUIRED for 2-phase generation)
curl https://ollama.ai/install.sh | sh

# Pull the required LLM model
ollama pull mistral-nemo

# Start Ollama service
ollama serve
```

### Dependencies

#### Core Dependencies
- **FastAPI** >= 0.128.0 - Web framework
- **Pydantic-AI** >= 1.44.0 - AI agent framework (for LLM interaction)
- **httpx** >= 0.28.1 - HTTP client
- **PyYAML** >= 6.0.2 - YAML parsing
- **pydantic-settings** >= 2.0.0 - Configuration management
- **Ollama** - Local LLM inference (**REQUIRED** for parameter pool generation)

#### Resilience & Observability (NEW)
- **tenacity** >= 9.0.0 - Retry with exponential backoff
- **aiobreaker** >= 1.2.0 - Circuit breaker pattern
- **structlog** >= 24.1.0 - Structured logging
- **prometheus-client** >= 0.19.0 - Metrics collection

## Usage

### Quick Start (Fastest Way) 🚀

**Fully automated with 2-phase approach (LLM REQUIRED):**

```bash
# CLI - Single command (requires Ollama running)
uv run main.py generate api.yaml -t functiongemma -v 5

# API - Single call
curl -X POST http://localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{"source": "api.yaml", "template": "functiongemma", "variations": 10}'
```

✅ **The service handles everything in 2 phases:**
1. **Phase 1:** LLM analyzes API and generates realistic value pools
2. **Phase 2:** Template engine combines patterns with pool values
- Contextual values (e.g., "Whiskers" for Pet Store, not "example")
- Automatic validation before saving
- Deduplication and provenance metadata
- Atomic dataset saving

---

### Real-World Example: Swagger Petstore 🐾

A practical example with Swagger's Petstore API (19 endpoints):

```bash
# 1. Make sure Ollama is running
ollama serve &
ollama pull mistral-nemo

# 2. Generate dataset with 2-phase approach (direct URL)
uv run main.py generate \
  https://petstore3.swagger.io/api/v3/openapi.json \
  -t functiongemma \
  -v 5

# 3. View the result
head -10 data/datasets/dataset.jsonl | jq
```

**Generated output with contextual values:**
```json
{"query": "Create a new pet with name Whiskers", "operation_id": "addPet", "_provenance": {...}}
{"query": "Update pet setting status to available", "operation_id": "updatePet", "_provenance": {...}}
{"query": "Find pet by status pending", "operation_id": "findByStatus", "_provenance": {...}}
{"query": "Remove pet with petId 10", "operation_id": "deletePet", "_provenance": {...}}
{"query": "Get inventory", "operation_id": "getInventory", "_provenance": {...}}
{"query": "Add new order setting username to petlover1", "operation_id": "placeOrder", "_provenance": {...}}
```

✅ **Realistic contextual values**: "Whiskers", "available", "pending" (not "example", "value")
✅ **LLM-generated pool**: Analyzes it's a Pet Store API
✅ **Provenance metadata**: Traceability of source, model, timestamp
✅ **JSONL format** ready for training

---

### CLI Interface

```bash
# Start the FastAPI service
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Generate dataset with 2-phase approach (requires Ollama)
uv run main.py generate https://api.example.com -t functiongemma -v 10

# Generate dataset from existing schema file
uv run main.py generate data/schemas/api.json -t functiongemma -v 10

# Complexity levels (controls query structure)
uv run main.py generate https://api.example.com -t functiongemma -v 5 -c complex

# Generate dataset in FunctionGemma format
uv run main.py generate https://api.example.com -t functiongemma -v 5 -o dataset_fg.jsonl

# Generate dataset in ShareGPT format (LLaMA-Factory compatible)
uv run main.py generate https://api.example.com -t sharegpt -v 5 -o dataset_sharegpt.jsonl

# Custom LLM service URL and model
uv run main.py generate https://api.example.com -t functiongemma -v 10 \
  --llm-base-url http://localhost:11434/v1 \
  --model ollama:mistral-nemo
```

### REST API

The API follows a RESTful pattern with async jobs and static resources.

```bash
# Start the service
uvicorn app.main:app --reload

# If API_KEY is set, add the X-API-Key header to all requests (except /, /health, /docs):
#   -H "X-API-Key: your-secret-key"

# ===== 1. CREATE JOB =====
# Creates a new dataset generation job and returns job_id
curl -X POST http://localhost:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "source": "https://petstore.swagger.io/v2/swagger.json",
    "variations": 10,
    "template": "functiongemma",
    "llm_base_url": "http://localhost:11434/v1",
    "model": "ollama:mistral-nemo"
  }'

# Response: {"job_id": "job_20260201_123456", "status": "pending", ...}

# ===== 2. POLL JOB STATUS =====
# Check job progress and get download_url when completed
curl http://localhost:8000/jobs/job_20260201_123456

# Response when running:
# {"job_id": "job_xxx", "status": "running", "progress": 50, "total": 1176, "download_url": null}

# Response when completed:
# {"job_id": "job_xxx", "status": "completed", "progress": 100, "download_url": "/datasets/dataset_functiongemma.jsonl"}

# ===== 3. DOWNLOAD DATASET =====
# Download the generated dataset file
curl http://localhost:8000/datasets/dataset_functiongemma.jsonl -o dataset.jsonl

# 💡 DOWNLOAD TIPS:
# - File is saved on the server at: data/datasets/{filename}.jsonl
# - Download it locally with curl: curl {URL} -o local_filename.jsonl
# - Or use wget: wget {URL} -O local_filename.jsonl
# - Or access directly from Python/Docker without filesystem access
#
# Example: Download and verify
curl http://localhost:8000/datasets/dataset_functiongemma.jsonl -o my_dataset.jsonl
wc -l my_dataset.jsonl  # Count lines/samples
head -1 my_dataset.jsonl | jq .  # Preview first sample

# ===== 4. LIST ALL DATASETS =====
curl http://localhost:8000/datasets

# ===== EXTRACTION (OPTIONAL) =====
# Extract schema from API (optional, can pass URL directly to /jobs)
curl -X POST http://localhost:8000/extract/from-url \
  -H "Content-Type: application/json" \
  -d '{"api_url": "https://petstore.swagger.io/v2/swagger.json"}'
```

### Python API

```python
import asyncio
from app.extractors import OpenAPIExtractor
from app.templates import QueryTemplateGenerator
from app.core import create_splitter_agent, create_worker_agent, run_parallel_pipeline

async def main():
    # Extract API schema
    extractor = OpenAPIExtractor()
    spec = await extractor.discover_endpoints("https://api.example.com")

    # Generate templates
    template_gen = QueryTemplateGenerator()
    templates = template_gen.generate_from_openapi(spec)

    # Create agents and run pipeline
    from pydantic import BaseModel, Field

    class QuerySplit(BaseModel):
        queries: list[str] = Field(description="List of sub-queries")

    class WeatherQuery(BaseModel):
        city: str
        country: str | None = None
        unit: str = "celsius"

    splitter_agent = create_splitter_agent(QuerySplit)
    worker_agent = create_worker_agent(WeatherQuery)

    # Process queries
    queries = ["Weather in Rome and Paris", "Temperature in London"]
    stats = await run_parallel_pipeline(
        queries,
        splitter_agent,
        worker_agent,
        "output.jsonl",
        max_concurrent=5,
    )

    logger.info(f"Processed {stats['total_results']} queries")

asyncio.run(main())
```

### Template System: Convert to Multiple Formats 🎨

Convert generated datasets to different formats (FunctionGemma, OpenAI, Custom) using external YAML/JSON templates.

#### Quick Examples

```bash
# List available templates
uv run python convert_dataset.py --list-templates

# Convert to FunctionGemma format (for Google FunctionGemma fine-tuning)
uv run python convert_dataset.py \
  data/datasets/dataset.jsonl \
  -t functiongemma \
  -o dataset_functiongemma.jsonl

# Convert to ShareGPT format (LLaMA-Factory compatible)
uv run python convert_dataset.py \
  data/datasets/dataset.jsonl \
  -t sharegpt \
  -o dataset_sharegpt.jsonl
```

#### Supported Formats

**FunctionGemma (Google)**:
```json
{
  "messages": [
    {"role": "user", "content": "Create a new pet with name Whiskers"},
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [{
        "type": "function",
        "function": {
          "name": "addPet",
          "arguments": {"name": "Whiskers"}
        }
      }]
    }
  ],
  "tools": [{
    "type": "function",
    "function": {
      "name": "addPet",
      "description": "Add a new pet to the store",
      "parameters": {...}
    }
  }]
}
```

**Simple Format**:
```json
{
  "user_content": "Create a new pet with name Whiskers",
  "tool_name": "addPet",
  "tool_arguments": "{\"name\": \"Whiskers\"}"
}
```

#### Create Custom Templates

Create a YAML template to define your own format:

```yaml
# templates/my_format.yaml
name: my_custom_format
version: "1.0"
format_type: simple

simple_mappings:
  - source: query
    target: instruction
  - source: operation_id
    target: function_name
    transform: lowercase

exclude_fields:
  - _provenance
  - complexity
```

#### Programmatic Usage

```python
from app.templates.template_loader import load_template
from app.templates.template_transformer import TemplateTransformer

# Load template
template = load_template('functiongemma')

# Transform data
transformer = TemplateTransformer(template)
output = transformer.transform({
    "query": "Create pet with name Whiskers",
    "operation_id": "addPet",
    "arguments": {"name": "Whiskers"}
})
```

📚 **Full Documentation**: See [TEMPLATE_SYSTEM.md](TEMPLATE_SYSTEM.md) for complete guide, examples, and advanced usage.

---

## Project Structure

```
/home/dio/traningdata-llm-generator/
├── app/
│   ├── api/
│   │   ├── extractor.py              # Schema extraction endpoints
│   │   └── generator.py              # Dataset generation endpoints
│   └── main.py                       # FastAPI application
│
├── utility/
│   ├── config.py             # Configuration settings
│   ├── extractors/
│   │   ├── openapi_extractor.py      # OpenAPI extraction logic

│   │
│   ├── schemas/
│   │
│   ├── templates/
│   │   ├── generator.py              # Template generation
│   │   ├── parameter_pool.py         # LLM parameter pool generation (NEW)
│   │   ├── output_schemas.py         # Pydantic models for templates (NEW)
│   │   ├── template_loader.py        # Template loader with validation (NEW)
│   │   ├── template_transformer.py   # Dataset transformer (NEW)
│   │   └── prompts/
│   │       ├── extraction.j2         # Extraction prompt template
│   │       └── query_generation.j2   # Query generation template
│   │
│   ├── core/
│   │   ├── agents.py                 # Agent factory
│   │   ├── pipeline.py               # Splitter-Worker pipeline
│   │   ├── pipeline_cli.py           # Pipeline CLI wrapper (NEW)
│   │   ├── resilience.py             # Resilience module (NEW)
│   │   ├── logging_config.py         # Structured logging (NEW)
│   │   ├── metrics.py                # Prometheus metrics (NEW)
│   │   ├── quality.py                # Generator-Critic (NEW)
│   │   └── validators.py             # Dataset validation
│   │
│   ├── evaluation/                   # Quality evaluation (NEW)
│   │   ├── __init__.py
│   │   └── bfcl_metrics.py           # BFCL metrics
│   │
│   └── generate_training_data.py     # Original weather data generator
│
├── templates/                        # Output format templates
│   ├── functiongemma.yaml            # FunctionGemma format template
│   └── sharegpt.yaml                 # ShareGPT format template (LLaMA-Factory)
│
├── data/
│   ├── schemas/                      # Extracted OpenAPI specs
│   └── datasets/                     # Generated datasets
│
├── tests/
│   ├── test_extractors.py
│   ├── test_pipeline.py
│   ├── test_generators.py
│   ├── test_improvements.py          # Security, dedup, atomic write tests (NEW)
│   ├── test_quality.py
│   ├── test_resilience.py
│   ├── test_metrics.py
│   ├── integration/
│   │   └── test_api_integration.py
│   └── e2e/
│       └── test_full_workflow.py
│
├── main.py                           # CLI entry point
├── convert_dataset.py                # Dataset format converter (NEW)
├── test_template_system.py          # Template system tests (NEW)
├── pyproject.toml                    # Dependencies
├── README.md                         # Main documentation
└── TEMPLATE_SYSTEM.md                # Template system guide (NEW)
```

## API Endpoints

### Jobs (Dataset Generation)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `POST /jobs` | POST | Create a new dataset generation job |
| `GET /jobs/{id}` | GET | Get job status + download URL when completed |

### Datasets (Static Resources)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /datasets` | GET | List all generated datasets |
| `GET /datasets/{filename}` | GET | Download dataset file |

### Schema Extraction

| Endpoint | Method | Description |
|----------|--------|-------------|
| `POST /extract/from-url` | POST | Extract OpenAPI schema from API URL |
| `GET /extract/schemas` | GET | List all extracted schemas |
| `GET /extract/schemas/{name}` | GET | Get schema details |
| `DELETE /extract/schemas/{name}` | DELETE | Delete a schema |

### Health & Status

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /` | GET | Service information |
| `GET /health` | GET | Health check |
| `GET /status` | GET | Service statistics |
| `GET /metrics` | GET | Prometheus metrics |

## Testing

### Unit & Integration Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app --cov=utility --cov-report=html

# Run specific test file
pytest tests/test_extractors.py -v

# Run with verbose output
pytest -v --tb=short
```

### End-to-End Tests (NEW ✨)

Comprehensive E2E testing using shell scripts and curl.

```bash
# E2E Test completo (CLI + API REST) - Raccomandato
./test_e2e_completo.sh

# E2E solo template dinamici
./test_e2e_dynamic.sh

# E2E classico
cd tests/e2e
./run_e2e.sh
```

# Or use Make (recommended)
make e2e          # Server must be running
make e2e-ci       # Auto start/stop server
make quick-test   # Start, test, stop

# Interactive manual testing
./manual_test.sh

# Test with specific API
TEST_API_URL="https://api.coingecko.com/api/v3" ./run_e2e.sh
```

#### Make Targets for E2E Testing

| Target | Description |
|--------|-------------|
| `make e2e` | Run E2E tests (server must be running) |
| `make e2e-ci` | Run E2E tests in CI mode (auto start/stop server) |
| `make quick-test` | Start server, test, stop server |
| `make test-petstore` | Test with Petstore API |
| `make test-coingecko` | Test with CoinGecko API |
| `make server` | Start development server |
| `make server-bg` | Start server in background |
| `make stop-server` | Stop background server |
| `make status` | Check server status |
| `make logs` | Show server logs |

For detailed E2E testing documentation, see [tests/e2e/README.md](tests/e2e/README.md)

## Configuration

Environment variables:

### Service Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `API_HOST` | `0.0.0.0` | API Host address |
| `API_PORT` | `8000` | API Port number |
| `LOG_LEVEL` | `INFO` | Logging level |
| `DATA_DIR` | `data` | Base directory for storage |

### LLM Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Ollama API endpoint |
| `SPLITTER_MODEL` | `ollama:mistral-nemo` | Model for splitting complex queries |
| `WORKER_MODEL` | `ollama:functiongemma` | Model for schema extraction |
| `GENERATOR_MODEL` | `ollama:mistral-nemo` | Model for template generation |

### Pipeline Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_CONCURRENT_TASKS` | `5` | Max concurrent processing tasks |
| `DEFAULT_NUM_SAMPLES` | `100` | Default dataset size |
| `MAX_NUM_SAMPLES` | `10000` | Maximum allowed `num_samples` per request |

### Security Configuration (NEW)
| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY` | `""` (disabled) | API key for `X-API-Key` header auth; empty = no auth |
| `CORS_ORIGINS` | `["*"]` | Allowed CORS origins (JSON list) |
| `RATE_LIMIT` | `10/minute` | Rate limit string for slowapi |

### Resilience Configuration (NEW)
| Variable | Default | Description |
|----------|---------|-------------|
| `HTTP_MAX_CONNECTIONS` | `100` | Max HTTP connections in pool |
| `HTTP_MAX_KEEPALIVE` | `20` | Max keepalive connections |
| `HTTP_CONNECT_TIMEOUT` | `5.0` | Connect timeout (seconds) |
| `HTTP_READ_TIMEOUT` | `30.0` | Read timeout (seconds) |
| `HTTP_WRITE_TIMEOUT` | `30.0` | Write timeout (seconds) |
| `HTTP_POOL_TIMEOUT` | `5.0` | Pool timeout (seconds) |
| `RETRY_MAX_ATTEMPTS` | `3` | Max retry attempts |
| `RETRY_MIN_WAIT` | `1.0` | Min wait between retries (seconds) |
| `RETRY_MAX_WAIT` | `10.0` | Max wait between retries (seconds) |
| `CIRCUIT_FAILURE_THRESHOLD` | `5` | Failures before circuit opens |
| `CIRCUIT_RECOVERY_TIMEOUT` | `60.0` | Recovery timeout (seconds) |

### Observability Configuration (NEW)
| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_METRICS` | `false` | Enable Prometheus metrics |
| `ENABLE_STRUCTURED_LOGGING` | `false` | Enable JSON structured logging |

### LLM Generation Configuration (2-Phase Approach)
| Variable | Default | Description |
|----------|---------|-------------|
| `GENERATOR_MODEL` | `ollama:mistral-nemo` | LLM model for parameter pool generation |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Ollama API base URL |

## API Parameters

### CreateJobRequest (POST /jobs)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `source` | string | **required** | API URL or path to OpenAPI schema |
| `variations` | integer | 10 | Number of template variations per operation (total samples = num_operations × variations) |
| `complexity` | string | "medium" | Query complexity: "simple", "medium", or "complex" |
| `template` | string | **required** | Output format template: "functiongemma" or "sharegpt" |
| `llm_base_url` | string | null | LLM service base URL (OpenAI-style API, default: Ollama from settings) |
| `model` | string | null | Model name (default: mistral-nemo from settings) |
| `output` | string | null | Output file path (default: data/datasets/dataset_{template}.jsonl) |

### JobStatusResponse (GET /jobs/{id})

| Field | Type | Description |
|-------|------|-------------|
| `job_id` | string | Unique job identifier |
| `status` | string | "pending", "running", "completed", or "failed" |
| `progress` | integer | Progress percentage (0-100) |
| `total` | integer | Total expected samples |
| `message` | string | Current status message |
| `download_url` | string or null | URL to download dataset when status is "completed" |

**Note:** The 2-phase LLM approach (parameter pool + template engine) is the default and only generation method. Total samples generated = number of operations × variations.

## References

### Dataset Generation
- [Mitmproxy2Swagger](https://github.com/alufers/mitmproxy2swagger) - Traffic to OpenAPI conversion
- [Optic](https://github.com/opticdev/optic) - HTTP traffic to OpenAPI

### LLM Function Calling & Fine-tuning
- [FunctionGemma](https://huggingface.co/google/gemma-3-27b-it) - Google's function calling model
- [FunctionGemma Fine-tuning Guide](https://ai.google.dev/gemma/docs/functiongemma/finetuning-with-functiongemma) - Official fine-tuning docs
- [FunctionGemma Formatting Best Practices](https://ai.google.dev/gemma/docs/functiongemma/formatting-and-best-practices) - Format specifications

### Template System
- [TEMPLATE_SYSTEM.md](TEMPLATE_SYSTEM.md) - Complete template system documentation
- [Pydantic](https://docs.pydantic.dev/) - Data validation library used for templates

## License

MIT License
