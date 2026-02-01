# How It Works - Synthetic Dataset Generation Service

Complete guide to the Synthetic Dataset Generation Service for FunctionGemma.

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Components](#components)
4. [Complete Workflow](#complete-workflow)
5. [Resilience Features (NEW)](#resilience-features)
6. [Pipeline Integration (NEW)](#pipeline-integration)
7. [Quality & Observability (NEW)](#quality--observability)
8. [Practical Examples](#practical-examples)
9. [Troubleshooting](#troubleshooting)
10. [API Reference](#api-reference)

---

## Overview

The service automatically generates **training datasets** to train models like **FunctionGemma** for function calling.

### What It Does

1. **Extracts** the OpenAPI schema of an API (automatically or provided by the user)
2. **Creates** natural language query templates (using static patterns or LLM)
3. **Produces** a JSONL dataset ready for training

### Why

- **FunctionGemma** needs structured training data
- Creating these datasets manually is tedious and slow
- The service automates the entire process

---

## Architecture

```mermaid
---
config:
  theme: neutral
  look: classic
---
flowchart TD
    %% Nodes
    Input[INPUT: API URL or OpenAPI Schema]

    subgraph Phase1 [PHASE 1: SCHEMA EXTRACTION]
        P1_Action1[Try Automatic Discovery<br/>HATEOAS crawler]
        P1_Fallback[Fallback: Request OpenAPI from user]
        P1_Validate[Validate OpenAPI/Swagger format]
        P1_Action1 --> P1_Fallback --> P1_Validate
    end

    subgraph Phase2 [PHASE 2: PARAMETER POOL LLM]
        P2_Analyze[Analyze API context]
        P2_Generate[Generate realistic value pools<br/>e.g., 'Whiskers', 'Max']
        P2_Analyze --> P2_Generate
    end

    subgraph Phase3 [PHASE 3: QUERY TEMPLATES]
        P3_Gen[Generator: operation → templates]
        P3_Options[Options:<br/>- Static: Fast, pattern-based<br/>- LLM: High diversity]
        P3_Gen --- P3_Options
    end

    subgraph Phase4 [PHASE 4: DATASET GENERATION]
        P4_Combine[Combine templates with pools]
        P4_Meta[Add operation_id and metadata]
        P4_Save[Save to JSONL format]
        P4_Combine --> P4_Meta --> P4_Save
    end

    Output[OUTPUT: Training Dataset JSONL<br/>Query + Operation ID]

    %% Edges
    Input --> Phase1
    Phase1 --> Phase2
    Phase2 --> Phase3
    Phase3 --> Phase4
    Phase4 --> Output

    %% Styles
    %% Styles
    style Input fill:#ebf5fb,stroke:#2874a6,stroke-width:2px,color:#1b4f72
    style Output fill:#e9f7ef,stroke:#1e8449,stroke-width:2px,color:#145a32
    style Phase1 fill:#fbfcfc,stroke:#99a3a4,stroke-width:2px,color:#333
    style Phase2 fill:#fbfcfc,stroke:#99a3a4,stroke-width:2px,color:#333
    style Phase3 fill:#fbfcfc,stroke:#99a3a4,stroke-width:2px,color:#333
    style Phase4 fill:#fbfcfc,stroke:#99a3a4,stroke-width:2px,color:#333
```

---

## Components

### 1. Smart Extractor (`utility/extractors/smart_extractor.py`)

**Purpose**: Extracts the OpenAPI schema with intelligent fallback.

**Workflow**:
```
1. Try automatic discovery (HATEOAS crawler)
   ├─ Success? → Use discovered schema
   └─ Failed? → Request schema from user
```

### 2. HATEOAS Crawler (`utility/extractors/api_crawler.py`)

**Purpose**: Automatically discovers endpoints by following links in API responses.

**Features**:
- **Zero hardcoded patterns**
- Follows links in JSON responses
- Infers schemas from real responses
- Automatically detects types (integer, string, email, etc.)

### 3. Query Template Generator (`utility/templates/generator.py`)

**Purpose**: Generates natural language queries from API schemas.

**Modes**:
- **Static**: Uses predefined patterns (Get {resource}, etc.)
- **LLM**: Uses a local LLM (e.g., Mistral) to generate diverse and realistic queries.

**Output Example**:
```python
{
    "listUsers": [
        "Show me users",
        "List users",
        "Get users",
        "Fetch users",
        "I need users"
    ]
}
```

### 4. Dataset Generator (`main.py`)

**Purpose**: Orchestrates the complete workflow.

---

## Complete Workflow

### Scenario 1: API with Working Discovery

```bash
$ uv run python main.py generate https://jsonplaceholder.typicode.com -t functiongemma -v 5
```

**Internal Process**:
1. **Smart Extractor** crawls the API.
2. **Schema Inference** builds the OpenAPI spec.
3. **Template Generation** creates queries.
4. **Dataset Generation** produces the JSONL file.

### Scenario 2: Using LLM for High Quality Templates

```bash
$ uv run python main.py generate https://jsonplaceholder.typicode.com -t functiongemma -v 5 --use-llm
```

**Note**: This requires Ollama running locally.

### Scenario 3: Protected API (Fallback)

```bash
$ uv run python main.py generate https://reqres.in/api -t functiongemma -v 5
```

1. Auto-discovery fails.
2. Prompts user for local OpenAPI file.
3. Continues with provided file.

---

## Resilience Features

### Connection Pooling

The service now uses a **singleton HTTP client** with connection pooling for all HTTP requests:

```python
from app.core.resilience import HttpClientManager, ResilienceConfig

# Shared client across all extractors
manager = HttpClientManager()
client = manager.get_client(config)

# Configuration
- Max connections: 100
- Keepalive connections: 20
- Timeouts: Connect 5s, Read 30s, Write 30s, Pool 5s
```

**Benefits**:
- ✅ Reduced connection overhead (~100ms faster per request)
- ✅ Better resource utilization
- ✅ No hanging connections

### Retry Logic

Automatic retry with **exponential backoff** for transient failures:

```python
@retry_with_backoff(operation_type="api_discovery")
async def discover_endpoints(url):
    # Automatically retries on TimeoutException, NetworkError
    # 3 attempts with 1s, 2s, 4s, 8s, 10s (max) backoff
    pass
```

**Retry Policy**:
- Max attempts: 3
- Min wait: 1 second
- Max wait: 10 seconds
- Retries on: TimeoutException, NetworkError

### Circuit Breaker

**Fail-fast pattern** to prevent cascading failures:

```python
@circuit_breaker(name="openapi_discovery")
async def discover_endpoints(url):
    # Opens after 5 consecutive failures
    # Recovers after 60 seconds
    pass
```

**Circuit States**:
1. **Closed**: Normal operation
2. **Open**: Failing fast (after 5 failures)
3. **Half-Open**: Testing recovery (after 60s)

---

## Pipeline Integration

The service now supports **two generation modes**:

### Static Mode (Default)

Traditional template-based generation:
- Fast and deterministic
- Uses predefined templates
- Good for simple use cases

```bash
uv run python main.py generate https://api.example.com -t functiongemma -v 10
```

### Pipeline Mode (Experimental)

**Splitter-Worker architecture** with LLM-powered processing:

```bash
uv run python main.py generate https://api.example.com -t functiongemma -v 10 --use-pipeline --max-concurrent 5
```

**How It Works**:
1. **Splitter Agent** (Mistral-Nemo) breaks complex queries into sub-queries
2. **Worker Agent** (FunctionGemma) extracts structured data from each sub-query
3. **Parallel Processing** with configurable concurrency (default: 5)
4. **Incremental Saving** to JSONL for crash safety

**Output Format**:
```json
{
  "original_query": "Get weather in Rome and Paris",
  "pipeline_trace": {
    "split_queries": ["Get weather in Rome", "Get weather in Paris"],
    "structured_outputs": [
      {"operation_id": "get_weather", "parameters": {"city": "Rome"}},
      {"operation_id": "get_weather", "parameters": {"city": "Paris"}}
    ]
  },
  "metadata": {
    "success": true,
    "processing_time_ms": 1234.56
  }
}
```

### API Pipeline Mode

```bash
curl -X POST http://localhost:8000/generate/dataset \
  -H "Content-Type: application/json" \
  -d '{
    "source": "https://petstore.swagger.io/v2/swagger.json",
    "num_samples": 100,
    "use_pipeline": true
  }'
```

---

## Quality & Observability

### Prometheus Metrics

Monitor service health and performance:

```bash
# Enable metrics
export ENABLE_METRICS=true
uv run python main.py serve

# Access metrics
curl http://localhost:8000/metrics
```

**Available Metrics**:
- `http_requests_total` - HTTP request count by method, endpoint, status
- `http_request_duration_seconds` - Request latency histogram
- `pipeline_queries_total` - Pipeline queries by status (success/error)
- `pipeline_query_duration_seconds` - Query processing duration
- `llm_tokens_total` - LLM token usage by model and type
- `llm_request_duration_seconds` - LLM request latency
- `dataset_generation_total` - Dataset generation runs
- `dataset_samples_generated` - Total samples generated

**Integration with Grafana**:
1. Configure Prometheus to scrape `/metrics` endpoint
2. Import dashboards for visualization
3. Set up alerts for errors, latency, circuit breaker state

### Structured Logging

JSON logging for production environments:

```bash
# Enable structured logging
export ENABLE_STRUCTURED_LOGGING=true
uv run python main.py serve

# Logs output as JSON
{"event": "Request started", "method": "POST", "path": "/generate/dataset", "timestamp": "2026-01-25T10:30:00Z"}
```

**Benefits**:
- ✅ Machine-readable logs
- ✅ Easy parsing and aggregation
- ✅ Better integration with log management systems (ELK, Splunk)

### BFCL Evaluation

**Berkeley Function Calling Leaderboard** style quality metrics:

```python
from app.evaluation import BFCLEvaluator

evaluator = BFCLEvaluator()

# Evaluate single call
metrics = evaluator.evaluate(
    query="Get weather in Rome",
    generated={"operation_id": "get_weather", "parameters": {"city": "Rome"}},
    expected_operation="get_weather"
)

logger.info(f"AST Accuracy: {metrics.ast_accuracy}")        # Syntactic correctness
logger.info(f"Relevance: {metrics.relevance_score}")        # Semantic alignment
logger.info(f"Execution: {metrics.execution_accuracy}")     # Would it execute?
logger.info(f"Parameters: {metrics.parameter_accuracy}")    # Correct types?
logger.info(f"Overall: {metrics.overall_score()}")          # Average
```

**Metrics Explained**:
1. **AST Accuracy** (0.0-1.0): Is the generated code syntactically valid?
2. **Relevance Score** (0.0-1.0): Does the function match the query intent?
3. **Execution Accuracy** (0.0-1.0): Would the call execute successfully?
4. **Parameter Accuracy** (0.0-1.0): Are parameter types and values correct?

### Generator-Critic Pattern

**LLM-based quality assurance** for generated function calls:

```python
from app.core.quality import GeneratorCritic
import asyncio

async def main():
    critic = GeneratorCritic()

    feedback = await critic.critique(
        query="Get weather in Rome",
        generated={"operation_id": "get_weather", "parameters": {"city": "Rome"}}
    )

    logger.info(f"Quality Score: {feedback.quality_score}")  # 0.0-1.0
    logger.info(f"Approved: {feedback.approved}")            # True/False
    logger.info(f"Issues: {feedback.issues}")                # List of problems
    logger.info(f"Suggestions: {feedback.suggestions}")      # Improvements

asyncio.run(main())
```

**Use Cases**:
- Automatic quality filtering during dataset generation
- A/B testing different generation strategies
- Identifying common failure patterns

---

## Configuration

Configuration is managed via `utility/config.py` and supports `.env` files.

### Service Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `API_HOST` | `0.0.0.0` | API Host |
| `API_PORT` | `8000` | API Port |
| `LOG_LEVEL` | `INFO` | Logging level |
| `DATA_DIR` | `data` | Data directory |

### LLM Configuration
| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Ollama URL |
| `SPLITTER_MODEL` | `ollama:mistral-nemo` | Splitter model |
| `WORKER_MODEL` | `ollama:functiongemma` | Worker model |
| `GENERATOR_MODEL` | `ollama:mistral-nemo` | Generator model |

### Resilience Configuration (NEW)
| Variable | Default | Description |
|----------|---------|-------------|
| `HTTP_MAX_CONNECTIONS` | `100` | Max HTTP connections |
| `RETRY_MAX_ATTEMPTS` | `3` | Max retry attempts |
| `CIRCUIT_FAILURE_THRESHOLD` | `5` | Failures before circuit opens |

### Observability Configuration (NEW)
| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_METRICS` | `false` | Enable Prometheus metrics |
| `ENABLE_STRUCTURED_LOGGING` | `false` | Enable JSON logging |

---

## Troubleshooting

### Issue: "Automatic discovery failed"
**Cause**: Protected API or no HATEOAS links.
**Solution**: Provide OpenAPI schema manually via CLI or allow the interactive fallback to ask for it.

### Issue: "LLM generation failed"
**Cause**: Ollama not running or model not found.
**Solution**: Ensure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull mistral-nemo`). The system falls back to static templates automatically.

### Issue: "Circuit breaker OPEN - failing fast"
**Cause**: Too many consecutive failures (5+) triggered the circuit breaker.
**Solution**:
- Check service logs for the root cause
- Wait 60 seconds for automatic recovery
- Verify the target API is accessible
- Check network connectivity

### Issue: "Connection timeout" or "Read timeout"
**Cause**: Request exceeded timeout limits.
**Solution**:
- Increase timeout values in `.env` (e.g., `HTTP_READ_TIMEOUT=60.0`)
- Check if the target API is slow or down
- Verify network latency

### Issue: "Pipeline mode hangs or fails"
**Cause**: Ollama models not available or insufficient resources.
**Solution**:
- Ensure Ollama is running: `ollama serve`
- Pull required models: `ollama pull mistral-nemo` and `ollama pull functiongemma`
- Reduce concurrency: `--max-concurrent 2`
- Check system resources (CPU, RAM)

### Issue: "Metrics endpoint returns error"
**Cause**: Metrics not enabled.
**Solution**: Set `ENABLE_METRICS=true` in environment variables or `.env` file.

---

## API Reference

### CLI Commands

```bash
# Generate dataset
uv run python main.py generate <source> -t <template> [options]

# Options:
--use-llm                # Use LLM for template generation
--use-pipeline           # Use Splitter-Worker pipeline (NEW)
--max-concurrent N       # Max concurrent tasks for pipeline (default: 5)
-n, --num-samples N      # Deprecated (use -v variations)
-v, --variations N       # Template variations per operation (default: 10)
-c, --complexity LEVEL   # simple|medium|complex (default: medium)

# Start API server
uv run python main.py serve [--host HOST] [--port PORT] [--reload]

# Extract schema
uv run python main.py extract <url> [-o output.json]
```

### Observability Commands

```bash
# Enable metrics and start server
ENABLE_METRICS=true uv run python main.py serve

# Access metrics
curl http://localhost:8000/metrics

# Enable structured logging
ENABLE_STRUCTURED_LOGGING=true uv run python main.py serve

# View logs with jq (if JSON logging enabled)
tail -f logs/app.log | jq .
```

---

## Support

For issues or questions:
1. Check console logs for detailed errors.
2. Verify `pyproject.toml` dependencies.
3. Run `pytest` to verify tests pass.

---

**Version**: 2.0.0
**Date**: 2026-01-25
**License**: MIT

**Changelog**:
- **v2.0.0** (2026-01-25): Added resilience features, pipeline integration, quality & observability
- **v1.1.0** (Previous): Initial stable release
- **v1.0.0** (Initial): Core functionality
