# LoRAX Structured JSON Output

> Generate guaranteed-valid JSON from LLMs using schema-constrained decoding with LoRAX and the Outlines library.

## Overview

### What is this?

This workflow generates structured JSON output from large language models served by [LoRAX](https://github.com/predibase/lorax). Instead of hoping the model outputs valid JSON and parsing it after the fact, LoRAX uses **constrained decoding** to guarantee that every generated token produces valid JSON that conforms to your schema. The [Outlines](https://github.com/outlines-dev/outlines) library compiles your JSON schema into a finite-state machine (FSM) that filters the model's vocabulary at each decoding step, making invalid tokens impossible.

### Why use this?

Without constrained decoding, LLMs frequently produce malformed JSON — missing quotes, trailing commas, incorrect types, or fields that don't match your schema. This forces you to write fragile post-hoc parsing, retry logic, and validation code. With this workflow, the output is structurally valid by construction: the FSM prevents the model from generating any token that would break the schema.

### When to use this?

Use this workflow when you need reliable, machine-readable JSON from an LLM:

- The model output feeds directly into downstream code or APIs
- You need specific fields, types, and constraints enforced at generation time
- Post-hoc validation and retries are too costly or unreliable

**Example use cases:**

- Extracting structured entities (people, products, events) from unstructured text
- Generating API-compatible response payloads from natural language queries
- Building data pipelines where LLM outputs must match a database schema
- Creating structured evaluation or annotation outputs

---

## Quick Start

### Prerequisites

- Python 3.10+
- A running [LoRAX](https://github.com/predibase/lorax) server (see [deployment guide](https://predibase.github.io/lorax/getting_started/docker/))
- GPU hardware for the LoRAX server (the client runs on CPU)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-predibase-lorax-structured-json-output.git
cd workflow-predibase-lorax-structured-json-output
pip install -r requirements.txt
```

### Basic Usage

```bash
# Generate a structured person record from natural language
python scripts/generate_json.py \
    --prompt "John Doe is a 35-year-old software engineer at john@example.com" \
    --schema person

# Use a different built-in schema
python scripts/generate_json.py \
    --prompt "Great laptop, fast but heavy. 4 out of 5 stars." \
    --schema product_review

# Generate arbitrary valid JSON (no specific schema)
python scripts/generate_json.py \
    --prompt "Describe the weather in Paris today" \
    --no-schema

# Use the OpenAI-compatible API
python scripts/generate_json.py \
    --prompt "Extract: Jane Smith, Senior Engineer at TechCorp" \
    --schema person \
    --use-openai
```

---

## Project Structure

```
workflow-predibase-lorax-structured-json-output/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default generation parameters
├── src/
│   ├── __init__.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── definitions.py      # Pydantic schema models and helpers
│   ├── client/
│   │   ├── __init__.py
│   │   └── connection.py       # Client factory functions
│   └── inference/
│       ├── __init__.py
│       └── structured_generate.py  # Core generation and parsing logic
├── scripts/
│   ├── generate_json.py        # Main CLI entry point
│   └── validate_schema.py      # Schema preview and validation tool
└── examples/
    ├── basic_usage.py          # Minimal example with native client
    ├── openai_api_usage.py     # Example using OpenAI-compatible API
    └── custom_schema.py        # Example with raw JSON schema dict
```

**Why this structure?** The workflow has three distinct concerns — defining schemas, connecting to a server, and running inference — so each gets its own module under `src/`. Scripts provide CLI entry points, and examples show self-contained usage patterns for different scenarios.

---

## Configuration

### Default Parameters (`config/default.yaml`)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `server.base_url` | LoRAX server URL | `http://localhost:3000` |
| `server.timeout` | Request timeout in seconds | `120` |
| `generation.max_new_tokens` | Maximum tokens to generate | `512` |
| `generation.temperature` | Sampling temperature (`null` = greedy) | `null` |
| `generation.do_sample` | Enable sampling | `false` |
| `adapter.adapter_id` | LoRA adapter ID | `null` |
| `response_format.type` | Output format type | `json_object` |

### CLI Parameters

Run `python scripts/generate_json.py --help` for full details. Key flags:

| Flag | Description |
|------|-------------|
| `--prompt` | Input text (required) |
| `--schema` | Built-in schema: `person`, `product_review`, `weather_report` |
| `--schema-file` | Path to a custom JSON schema file |
| `--no-schema` | Generate arbitrary valid JSON |
| `--adapter-id` | LoRA adapter to use |
| `--max-new-tokens` | Max generation length (default: 512) |
| `--use-openai` | Use OpenAI-compatible API instead of native client |
| `--verbose` | Enable debug logging |

---

## Detailed Usage

### How It Works

The workflow follows four steps:

1. **Schema Definition** — Define the structure of the desired JSON output using a Pydantic model or a raw JSON schema dict.

2. **Request Configuration** — Pass the schema in the `response_format` parameter. Three modes are available:
   - `text` — Standard unstructured text (default, no constraint)
   - `json_object` — Guarantees valid JSON, optionally conforming to a schema
   - `json_schema` — Guarantees JSON conforming to a specific schema

3. **Constrained Decoding** — The LoRAX server compiles the schema into a regex via Outlines, then into a finite-state machine. At each token generation step, the FSM masks out tokens that would produce invalid JSON, so sampling only occurs over valid continuations.

4. **Response Parsing** — The output string is guaranteed valid JSON and can be directly parsed with `json.loads()`. With Pydantic, you can also validate against the original model for type safety.

### Defining Custom Schemas

**Using Pydantic (recommended):**

```python
from pydantic import BaseModel, Field

class MyOutput(BaseModel):
    name: str = Field(..., description="Entity name")
    score: float = Field(..., ge=0, le=1)
    tags: list[str] = Field(default_factory=list)

# Convert to JSON schema
schema = MyOutput.model_json_schema()
```

**Using a raw JSON schema dict:**

```python
schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "score": {"type": "number"},
        "tags": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["name", "score"]
}
```

### Using with a LoRA Adapter

```bash
python scripts/generate_json.py \
    --prompt "Your input text here" \
    --schema person \
    --adapter-id "my-org/my-lora-adapter" \
    --adapter-source hub
```

### Setting max_new_tokens

The `max_new_tokens` parameter is important for structured output. If the value is too low, the JSON may be truncated (missing closing braces). Set it high enough to accommodate the full schema structure. 512 tokens is a reasonable default for most schemas.

---

## Development

### Running Syntax Checks

```bash
python -m py_compile scripts/generate_json.py
python -m py_compile scripts/validate_schema.py
python -m py_compile src/schemas/definitions.py
python -m py_compile src/client/connection.py
python -m py_compile src/inference/structured_generate.py
```

### Previewing Schemas

```bash
# List built-in schemas
python scripts/validate_schema.py --list

# Preview a schema's JSON
python scripts/validate_schema.py --schema person --show-response-format
```

---

## References

- [LoRAX GitHub Repository](https://github.com/predibase/lorax)
- [LoRAX Structured Output Guide](https://predibase.github.io/lorax/guides/structured_output)
- [Outlines Library](https://github.com/outlines-dev/outlines) — Schema-to-FSM constrained decoding
- [Pydantic Documentation](https://docs.pydantic.dev/) — Schema definition via Python models

---

## License

This project is provided under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0).
