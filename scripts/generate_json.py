#!/usr/bin/env python3
"""
Generate structured JSON output from a LoRAX server.

This is the main entry point for the structured JSON output workflow.
It connects to a running LoRAX server, sends a prompt with a JSON schema
constraint, and returns guaranteed-valid JSON output.

Usage:
    # Generate with a built-in schema (person extraction):
    python scripts/generate_json.py --prompt "John is a 30 year old software engineer"

    # Generate with the product review schema:
    python scripts/generate_json.py \\
        --prompt "Great laptop, fast processor but heavy" \\
        --schema product_review

    # Generate with a custom JSON schema from a file:
    python scripts/generate_json.py \\
        --prompt "Sunny day in Paris, 22C" \\
        --schema-file my_schema.json

    # Use with a LoRA adapter:
    python scripts/generate_json.py \\
        --prompt "Extract the info" \\
        --adapter-id my-org/my-adapter

    # Use the OpenAI-compatible API:
    python scripts/generate_json.py \\
        --prompt "Tell me about the weather" \\
        --schema weather_report \\
        --use-openai
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.connection import create_lorax_client, create_openai_client
from src.inference.structured_generate import (
    generate_structured_json,
    generate_structured_json_openai,
    parse_json_response,
)
from src.schemas.definitions import (
    PersonSchema,
    ProductReviewSchema,
    WeatherReportSchema,
    build_response_format,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Built-in schema registry
BUILTIN_SCHEMAS = {
    "person": PersonSchema,
    "product_review": ProductReviewSchema,
    "weather_report": WeatherReportSchema,
}


def load_schema(args) -> dict | None:
    """Resolve the schema from CLI arguments."""
    if args.schema_file:
        with open(args.schema_file) as f:
            return json.load(f)
    if args.schema and args.schema in BUILTIN_SCHEMAS:
        return BUILTIN_SCHEMAS[args.schema]
    if args.no_schema:
        return None
    # Default: person schema
    return PersonSchema


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Input prompt for the model",
    )
    parser.add_argument(
        "--schema",
        type=str,
        choices=list(BUILTIN_SCHEMAS.keys()),
        default="person",
        help="Built-in schema to use (default: person)",
    )
    parser.add_argument(
        "--schema-file",
        type=str,
        default=None,
        help="Path to a custom JSON schema file",
    )
    parser.add_argument(
        "--no-schema",
        action="store_true",
        help="Generate arbitrary valid JSON without a specific schema",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:3000",
        help="LoRAX server URL (default: http://localhost:3000)",
    )
    parser.add_argument(
        "--adapter-id",
        type=str,
        default=None,
        help="Optional LoRA adapter ID to use",
    )
    parser.add_argument(
        "--adapter-source",
        type=str,
        default=None,
        choices=["hub", "local", "s3", "pbase"],
        help="Adapter source type",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate (default: 512)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (omit for greedy decoding)",
    )
    parser.add_argument(
        "--use-openai",
        action="store_true",
        help="Use the OpenAI-compatible API instead of the native client",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Request timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    schema = load_schema(args)
    schema_name = args.schema if not args.schema_file and not args.no_schema else "custom"
    logger.info("Using schema: %s", schema_name)

    if args.use_openai:
        client = create_openai_client(base_url=f"{args.base_url}/v1")
        messages = [{"role": "user", "content": args.prompt}]
        result = generate_structured_json_openai(
            client=client,
            messages=messages,
            schema=schema,
            model=args.adapter_id,
            max_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
    else:
        client = create_lorax_client(
            base_url=args.base_url,
            timeout=args.timeout,
        )
        result = generate_structured_json(
            client=client,
            prompt=args.prompt,
            schema=schema,
            adapter_id=args.adapter_id,
            adapter_source=args.adapter_source,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

    print(json.dumps(result, indent=2))
    logger.info("Structured JSON generation completed successfully")


if __name__ == "__main__":
    main()
