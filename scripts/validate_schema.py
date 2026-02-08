#!/usr/bin/env python3
"""
Validate and preview JSON schemas before sending them to LoRAX.

Use this script to inspect what schema will be sent to the server, or to
validate a custom schema file.

Usage:
    # Preview a built-in schema:
    python scripts/validate_schema.py --schema person

    # Validate a custom schema file:
    python scripts/validate_schema.py --schema-file my_schema.json

    # List all built-in schemas:
    python scripts/validate_schema.py --list
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schemas.definitions import (
    PersonSchema,
    ProductReviewSchema,
    WeatherReportSchema,
    build_response_format,
    schema_from_pydantic,
)

BUILTIN_SCHEMAS = {
    "person": PersonSchema,
    "product_review": ProductReviewSchema,
    "weather_report": WeatherReportSchema,
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--schema",
        type=str,
        choices=list(BUILTIN_SCHEMAS.keys()),
        help="Built-in schema to preview",
    )
    parser.add_argument(
        "--schema-file",
        type=str,
        help="Path to a custom JSON schema file to validate",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all built-in schemas",
    )
    parser.add_argument(
        "--show-response-format",
        action="store_true",
        help="Show the full response_format dict sent to LoRAX",
    )

    args = parser.parse_args()

    if args.list:
        print("Built-in schemas:")
        for name, model_cls in BUILTIN_SCHEMAS.items():
            print(f"  {name}: {model_cls.__doc__.strip()}")
        return

    if args.schema_file:
        path = Path(args.schema_file)
        if not path.exists():
            print(f"Error: file not found: {path}", file=sys.stderr)
            sys.exit(1)
        with open(path) as f:
            try:
                schema = json.load(f)
            except json.JSONDecodeError as e:
                print(f"Error: invalid JSON in {path}: {e}", file=sys.stderr)
                sys.exit(1)
        print(f"Schema from {path}:")
        print(json.dumps(schema, indent=2))

        if args.show_response_format:
            print("\nresponse_format payload:")
            print(json.dumps(build_response_format(schema), indent=2))
        return

    if args.schema:
        model_cls = BUILTIN_SCHEMAS[args.schema]
        schema = schema_from_pydantic(model_cls)
        print(f"Schema: {args.schema} ({model_cls.__name__})")
        print(json.dumps(schema, indent=2))

        if args.show_response_format:
            print("\nresponse_format payload:")
            print(json.dumps(build_response_format(model_cls), indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
