"""
Example: Using a custom JSON schema (without Pydantic) for structured output.

This example shows how to use a raw JSON schema dictionary directly,
which is useful when schemas are loaded from files or generated dynamically.
"""

import json

from lorax import Client


# ---------------------------------------------------------------------------
# Step 1: Define a raw JSON schema dict
# ---------------------------------------------------------------------------

# This schema describes a simple event extraction format.
# You can also load this from a .json file.
event_schema = {
    "type": "object",
    "properties": {
        "event_name": {"type": "string", "description": "Name of the event"},
        "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
        "location": {"type": "string", "description": "Event location"},
        "attendees": {
            "type": "integer",
            "description": "Expected number of attendees",
        },
        "is_virtual": {
            "type": "boolean",
            "description": "Whether the event is virtual",
        },
    },
    "required": ["event_name", "date", "location", "attendees", "is_virtual"],
}


# ---------------------------------------------------------------------------
# Step 2: Configure and send the request
# ---------------------------------------------------------------------------

client = Client(base_url="http://localhost:3000", timeout=120)

response_format = {
    "type": "json_object",
    "schema": event_schema,
}

prompt = (
    "Extract event details: The annual PyCon conference will be held on "
    "2025-04-15 in Pittsburgh with approximately 3000 attendees. "
    "It will be an in-person event. Respond in JSON."
)

response = client.generate(
    prompt=prompt,
    max_new_tokens=256,
    response_format=response_format,
)

# ---------------------------------------------------------------------------
# Step 3: Parse the result
# ---------------------------------------------------------------------------

result = json.loads(response.generated_text)
print("Extracted event details:")
print(json.dumps(result, indent=2))
