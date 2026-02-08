"""
Example: Structured JSON output via the OpenAI-compatible Chat Completions API.

Prerequisites:
    - A running LoRAX server
    - pip install openai pydantic

LoRAX exposes an OpenAI-compatible endpoint at /v1/chat/completions.
This example shows how to use the standard OpenAI SDK to get structured
JSON from a LoRAX server with constrained decoding.
"""

import json

from openai import OpenAI
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Step 1: Define the schema
# ---------------------------------------------------------------------------

class ContactInfo(BaseModel):
    """Structured contact information."""
    name: str = Field(..., description="Full name")
    company: str = Field(..., description="Company name")
    role: str = Field(..., description="Job role or title")
    email: str = Field(..., description="Email address")
    phone: str = Field(..., description="Phone number")


# ---------------------------------------------------------------------------
# Step 2: Create client and make the request
# ---------------------------------------------------------------------------

client = OpenAI(
    base_url="http://localhost:3000/v1",
    api_key="unused",  # LoRAX does not require a real API key by default
)

response_format = {
    "type": "json_object",
    "schema": ContactInfo.model_json_schema(),
}

# ---------------------------------------------------------------------------
# Step 3: Generate with schema constraint
# ---------------------------------------------------------------------------

completion = client.chat.completions.create(
    model="default",  # Use base model; set to adapter ID for LoRA
    messages=[
        {
            "role": "user",
            "content": (
                "Extract contact information from this text: "
                "Jane Smith is a Senior Engineer at TechCorp. "
                "Reach her at jane.smith@techcorp.com or 555-0123."
            ),
        }
    ],
    max_tokens=256,
    response_format=response_format,
)

# ---------------------------------------------------------------------------
# Step 4: Parse the structured response
# ---------------------------------------------------------------------------

result = json.loads(completion.choices[0].message.content)
print("Extracted contact info:")
print(json.dumps(result, indent=2))

# Validate with Pydantic
contact = ContactInfo(**result)
print(f"\n{contact.name} - {contact.role} at {contact.company}")
