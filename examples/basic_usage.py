"""
Basic example: Generate structured JSON from a LoRAX server.

Prerequisites:
    - A running LoRAX server (e.g., via Docker)
    - pip install lorax-client pydantic

This example demonstrates the four steps of the structured JSON output workflow:
1. Define a schema (using Pydantic)
2. Configure the request with response_format
3. Server performs constrained decoding (automatic)
4. Parse the guaranteed-valid JSON response
"""

import json

from lorax import Client
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Step 1: Define the JSON schema
# ---------------------------------------------------------------------------

class MovieReview(BaseModel):
    """Schema for a structured movie review."""
    title: str = Field(..., description="Movie title")
    year: int = Field(..., description="Release year")
    rating: float = Field(..., ge=0, le=10, description="Rating out of 10")
    genre: str = Field(..., description="Primary genre")
    review: str = Field(..., description="Brief review text")


# ---------------------------------------------------------------------------
# Step 2: Create the client and configure the request
# ---------------------------------------------------------------------------

# Connect to a running LoRAX server
client = Client(base_url="http://localhost:3000", timeout=120)

# Build the response_format parameter
response_format = {
    "type": "json_object",
    "schema": MovieReview.model_json_schema(),
}

# ---------------------------------------------------------------------------
# Step 3: Generate (constrained decoding happens server-side)
# ---------------------------------------------------------------------------

prompt = (
    "Write a review for the movie Inception directed by Christopher Nolan. "
    "Respond in JSON format."
)

response = client.generate(
    prompt=prompt,
    max_new_tokens=256,
    response_format=response_format,
)

# ---------------------------------------------------------------------------
# Step 4: Parse the response
# ---------------------------------------------------------------------------

result = json.loads(response.generated_text)
print("Generated structured output:")
print(json.dumps(result, indent=2))

# Optionally validate with the Pydantic model
movie = MovieReview(**result)
print(f"\nParsed: {movie.title} ({movie.year}) - {movie.rating}/10")
