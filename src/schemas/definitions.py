"""
Pydantic schema definitions for structured JSON output.

Defines reusable Pydantic models that serve as JSON schemas for constrained
decoding. Each model can be converted to a JSON schema dict via
`model_json_schema()`, which is then passed to the LoRAX server's
`response_format` parameter.

The Outlines library on the server side compiles these schemas into
finite-state machines that guide token generation.
"""

from enum import Enum
from typing import Any, Dict, List, Optional, Type, Union

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Example schemas
# ---------------------------------------------------------------------------


class PersonSchema(BaseModel):
    """Schema for extracting person information from text."""

    name: str = Field(..., description="Full name of the person")
    age: int = Field(..., description="Age in years")
    occupation: str = Field(..., description="Current occupation or job title")
    email: Optional[str] = Field(None, description="Email address if available")


class SentimentValue(str, Enum):
    """Allowed sentiment values."""

    positive = "positive"
    negative = "negative"
    neutral = "neutral"


class ProductReviewSchema(BaseModel):
    """Schema for structured product review extraction."""

    product_name: str = Field(..., description="Name of the reviewed product")
    rating: int = Field(..., ge=1, le=5, description="Rating from 1 to 5")
    sentiment: SentimentValue = Field(..., description="Overall sentiment")
    pros: List[str] = Field(default_factory=list, description="List of positive points")
    cons: List[str] = Field(default_factory=list, description="List of negative points")
    summary: str = Field(..., description="One-sentence review summary")


class WeatherReportSchema(BaseModel):
    """Schema for structured weather report output."""

    location: str = Field(..., description="City or region name")
    temperature_celsius: float = Field(..., description="Temperature in Celsius")
    condition: str = Field(..., description="Weather condition (e.g., sunny, cloudy)")
    humidity_percent: int = Field(..., ge=0, le=100, description="Humidity percentage")
    wind_speed_kmh: float = Field(..., ge=0, description="Wind speed in km/h")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def schema_from_pydantic(model_class: Type[BaseModel]) -> Dict[str, Any]:
    """Convert a Pydantic model class to a JSON schema dict.

    Args:
        model_class: A Pydantic BaseModel subclass.

    Returns:
        A JSON schema dictionary suitable for the LoRAX response_format parameter.
    """
    return model_class.model_json_schema()


def build_response_format(
    schema: Optional[Union[Dict[str, Any], Type[BaseModel]]] = None,
) -> Dict[str, Any]:
    """Build a ``response_format`` dict for the LoRAX generate API.

    Args:
        schema: Either a JSON schema dict, a Pydantic model class, or ``None``.
            When ``None``, the response format enforces arbitrary valid JSON.

    Returns:
        A dict with ``type`` and optional ``schema`` keys, ready to pass as
        the ``response_format`` parameter.
    """
    response_format: Dict[str, Any] = {"type": "json_object"}

    if schema is not None:
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            response_format["schema"] = schema.model_json_schema()
        elif isinstance(schema, dict):
            response_format["schema"] = schema
        else:
            raise TypeError(
                f"schema must be a dict or Pydantic BaseModel subclass, got {type(schema)}"
            )

    return response_format
