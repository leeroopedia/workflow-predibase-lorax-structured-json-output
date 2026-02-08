"""
Structured JSON generation via LoRAX constrained decoding.

This module implements the core workflow:
1. Accept a prompt and JSON schema
2. Send a request to the LoRAX server with ``response_format``
3. The server uses the Outlines library to compile the schema into a
   finite-state machine (FSM) that constrains token generation
4. Parse and return the guaranteed-valid JSON response

Two client paths are supported:
- Native LoRAX client (``lorax.Client``)
- OpenAI-compatible client (``openai.OpenAI``)
"""

import json
import logging
from typing import Any, Dict, Optional, Type, Union

from pydantic import BaseModel

from src.schemas.definitions import build_response_format

logger = logging.getLogger(__name__)


def generate_structured_json(
    client,
    prompt: str,
    schema: Optional[Union[Dict[str, Any], Type[BaseModel]]] = None,
    adapter_id: Optional[str] = None,
    adapter_source: Optional[str] = None,
    max_new_tokens: int = 512,
    temperature: Optional[float] = None,
    do_sample: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Generate structured JSON using the native LoRAX client.

    Sends a prompt to the LoRAX server with a ``response_format`` that
    activates schema-constrained decoding. The Outlines FSM on the server
    ensures every generated token is valid according to the schema.

    Args:
        client: A ``lorax.Client`` instance.
        prompt: The input text prompt.
        schema: JSON schema dict or Pydantic model class. When ``None``,
            the server enforces arbitrary valid JSON.
        adapter_id: Optional LoRA adapter identifier.
        adapter_source: Adapter source (``hub``, ``local``, ``s3``, ``pbase``).
        max_new_tokens: Maximum tokens to generate. Set high enough to
            accommodate the full JSON structure.
        temperature: Sampling temperature. ``None`` uses greedy decoding.
        do_sample: Whether to enable sampling.
        **kwargs: Additional parameters forwarded to ``client.generate()``.

    Returns:
        Parsed JSON as a Python dict.

    Raises:
        json.JSONDecodeError: If the response is not valid JSON (typically
            caused by ``max_new_tokens`` being too low).
    """
    response_format = build_response_format(schema)

    logger.info(
        "Generating structured JSON (adapter=%s, max_new_tokens=%d)",
        adapter_id or "none",
        max_new_tokens,
    )

    response = client.generate(
        prompt=prompt,
        adapter_id=adapter_id,
        adapter_source=adapter_source,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=do_sample,
        response_format=response_format,
        **kwargs,
    )

    generated_text = response.generated_text
    logger.info("Generation complete (%d chars)", len(generated_text))
    logger.debug("Raw output: %s", generated_text)

    return parse_json_response(generated_text)


def generate_structured_json_openai(
    client,
    messages: list,
    schema: Optional[Union[Dict[str, Any], Type[BaseModel]]] = None,
    model: Optional[str] = None,
    max_tokens: int = 512,
    temperature: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate structured JSON using the OpenAI-compatible Chat Completions API.

    The LoRAX server's ``/v1/chat/completions`` endpoint supports the
    ``response_format`` parameter for constrained JSON generation.

    Args:
        client: An ``openai.OpenAI`` client pointing at LoRAX.
        messages: Chat messages in OpenAI format
            (e.g., ``[{"role": "user", "content": "..."}]``).
        schema: JSON schema dict or Pydantic model class.
        model: The model or adapter ID to use.
        max_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.

    Returns:
        Parsed JSON as a Python dict.
    """
    response_format_arg: Optional[Dict[str, Any]] = None
    if schema is not None:
        response_format_arg = build_response_format(schema)

    logger.info(
        "Generating structured JSON via OpenAI API (model=%s, max_tokens=%d)",
        model or "default",
        max_tokens,
    )

    extra_kwargs: Dict[str, Any] = {}
    if temperature is not None:
        extra_kwargs["temperature"] = temperature
    if response_format_arg is not None:
        extra_kwargs["response_format"] = response_format_arg

    completion = client.chat.completions.create(
        model=model or "default",
        messages=messages,
        max_tokens=max_tokens,
        **extra_kwargs,
    )

    generated_text = completion.choices[0].message.content
    logger.info("Generation complete (%d chars)", len(generated_text))

    return parse_json_response(generated_text)


def parse_json_response(generated_text: str) -> Dict[str, Any]:
    """Parse a JSON string returned by the model.

    Since LoRAX uses constrained decoding via the Outlines FSM, the output
    is guaranteed to be valid JSON as long as ``max_new_tokens`` was
    sufficient for the full structure.

    Args:
        generated_text: Raw text from the model response.

    Returns:
        Parsed Python dict.

    Raises:
        json.JSONDecodeError: If parsing fails (usually due to truncation
            from insufficient ``max_new_tokens``).
    """
    try:
        result = json.loads(generated_text)
        logger.debug("JSON parsed successfully")
        return result
    except json.JSONDecodeError as e:
        logger.error(
            "Failed to parse JSON response. This usually means max_new_tokens "
            "was too low for the schema. Raw text: %s",
            generated_text[:200],
        )
        raise
