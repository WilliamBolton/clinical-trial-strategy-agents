"""Shared JSON parsing utilities for agent modules."""

from __future__ import annotations

import json
import logging

logger = logging.getLogger(__name__)


def parse_json_response(text: str) -> dict | list | None:
    """Extract JSON from LLM response text, handling markdown code blocks."""
    text = text.strip()
    # Strip markdown code blocks
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines (``` markers)
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON within the text
        for start_char, end_char in [("{", "}"), ("[", "]")]:
            start = text.find(start_char)
            end = text.rfind(end_char)
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    continue
        logger.warning("Could not parse JSON from response: %.200s", text)
        return None


# Backward-compatible alias
_parse_json_response = parse_json_response
