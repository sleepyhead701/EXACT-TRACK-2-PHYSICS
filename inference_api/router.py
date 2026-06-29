from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


TaskName = Literal["task1_logic", "task2_physics"]


@dataclass(frozen=True)
class RoutedRequest:
    task: TaskName
    payload: dict[str, Any]


class PayloadValidationError(ValueError):
    pass

def route_payload(payload: dict[str, Any]) -> RoutedRequest:
    if not isinstance(payload, dict):
        raise PayloadValidationError("Request body must be a JSON object.")

    query_id = payload.get("query_id")
    if not query_id or not isinstance(query_id, str):
        raise PayloadValidationError("`query_id` is required and must be a non-empty string.")

    qtype = payload.get("type")
    if qtype not in ("type1", "type2"):
        raise PayloadValidationError("`type` must be either 'type1' or 'type2'.")

    query = payload.get("query")
    if not query or not isinstance(query, str):
        raise PayloadValidationError("`query` is required and must be a non-empty string.")

    premises = payload.get("premises", [])
    if not isinstance(premises, list) or not all(isinstance(p, str) for p in premises):
        raise PayloadValidationError("`premises` must be a list of strings.")

    options = payload.get("options", [])
    if not isinstance(options, list) or not all(isinstance(o, str) for o in options):
        raise PayloadValidationError("`options` must be a list of strings.")

    # Clean strings
    cleaned_premises = [p.strip() for p in premises if p.strip()]
    cleaned_options = [o.strip() for o in options if o.strip()]

    return RoutedRequest(
        task="task1_logic" if qtype == "type1" else "task2_physics",
        payload={
            "query_id": query_id.strip(),
            "query": query.strip(),
            "premises": cleaned_premises,
            "options": cleaned_options,
        },
    )
