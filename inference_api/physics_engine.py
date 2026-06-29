from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict, is_dataclass
from typing import Any

from .settings import Settings
from .vllm_client import VLLMClient


def split_answer_unit(answer: str, unit: str = "-") -> tuple[str, str]:
    answer = str(answer or "").strip()
    unit = str(unit or "-").strip() or "-"
    if "=" in answer:
        answer = answer.split("=")[-1].strip()
    if unit != "-":
        unit_pattern = re.escape(unit)
        answer = re.sub(rf"\s*{unit_pattern}\s*$", "", answer, flags=re.I).strip()
        return answer, unit
    if unit != "-":
        return answer, unit
    match = re.fullmatch(
        r"\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s+(.+?)\s*",
        answer,
    )
    if match:
        return match.group(1), match.group(2)
    return answer, unit


def _format_answer_with_unit(answer: str, unit: str) -> str:
    answer = str(answer or "").strip()
    unit = str(unit or "").strip()
    if unit and unit != "-":
        return f"{answer} {unit}".strip()
    return answer


_FINAL_LINE_MARKERS = (
    "final answer",
    "therefore",
    "thus",
    "hence",
    "answer is",
    "result is",
    "net force is",
    "conclusion",
    "so the answer",
    "so, the answer",
)


def _strip_model_final_tail(explanation: str) -> str:
    lines = [line.rstrip() for line in str(explanation or "").strip().splitlines() if line.strip()]
    while lines and any(marker in lines[-1].lower() for marker in _FINAL_LINE_MARKERS):
        lines.pop()
    return "\n".join(lines).strip()


def _short_trace_summary(result_dict: dict[str, Any] | None) -> str:
    if not isinstance(result_dict, dict):
        return ""
    trace = result_dict.get("trace")
    if not trace:
        return ""
    parts: list[str] = []
    if isinstance(trace, dict):
        steps = trace.get("steps")
        if isinstance(steps, list):
            parts.extend(str(step) for step in steps[:5])
        else:
            for key, value in list(trace.items())[:6]:
                parts.append(f"{key}: {value}")
    elif isinstance(trace, list):
        parts.extend(str(step) for step in trace[:5])
    else:
        parts.append(str(trace))
    if not parts:
        return ""
    return "Solver trace used:\n" + "\n".join(f"- {part}" for part in parts)


def lock_explanation_final_answer(
    explanation: str,
    answer: str,
    unit: str,
    solver_result: dict[str, Any] | None = None,
) -> str:
    """Keep public explanation non-empty and force the final line to match the locked answer."""
    locked = _format_answer_with_unit(answer, unit)
    body = _strip_model_final_tail(explanation)
    if not body:
        body = _short_trace_summary(solver_result)
    if not body:
        body = "The physics pipeline computed the requested quantity from the parsed givens and equations."
    if locked:
        return f"{body}\nFinal answer: {locked}.".strip()
    return body.strip()


def _extract_balanced_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    quote = ""
    for index in range(start, len(text)):
        char = text[index]
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if in_string:
            if char == quote:
                in_string = False
            continue
        if char in {'"', "'"}:
            in_string = True
            quote = char
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    return None


def _relaxed_json_fields(text: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for name in ("answer", "unit", "explanation"):
        pattern = rf"[\"']?{name}[\"']?\s*:\s*(?:\"((?:\\\\.|[^\"])*)\"|'((?:\\\\.|[^'])*)'|([^,\n}}]+))"
        match = re.search(pattern, text or "", re.S | re.I)
        if not match:
            continue
        value = next((group for group in match.groups() if group is not None), "")
        parsed[name] = value.strip().strip('"').strip("'")
    return parsed


def parse_model_json_object(raw: str) -> dict[str, Any]:
    text = raw or ""
    candidates: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I):
        candidates.append(match.group(1))
    balanced = _extract_balanced_json_object(text)
    if balanced:
        candidates.append(balanced)
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except Exception:
            continue
    return _relaxed_json_fields(text)


def _result_to_dict(result: Any) -> dict[str, Any]:
    if is_dataclass(result):
        return asdict(result)
    if hasattr(result, "__dict__"):
        return dict(result.__dict__)
    return {"result": repr(result)}


def build_trace_explanation_prompt(question: str, result_dict: dict[str, Any]) -> str:
    answer, unit = split_answer_unit(
        str(result_dict.get("pred_answer", "")),
        str(result_dict.get("pred_unit", "-")),
    )
    return f"""
You are a physics explanation assistant.

Question:
{question}

The deterministic solver already computed the final answer. Do not change it.

Final answer: {answer}
Final unit: {unit}
Solver status: {result_dict.get("status", "")}
Solver family: {result_dict.get("family", "")}
Solver trace:
```json
{json.dumps(result_dict.get("trace", {}), ensure_ascii=False, indent=2)}
```

Write a concise public derivation that explains the formula, substitutions, and unit
conversion. Do not write a final answer or conclusion line; the system will append
the locked final answer. Do not reveal hidden chain-of-thought. Return plain text
only, not JSON.
""".strip()


def _fallback_prompt(question: str, solver_result: dict[str, Any]) -> str:
    return f"""
You are a careful physics solver.

Question:
{question}

The deterministic solver could not solve this confidently:
{json.dumps(solver_result, ensure_ascii=False, indent=2)}

Return a valid JSON object only:
{{
  "answer": "numeric or text answer without unit",
  "unit": "unit or -",
  "explanation": "concise public derivation"
}}
Do not reveal hidden chain-of-thought.
""".strip()


class PhysicsEngine:
    def __init__(self, settings: Settings, client: VLLMClient):
        self.settings = settings
        self.client = client

    async def solve(self, *, question: str) -> dict[str, str]:
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(self._solve_deterministic, question),
                timeout=self.settings.task2_solver_timeout_seconds,
            )
        except Exception as exc:
            result = {
                "status": "executor_failed",
                "failure_reason": repr(exc),
                "pred_answer": "",
                "pred_unit": "-",
                "trace": {},
            }

        if result.get("status") == "ok":
            answer, unit = split_answer_unit(
                str(result.get("pred_answer", "")),
                str(result.get("pred_unit", "-")),
            )
            explanation = await self.client.chat(
                model=self.settings.task2_lora_model,
                messages=[
                    {
                        "role": "system",
                        "content": "Explain solver traces without changing answers.",
                    },
                    {
                        "role": "user",
                        "content": build_trace_explanation_prompt(question, result),
                    },
                ],
                max_tokens=self.settings.task2_explain_max_tokens,
                timeout=self.settings.task2_explain_timeout_seconds,
            )
            return {
                "answer": answer,
                "unit": unit,
                "explanation": lock_explanation_final_answer(explanation, answer, unit, result),
                "trace": result.get("trace"),
            }

        return await self._solve_with_model_fallback(question, result)

    def _solve_deterministic(self, question: str) -> dict[str, Any]:
        import physics_baseline_solver as solver

        return _result_to_dict(solver.route_and_solve({"question": question}))

    async def _solve_with_model_fallback(
        self,
        question: str,
        solver_result: dict[str, Any],
    ) -> dict[str, str]:
        raw = await self.client.chat(
            model=self.settings.task2_lora_model,
            messages=[
                {"role": "system", "content": "Return valid JSON only."},
                {"role": "user", "content": _fallback_prompt(question, solver_result)},
            ],
            max_tokens=self.settings.task2_explain_max_tokens,
            timeout=self.settings.task2_explain_timeout_seconds,
        )
        parsed = parse_model_json_object(raw)
        if not parsed:
            explanation = raw.strip() or "The model fallback did not return a structured answer."
            return {"answer": "", "unit": "-", "explanation": explanation, "trace": None}
        answer, unit = split_answer_unit(
            str(parsed.get("answer", "")),
            str(parsed.get("unit", "-")),
        )
        explanation = str(parsed.get("explanation", "")).strip() or raw.strip()
        return {
            "answer": answer,
            "unit": unit,
            "explanation": lock_explanation_final_answer(explanation, answer, unit),
            "trace": None,
        }

