from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException

from .logic_engine import LogicEngine
from .physics_engine import PhysicsEngine
from .router import PayloadValidationError, route_payload
from .settings import Settings
from .vllm_client import VLLMClient


logger = logging.getLogger("inference_api")

def normalize_type2_unit(unit: Any) -> str:
    """Return submission-safe ASCII units for Type 2 physics answers."""
    text = str(unit or "").strip()
    if text in {"", "-", "None", "none", "null"}:
        return ""
    replacements = {
        "μ": "u",
        "µ": "u",
        "Ω": "ohm",
        "Ω": "ohm",
        "°": "degree",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    superscripts = str.maketrans({
        "⁰": "^0",
        "¹": "^1",
        "²": "^2",
        "³": "^3",
        "⁴": "^4",
        "⁵": "^5",
        "⁶": "^6",
        "⁷": "^7",
        "⁸": "^8",
        "⁹": "^9",
        "⁻": "^-",
    })
    text = text.translate(superscripts)
    text = " ".join(text.split())
    if text.lower() in {"ohms", "omega"}:
        return "ohm"
    return text


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    client = VLLMClient(settings)
    logic_engine = LogicEngine(settings, client)
    physics_engine = PhysicsEngine(settings, client)
    app = FastAPI(title="EXACT2026 Two-Task Inference API")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/models")
    async def models() -> dict[str, list[str]]:
        return {"models": await client.models()}
    @app.post("/predict")
    @app.post("/solve")
    async def predict(payload: dict[str, Any]) -> list[dict[str, Any]]:
        request_id = str(uuid.uuid4())
        started = time.perf_counter()
        try:
            routed = route_payload(payload)
        except PayloadValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            if routed.task == "task1_logic":
                result = await asyncio.wait_for(
                    logic_engine.solve(
                        premises=routed.payload["premises"],
                        question=routed.payload["query"],
                        options=routed.payload["options"],
                    ),
                    timeout=settings.request_timeout_seconds,
                )
                answer = result.answer.strip()
                options = routed.payload["options"]
                if options:
                    options_lower = [opt.strip().lower() for opt in options]
                    
                    # 1. Check if computed answer (with grounding override) is in options
                    matched = False
                    for opt in options:
                        if opt.strip().lower() == answer.lower():
                            answer = opt.strip()
                            matched = True
                            break
                            
                    # 2. If not matched, try mapping Unknown <-> Uncertain
                    if not matched:
                        if answer.lower() == "unknown" and "uncertain" in options_lower:
                            for opt in options:
                                if opt.strip().lower() == "uncertain":
                                    answer = opt.strip()
                                    matched = True
                                    break
                        elif answer.lower() == "uncertain" and "unknown" in options_lower:
                            for opt in options:
                                if opt.strip().lower() == "unknown":
                                    answer = opt.strip()
                                    matched = True
                                    break
                                    
                    # 3. If still not matched, fallback to model's raw answer (applying same mapping)
                    if not matched:
                        raw_ans = str(result.raw.get("answer", "")).strip()
                        for opt in options:
                            if opt.strip().lower() == raw_ans.lower():
                                answer = opt.strip()
                                matched = True
                                break
                        if not matched:
                            if raw_ans.lower() == "unknown" and "uncertain" in options_lower:
                                for opt in options:
                                    if opt.strip().lower() == "uncertain":
                                        answer = opt.strip()
                                        matched = True
                                        break
                            elif raw_ans.lower() == "uncertain" and "unknown" in options_lower:
                                for opt in options:
                                    if opt.strip().lower() == "unknown":
                                        answer = opt.strip()
                                        matched = True
                                        break

                # Map 1-based premise index to 0-based
                raw_idx = result.raw.get("idx", [])
                premises_used = []
                for x in raw_idx:
                    try:
                        idx_val = int(x)
                        if 1 <= idx_val <= len(routed.payload["premises"]):
                            premises_used.append(idx_val - 1)
                    except (ValueError, TypeError):
                        pass

                # Build reasoning object
                reasoning = None
                fol_code = result.raw.get("fol")
                if fol_code:
                    reasoning = {
                        "type": "fol",
                        "steps": [line.strip() for line in fol_code.split("\n") if line.strip()]
                    }

                response = [
                    {
                        "query_id": routed.payload["query_id"],
                        "answer": answer,
                        "unit": "",
                        "explanation": result.explanation,
                        "premises_used": premises_used,
                        "reasoning": reasoning
                    }
                ]
            else:
                physics_result = await asyncio.wait_for(
                    physics_engine.solve(question=routed.payload["query"]),
                    timeout=settings.request_timeout_seconds,
                )
                
                # Type 2 units must be ASCII for the submission evaluator.
                unit = normalize_type2_unit(physics_result.get("unit", "-"))

                # Build reasoning object if trace is present
                reasoning = None
                trace = physics_result.get("trace")
                if trace:
                    if isinstance(trace, list):
                        steps = [str(step) for step in trace]
                    elif isinstance(trace, dict):
                        if "steps" in trace and isinstance(trace["steps"], list):
                            steps = [str(step) for step in trace["steps"]]
                        else:
                            steps = [f"{k}: {v}" for k, v in trace.items()]
                    else:
                        steps = [str(trace)]
                    
                    reasoning = {
                        "type": "cot",
                        "steps": steps
                    }

                response = [
                    {
                        "query_id": routed.payload["query_id"],
                        "answer": physics_result.get("answer", ""),
                        "unit": unit,
                        "explanation": physics_result.get("explanation", ""),
                        "premises_used": [],
                        "reasoning": reasoning
                    }
                ]
        except asyncio.TimeoutError as exc:
            logger.exception("request_timeout", extra={"request_id": request_id})
            raise HTTPException(status_code=504, detail="Request timed out") from exc
        except Exception as exc:
            logger.exception(
                "request_failed",
                extra={"request_id": request_id, "task": routed.task},
            )
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            elapsed = time.perf_counter() - started
            logger.info(
                "request_finished",
                extra={
                    "request_id": request_id,
                    "elapsed_seconds": elapsed,
                },
            )

        return response

    return app


app = create_app()



