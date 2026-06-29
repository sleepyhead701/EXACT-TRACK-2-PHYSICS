from __future__ import annotations

import os
from dataclasses import dataclass


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_api_key: str = "EMPTY"
    task1_lora_model: str = "/workingspace_aiclub/WorkingSpace/Personal/nguyenmv/khoinna/EXACT2026/qwen-z3-unsloth/final_model"
    task2_lora_model: str = "/workingspace_aiclub/WorkingSpace/Personal/nguyenmv/khoinna/exact/dynamic_fewshot_qwen25_coder_7b_qlora_adapter/"
    request_timeout_seconds: float = 120.0
    task1_code_timeout_seconds: float = 60.0
    task1_z3_timeout_seconds: float = 5.0
    task1_explain_timeout_seconds: float = 60.0
    task2_solver_timeout_seconds: float = 5.0
    task2_explain_timeout_seconds: float = 60.0
    task1_code_max_tokens: int = 1500
    task1_explain_max_tokens: int = 1024
    task2_explain_max_tokens: int = 1024

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            vllm_base_url=os.getenv("VLLM_BASE_URL", cls.vllm_base_url).rstrip("/"),
            vllm_api_key=os.getenv("VLLM_API_KEY", cls.vllm_api_key),
            task1_lora_model=os.getenv("TASK1_LORA_MODEL", cls.task1_lora_model),
            task2_lora_model=os.getenv("TASK2_LORA_MODEL", cls.task2_lora_model),
            request_timeout_seconds=_env_float(
                "REQUEST_TIMEOUT_SECONDS",
                cls.request_timeout_seconds,
            ),
            task1_code_timeout_seconds=_env_float(
                "TASK1_CODE_TIMEOUT_SECONDS",
                cls.task1_code_timeout_seconds,
            ),
            task1_z3_timeout_seconds=_env_float(
                "TASK1_Z3_TIMEOUT_SECONDS",
                cls.task1_z3_timeout_seconds,
            ),
            task1_explain_timeout_seconds=_env_float(
                "TASK1_EXPLAIN_TIMEOUT_SECONDS",
                cls.task1_explain_timeout_seconds,
            ),
            task2_solver_timeout_seconds=_env_float(
                "TASK2_SOLVER_TIMEOUT_SECONDS",
                cls.task2_solver_timeout_seconds,
            ),
            task2_explain_timeout_seconds=_env_float(
                "TASK2_EXPLAIN_TIMEOUT_SECONDS",
                cls.task2_explain_timeout_seconds,
            ),
            task1_code_max_tokens=_env_int(
                "TASK1_CODE_MAX_TOKENS",
                cls.task1_code_max_tokens,
            ),
            task1_explain_max_tokens=_env_int(
                "TASK1_EXPLAIN_MAX_TOKENS",
                cls.task1_explain_max_tokens,
            ),
            task2_explain_max_tokens=_env_int(
                "TASK2_EXPLAIN_MAX_TOKENS",
                cls.task2_explain_max_tokens,
            ),
        )

