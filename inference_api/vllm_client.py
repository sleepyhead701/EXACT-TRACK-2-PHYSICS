from __future__ import annotations

from typing import Any

from .settings import Settings


class VLLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._available_models: list[str] | None = None
        self._model_cache: dict[str, str] = {}

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        timeout: float,
        temperature: float = 0.0,
    ) -> str:
        import httpx

        if model not in self._model_cache:
            resolved = model
            try:
                if self._available_models is None:
                    self._available_models = await self.models(timeout=5.0)
                norm_model = model.rstrip("/")
                for m in self._available_models:
                    if m.rstrip("/") == norm_model:
                        resolved = m
                        break
            except Exception:
                pass
            self._model_cache[model] = resolved

        model = self._model_cache[model]

        # Estimate input token count to prevent exceeding the model's 4096 context length limit
        # (Assuming ~3.2 chars/token; we use 3.0 chars/token for safety estimation)
        total_chars = sum(len(m.get("content", "")) for m in messages)
        estimated_input_tokens = (total_chars // 3) + 100
        max_context = 4096
        if estimated_input_tokens + max_tokens > max_context:
            adjusted_tokens = max(256, max_context - estimated_input_tokens)
            print(f"Warning: Estimated total tokens ({estimated_input_tokens} input + {max_tokens} output) exceeds context limit of {max_context}. Capping max_tokens to {adjusted_tokens}.", flush=True)
            max_tokens = adjusted_tokens

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": 1,
            "max_tokens": max_tokens,
        }
        headers = {"Authorization": f"Bearer {self.settings.vllm_api_key}"}
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{self.settings.vllm_base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()
        return data["choices"][0]["message"]["content"]

    async def models(self, timeout: float = 10.0) -> list[str]:
        import httpx

        headers = {"Authorization": f"Bearer {self.settings.vllm_api_key}"}
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                f"{self.settings.vllm_base_url}/models",
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()
        return [item["id"] for item in data.get("data", [])]

