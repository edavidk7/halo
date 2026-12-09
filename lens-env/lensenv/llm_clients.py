"""Chat clients the policy eval drives: any OpenAI-compatible endpoint, or Tinker's sampling client.

Keys come from the environment only: LENSENV_LLM_API_KEY (else OPENAI_API_KEY) and LENSENV_LLM_BASE_URL
(else OPENAI_BASE_URL) for the OpenAI-compatible client; TINKER_API_KEY for Tinker.
"""

from __future__ import annotations

import base64
import io
import os
from typing import Any, Protocol


class ChatClient(Protocol):
    name: str

    def complete(self, messages: list[dict[str, Any]]) -> str: ...


class OpenAICompatibleClient:
    def __init__(self, model: str, temperature: float = 0.7, max_tokens: int = 2048, base_url: str | None = None):
        from openai import OpenAI  # noqa: PLC0415 - optional dependency, only for LLM evals

        key = os.environ.get("LENSENV_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("set LENSENV_LLM_API_KEY or OPENAI_API_KEY for the OpenAI-compatible client")
        url = base_url or os.environ.get("LENSENV_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        self._client = OpenAI(api_key=key, base_url=url)
        self.name = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, messages: list[dict[str, Any]]) -> str:
        resp = self._client.chat.completions.create(model=self.name, messages=messages,
                                                    temperature=self.temperature, max_tokens=self.max_tokens)
        return resp.choices[0].message.content or ""


class TinkerClient:
    """Samples from a Tinker base model or checkpoint through tinker-cookbook's chat renderer.

    Written against tinker / tinker-cookbook as documented, not yet run: the renderer name for Inkling 2 Small
    and its image-part format must be checked against the installed tinker_cookbook source before relying on it.
    """

    def __init__(self, model: str, renderer_name: str | None = None, temperature: float = 0.7,
                 max_tokens: int = 2048, model_path: str | None = None):
        import tinker  # noqa: PLC0415 - optional dependency, only for Tinker evals
        from tinker_cookbook import model_info, renderers  # noqa: PLC0415
        from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: PLC0415

        if not os.environ.get("TINKER_API_KEY"):
            raise RuntimeError("set TINKER_API_KEY for the Tinker client")
        self._tinker = tinker
        service = tinker.ServiceClient()
        if model_path:
            self._sampler = service.create_sampling_client(model_path=model_path)
        else:
            self._sampler = service.create_sampling_client(base_model=model)
        renderer_name = renderer_name or model_info.get_recommended_renderer_name(model)
        self._renderer = renderers.get_renderer(renderer_name, get_tokenizer(model))
        self.name = model_path or model
        self.temperature = temperature
        self.max_tokens = max_tokens

    @staticmethod
    def _to_renderer_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from PIL import Image  # noqa: PLC0415 - optional dependency, only for Tinker evals

        out = []
        for m in messages:
            content = m["content"]
            if isinstance(content, str):
                out.append({"role": m["role"], "content": content})
                continue
            parts = []
            for p in content:
                if p["type"] == "text":
                    parts.append({"type": "text", "text": p["text"]})
                else:
                    b64 = p["image_url"]["url"].split(",", 1)[1]
                    parts.append({"type": "image", "image": Image.open(io.BytesIO(base64.b64decode(b64)))})
            out.append({"role": m["role"], "content": parts})
        return out

    def complete(self, messages: list[dict[str, Any]]) -> str:
        prompt = self._renderer.build_generation_prompt(self._to_renderer_messages(messages))
        params = self._tinker.SamplingParams(max_tokens=self.max_tokens, temperature=self.temperature,
                                             stop=self._renderer.get_stop_sequences())
        result = self._sampler.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
        message, _ = self._renderer.parse_response(result.sequences[0].tokens)
        content = message["content"]
        return content if isinstance(content, str) else "".join(p.get("text", "") for p in content)


def build_client(kind: str, model: str, **kwargs: Any) -> ChatClient:
    if kind == "openai":
        return OpenAICompatibleClient(model, **kwargs)
    if kind == "tinker":
        return TinkerClient(model, **kwargs)
    raise ValueError(f"unknown client {kind!r}; use 'openai' or 'tinker'")
