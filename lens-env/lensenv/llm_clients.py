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


def _load_vlm(model: str, dtype: Any, device_map: str, auto_cls: Any) -> Any:
    """Load a VLM through Halo's frozen-model path when Halo is importable, else stock `from_pretrained`.

    Halo's path applies the family patches and the family's own attention kernel: Inkling 2's stock eager attention
    builds a fp32 [heads, T, T] score matrix, which runs out of memory on multi-image prompts on one H200.
    """
    try:
        from halo.model_loading.parallel.frozen_models import (  # noqa: PLC0415 - Halo image only
            load_frozen_auxiliary_model,
        )
    except ImportError:
        return auto_cls.from_pretrained(model, dtype=dtype, device_map=device_map)
    return load_frozen_auxiliary_model(
        model, dtype=dtype, trust_remote_code=False, is_vlm=True, device_map=device_map, download_tag=None
    )


class TransformersClient:
    """Samples locally from a HuggingFace checkpoint (and optional PEFT LoRA adapter) inside the Halo image.

    Designed for multimodal or text checkpoints such as `thinkingmachines/Inkling-2-Mini` that dequantize to bf16
    via `from_pretrained` and do not require an external vLLM server.
    """

    def __init__(
        self,
        model: str,
        adapter_path: str | None = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        pad_token: str | None = "<|endoftext|>",
        dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        import torch  # noqa: PLC0415 - optional dependency, available inside Halo container
        from transformers import (  # noqa: PLC0415
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoProcessor,
            AutoTokenizer,
        )

        self._torch = torch
        torch_dtype = getattr(torch, dtype)
        cfg = AutoConfig.from_pretrained(model)
        self._is_vlm = hasattr(cfg, "vision_config") or cfg.model_type in {"inkling2", "inkling2_loop"}
        if self._is_vlm:
            self._processor = AutoProcessor.from_pretrained(model)
            self._tokenizer = getattr(self._processor, "tokenizer", self._processor)
            base_model = _load_vlm(model, torch_dtype, device_map, AutoModelForImageTextToText)
        else:
            self._processor = None
            self._tokenizer = AutoTokenizer.from_pretrained(model)
            base_model = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype, device_map=device_map)

        if self._tokenizer.pad_token is None and pad_token:
            self._tokenizer.pad_token = pad_token

        if adapter_path:
            from peft import PeftModel  # noqa: PLC0415 - optional dependency, available inside Halo container

            base_model = PeftModel.from_pretrained(base_model, adapter_path)

        self._model = base_model.eval()
        self.name = f"{model}+{adapter_path}" if adapter_path else model
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)

    @staticmethod
    def _to_hf_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        """Convert OpenAI `image_url` data URIs to HF `{"type": "image", "image": PIL.Image}` parts."""
        has_images = False
        converted: list[dict[str, Any]] = []
        pil_image_mod = None
        for msg in messages:
            content = msg["content"]
            if isinstance(content, str):
                converted.append({"role": msg["role"], "content": content})
                continue
            parts: list[dict[str, Any]] = []
            for part in content:
                if part["type"] == "text":
                    parts.append({"type": "text", "text": part["text"]})
                elif part["type"] == "image_url":
                    if pil_image_mod is None:
                        from PIL import Image  # noqa: PLC0415 - optional dependency

                        pil_image_mod = Image
                    url = part["image_url"]["url"]
                    if url.startswith("data:"):
                        b64 = url.split(",", 1)[1]
                        img = pil_image_mod.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                    else:
                        img = pil_image_mod.open(url).convert("RGB")
                    parts.append({"type": "image", "image": img})
                    has_images = True
            if not has_images and all(p["type"] == "text" for p in parts):
                converted.append({"role": msg["role"], "content": "\n".join(p["text"] for p in parts)})
            else:
                converted.append({"role": msg["role"], "content": parts})
        return converted, has_images

    def complete(self, messages: list[dict[str, Any]]) -> str:
        hf_messages, has_images = self._to_hf_messages(messages)
        if self._is_vlm and has_images:
            inputs = self._processor.apply_chat_template(
                hf_messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        else:
            text_messages = [
                {
                    "role": m["role"],
                    "content": m["content"]
                    if isinstance(m["content"], str)
                    else "\n".join(p["text"] for p in m["content"] if p["type"] == "text"),
                }
                for m in hf_messages
            ]
            inputs = self._tokenizer.apply_chat_template(
                text_messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_tokens,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if self.temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=self.temperature, top_p=self.top_p)
        else:
            gen_kwargs["do_sample"] = False
        with self._torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)
        prompt_len = inputs["input_ids"].shape[1]
        new_tokens = output_ids[0, prompt_len:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)


def build_client(kind: str, model: str, **kwargs: Any) -> ChatClient:
    if kind == "openai":
        return OpenAICompatibleClient(model, **kwargs)
    if kind == "tinker":
        return TinkerClient(model, **kwargs)
    if kind == "transformers":
        return TransformersClient(model, **kwargs)
    raise ValueError(f"unknown client {kind!r}; use 'openai', 'tinker', or 'transformers'")
