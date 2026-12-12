"""What the LLM agent reads: the system prompt, observations and tool results as chat messages with PNGs, and
the parser for its JSON actions. Provider-neutral: messages use the OpenAI content-part format."""

from __future__ import annotations

import json
import re
from typing import Any

from lensenv.claims import CLAIM_HELP
from lensenv.dsl import EXAMPLE_SPEC

JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
IMAGE_KEYS = {"data_png": "data", "png": "PSF", "model_png": "model", "residual_png": "normalized residuals"}


def system_prompt(observation: dict[str, Any]) -> str:
    claims = "\n".join(f"- {k}: {CLAIM_HELP[k]}" for k in observation["claims_required"])
    tools = "\n".join(f"- {v}" for v in observation["tools"].values())
    images = (", and PNGs of the model and the normalized residuals (the observation shows the data and PSF)"
              if observation["visual"] else "; there are no images: the data reach you only through these numbers")
    scoring = (
        "These are real telescope data with no simulated truth. The submission is compared with an independent expert "
        "model of this system: its Einstein radius and the structural claims that model settles." if
        observation["real_data"] else
        "Claims are scored against the truth, and the submitted fit's parameters (Einstein radius and, at higher "
        "levels, mass profile, shear, source position, posterior calibration and prediction of unseen data) are "
        "scored too.")
    return f"""You are an astrophysicist modeling a galaxy-scale strong gravitational lens. You act only through tools.

Each reply: think briefly, then give exactly one action as a JSON object in a ```json fenced block. Tools:
{tools}

fit runs MAP (with a Laplace posterior) or VI on a model spec and returns the posterior summary, convergence,
reduced chi2 overall and per region, the BIC, the top residual peaks with positions, ring harmonics of the
residuals, the radial residual profile across the arcs, residual coherence{images}. `init` reuses an earlier
fit's parameter values for matching components.

{observation["dsl"]}

Example spec: {json.dumps(EXAMPLE_SPEC)}
Optional "inference": {{"steps": multiple of 50, "learning_rate", "seed", "restarts", "vi_family", "vi_samples"}}.
"restarts" (MAP, default 1) runs that many starts: your init, then the tool's data-driven default (lens at the
image centre, round, no shear, theta_E from the ring) with fresh jitter each time. It keeps the start with the
highest posterior and lists every start's final log posterior; each start pays its steps.
A parameter whose fitted value sits at the edge of its allowed range is marked "at_bound" in the posterior.
Free light amplitudes ("amp", "amps") are solved by weighted least squares at every step (with bounded "amp" held
to its positive bounds), so their init does not matter; fix or tie one to keep it out of the solve.

Budget: {observation["budget"]["total"]} units; a fit costs steps x (VI samples or MAP restarts)
x (1 + n_free_params / 10) (MAP adds n_free_params; full-rank VI doubles). A fit that would exceed the
remaining budget is rejected.
You have at most {observation["max_turns"]} tool calls; the episode scores 0 without a submit.

submit ends the episode with one fit and these claims:
{claims}
{scoring}"""


def _strip(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k not in IMAGE_KEYS and k not in ("dsl", "tools")}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _images(obj: Any, out: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in IMAGE_KEYS and isinstance(v, str):
                out.append((IMAGE_KEYS[k], v))
            else:
                _images(v, out)
    return out


def content_parts(header: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Text (the payload as JSON without images) followed by each PNG as an image part."""
    parts: list[dict[str, Any]] = [{"type": "text", "text": f"{header}\n{json.dumps(_strip(payload), indent=1)}"}]
    for label, b64 in _images(payload, []):
        parts.append({"type": "text", "text": f"[{label} image]"})
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    return parts


def text_only(payload: dict[str, Any]) -> str:
    return json.dumps(_strip(payload))


def format_action(action: dict[str, Any]) -> str:
    """An action as the fenced JSON block `parse_action` reads."""
    return f"```json\n{json.dumps(action)}\n```"


def history_reply(action: dict[str, Any] | None) -> str:
    """What a past assistant turn keeps in the conversation: its action alone, or a note that it had none.

    Earlier reasoning is dropped so a reply cut at the token limit cannot seed the next one with its loop, and so live
    episodes and replayed forks show the policy the same history.
    """
    return format_action(action) if action is not None else "(no valid action in this reply)"


def parse_action(text: str) -> dict[str, Any]:
    """The last fenced JSON object in the reply, else the last balanced {...}. Raises ValueError with a hint."""
    blocks = JSON_BLOCK.findall(text)
    candidates = blocks[::-1]
    if not candidates:
        depth, start = 0, None
        for i, ch in enumerate(text):
            if ch == "{":
                depth, start = depth + 1, i if depth == 0 else start
            elif ch == "}" and depth:
                depth -= 1
                if depth == 0 and start is not None:
                    candidates.insert(0, text[start:i + 1])
    for c in candidates:
        try:
            action = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(action, dict) and "tool" in action:
            return action
    raise ValueError("no action found: reply with one JSON object such as "
                     "```json\n{\"tool\": \"fit\", \"spec\": {...}, \"method\": \"MAP\"}\n``` in a fenced block")


def trim_images(messages: list[dict[str, Any]], keep: int) -> list[dict[str, Any]]:
    """Copy of the conversation keeping only the last `keep` images (older ones become a text note)."""
    seen = 0
    out = []
    for msg in reversed(messages):
        content = msg["content"]
        if isinstance(content, list):
            new = []
            for part in reversed(content):
                if part["type"] == "image_url":
                    seen += 1
                    if seen > keep:
                        part = {"type": "text", "text": "(older image omitted)"}
                new.append(part)
            msg = {**msg, "content": list(reversed(new))}
        out.append(msg)
    return list(reversed(out))
