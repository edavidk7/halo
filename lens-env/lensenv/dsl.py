"""The model-spec DSL: its published JSON Schema and the validator that turns a spec into a normalized one.

A spec names mass, lens-light and source components, the noise model, priors, inits, fixed and tied
parameters, an optional likelihood mask and inference settings. Each level allows a subset (levels.yaml).
"""

from __future__ import annotations

import copy
import difflib
from typing import Any

import jsonschema

from lensenv.components import (
    COMPONENTS,
    MAIN_MASS_TYPES,
    NOISE_PARAMS,
    SECTIONS,
    build_layout,
    get_component,
    shapelet_count,
)
from lensenv.geometry import Geometry, build_mask
from lensenv.levels import EnvConfig, LevelConfig, get_config

METHODS = ("MAP", "VI")
VI_FAMILIES = ("mean_field", "full_rank")
NOISE_MODELS = ("given", "free")
MIN_UNMASKED_FRACTION = 0.5

EXAMPLE_SPEC = {
    "mass": [{"type": "SIE"}, {"type": "SHEAR"}],
    "lens_light": [],
    "source": [{"type": "SERSIC"}],
    "noise": {"model": "given"},
    "init": {"mass.0.theta_E": 1.2},
    "priors": {"mass.0.theta_E": {"dist": "uniform", "low": 0.8, "high": 1.8}},
    "inference": {"steps": 1000, "learning_rate": 0.03, "seed": 0, "restarts": 1},
}


class SpecError(ValueError):
    """A spec the current level cannot run. `errors` lists every problem, each with its fix."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("invalid spec:\n- " + "\n- ".join(errors))


def _component_schema(section: str, allowed: tuple[str, ...] | None) -> dict[str, Any]:
    types = sorted(t for (s, t), c in COMPONENTS.items() if s == section and c.agent_visible)
    if allowed is not None:
        types = [t for t in types if t in allowed]
    props: dict[str, Any] = {
        "type": {"enum": types, "description": "component type"},
        "name": {"type": "string", "description": "optional label, ignored by the fitter"},
    }
    if section == "source":
        props["n_max"] = {"type": "integer", "minimum": 1, "description": "shapelet order, SHAPELETS only"}
    return {"type": "object", "required": ["type"], "properties": props, "additionalProperties": False}


def spec_schema(level: int | None = None, config: EnvConfig | None = None) -> dict[str, Any]:
    """JSON Schema of the spec, for one level (its allowed components only) or for all of them."""
    cfg = config or get_config()
    lc = cfg.level(level) if level is not None else None
    allowed = (lambda s: lc.components.get(s, ())) if lc else (lambda s: None)
    infer = cfg.inference
    number_or_list = {"oneOf": [{"type": "number"}, {"type": "array", "items": {"type": "number"}}]}
    prior = {
        "oneOf": [
            {"type": "object", "required": ["dist", "mu", "sigma"], "additionalProperties": False,
             "properties": {"dist": {"const": "normal"}, "mu": {"type": "number"},
                            "sigma": {"type": "number", "exclusiveMinimum": 0}}},
            {"type": "object", "required": ["dist", "low", "high"], "additionalProperties": False,
             "properties": {"dist": {"const": "uniform"}, "low": {"type": "number"}, "high": {"type": "number"}}},
        ]
    }
    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"Lens model spec{'' if level is None else f' (level {level})'}",
        "description": "Parameter paths read '<section>.<index>.<param>', e.g. 'mass.0.theta_E', or 'noise.<param>'.",
        "type": "object",
        "required": ["mass", "source"],
        "additionalProperties": False,
        "properties": {
            "mass": {"type": "array", "minItems": 1, "items": _component_schema("mass", allowed("mass"))},
            "lens_light": {"type": "array", "items": _component_schema("lens_light", allowed("lens_light"))},
            "source": {"type": "array", "minItems": 1, "items": _component_schema("source", allowed("source"))},
            "noise": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"model": {"enum": list(lc.noise_models if lc else NOISE_MODELS)}},
                "description": "'given': trust the stated rms and exposure; 'free': fit a scale on each",
            },
            "init": {"type": "object", "additionalProperties": number_or_list},
            "priors": {"type": "object", "additionalProperties": prior},
            "inference": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "steps": {"type": "integer", "minimum": infer["chunk_steps"], "maximum": infer["max_steps"],
                              "multipleOf": infer["chunk_steps"]},
                    "learning_rate": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.5},
                    "seed": {"type": "integer", "minimum": 0},
                    "restarts": {"type": "integer", "minimum": 1, "maximum": infer["max_restarts"]},
                    "vi_family": {"enum": list(lc.vi_families if lc else VI_FAMILIES)},
                    "vi_samples": {"enum": list(infer["vi_sample_choices"])},
                },
            },
        },
    }
    if lc is None or lc.fixed_and_tied:
        schema["properties"]["fixed"] = {"type": "object", "additionalProperties": {"type": "number"}}
        schema["properties"]["tied"] = {"type": "object", "additionalProperties": {"type": "string"}}
    if lc is None or lc.masks:
        circle = {"type": "object", "required": ["x", "y", "r"], "additionalProperties": False,
                  "properties": {"x": {"type": "number"}, "y": {"type": "number"},
                                 "r": {"type": "number", "exclusiveMinimum": 0}}}
        schema["properties"]["mask"] = {
            "type": "object",
            "additionalProperties": False,
            "description": "pixels excluded from the likelihood: circles, and/or everything outside an annulus",
            "properties": {
                "exclude_circles": {"type": "array", "items": circle},
                "annulus": {"type": "object", "required": ["r_min", "r_max"], "additionalProperties": False,
                            "properties": {"r_min": {"type": "number", "minimum": 0},
                                           "r_max": {"type": "number", "exclusiveMinimum": 0}}},
            },
        }
    return schema


def _format_schema_error(err: jsonschema.ValidationError) -> str:
    path = "spec" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in err.absolute_path)
    if err.validator == "additionalProperties":
        allowed = sorted(err.schema.get("properties", {}))
        return f"{path}: {err.message}. Remove the unknown key(s); allowed keys: {allowed}"
    if err.validator == "enum":
        return f"{path}: {err.instance!r} is not allowed here; use one of {err.validator_value}"
    if err.validator == "multipleOf":
        return f"{path}: {err.instance} must be a multiple of {err.validator_value} (e.g. {err.validator_value * 20})"
    if err.validator == "oneOf" and path.startswith("spec.priors"):
        return (f"{path}: a prior is {{'dist': 'normal', 'mu': <number>, 'sigma': <positive number>}} "
                f"or {{'dist': 'uniform', 'low': <number>, 'high': <number>}}; got {err.instance!r}")
    return f"{path}: {err.message}"


def _suggest(path: str, known: list[str]) -> str:
    close = difflib.get_close_matches(path, known, n=3, cutoff=0.5)
    if close:
        return f" Did you mean {', '.join(repr(c) for c in close)}?"
    return f" Valid paths for this spec: {', '.join(known)}."


def _check_components(spec: dict[str, Any], lc: LevelConfig, errors: list[str]) -> None:
    mains = [i for i, c in enumerate(spec["mass"]) if c["type"] in MAIN_MASS_TYPES]
    if len(mains) != 1:
        errors.append(f"spec.mass: needs exactly one main mass component ({', '.join(MAIN_MASS_TYPES)}); "
                      f"found {len(mains)}. Example: \"mass\": [{{\"type\": \"SIE\"}}, {{\"type\": \"SHEAR\"}}]")
    for section in SECTIONS:
        counts: dict[str, int] = {}
        for i, comp in enumerate(spec.get(section, [])):
            ctype = comp["type"]
            counts[ctype] = counts.get(ctype, 0) + 1
            limit = 2 if (section, ctype) == ("mass", "SUBHALO") else get_component(section, ctype).max_count
            if counts[ctype] > limit:
                errors.append(f"spec.{section}[{i}]: at most {limit} {ctype} component(s) allowed")
            if ctype == "SHAPELETS":
                n_max = comp.get("n_max")
                if n_max is None:
                    errors.append(f"spec.source[{i}]: SHAPELETS needs 'n_max' (1 to {lc.max_shapelet_order}), "
                                  f"e.g. {{\"type\": \"SHAPELETS\", \"n_max\": 4}}")
                elif n_max > lc.max_shapelet_order:
                    errors.append(f"spec.source[{i}].n_max: {n_max} exceeds the level-{lc.level} limit "
                                  f"{lc.max_shapelet_order}")
            elif "n_max" in comp:
                errors.append(f"spec.{section}[{i}]: 'n_max' applies to SHAPELETS only; remove it from {ctype}")
    sources = [c["type"] for c in spec["source"]]
    if "SERSIC" not in sources:
        errors.append("spec.source: needs a SERSIC component; SHAPELETS add detail on top of it")


def _check_values(spec: dict[str, Any], lc: LevelConfig, errors: list[str]) -> None:
    layout = build_layout(spec)
    known = layout.paths()
    noise_free = spec["noise"]["model"] == "free"

    def resolve(where: str, path: str):
        if not layout.has(path):
            errors.append(f"spec.{where}: unknown parameter path {path!r}.{_suggest(path, known)}")
            return None
        entry = layout.entry(path)
        if entry.section == "noise" and not noise_free:
            errors.append(f"spec.{where}: {path!r} only exists with \"noise\": {{\"model\": \"free\"}}")
            return None
        return entry

    for path, value in spec.get("init", {}).items():
        entry = resolve("init", path)
        if entry is None:
            continue
        values = value if isinstance(value, list) else [value]
        if len(values) != entry.size:
            errors.append(f"spec.init[{path!r}]: expected {entry.size} value(s), got {len(values)}")
            continue
        lo, hi = entry.pdef.low, entry.pdef.high
        bad = [v for v in values if not (lo < v < hi)]
        if bad:
            errors.append(f"spec.init[{path!r}]: {bad[0]} is outside the open interval ({lo}, {hi})")

    for path, prior in spec.get("priors", {}).items():
        entry = resolve("priors", path)
        if entry is None:
            continue
        lo, hi = entry.pdef.low, entry.pdef.high
        if path in spec.get("fixed", {}) or path in spec.get("tied", {}):
            errors.append(f"spec.priors[{path!r}]: the parameter is fixed or tied, so a prior on it has no effect; "
                          "remove the prior (a tied parameter follows the prior of the one it is tied to)")
        elif prior["dist"] == "uniform" and entry.pdef.scale == "real":
            errors.append(f"spec.priors[{path!r}]: {path} is unbounded and takes only a normal prior, "
                          "e.g. {'dist': 'normal', 'mu': 0, 'sigma': 10}")
        elif prior["dist"] == "uniform":
            if not prior["low"] < prior["high"]:
                errors.append(f"spec.priors[{path!r}]: low ({prior['low']}) must be below high ({prior['high']})")
            elif prior["low"] < lo or prior["high"] > hi:
                errors.append(f"spec.priors[{path!r}]: uniform range [{prior['low']}, {prior['high']}] must lie "
                              f"inside the parameter bounds [{lo}, {hi}]")
        elif entry.pdef.scale != "real" and not (lo <= prior["mu"] <= hi):
            errors.append(f"spec.priors[{path!r}]: mu {prior['mu']} is outside the parameter bounds [{lo}, {hi}]")

    fixed = spec.get("fixed", {})
    for path, value in fixed.items():
        entry = resolve("fixed", path)
        if entry is None:
            continue
        if entry.size != 1:
            errors.append(f"spec.fixed[{path!r}]: only scalar parameters can be fixed")
        elif entry.pdef.scale != "real" and not (entry.pdef.low < value < entry.pdef.high):
            errors.append(f"spec.fixed[{path!r}]: {value} is outside ({entry.pdef.low}, {entry.pdef.high})")
    for path, target in spec.get("tied", {}).items():
        entry, tentry = resolve("tied", path), resolve("tied", target)
        if entry is None or tentry is None:
            continue
        if path == target:
            errors.append(f"spec.tied[{path!r}]: a parameter cannot be tied to itself")
        elif entry.size != 1 or tentry.size != 1:
            errors.append(f"spec.tied[{path!r}]: only scalar parameters can be tied")
        elif target in spec.get("tied", {}):
            errors.append(f"spec.tied[{path!r}]: target {target!r} is itself tied; tie both to the same free parameter")
        elif path in fixed:
            errors.append(f"spec.tied[{path!r}]: parameter is also fixed; choose one")
        elif (entry.pdef.low, entry.pdef.high) != (tentry.pdef.low, tentry.pdef.high):
            errors.append(f"spec.tied[{path!r}]: bounds differ from {target!r}; tie like to like "
                          f"(e.g. lens_light.0.center_x to mass.0.center_x)")


def _check_mask(spec: dict[str, Any], grid: Geometry, errors: list[str]) -> None:
    mask = spec.get("mask")
    if not mask:
        return
    ann = mask.get("annulus")
    if ann and ann["r_min"] >= ann["r_max"]:
        errors.append(f"spec.mask.annulus: r_min ({ann['r_min']}) must be below r_max ({ann['r_max']})")
        return
    n = grid.npix
    kept = int(build_mask(mask, n, grid.pixel_scale).sum())
    if kept < MIN_UNMASKED_FRACTION * n * n:
        errors.append(f"spec.mask: keeps {kept} of {n * n} pixels; at least {int(MIN_UNMASKED_FRACTION * 100)}% "
                      "must stay in the likelihood. Shrink the circles or widen the annulus")


def fill_defaults(spec: dict[str, Any], config: EnvConfig | None = None) -> dict[str, Any]:
    """Copy of `spec` with every optional key at its default; checks nothing (validate_spec does)."""
    cfg = config or get_config()
    norm = copy.deepcopy(spec)
    norm.setdefault("lens_light", [])
    norm.setdefault("noise", {})
    norm["noise"].setdefault("model", "given")
    for key in ("init", "priors", "fixed", "tied"):
        norm.setdefault(key, {})
    infer = norm.setdefault("inference", {})
    infer.setdefault("steps", cfg.inference["default_steps"])
    infer.setdefault("learning_rate", cfg.inference["default_learning_rate"])
    infer.setdefault("seed", 0)
    infer.setdefault("restarts", 1)
    infer.setdefault("vi_family", "mean_field")
    infer.setdefault("vi_samples", cfg.inference["default_vi_samples"])
    return norm


def validate_spec(spec: Any, level: int, method: str = "MAP", config: EnvConfig | None = None,
                  grid: Geometry | None = None) -> dict[str, Any]:
    """Raise SpecError listing every problem; return a normalized copy. `grid` (default: the level's) is the image
    a mask is checked against.

    Normalization fills `lens_light: []`, `noise: {model: given}`, empty `init`/`priors`/`fixed`/`tied`,
    and every inference default from levels.yaml.
    """
    cfg = config or get_config()
    lc = cfg.level(level)
    errors: list[str] = []
    if method not in METHODS:
        errors.append(f"method: {method!r} is not a method; use one of {list(METHODS)}")
    elif method not in lc.methods:
        errors.append(f"method: {method!r} is not available at level {level}; use one of {list(lc.methods)}")
    if not isinstance(spec, dict):
        raise SpecError(errors + [f"spec: expected a JSON object like {EXAMPLE_SPEC}, got {type(spec).__name__}"])

    validator = jsonschema.Draft202012Validator(spec_schema(level, cfg))
    schema_errors = sorted(validator.iter_errors(spec), key=lambda e: list(e.absolute_path))
    for err in schema_errors:
        msg = _format_schema_error(err)
        if err.validator == "enum" and err.absolute_path and err.absolute_path[-1] == "type":
            section = err.absolute_path[0]
            msg += f" (level {level} allows {section} components: {list(lc.components.get(section, ()))})"
        if err.validator == "additionalProperties" and not err.absolute_path:
            extra = set(spec) - set(err.schema["properties"])
            if extra & {"fixed", "tied"}:
                msg += f". Fixed and tied parameters start at level 3 (this is level {level})"
            if "mask" in extra:
                msg += f". Likelihood masks start at level 3 (this is level {level})"
        errors.append(msg)
    if errors:
        raise SpecError(errors)

    norm = fill_defaults(spec, cfg)
    if norm["inference"]["vi_family"] == "full_rank" and method != "VI":
        errors.append("spec.inference.vi_family: 'full_rank' only applies with method 'VI'")
    if norm["inference"]["restarts"] > 1 and method != "MAP":
        errors.append("spec.inference.restarts: restarts only apply with method 'MAP'")

    _check_components(norm, lc, errors)
    if not errors:
        _check_values(norm, lc, errors)
        _check_mask(norm, grid or lc.geometry, errors)
    if errors:
        raise SpecError(errors)
    return norm


def count_free_params(spec: dict[str, Any]) -> int:
    """Free scalar parameters of a normalized spec: noise scales only when free, minus fixed and tied ones."""
    layout = build_layout(spec)
    n = 0
    for e in layout.entries:
        if e.section == "noise" and spec["noise"]["model"] != "free":
            continue
        if e.path in spec.get("fixed", {}) or e.path in spec.get("tied", {}):
            continue
        n += e.size
    return n


def describe_dsl(level: int, config: EnvConfig | None = None) -> str:
    """Plain-text description of the components and parameters a level allows, for the agent's prompt."""
    cfg = config or get_config()
    lc = cfg.level(level)
    lines = [f"Level {level} model components (parameter paths are '<section>.<index>.<param>'):"]
    for section in SECTIONS:
        for ctype in lc.components.get(section, ()):
            cdef = get_component(section, ctype)
            params = ", ".join(f"{p.name}" + ("" if p.scale == "real" else f" [{p.low:g}, {p.high:g}]")
                               for p in cdef.params)
            lines.append(f"- {section} {ctype}: {cdef.description}. Params: {params}")
    lines.append(f"- noise models: {', '.join(lc.noise_models)}; 'free' adds "
                 + ", ".join(f"noise.{p.name} [{p.low:g}, {p.high:g}] ({p.description})" for p in NOISE_PARAMS))
    if "SHAPELETS" in lc.components.get("source", ()):
        lines.append(f"- SHAPELETS with n_max adds {shapelet_count(1)}..{shapelet_count(lc.max_shapelet_order)} "
                     "coefficients; cost grows with them")
    lines.append(f"- methods: {', '.join(lc.methods)}; VI families: {', '.join(lc.vi_families)}")
    if lc.fixed_and_tied:
        lines.append("- 'fixed': {path: value}; 'tied': {path: other_path} (scalar params with equal bounds)")
    if lc.masks:
        lines.append("- 'mask': {'exclude_circles': [{x, y, r}], 'annulus': {r_min, r_max}} in arcsec from the "
                     "image centre")
    return "\n".join(lines)
