import json

import numpy as np
import pytest

from lensenv.agent_prompt import content_parts, format_action, history_reply, parse_action, system_prompt, trim_images
from lensenv.cli import main as cli_main
from lensenv.geometry import psf_summary
from lensenv.real_systems import REAL_SYSTEMS_DIR, load_all, load_system


def test_parse_fenced_and_bare_actions():
    a = parse_action('I will fit.\n```json\n{"tool": "fit", "spec": {"mass": [{"type": "SIS"}]}}\n```')
    assert a["tool"] == "fit"
    b = parse_action('first {"x": 1} then {"tool": "submit", "fit": "fit_2", "claims": {"subhalo": false}}')
    assert b == {"tool": "submit", "fit": "fit_2", "claims": {"subhalo": False}}
    with pytest.raises(ValueError, match="fenced block"):
        parse_action("no json here")


def test_images_become_parts_and_old_ones_are_trimmed():
    parts = content_parts("Observation:", {"a": 1, "image": {"data_png": "AAAA"}, "psf": {"png": "BBBB"}})
    assert json.loads(parts[0]["text"].split("\n", 1)[1]) == {"a": 1, "image": {}, "psf": {}}
    assert [p["type"] for p in parts].count("image_url") == 2
    msgs = [{"role": "user", "content": parts}, {"role": "user", "content": list(parts)}]
    trimmed = trim_images(msgs, keep=2)
    assert sum(p["type"] == "image_url" for m in trimmed for p in m["content"]) == 2
    assert all(p["type"] == "text" for p in trimmed[0]["content"])


def test_cli_validate_cost_and_schema(tmp_path, capsys):
    spec = json.dumps({"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}]})
    assert cli_main(["cost", spec, "--level", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["n_free_params"] == 12
    assert cli_main(["validate", json.dumps({"mass": [{"type": "EPL"}]}), "--level", "1"]) == 1
    assert cli_main(["schema", "--out-dir", str(tmp_path)]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {"spec.schema.json", "spec.level1.schema.json",
                                                    "spec.level2.schema.json", "spec.level3.schema.json"}


def test_real_system_stub_is_labeled_fake():
    assert load_all() == []
    (fake,) = load_all(include_fake=True)
    assert fake.is_fake and "FAKE" in fake.name and fake.image.shape == (64, 64)
    assert fake.anon_id.startswith("real-") and "FAKE" not in fake.anon_id
    assert fake.psf.sum() == pytest.approx(1.0) and fake.geometry.npix == 64
    assert load_system(REAL_SYSTEMS_DIR / "FAKE_example.json").anon_id == fake.anon_id


@pytest.mark.parametrize("visual", [True, False])
@pytest.mark.parametrize("real", [True, False])
def test_briefing_matches_the_modality_and_data(visual, real):
    obs = {"visual": visual, "real_data": real, "claims_required": ["subhalo"], "tools": {"fit": "fit(...)"},
           "dsl": "DSL", "budget": {"total": 100}, "max_turns": 5}
    text = system_prompt(obs)
    assert ("PNGs of the model" in text) is visual
    assert ("there are no images" in text) is not visual
    assert ("independent expert model" in text) is real
    assert ("scored against the truth" in text) is not real


def test_text_payload_carries_no_image_parts():
    parts = content_parts("Tool result:", {"ok": True, "bic": 1.0, "images": {}})
    assert [p["type"] for p in parts] == ["text"]


def test_psf_summary_is_compact_and_recovers_shape_and_asymmetry():
    y, x = np.mgrid[-20:21, -20:21]
    psf = np.exp(-0.5 * ((x / 3.0) ** 2 + (y / 1.5) ** 2))
    psf /= psf.sum()
    summary = psf_summary(psf, pixel_scale=0.05)
    assert "kernel" not in summary
    assert summary["shape"] == [41, 41]
    assert summary["sum"] == pytest.approx(1.0, abs=1e-4)
    assert summary["fwhm_arcsec"] > 0.2
    assert summary["axis_ratio"] < 0.7
    assert len(json.dumps(summary)) < 300


def test_history_keeps_only_the_action():
    action = {"tool": "fit", "spec": {"mass": [{"type": "SIS"}]}, "method": "MAP"}
    assert parse_action(history_reply(action)) == action
    assert history_reply(action) == format_action(action)
    with pytest.raises(ValueError):
        parse_action(history_reply(None))
