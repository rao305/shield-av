"""Checks that the static replay viewer and its bundled data are complete and offline."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer"
DATA = VIEWER / "data"
EXPECTED_REPLAYS = 8
PLANNERS = ("pure_learned", "learned_plus_shield", "rule_based", "log_replay_ego")


class _AssetParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name in ("src", "href") and value is not None:
                self.refs.append((tag, value))


def test_viewer_index_exists() -> None:
    assert (VIEWER / "index.html").is_file()
    assert (VIEWER / "app.js").is_file()
    assert (VIEWER / "style.css").is_file()


def test_viewer_has_no_external_dependencies() -> None:
    parser = _AssetParser()
    parser.feed((VIEWER / "index.html").read_text())
    assert parser.refs, "expected local script and stylesheet references"
    for _tag, value in parser.refs:
        assert not re.match(r"^(https?:)?//", value), f"external reference: {value}"
        if not value.startswith("data:"):
            assert (VIEWER / value).is_file(), f"missing local asset: {value}"
    for name in ("app.js", "style.css"):
        text = (VIEWER / name).read_text()
        assert "https://" not in text and "http://" not in text, f"external URL in {name}"
    assert "@import" not in (VIEWER / "style.css").read_text()


def test_manifest_lists_all_replays() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    assert len(manifest) == EXPECTED_REPLAYS
    files = [entry["file"] for entry in manifest]
    assert len(set(files)) == EXPECTED_REPLAYS
    assert [f[:2] for f in files] == [f"{i:02d}" for i in range(1, EXPECTED_REPLAYS + 1)]
    for entry in manifest:
        for key in ("file", "scenario_id", "city", "category", "note", "outcomes"):
            assert key in entry, f"{entry.get('file')} missing {key}"


@pytest.mark.parametrize("index", range(EXPECTED_REPLAYS))
def test_replay_files_load(index: int) -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    entry = manifest[index]
    path = DATA / entry["file"]
    assert path.is_file()
    replay = json.loads(path.read_text())
    assert replay["scenario_id"] == entry["scenario_id"]
    assert replay["city"] == entry["city"]
    for key in ("drivable_areas", "lane_centerlines", "lane_boundaries"):
        assert replay["map"][key], f"{entry['file']} has empty map layer {key}"
    assert replay["map"]["drivable_areas"]
    for name in PLANNERS:
        p = replay["planners"][name]
        assert len(p["ego"]["x"]) == 61
        assert len(p["ego"]["y"]) == 61
        assert len(p["ego"]["heading"]) == 61
        assert len(p["agents"]) == 61
        assert len(p["series"]["speed_m_s"]) == 61
        assert len(p["series"]["drivable_clearance_m"]) == 60
    shield = replay["planners"]["learned_plus_shield"]["shield"]
    for key in ("reason", "fallback_mode", "intervened"):
        assert len(shield[key]) == 60
    outcome = entry["outcomes"]["learned_plus_shield"]
    metrics = replay["planners"]["learned_plus_shield"]["metrics"]
    assert metrics["collision"] == outcome["collision"]
    assert metrics["off_road"] == outcome["off_road"]


def test_failure_case_is_included() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    failure = [e for e in manifest if e["category"] == "shield_failure"]
    assert len(failure) == 1
    assert failure[0]["file"].startswith("08_")
    assert failure[0]["outcomes"]["learned_plus_shield"]["collision"] is True


def test_reactive_scenario_bundles_other_mode() -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    entry = next(e for e in manifest if e["category"] == "reactive_vs_log_replay")
    replay = json.loads((DATA / entry["file"]).read_text())
    assert replay["other_mode"]["traffic_mode"] == "reactive"
    assert set(replay["other_mode"]["planners"]) == set(PLANNERS)
