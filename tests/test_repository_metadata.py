"""Plugin packaging and curated-fork hygiene invariants."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CURATED_SKILLS = {
    "llm-torch-profiler-analysis",
    "llm-pipeline-analysis",
    "torch-profiler-layer-track",
    "llm-serving-capacity-planner",
}

FORBIDDEN_PATTERNS = (
    "sglang_bbuf",
    "/data/bbuf",
    "docker rm -f",
    "pkill -f",
    "pickle.load",
    "~/Desktop",
)


def test_plugin_and_marketplace_agree():
    plugin = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())
    marketplace = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text())
    entry = next(p for p in marketplace["plugins"] if p["name"] == plugin["name"])
    assert entry["version"] == plugin["version"]


def test_curated_skills_set_and_removed_host_scripts():
    skill_dirs = {p.name for p in (ROOT / "skills").iterdir() if p.is_dir()}
    assert skill_dirs == CURATED_SKILLS

    profiler_scripts = ROOT / "skills/llm-torch-profiler-analysis/scripts"
    assert not (profiler_scripts / "run_vllm_torch_profile_host.sh").exists()
    assert not (profiler_scripts / "run_sglang_torch_profile_host.sh").exists()


def test_no_forbidden_hardcoded_or_unsafe_patterns_in_skills():
    for path in (ROOT / "skills").rglob("*"):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in FORBIDDEN_PATTERNS:
            assert pattern not in text, f"Forbidden pattern {pattern!r} found in {path}"
