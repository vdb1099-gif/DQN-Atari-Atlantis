"""Package notices and release-content checks."""
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]

def test_license_notices_and_packaging():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert config["license"] == "MIT"
    assert set(config["license-files"]) == {"LICENSE", "THIRD_PARTY_NOTICES.md"}
    notice = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "2019 CleanRL developers" in notice
    assert "2019 Antonin Raffin" in notice
    assert "2017 OpenAI" in notice
    assert notice.count("Permission is hereby granted") == 4
    assert notice.count("THE SOFTWARE IS PROVIDED") == 4

def test_project_configuration_and_readme_links():
    assert (ROOT / "configs/atlantis.yaml").is_file()
    assert (ROOT / "docs/behavior.md").is_file()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "THIRD_PARTY_NOTICES.md" in readme
    assert "No trained model is bundled" in readme

def test_release_sources_are_text_only():
    for directory in ("src", "tests", "docs", "configs"):
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                assert path.suffix in {".py", ".md", ".yaml"}
                assert b"\0" not in path.read_bytes()
