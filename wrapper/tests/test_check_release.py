"""Tests for ``tools/release/check_release.py`` (release-day input checks of the CI job release-build)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = REPO_ROOT / "tools" / "release" / "check_release.py"

# The release zip ships wrapper/tests but not tools/, so an installed wrapper has no script to test.
pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="tools/release not present")

TAG = "0.0.4.1"
NOTES = (
    "# Release notes\n\nIntro.\n\n## Unreleased\n\n"
    f"## {TAG}\n\n- Engine uninstall.\n\n"
    "## 0.0.3.2\n\n- Older entry.\n"
)


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("check_release_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _repo(tmp_path: Path, *, engines: dict | None = None, notes: str = NOTES) -> Path:
    doc = engines if engines is not None else {
        "version": 1,
        "engines": [{"id": "xtts", "minVersion": "0.0.0.1"}, {"id": "omnivoice", "minVersion": "0.0.3.0"}],
    }
    (tmp_path / "engines.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "RELEASE_NOTES.md").write_text(notes, encoding="utf-8")
    return tmp_path


def test_valid_repo_passes_every_check(check, tmp_path, capsys):
    assert check.main(["--tag", TAG, "--root", str(_repo(tmp_path))]) == 0
    assert capsys.readouterr().out == "OK   tag\nOK   engines.json\nOK   release notes\n"


@pytest.mark.parametrize("tag", ["0.0.4", "v0.0.4.1", "0.0.4.1.0", "0.0.4.x"])
def test_tag_that_is_not_four_numbers_is_refused(check, tmp_path, capsys, tag):
    assert check.main(["--tag", tag, "--root", str(_repo(tmp_path))]) == 1
    assert capsys.readouterr().out == f"FAIL tag: tag {tag!r} is not four dot-separated numbers\n"


def test_engine_newer_than_the_tag_is_refused(check, tmp_path):
    root = _repo(tmp_path, engines={"version": 1, "engines": [{"id": "next", "minVersion": "0.0.5.0"}]})
    assert check.check_engines(root / "engines.json", TAG) == "engine 'next' needs 0.0.5.0, newer than the tag 0.0.4.1"


def test_engine_of_exactly_the_tag_passes(check, tmp_path):
    root = _repo(tmp_path, engines={"version": 1, "engines": [{"id": "new", "minVersion": TAG}]})
    assert check.check_engines(root / "engines.json", TAG) is None


def test_versions_compare_numerically_not_as_text(check, tmp_path):
    root = _repo(tmp_path, engines={"version": 1, "engines": [{"id": "new", "minVersion": "0.0.4.10"}]})
    assert check.check_engines(root / "engines.json", "0.0.4.9") == "engine 'new' needs 0.0.4.10, newer than the tag 0.0.4.9"
    assert check.check_engines(root / "engines.json", "0.0.4.10") is None


def test_engines_schema_version_other_than_one_is_refused(check, tmp_path):
    root = _repo(tmp_path, engines={"version": 2, "engines": [{"id": "xtts"}]})
    assert check.check_engines(root / "engines.json", TAG) == "engines.json has version 2; the plugin accepts only 1"


def test_engines_without_entries_is_refused(check, tmp_path):
    root = _repo(tmp_path, engines={"version": 1, "engines": []})
    assert check.check_engines(root / "engines.json", TAG) == "engines.json lists no engines"


def test_missing_section_for_the_tag_is_refused(check, tmp_path):
    root = _repo(tmp_path, notes="## Unreleased\n\n## 0.0.3.2\n\n- Older entry.\n")
    assert check.check_notes(root / "docs" / "RELEASE_NOTES.md", TAG) == "RELEASE_NOTES.md has no '## 0.0.4.1' section"


def test_longer_tag_with_the_same_prefix_does_not_count(check, tmp_path):
    root = _repo(tmp_path, notes="## Unreleased\n\n## 0.0.4.10\n\n- Entry.\n")
    assert check.check_notes(root / "docs" / "RELEASE_NOTES.md", TAG) == "RELEASE_NOTES.md has no '## 0.0.4.1' section"


def test_heading_with_two_spaces_does_not_count(check, tmp_path):
    root = _repo(tmp_path, notes=f"## Unreleased\n\n##  {TAG}\n\n- Entry.\n")
    assert check.check_notes(root / "docs" / "RELEASE_NOTES.md", TAG) == "RELEASE_NOTES.md has no '## 0.0.4.1' section"


def test_blank_section_is_refused(check, tmp_path):
    root = _repo(tmp_path, notes=f"## Unreleased\n\n## {TAG}\n\n  \n## 0.0.3.2\n\n- Older entry.\n")
    assert check.check_notes(root / "docs" / "RELEASE_NOTES.md", TAG) == "RELEASE_NOTES.md section '## 0.0.4.1' is blank"


def test_entries_left_under_unreleased_are_refused(check, tmp_path):
    root = _repo(tmp_path, notes=NOTES.replace("## Unreleased\n\n", "## Unreleased\n\n- Forgotten.\n\n"))
    assert check.check_notes(root / "docs" / "RELEASE_NOTES.md", TAG) == (
        "RELEASE_NOTES.md still has entries under '## Unreleased'; move them under '## 0.0.4.1'")


def test_notes_without_unreleased_section_are_refused(check, tmp_path):
    root = _repo(tmp_path, notes=f"## {TAG}\n\n- Entry.\n")
    assert check.check_notes(root / "docs" / "RELEASE_NOTES.md", None) == "RELEASE_NOTES.md has no '## Unreleased' section"


def test_crlf_notes_with_byte_order_mark_are_read_like_lf(check, tmp_path):
    root = _repo(tmp_path, notes="\ufeff" + NOTES.replace("\n", "\r\n"))
    assert check.check_notes(root / "docs" / "RELEASE_NOTES.md", TAG) is None


def test_failed_tag_check_stops_before_the_file_checks(check, tmp_path):
    assert [name for name, _ in check.run(tmp_path, "0.0.4")] == ["tag"]


def test_real_repo_files_hold_the_checks_valid_at_every_commit(check):
    assert check.check_engines(REPO_ROOT / "engines.json", "9999.0.0.0") is None
    assert check.check_notes(REPO_ROOT / "docs" / "RELEASE_NOTES.md", None) is None
