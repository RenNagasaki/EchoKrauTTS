#!/usr/bin/env python3
"""Release-day input checks for a wrapper tag, run by the CI job ``release-build``.

    python tools/release/check_release.py --tag 0.0.4.1

Checks, in order: the tag has four numbers; ``engines.json`` has schema
version 1 and no engine whose ``minVersion`` is newer than the tag; the
release notes have a non-blank ``## <tag>`` section and an empty
``## Unreleased`` section. Prints one line per passed check and exits 1 with
the reason at the first failure. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TAG_PATTERN = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$")
ENGINES_SCHEMA_VERSION = 1
UNRELEASED = "Unreleased"


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def check_tag(tag: str) -> str | None:
    if not TAG_PATTERN.match(tag):
        return f"tag {tag!r} is not four dot-separated numbers"
    return None


def check_engines(engines_path: Path, tag: str) -> str | None:
    try:
        doc = json.loads(engines_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"{engines_path.name} is not readable JSON: {exc}"
    if doc.get("version") != ENGINES_SCHEMA_VERSION:
        return (f"{engines_path.name} has version {doc.get('version')!r}; the plugin accepts only "
                f"{ENGINES_SCHEMA_VERSION}")
    engines = doc.get("engines")
    if not isinstance(engines, list) or not engines:
        return f"{engines_path.name} lists no engines"
    for engine in engines:
        minimum = engine.get("minVersion")
        if minimum is None:
            continue
        if not TAG_PATTERN.match(minimum):
            return f"engine {engine.get('id')!r} has minVersion {minimum!r}, not four numbers"
        if version_key(minimum) > version_key(tag):
            return f"engine {engine.get('id')!r} needs {minimum}, newer than the tag {tag}"
    return None


def notes_sections(text: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current: str | None = None
    for line in text.replace("\r\n", "\n").lstrip("\ufeff").split("\n"):
        if line.startswith("## "):
            # rstrip only: the release tool matches the heading line exactly as '## <tag>'.
            current = line[3:].rstrip()
            sections[current] = ""
        elif current is not None:
            sections[current] += line + "\n"
    return sections


def check_notes(notes_path: Path, tag: str | None) -> str | None:
    """With ``tag`` None only the structure is checked (holds at every commit)."""
    try:
        sections = notes_sections(notes_path.read_text(encoding="utf-8"))
    except OSError as exc:
        return f"{notes_path.name} is not readable: {exc}"
    if UNRELEASED not in sections:
        return f"{notes_path.name} has no '## {UNRELEASED}' section"
    if tag is None:
        return None
    if tag not in sections:
        return f"{notes_path.name} has no '## {tag}' section"
    if not sections[tag].strip():
        return f"{notes_path.name} section '## {tag}' is blank"
    if sections[UNRELEASED].strip():
        return f"{notes_path.name} still has entries under '## {UNRELEASED}'; move them under '## {tag}'"
    return None


def run(root: Path, tag: str) -> list[tuple[str, str | None]]:
    results = [("tag", check_tag(tag))]
    if results[0][1] is None:
        results.append(("engines.json", check_engines(root / "engines.json", tag)))
        results.append(("release notes", check_notes(root / "docs" / "RELEASE_NOTES.md", tag)))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tag", required=True, help="the wrapper tag, e.g. 0.0.4.1")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent.parent,
                        help="repo root (default: the checkout this script lives in)")
    args = parser.parse_args(argv)

    for name, error in run(args.root, args.tag):
        if error:
            print(f"FAIL {name}: {error}")
            return 1
        print(f"OK   {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
