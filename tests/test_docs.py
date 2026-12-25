"""The documentation keeps up with the code."""

import argparse
import ast
import re
from pathlib import Path

import pytest

from tensortrace.cli import build_parser

ROOT = Path(__file__).parent.parent
GUIDE = ROOT / "docs" / "ONBOARDING.md"
DIAGRAMS = sorted((ROOT / "docs" / "diagrams").glob("*.mmd"))
PAGES = [*sorted(ROOT.glob("*.md")), *sorted((ROOT / "docs").glob("*.md")),
         ROOT / "llms.txt"]
COMMANDS = next(a for a in build_parser()._actions
                if isinstance(a, argparse._SubParsersAction)).choices


def _prose(page: Path) -> str:
    return re.sub(r"^```.*?^```", "", page.read_text(), flags=re.S | re.M)


def _anchors(page: Path) -> set[str]:
    """Heading anchors as GitHub makes them."""
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")
            for h in re.findall(r"^#+ (.+?)\s*$", _prose(page), flags=re.M)}


def _members() -> dict[str, set[str]]:
    """Every class in the package, with its fields, attributes and methods."""
    found: dict[str, set[str]] = {}
    for path in (ROOT / "src").rglob("*.py"):
        for cls in ast.walk(ast.parse(path.read_text())):
            if not isinstance(cls, ast.ClassDef):
                continue
            names = found.setdefault(cls.name, set())
            for node in ast.walk(cls):
                if isinstance(node, ast.FunctionDef):
                    names.add(node.name)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    names.add(node.id)
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                    names.add(node.attr)
    return found


@pytest.mark.parametrize("path", DIAGRAMS, ids=lambda p: p.stem)
def test_guide_shows_the_diagram_files(path):
    assert f"```mermaid\n{path.read_text().rstrip()}\n```" in GUIDE.read_text(), (
        f"copy {path.name} into docs/ONBOARDING.md")


def test_class_diagrams_match_the_code():
    code, checked = _members(), 0
    for path in DIAGRAMS:
        for name, body in re.findall(r"^\s*class (\w+) \{\n(.*?)^\s*\}", path.read_text(),
                                     flags=re.S | re.M):
            assert name in code, f"{path.name}: no class {name}"
            for line in map(str.strip, body.splitlines()):
                if line and not line.startswith("<<"):
                    member = re.match(r"\w+", line)[0]
                    assert member in code[name], f"{path.name}: {name} has no {member}"
                    checked += 1
    assert checked > 50


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_links_lead_somewhere(page):
    for target in re.findall(r"\]\(([^)\s]+)\)", _prose(page)):
        if "://" in target:
            continue
        name, _, anchor = target.partition("#")
        file = page.parent / name if name else page
        assert file.exists(), target
        if anchor:
            assert anchor in _anchors(file), target


def test_llms_txt_names_real_commands():
    named = set(re.findall(r"`tensortrace (\w+)", (ROOT / "llms.txt").read_text()))
    assert len(named) > 8 and named <= set(COMMANDS)


@pytest.mark.parametrize("command", COMMANDS)
def test_commands_are_documented_and_have_help(command, capsys):
    assert f"tensortrace {command}" in (ROOT / "MANUAL.md").read_text()
    with pytest.raises(SystemExit) as done:
        build_parser().parse_args([command, "--help"])
    assert done.value.code == 0 and "usage:" in capsys.readouterr().out
