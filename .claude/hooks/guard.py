#!/usr/bin/env python3
"""PreToolUse hook enforcing the information barrier between the agents.

Called from agent frontmatter as `guard.py writer` or `guard.py tester`.
Exit 0 allows the tool call. Exit 2 blocks it, and stderr is shown to the agent.

This is a guardrail against accidental reads, not a sandbox: an agent that
deliberately tried could still find indirect routes around it.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys

PROJECT = os.path.realpath(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())

TESTER_READABLE = {"tests", "docs", "README.md", "CLAUDE.md", "pyproject.toml", "environment.yml"}
WRITER_SEARCHABLE = {"src", "scripts", "docs"}
PYTHON = {"python", "python3"}
SHELL_METACHARS = re.compile(r"[;&|<>`$\n]")
LEAKY_PYTEST_FLAGS = {"-l", "--showlocals", "--full-trace", "--pdb", "--trace"}
SOURCE_PEEKING = re.compile(r"\binspect\b|getsource|__code__|linecache")
MODULE_NAME = re.compile(r"[A-Za-z_][\w.]*")
TESTS_OUTSIDE_DRAFTING = re.compile(r"tests(?!/drafting\b)")


def block(reason: str) -> None:
    print(f"Blocked by guard: {reason}", file=sys.stderr)
    sys.exit(2)


def rel_path(path: str | None) -> str | None:
    """`path` relative to the project root, with '/' separators ('.' for the root, None if outside)."""
    full = os.path.realpath(os.path.join(PROJECT, path or ""))
    rel = os.path.relpath(full, PROJECT).replace("\\", "/")
    if rel == ".." or rel.startswith("../"):
        return None
    return rel


def top_level(path: str | None) -> str | None:
    rel = rel_path(path)
    return None if rel is None else rel.split("/")[0]


def in_drafting(path: str | None) -> bool:
    rel = rel_path(path)
    return rel is not None and (rel == "tests/drafting" or rel.startswith("tests/drafting/"))


def in_real_tests(path: str | None) -> bool:
    return top_level(path) == "tests" and not in_drafting(path)


# ---------- tester ----------

def check_tester(tool: str, inp: dict) -> None:
    if tool == "Read":
        path = inp.get("file_path")
        if top_level(path) not in TESTER_READABLE or in_drafting(path):
            block("the tester may read only tests/ (not tests/drafting/), docs/, README.md, CLAUDE.md, "
                  "pyproject.toml, environment.yml. Use `python -m pydoc sim.<module>` for interfaces.")
    elif tool in ("Write", "Edit"):
        if not in_real_tests(inp.get("file_path")):
            block("the tester may write only inside tests/, excluding tests/drafting/.")
        if SOURCE_PEEKING.search(inp.get("content", "") + inp.get("new_string", "")):
            block("tests must not inspect implementation source.")
    elif tool == "Bash":
        check_tester_command(inp.get("command", ""))


def check_tester_command(command: str) -> None:
    if SHELL_METACHARS.search(command):
        block("no pipes, redirects, chaining, or substitutions; run one allowed command at a time.")
    tokens = shlex.split(command)
    if is_pytest(tokens) or is_pydoc(tokens) or is_tester_git(tokens):
        return
    block('the tester may run only `python -m pytest --tb=line --ignore=tests/drafting ...`, '
          '`python -m pydoc <module>`, `git status`, `git add tests/...`, and `git commit -m "..."`.')


def is_pytest(tokens: list[str]) -> bool:
    if len(tokens) < 3 or tokens[0] not in PYTHON or tokens[1:3] != ["-m", "pytest"]:
        return False
    args = tokens[3:]
    if [a for a in args if a.startswith("--tb")] != ["--tb=line"]:
        block("run pytest with exactly `--tb=line`; other traceback modes print source code.")
    if "--ignore=tests/drafting" not in args:
        block("run pytest with `--ignore=tests/drafting`; the writer's scratch tests are off limits.")
    if LEAKY_PYTEST_FLAGS & set(args):
        block(f"pytest flags {sorted(LEAKY_PYTEST_FLAGS)} are not allowed; they print source or locals.")
    if any(in_drafting(a) for a in args if not a.startswith("-")):
        block("don't run the writer's scratch tests in tests/drafting/.")
    return True


def is_pydoc(tokens: list[str]) -> bool:
    return (len(tokens) == 4 and tokens[0] in PYTHON and tokens[1:3] == ["-m", "pydoc"]
            and MODULE_NAME.fullmatch(tokens[3]) is not None)


def is_tester_git(tokens: list[str]) -> bool:
    if tokens == ["git", "status"]:
        return True
    if tokens[:2] == ["git", "add"] and len(tokens) > 2:
        return all(in_real_tests(p) for p in tokens[2:])
    return len(tokens) == 4 and tokens[:3] == ["git", "commit", "-m"]


# ---------- writer ----------

def check_writer(tool: str, inp: dict) -> None:
    if tool in ("Read", "Write", "Edit"):
        if in_real_tests(inp.get("file_path")):
            block("the writer may use only tests/drafting/; work from the tester's failure report.")
    elif tool == "Grep":
        path = inp.get("path")
        if top_level(path) not in WRITER_SEARCHABLE and not in_drafting(path):
            block("give Grep a path inside src/, scripts/, docs/, or tests/drafting/.")
    elif tool == "Bash":
        check_writer_command(inp.get("command", ""))


def check_writer_command(command: str) -> None:
    if TESTS_OUTSIDE_DRAFTING.search(command):
        block("the writer may touch only tests/drafting/ under tests/.")
    if re.search(r"\bgit\s+push\b", command):
        block("agents never push; the user pushes manually.")
    if "pytest" in command and "tests/drafting" not in command:
        block("run pytest only on your scratch tests: `python -m pytest tests/drafting`.")


def main() -> None:
    role = sys.argv[1]
    event = json.load(sys.stdin)
    checks = {"tester": check_tester, "writer": check_writer}
    checks[role](event.get("tool_name", ""), event.get("tool_input") or {})
    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # fail closed: a crashing guard must not let the call through
        block(f"guard error ({exc!r}); failing closed.")
