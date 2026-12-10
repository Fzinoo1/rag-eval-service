#!/usr/bin/env bash
# Claude Code PreToolUse hook: before any `git commit`, run lint and tests.
# Exit code 2 blocks the commit and shows the failure to Claude so it can fix it.
set -u
input="$(cat)"
cmd="$(printf '%s' "$input" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("command",""))' 2>/dev/null)"

case "$cmd" in
  *"git commit"*) ;;
  *) exit 0 ;;
esac

cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
py=python3
[ -x .venv/bin/python ] && py=.venv/bin/python

if ! out="$("$py" -m ruff check . 2>&1 && "$py" -m ruff format --check . 2>&1)"; then
  printf 'Commit blocked: ruff failed. Fix these first:\n%s\n' "$out" >&2
  exit 2
fi
if ! out="$("$py" -m pytest -q 2>&1)"; then
  printf 'Commit blocked: tests failed.\n%s\n' "$(printf '%s' "$out" | tail -25)" >&2
  exit 2
fi
exit 0
