#!/usr/bin/env bash
# Verify that grammar/bac.y is LALR(1): Bison fails on any shift/reduce or
# reduce/reduce conflict. Modelled on the Panini repository's
# tools/check-panini-grammar.sh.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
grammar="${1:-$repo_root/grammar/bac.y}"
output_dir="${2:-${TMPDIR:-/tmp}/bac-grammar}"

if ! command -v bison >/dev/null 2>&1; then
  echo "error: GNU Bison is required to check $grammar" >&2
  exit 127
fi

mkdir -p "$output_dir"
bison \
  --warnings=all \
  -Werror=conflicts-sr \
  -Werror=conflicts-rr \
  --report=all \
  --report-file="$output_dir/bac.output" \
  --graph="$output_dir/bac.dot" \
  --output="$output_dir/bac.c" \
  "$grammar"

states="$(sed -n 's/^State \([0-9][0-9]*\)$/\1/p' "$output_dir/bac.output" | tail -1)"
echo "BAC grammar is LALR(1): no shift/reduce or reduce/reduce conflicts."
echo "Automaton states: $((states + 1))"
echo "State report:     $output_dir/bac.output"
