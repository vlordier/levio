#!/usr/bin/env bash
# LEVIO cross-language numerical consistency test runner.
#
# Runs linters then tests for C, Python, and Rust; reports combined pass/fail.
# Usage: bash run_all.sh  (from any directory)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST_DIR="$SCRIPT_DIR/../levio_rust"

RED='\033[0;31m'
GREEN='\033[0;32m'
BOLD='\033[1m'
RESET='\033[0m'

pass() { echo -e "${GREEN}  PASS${RESET}  $1"; }
fail() { echo -e "${RED}  FAIL${RESET}  $1"; }

echo -e "${BOLD}LEVIO cross-language numerical consistency tests${RESET}"
echo "================================================"

FAILED=0

# ── Lint ──────────────────────────────────────────────────────────────────────
echo -e "\n${BOLD}[lint] Static analysis (all warnings as errors)${RESET}"

# C: build triggers -Wall -Wextra -Werror -Wshadow -Wdouble-promotion -Wformat=2
if (cd "$SCRIPT_DIR/c" && make -s 2>&1); then
    pass "C  (cc -Wall -Wextra -Werror -Wshadow -Wdouble-promotion -Wformat=2)"
else
    fail "C  compile"
    FAILED=$((FAILED + 1))
fi

# Python: ruff (E W F I UP B C4 SIM RUF, warnings-as-errors)
if python3 -m ruff check --quiet "$SCRIPT_DIR/python/test_numerics.py"; then
    pass "Python  (ruff E W F I UP B C4 SIM RUF)"
else
    fail "Python  (ruff)"
    FAILED=$((FAILED + 1))
fi

# Rust: clippy with -D warnings (all lints fatal)
if (cd "$RUST_DIR" && cargo clippy --quiet -- -D warnings 2>&1); then
    pass "Rust  (cargo clippy -D warnings)"
else
    fail "Rust  (cargo clippy)"
    FAILED=$((FAILED + 1))
fi

# ── C ─────────────────────────────────────────────────────────────────────────
echo -e "\n${BOLD}[1/3] C (standalone, no GAP9 SDK)${RESET}"
if (cd "$SCRIPT_DIR/c" && make -s run); then
    pass "C test_numerics"
else
    fail "C test_numerics"
    FAILED=$((FAILED + 1))
fi

# ── Python ────────────────────────────────────────────────────────────────────
echo -e "\n${BOLD}[2/3] Python (NumPy reference)${RESET}"
if python3 "$SCRIPT_DIR/python/test_numerics.py"; then
    pass "Python test_numerics"
else
    fail "Python test_numerics"
    FAILED=$((FAILED + 1))
fi

# ── Rust ──────────────────────────────────────────────────────────────────────
echo -e "\n${BOLD}[3/3] Rust (levio crate)${RESET}"
if (cd "$RUST_DIR" && cargo test --test cross_lang --quiet 2>&1); then
    pass "Rust cross_lang"
else
    fail "Rust cross_lang"
    FAILED=$((FAILED + 1))
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "================================================"
if [ "$FAILED" -eq 0 ]; then
    echo -e "${GREEN}${BOLD}All lint + test steps passed.${RESET}"
    exit 0
else
    echo -e "${RED}${BOLD}$FAILED step(s) FAILED.${RESET}"
    exit 1
fi
