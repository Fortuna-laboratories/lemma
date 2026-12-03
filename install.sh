#!/bin/sh
# Install what Lemma needs outside Python, then check it with `lemma doctor`.
#
#   curl -fsSL https://raw.githubusercontent.com/Francesco215/lemma/main/install.sh | sh
#
# Installs uv, Bend and pi with their own installers, without sudo. Everything else,
# clang included (as libclang), comes from PyPI with Lemma.
# Lemma itself goes into your project with `uv add` (printed at the end).
set -eu

LEMMA_SOURCE="${LEMMA_SOURCE:-git+https://github.com/Francesco215/lemma}"
todo=""

say() { printf '%s\n' "$*"; }
step() { printf '\n\033[1m%s\033[0m\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }
later() { todo="$todo
  $*"; }

# uv: Python, the environment and Lemma itself
step "uv"
if have uv; then
    say "found $(uv --version)"
else
    curl -LsSf https://astral.sh/uv/install.sh | sh
    PATH="$HOME/.local/bin:$PATH"
fi

# Bend: the prover
step "Bend"
if have bend || [ -x "$HOME/.bend/bin/bend" ]; then
    say "found $( (have bend && bend version) || "$HOME/.bend/bin/bend" version)"
else
    curl -fsSL https://bend-lang.com/install.sh | sh
fi

# Ask on the terminal even when this script is piped into sh. With no terminal the answer is no.
ask() {
    ( : <>/dev/tty ) 2>/dev/null || return 1
    printf '%s [Y/n] ' "$1" >/dev/tty
    read -r answer </dev/tty || return 1
    case "$answer" in n|N|no|NO) return 1 ;; esac
}

# pi: asks the LLM of your choice to write the CUDA. Its own installer also offers to
# install Node if needed, and at the end to start pi, where /login signs it in.
step "pi"
if have pi; then
    say "found pi $(pi --version)"
else
    curl -fsSL https://pi.dev/install.sh | sh || later "curl -fsSL https://pi.dev/install.sh | sh"
    PATH="$HOME/.pi/agent/bin:$HOME/.local/bin:$PATH"
fi

# Check everything from a throwaway environment; `uv add` later reuses the same downloads.
extra=""
if have nvidia-smi; then extra="[cuda]"; fi
step "lemma doctor"
uvx --from "lemma$extra @ $LEMMA_SOURCE" lemma doctor || true

step "Next"
if [ -n "$todo" ]; then
    say "Still to do:$todo"
    say ""
fi
if [ -f pyproject.toml ] && ask "Add Lemma to the project in $(pwd) with uv add?"; then
    uv add "lemma$extra @ $LEMMA_SOURCE"
    say "Done. Run your code with: uv run train.py"
else
    say "Add Lemma to a project and run it:
  uv init my-project && cd my-project
  uv add \"lemma$extra @ $LEMMA_SOURCE\"
  uv run train.py"
fi
