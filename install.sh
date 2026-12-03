#!/bin/sh
# Install what Lemma needs outside Python, then check it with `lemma doctor`.
#
#   curl -fsSL https://raw.githubusercontent.com/Francesco215/lemma/main/install.sh | sh
#
# Installs uv, Bend and pi (when Node 22.19+ is there) for the current user, without sudo.
# clang needs your package manager, so for it this script prints the command to run.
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

# clang: reads the LLM's CUDA into a syntax tree (any recent version, no CUDA SDK)
step "clang"
if have clang; then
    say "found $(clang --version | head -n 1)"
elif have apt-get; then later "sudo apt-get install -y clang"
elif have dnf; then later "sudo dnf install -y clang"
elif have pacman; then later "sudo pacman -S clang"
elif have brew; then later "brew install llvm"
else later "install clang with your package manager"
fi
have clang || say "not found: install it with the command printed at the end"

# pi: asks the LLM of your choice to write the CUDA (needs Node 22.19 or newer).
# Sign it in afterwards: an API key such as ANTHROPIC_API_KEY, or run `pi` and /login.
step "pi"
PI_PACKAGE="@earendil-works/pi-coding-agent"
if have pi; then
    say "found pi $(pi --version)"
elif have node && have npm && node -e 'const [a, b] = process.versions.node.split(".").map(Number); process.exit(a > 22 || (a === 22 && b >= 19) ? 0 : 1)'; then
    if ! npm install -g --ignore-scripts "$PI_PACKAGE"; then
        say "npm could not install globally without sudo"
        later "sudo npm install -g --ignore-scripts $PI_PACKAGE"
    fi
else
    say "needs Node 22.19 or newer: https://nodejs.org"
    later "install Node 22.19+, then: npm install -g --ignore-scripts $PI_PACKAGE"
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
say "Add Lemma to a project and run it:
  uv init my-project && cd my-project
  uv add \"lemma$extra @ $LEMMA_SOURCE\"
  uv run train.py"
