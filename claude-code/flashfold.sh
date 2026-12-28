#!/bin/sh
# Runs the flashfold that ships with this plugin on any Python 3.10 or newer, so nothing has to be installed.
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
export FLASHFOLD_SRC="$root/src"
# -I keeps the user's project folder and PYTHONPATH out of the way.
main='import os, sys; sys.path.insert(0, os.environ.pop("FLASHFOLD_SRC")); from flashfold.cli import main; main()'
# An app started from the desktop may not have the shell's PATH.
PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin"

for name in python3 python3.14 python3.13 python3.12 python3.11 python3.10 python; do
  at=$(command -v "$name") || continue
  # Apple's own python3 is 3.9, and without the developer tools it opens an install window.
  [ "$at" = /usr/bin/python3 ] && [ "$(uname)" = Darwin ] && continue
  if "$at" -c 'import sys; sys.exit(sys.version_info < (3, 10))' </dev/null >/dev/null 2>&1; then
    exec "$at" -I -c "$main" "$@"
  fi
done
if command -v uv >/dev/null 2>&1; then
  exec uv run --quiet --no-project --python '>=3.10' python -I -c "$main" "$@"
fi
echo "flashfold: needs Python 3.10 or newer (or uv), and found neither" >&2
exit 127
