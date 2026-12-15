#!/usr/bin/env sh
# Fetch foldback at the version flashfold is checked against, and make its
# sources loadable by Node's type stripping (imports end in .ts, not .js).
set -eu
COMMIT=7ec8874a17c7a89b6627656fe59f6849d99f36ed   # foldback v0.3.1
DEST="$(dirname "$0")/../.foldback-ts"
rm -rf "$DEST"
git clone --quiet https://github.com/parratt-labs/foldback "$DEST"
git -C "$DEST" checkout --quiet "$COMMIT"
for f in "$DEST"/src/*.ts; do sed -i.bak "s/\.js'/.ts'/g" "$f" && rm "$f.bak"; done
echo "foldback $COMMIT ready in $DEST/src"
