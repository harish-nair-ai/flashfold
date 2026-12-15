#!/usr/bin/env sh
# Fetch the public transcripts the benchmark uses, at the commits it was run on,
# and link the ones listed in bench/data/transcripts.tsv into bench/data/transcripts/.
#   marcoemrich/agentic_coding_lab  MIT        f297714d28a316ae5b68bbffad3f898ef1ea7f76
#   ryantuck/erdos-ai               Unlicense  8c15e5b7ff55dffecaedf8c3621bf043d4fdf00e
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/data/src"
OUT="$HERE/data/transcripts"
mkdir -p "$SRC" "$OUT"
get() { # name url commit
  if [ ! -d "$SRC/$1/.git" ]; then git clone --quiet --filter=blob:none "$2" "$SRC/$1"; fi
  git -C "$SRC/$1" checkout --quiet "$3"
}
get marcoemrich_agentic_coding_lab https://github.com/marcoemrich/agentic_coding_lab f297714d28a316ae5b68bbffad3f898ef1ea7f76
get ryantuck_erdos-ai https://github.com/ryantuck/erdos-ai 8c15e5b7ff55dffecaedf8c3621bf043d4fdf00e
n=0
grep -v '^#' "$HERE/data/transcripts.tsv" | while IFS="$(printf '\t')" read -r repo path name; do
  ln -sf "$SRC/$repo/$path" "$OUT/$name"
done
echo "linked $(ls "$OUT" | wc -l) transcripts into $OUT"
