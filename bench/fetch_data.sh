#!/usr/bin/env sh
# Download the public transcripts listed in bench/data/transcripts.tsv, at the commits the
# benchmark was run on, into bench/data/transcripts/ (about 1.2 GB). Files already there are kept.
#   marcoemrich/agentic_coding_lab  MIT        f297714d28a316ae5b68bbffad3f898ef1ea7f76
#   ryantuck/erdos-ai               Unlicense  8c15e5b7ff55dffecaedf8c3621bf043d4fdf00e
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/data/transcripts"
LIST="$HERE/data/transcripts.tsv"
mkdir -p "$OUT"
grep -v '^#' "$LIST" | while IFS="$(printf '\t')" read -r repo path name; do
  case "$repo" in
    marcoemrich_agentic_coding_lab) at=marcoemrich/agentic_coding_lab/f297714d28a316ae5b68bbffad3f898ef1ea7f76 ;;
    ryantuck_erdos-ai) at=ryantuck/erdos-ai/8c15e5b7ff55dffecaedf8c3621bf043d4fdf00e ;;
    *) echo "unknown repository $repo" >&2; exit 1 ;;
  esac
  [ -s "$OUT/$name" ] || printf '%s\n%s\n' "https://raw.githubusercontent.com/$at/$path" "$OUT/$name"
done | xargs -P 6 -n 2 sh -c 'curl -fsSL --retry 5 --retry-delay 2 -o "$2.part" "$1" && mv "$2.part" "$2"' get
want="$(grep -vc '^#' "$LIST")"
have="$(ls "$OUT" | grep -vc '\.part$')"
echo "$have of $want transcripts in $OUT"
[ "$have" -ge "$want" ]
