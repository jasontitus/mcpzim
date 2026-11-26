#!/usr/bin/env bash
# Pull new Zimfo debug logs and fold them into the conversation corpus.
#
#   tools/logpipe/ingest.sh                 # pull from Firebase Storage, then parse
#   tools/logpipe/ingest.sh --from ~/Downloads/zimfo-logs   # ingest a local dump
#                                           # (AirDrop / Save-to-Files bulk export)
#
# Transport: the app auto-uploads each finished session log to
#   gs://tiltastech-zimfo.firebasestorage.app/debug-logs/<device>/<name>.log
# (works over cellular — a walking session lands without any fiddling). The
# session that is still open on the phone uploads at the app's next launch or
# backgrounding. This script rsyncs that prefix down, so re-runs only fetch
# what's new. `--from` skips the cloud and ingests a directory of .log files.
#
# Auth: uses `gcloud storage` against project tiltastech-zimfo. The bucket
# belongs to the Zimfo Google account; when gcloud's active account is a
# different one, set ZIMFO_GCLOUD_ACCOUNT=<that account> (it is passed as
# --account for these calls only and never changes your gcloud config).
#
# Output: eval/corpus/raw/*.log (verbatim) and eval/corpus/conversations.jsonl
# (one structured conversation per line, deduped by session id). Judge the new
# rows with tools/logpipe/judge.md.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RAW="$ROOT/eval/corpus/raw"
CORPUS="$ROOT/eval/corpus/conversations.jsonl"
BUCKET="gs://tiltastech-zimfo.firebasestorage.app/debug-logs"
PROJECT="tiltastech-zimfo"
mkdir -p "$RAW"

gcs() {
  if [ -n "${ZIMFO_GCLOUD_ACCOUNT:-}" ]; then
    gcloud storage "$@" --project "$PROJECT" --account "$ZIMFO_GCLOUD_ACCOUNT"
  else
    gcloud storage "$@" --project "$PROJECT"
  fi
}

if [ "${1:-}" = "--from" ]; then
  SRC="${2:?--from needs a directory}"
  echo "logpipe: copying *.log from $SRC"
  cp -n "$SRC"/*.log "$RAW"/ 2>/dev/null || true
else
  echo "logpipe: checking $BUCKET"
  ERR="$(mktemp -t logpipe_err)"
  LIST="$(mktemp -t logpipe_ls)"
  trap 'rm -f "$ERR" "$LIST"' EXIT
  # Distinguish "nothing uploaded yet" from "could not read the bucket":
  # an auth or permission failure must never be reported as an empty bucket.
  if gcs ls -r "$BUCKET/**" >"$LIST" 2>"$ERR"; then
    if grep -q '\.log$' "$LIST"; then
      echo "logpipe: rsync $BUCKET/ → $RAW/"
      if ! gcs rsync -r "$BUCKET/" "$RAW/" 2>"$ERR"; then
        echo "logpipe: rsync failed:" >&2
        tail -3 "$ERR" >&2
        exit 1
      fi
    else
      echo "logpipe: no logs in bucket yet — nothing to pull"
    fi
  elif grep -qiE "matched no objects|One or more URLs matched no objects" "$ERR"; then
    echo "logpipe: no logs in bucket yet — nothing to pull"
  else
    echo "logpipe: could not read $BUCKET as $(gcloud config get-value account 2>/dev/null || echo '?')${ZIMFO_GCLOUD_ACCOUNT:+ (using $ZIMFO_GCLOUD_ACCOUNT)}." >&2
    echo "logpipe: run 'gcloud auth login <zimfo account>', or set ZIMFO_GCLOUD_ACCOUNT, or use --from <dir>:" >&2
    tail -3 "$ERR" >&2
    exit 1
  fi
fi

# Parse only sessions not already in the corpus (dedup by session id = log stem).
python3 - "$RAW" "$CORPUS" "$ROOT/tools/logpipe/parse_log.py" <<'PY'
import json, sys, subprocess
from pathlib import Path
raw_dir, corpus_path, parser = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]

seen = set()
if corpus_path.exists():
    for line in corpus_path.open():
        try: seen.add(json.loads(line)["session"])
        except Exception: pass

new_convs, new_sessions = [], set()
for log in sorted(raw_dir.rglob("*.log")):   # recurse into per-device folders
    if log.stem in seen:
        continue
    out = subprocess.run(["python3", parser, str(log)],
                         capture_output=True, text=True)
    for line in out.stdout.splitlines():
        if not line.strip():
            continue
        conv = json.loads(line)
        # A session can split into several conversations (reset); the first
        # keeps the stem, later ones are suffixed so dedup stays stable.
        new_convs.append(line)
        new_sessions.add(conv["session"])

with corpus_path.open("a") as f:
    for line in new_convs:
        f.write(line + "\n")

total = sum(1 for _ in corpus_path.open()) if corpus_path.exists() else 0
print(f"logpipe: +{len(new_convs)} conversations from {len(new_sessions)} new session(s); corpus now {total} conversations")
PY
