#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  echo "usage: $0 SIGNED_URL OUTPUT_FILE TOTAL_BYTES [PARTS]" >&2
  exit 2
}

[[ $# -ge 3 && $# -le 4 ]] || usage

URL=$1
OUTPUT=$2
TOTAL_BYTES=$3
PARTS=${4:-16}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-20}
REQUEST_BYTES=${REQUEST_BYTES:-268435456}

[[ "$TOTAL_BYTES" =~ ^[0-9]+$ && "$TOTAL_BYTES" -gt 0 ]] || {
  echo "TOTAL_BYTES must be a positive integer" >&2
  exit 2
}
[[ "$PARTS" =~ ^[0-9]+$ && "$PARTS" -ge 2 && "$PARTS" -le 64 ]] || {
  echo "PARTS must be an integer from 2 to 64" >&2
  exit 2
}
[[ "$REQUEST_BYTES" =~ ^[0-9]+$ && "$REQUEST_BYTES" -gt 0 ]] || {
  echo "REQUEST_BYTES must be a positive integer" >&2
  exit 2
}
command -v curl >/dev/null || { echo "curl is required" >&2; exit 2; }

OUTPUT=$(realpath -m "$OUTPUT")
PART_DIR="${OUTPUT}.parts"
mkdir -p "$(dirname "$OUTPUT")" "$PART_DIR"

if [[ -e "$OUTPUT" && ! -f "$OUTPUT" ]]; then
  echo "output is not a regular file: $OUTPUT" >&2
  exit 1
fi
if ! mkdir "$PART_DIR/.lock" 2>/dev/null; then
  echo "another range download appears to be using: $PART_DIR" >&2
  exit 1
fi
cleanup_lock() {
  rmdir "$PART_DIR/.lock" 2>/dev/null || true
}
trap cleanup_lock EXIT

part_path() {
  printf '%s/part-%04d' "$PART_DIR" "$1"
}

download_part() {
  local index=$1
  local start=$((TOTAL_BYTES * index / PARTS))
  local end=$((TOTAL_BYTES * (index + 1) / PARTS - 1))
  local expected=$((end - start + 1))
  local part
  part=$(part_path "$index")
  local log="${part}.log"

  if [[ "$index" -eq 0 && ! -e "$part" && -f "$OUTPUT" ]]; then
    ln "$OUTPUT" "$part"
  fi
  if [[ -e "$part" && ! -f "$part" ]]; then
    echo "part $index is not a regular file" >&2
    return 1
  fi

  local current=0
  if [[ -f "$part" ]]; then
    current=$(stat -c '%s' "$part")
  fi
  if (( current > expected )); then
    echo "part $index is larger than its range: $current > $expected" >&2
    return 1
  fi

  while (( current < expected )); do
    local request_start=$((start + current))
    local request_end=$((request_start + REQUEST_BYTES - 1))
    (( request_end > end )) && request_end=$end
    local request_expected=$((request_end - request_start + 1))
    local attempt=0
    local tmp="${part}.incoming"
    local headers="${tmp}.headers"
    local actual=0
    local content_range=''

    while :; do
      attempt=$((attempt + 1))
      rm -f "$tmp" "$headers"
      {
        printf 'range=%d-%d attempt=%d\n' "$request_start" "$request_end" "$attempt"
        curl --location --fail --silent --show-error --retry 3 --retry-all-errors \
          --connect-timeout 30 --speed-time 60 --speed-limit 1024 \
          --range "${request_start}-${request_end}" \
          --dump-header "$headers" --output "$tmp" "$URL"
      } >"$log" 2>&1 || true

      actual=0
      [[ -f "$tmp" ]] && actual=$(stat -c '%s' "$tmp")
      content_range=''
      if [[ -f "$headers" ]]; then
        content_range=$(awk 'BEGIN { IGNORECASE = 1 } /^Content-Range:/ { gsub("\r", ""); value = $3 } END { print value }' "$headers")
      fi
      if [[ "$content_range" == "${request_start}-"*"/${TOTAL_BYTES}" && "$actual" -gt 0 && "$actual" -le "$request_expected" ]]; then
        cat "$tmp" >> "$part"
        rm -f "$tmp" "$headers"
        current=$(stat -c '%s' "$part")
        break
      fi

      rm -f "$tmp" "$headers"
      if (( attempt >= MAX_ATTEMPTS )); then
        echo "part $index failed after $attempt attempts; see $log" >&2
        return 1
      fi
      sleep $((attempt < 6 ? attempt * 2 : 10))
    done
  done
  [[ "$current" -eq "$expected" ]]
}

echo "Downloading $TOTAL_BYTES bytes in $PARTS parallel ranges"
echo "Output: $OUTPUT"
echo "Parts:  $PART_DIR"
echo "Chunk:  $REQUEST_BYTES bytes"

pids=()
for ((index = 0; index < PARTS; index++)); do
  download_part "$index" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if (( status != 0 )); then
  echo "download incomplete; rerun the same command to resume completed parts" >&2
  exit 1
fi

for ((index = 0; index < PARTS; index++)); do
  part=$(part_path "$index")
  start=$((TOTAL_BYTES * index / PARTS))
  end=$((TOTAL_BYTES * (index + 1) / PARTS - 1))
  expected=$((end - start + 1))
  actual=$(stat -c '%s' "$part")
  [[ "$actual" -eq "$expected" ]] || {
    echo "part $index has size $actual, expected $expected" >&2
    exit 1
  }
done

temporary="${OUTPUT}.assembling.$$"
if [[ -e "$temporary" ]]; then
  echo "assembly path already exists: $temporary" >&2
  exit 1
fi
for ((index = 0; index < PARTS; index++)); do
  cat "$(part_path "$index")" >> "$temporary"
done
assembled=$(stat -c '%s' "$temporary")
if [[ "$assembled" -ne "$TOTAL_BYTES" ]]; then
  rm -f "$temporary"
  echo "assembled file has size $assembled, expected $TOTAL_BYTES" >&2
  exit 1
fi
mv -f "$temporary" "$OUTPUT"
rm -rf "$PART_DIR"
echo "Complete: $OUTPUT ($assembled bytes)"
