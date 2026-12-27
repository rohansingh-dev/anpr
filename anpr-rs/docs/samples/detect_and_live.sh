#!/usr/bin/env bash
# ANPR API with curl (Linux, macOS, Git Bash): read one picture, or send the pictures of a folder
# as the running video of a camera. Set ANPR_URL and ANPR_KEY, then:
#
#   bash detect_and_live.sh me
#   bash detect_and_live.sh detect car.jpg
#   bash detect_and_live.sh live gate-1 folder-with-jpegs
#
# For trying things out: every curl opens a new connection, so this is slower than a real client.
set -u
url="${ANPR_URL:-http://127.0.0.1:8090}"
key="X-API-Key: ${ANPR_KEY:?set ANPR_KEY to your API key}"

case "${1:-}" in
me)
  curl -sS -H "$key" "$url/v1/me"
  ;;
detect)
  printf '{"detail": false, "image_base64": "%s"}' "$(base64 < "$2" | tr -d '\r\n')" |
    curl -sS -H "$key" -H "Content-Type: application/json" --data-binary @- "$url/v1/detect"
  ;;
live)
  headers=$(mktemp) && answer=$(mktemp) || exit 1
  trap 'rm -f "$headers" "$answer"' EXIT
  for picture in "$3"/*.jpg; do
    status=$(curl -sS -m 30 -D "$headers" -o "$answer" -w '%{http_code}' \
      -H "$key" -H "Content-Type: image/jpeg" --data-binary "@$picture" "$url/v1/live?camera_id=$2") || status=000
    case "$status" in
      200) cat "$answer"; echo ;;
      000 | 429 | 5??) # wait as long as the server asks for, else 2 s, and go on with the next picture
        wait=$(tr -d '\r' < "$headers" | awk 'tolower($1) == "retry-after:" { print $2 }')
        echo "status $status, waiting ${wait:-2} s"
        sleep "${wait:-2}"
        ;;
      *) # this picture cannot be used, or: wrong key, wrong request, waiting does not help
        cat "$answer"; echo
        grep -q invalid_image "$answer" || exit 1
        ;;
    esac
    sleep 0.1
  done
  curl -sS -X DELETE -H "$key" "$url/v1/live/$2"
  ;;
*)
  echo "usage: detect_and_live.sh me | detect <picture> | live <camera id> <folder>" >&2
  exit 1
  ;;
esac
