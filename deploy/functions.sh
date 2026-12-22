#!/usr/bin/env bash
# functions.sh running FUNCTION...       fail when the killswitch has paused one of them
# functions.sh check FUNCTION... API     fail unless all can be read, are running and match this code, and note their images
# functions.sh update IMAGE FUNCTION...  point them at IMAGE in the order given
# functions.sh restore                   put back the images that check noted
set -euo pipefail
state="${FUNCTIONS_STATE:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/functions.previous}"

read_function() {
  aws lambda get-function --function-name "$1" --query "$2" --output text
}

running() {
  local function reserved
  for function in "$@"; do
    if ! reserved="$(read_function "$function" Concurrency.ReservedConcurrentExecutions 2>&1)"; then
      [[ "$reserved" == *ResourceNotFoundException* ]] && continue
      echo "$reserved" >&2
      return 1
    fi
    if [ "$reserved" = "0" ]; then
      echo "$function is paused. Bring the backend back with python -m synergy killswitch --restore, then deploy" >&2
      return 1
    fi
  done
}

check() {
  local function image failed=0 noted=""
  for function in "$@"; do
    if image="$(read_function "$function" Code.ResolvedImageUri)"; then
      noted+="$function $image"$'\n'
    else
      echo "$function is missing or this role may not read it. Apply Terraform, then deploy" >&2
      failed=1
    fi
  done
  [ "$failed" = "0" ] || return 1
  running "$@" || return 1
  if [ "$(read_function "$function" Configuration.Environment.Variables.HISTORY_QUEUE)" = "None" ]; then
    echo "$function has no HISTORY_QUEUE. Apply Terraform, then deploy" >&2
    return 1
  fi
  printf '%s' "$noted" > "$state"
}

update() {
  local image="$1" function
  shift
  for function in "$@"; do
    if ! aws lambda update-function-code --function-name "$function" --image-uri "$image" --dry-run > /dev/null; then
      echo "$function would refuse the image, so nothing was changed. If access was denied, apply Terraform, then deploy" >&2
      return 1
    fi
  done
  for function in "$@"; do
    aws lambda update-function-code --function-name "$function" --image-uri "$image" > /dev/null
    aws lambda wait function-updated --function-name "$function"
  done
}

restore() {
  local function image lines="" failed=0
  [ -f "$state" ] || { echo "no images were noted, nothing to put back"; return 0; }
  while read -r function image; do
    lines="$function $image"$'\n'"$lines"
  done < "$state"
  while read -r function image; do
    [ -n "$function" ] || continue
    [ "$(read_function "$function" Code.ResolvedImageUri || true)" = "$image" ] && continue
    aws lambda wait function-updated --function-name "$function" || true
    if aws lambda update-function-code --function-name "$function" --image-uri "$image" > /dev/null && aws lambda wait function-updated --function-name "$function"; then
      echo "$function is back on $image"
    else
      echo "$function could not be put back on $image" >&2
      failed=1
    fi
  done <<< "$lines"
  return "$failed"
}

command="${1:?running, check, update or restore}"
shift
case "$command" in
  running | check | update | restore) "$command" "$@" ;;
  *) echo "unknown command $command" >&2; exit 2 ;;
esac
