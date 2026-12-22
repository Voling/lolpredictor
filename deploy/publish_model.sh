#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && { pwd -W 2> /dev/null || pwd; })"
run="${1:-$(sed -E 's/.*"run": *"([^"]+)".*/\1/' "$root/data/serve/current.json")}"
bucket="${MODEL_BUCKET:-$(terraform -chdir="$root/deploy/terraform" output -raw models_bucket)}"
source="$root/data/runs/$run"
[ -d "$source/serve" ] || { echo "no served artifacts for run $run" >&2; exit 1; }
grep -Eq '"status": *"served"' "$source/manifest.json" || { echo "run $run was never served, promote it first" >&2; exit 1; }
for name in models/synergy_model.pkl processed/player_profiles.parquet; do
  [ -f "$source/serve/$name" ] || { echo "run $run has no $name, so the API could not start from it" >&2; exit 1; }
done
if [ ! -f "$source/serve/evaluator/standardise.npz" ] && [ "${WITHOUT_EVALUATOR:-0}" != "1" ]; then
  echo "run $run has no evaluator bundle, so new players could not be scored. Run python -m synergy bundle, or set WITHOUT_EVALUATOR=1" >&2
  exit 1
fi
aws s3 sync "$source/serve/models" "s3://$bucket/runs/$run/models" --delete --only-show-errors
aws s3 sync "$source/serve/processed" "s3://$bucket/runs/$run/processed" --delete --only-show-errors
if [ -d "$source/serve/evaluator" ]; then
  aws s3 sync "$source/serve/evaluator" "s3://$bucket/runs/$run/evaluator" --delete --only-show-errors
fi
aws s3 cp "$source/manifest.json" "s3://$bucket/runs/$run/manifest.json" --only-show-errors
printf '{"run": "%s"}' "$run" | aws s3 cp - "s3://$bucket/current.json" --only-show-errors
echo "published run $run, the next backend deploy serves it"
