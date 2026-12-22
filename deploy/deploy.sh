#!/usr/bin/env bash
set -euo pipefail
export MSYS_NO_PATHCONV=1
root="$(cd "$(dirname "$0")/.." && { pwd -W 2> /dev/null || pwd; })"
tf="$root/deploy/terraform"
approve=()
[ "${AUTO_APPROVE:-0}" = "1" ] && approve=(-auto-approve)

run="$(date -u +%Y%m%d-%H%M%S)"

terraform -chdir="$tf" init -input=false
terraform -chdir="$tf" apply -input=false -auto-approve -var bootstrap=true -target=aws_ecr_repository.api -target=aws_ecr_lifecycle_policy.api
repository="$(terraform -chdir="$tf" output -raw repository_url)"
region="$(terraform -chdir="$tf" console -var bootstrap=true <<< 'var.region' | tr -d '"')"
parameter="$(terraform -chdir="$tf" console -var bootstrap=true <<< 'local.riot_key_parameter' | tr -d '"')"
name="$(terraform -chdir="$tf" console -var bootstrap=true <<< 'var.name' | tr -d '"')"
export AWS_REGION="$region" AWS_DEFAULT_REGION="$region"
bash "$root/deploy/functions.sh" running "$name-api"

key_file="$(mktemp)"
trap 'rm -f "$key_file"' EXIT
sed -n 's/^RIOT_API_KEY=//p' "$root/.env" | tr -d '\r\n' > "$key_file"
[ -s "$key_file" ] || { echo "RIOT_API_KEY is missing from .env" >&2; exit 1; }
key_path="$key_file"
command -v cygpath > /dev/null && key_path="$(cygpath -w "$key_file")"
aws ssm put-parameter --region "$region" --name "$parameter" --type SecureString --overwrite --value "file://$key_path" > /dev/null
rm -f "$key_file"

aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "${repository%%/*}"
docker build --platform linux/amd64 --provenance=false -f "$root/deploy/lambda.Dockerfile" -t "$repository:$run" "$root"
docker push "$repository:$run"
digest="$(docker inspect --format '{{index .RepoDigests 0}}' "$repository:$run")"

terraform -chdir="$tf" apply -input=false "${approve[@]}" -var "image_uri=$digest"
models="$(terraform -chdir="$tf" output -raw models_bucket)"
if ! aws s3api head-object --bucket "$models" --key current.json > /dev/null 2>&1; then
  if [ -f "$root/data/serve/current.json" ]; then
    MODEL_BUCKET="$models" bash "$root/deploy/publish_model.sh"
  else
    echo "no run is served here, so the API has no model until deploy/publish_model.sh runs" >&2
  fi
fi

functions=()
for output in history_function downloads_function sweep_function function_name; do
  functions+=("$(terraform -chdir="$tf" output -raw "$output")")
done
bash "$root/deploy/functions.sh" check "${functions[@]}"
bash "$root/deploy/functions.sh" update "$digest" "${functions[@]}" || { bash "$root/deploy/functions.sh" restore; exit 1; }

evaluator="$(terraform -chdir="$tf" output -raw evaluator_repository_url)"
docker build --platform linux/amd64 --provenance=false -f "$root/deploy/evaluator.Dockerfile" -t "$evaluator:$run" -t "$evaluator:latest" "$root"
docker push "$evaluator:$run"
docker push "$evaluator:latest"

bucket="$(terraform -chdir="$tf" output -raw bucket)"
distribution="$(terraform -chdir="$tf" output -raw distribution_id)"
cognito_client="$(terraform -chdir="$tf" output -raw cognito_client_id)"

(cd "$root/frontend" && STATIC_EXPORT=1 NEXT_PUBLIC_COGNITO_REGION="$region" NEXT_PUBLIC_COGNITO_CLIENT_ID="$cognito_client" npx next build)
aws s3 sync "$root/frontend/out" "s3://$bucket" --delete
aws cloudfront create-invalidation --distribution-id "$distribution" --paths "/*" > /dev/null
echo "live at $(terraform -chdir="$tf" output -raw site_url)"
echo "contributed games land in $(terraform -chdir="$tf" output -raw contributed_store), put it in CONTRIBUTED_STORE in .env"
