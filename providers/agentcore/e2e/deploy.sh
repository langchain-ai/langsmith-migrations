#!/usr/bin/env bash
# Package the test agents for AgentCore direct code deployment and deploy them with CloudFormation.
set -euo pipefail

: "${AWS_REGION:=us-west-2}"
: "${OWNER:?set OWNER to tag the test resources}"
: "${NAME_PREFIX:=lsmig}"
STACK="${NAME_PREFIX}-agentcore-e2e"
HERE="$(cd "$(dirname "$0")" && pwd)"
ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
BUCKET="${CODE_BUCKET:-${NAME_PREFIX}-agentcore-code-${ACCOUNT}-${AWS_REGION}}"
BUILD="$(mktemp -d)"
TAGS="TagSet=[{Key=owner,Value=${OWNER}},{Key=environment,Value=test},{Key=product,Value=langsmith}]"

if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  aws s3api create-bucket --bucket "$BUCKET" --region "$AWS_REGION" \
    --create-bucket-configuration "LocationConstraint=${AWS_REGION}" >/dev/null
  aws s3api put-bucket-tagging --bucket "$BUCKET" --tagging "$TAGS"
fi

package() {
  local name="$1" dir="$BUILD/$1"
  uv pip install --quiet --python-platform aarch64-manylinux2014 --python-version 3.13 \
    --only-binary=:all: --target "$dir" -r "$HERE/$name/requirements.txt"
  cp "$HERE/$name/main.py" "$dir/"
  find "$dir" -name __pycache__ -type d -prune -exec rm -rf {} +
  chmod -R u=rwX,go=rX "$dir"
  (cd "$dir" && zip -qr "$BUILD/$name.zip" .)
  local key="$name/$(sha256sum "$BUILD/$name.zip" | cut -c1-12).zip"
  aws s3 cp --quiet "$BUILD/$name.zip" "s3://$BUCKET/$key"
  echo "$key"
}

STRANDS_KEY="$(package strands_agent)"
LANGGRAPH_KEY="$(package langgraph_agent)"

aws cloudformation deploy --region "$AWS_REGION" --stack-name "$STACK" \
  --template-file "$HERE/template.yaml" --capabilities CAPABILITY_IAM \
  --parameter-overrides CodeBucket="$BUCKET" StrandsCodeKey="$STRANDS_KEY" \
    LangGraphCodeKey="$LANGGRAPH_KEY" NamePrefix="$NAME_PREFIX" Owner="$OWNER" \
  --tags owner="$OWNER" environment=test product=langsmith

aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "$STACK" \
  --query 'Stacks[0].Outputs' --output table
rm -rf "$BUILD"
