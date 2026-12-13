#!/usr/bin/env bash
# AWS foundations for batch-scoring-lab, with Terraform. Sign in first: aws login --remote
#   scripts/aws.sh apply     plan, show it, and apply it only after you type yes
#   scripts/aws.sh plan      show what would change; changes nothing
#   scripts/aws.sh github    give the release workflow its AWS role (a repository secret)
#   scripts/aws.sh outputs   bucket, registry and role names
#   scripts/aws.sh images    what the registry holds: tags (or untagged), kind, size
#   scripts/aws.sh destroy   delete what infra/base created (asks first); the state bucket stays
# Account numbers are masked in everything this script prints.
set -euo pipefail
cd "$(dirname "$0")/.."

REGION=${AWS_REGION:-eu-west-1}
REPO=${GITHUB_REPO:-hamzaallen/batch-scoring-lab}

mask() { sed -u -E 's/[0-9]{12}/<account>/g'; }
tf() { local dir=$1; shift; terraform -chdir="infra/$dir" "$@"; }

who=$(aws sts get-caller-identity --query Arn --output text) \
    || { echo "not signed in to AWS: run  aws login --remote"; exit 1; }
case "$who" in
    *:root) echo "signed in as root: sign in as hamza-admin (aws logout, then aws login --remote)"; exit 1 ;;
esac
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
STATE_BUCKET="bsl-tfstate-$ACCOUNT"

sub_prefix() {   # how GitHub names this repository in its OIDC tokens
    local p info owner oid name rid created
    p=$(gh api "repos/$REPO/actions/oidc/customization/sub" --jq '.sub_claim_prefix // ""' 2>/dev/null || true)
    if [ -z "$p" ]; then   # repositories created after 15 July 2026 carry immutable owner and repository IDs
        info=$(gh api "repos/$REPO" --jq '"\(.owner.login) \(.owner.id) \(.name) \(.id) \(.created_at)"')
        read -r owner oid name rid created <<<"$info"
        if [[ "$created" > "2026-07-15" ]]; then p="repo:$owner@$oid/$name@$rid"; else p="repo:$owner/$name"; fi
    fi
    [[ "$p" == repo:?*/?* ]] || { echo "could not read $REPO's OIDC subject from GitHub (gh auth status?)" >&2; return 1; }
    echo "$p"
}

plan_apply() {   # plan to a file, show it, apply exactly that plan after a yes
    local dir=$1 rc answer; shift
    set +e
    tf "$dir" plan -input=false -detailed-exitcode -out=tfplan "$@" | mask
    rc=${PIPESTATUS[0]}
    set -e
    case $rc in
        0) echo "infra/$dir: nothing to change"; rm -f "infra/$dir/tfplan"; return 0 ;;
        2) ;;
        *) echo "infra/$dir: plan failed"; return 1 ;;
    esac
    read -r -p "Apply this plan to AWS? Type yes: " answer
    [ "$answer" = yes ] || { echo "not applied"; rm -f "infra/$dir/tfplan"; return 1; }
    tf "$dir" apply -input=false tfplan | mask
    rm -f "infra/$dir/tfplan"
}

bootstrap() {   # the state bucket must exist before infra/base can keep its state in it
    if aws s3api head-bucket --bucket "$STATE_BUCKET" >/dev/null 2>&1; then return 0; fi
    echo "== state bucket (once)"
    tf bootstrap init -input=false >/dev/null
    plan_apply bootstrap -var "region=$REGION" -var "bucket=$STATE_BUCKET"
}

init_base() {
    tf base init -input=false -reconfigure \
        -backend-config="bucket=$STATE_BUCKET" -backend-config="region=$REGION" >/dev/null
}

base_vars() {
    local sp
    sp=$(sub_prefix) || exit 1
    echo "GitHub OIDC subject for $REPO: $sp:ref:refs/tags/v*"
    BASE_VARS=(-var "region=$REGION" -var "github_repo=$REPO" -var "github_sub_prefix=$sp")
}

case "${1:-}" in
    plan)
        aws s3api head-bucket --bucket "$STATE_BUCKET" >/dev/null 2>&1 \
            || { echo "no state bucket yet: the first 'scripts/aws.sh apply' creates it"; exit 0; }
        init_base; base_vars
        tf base plan -input=false "${BASE_VARS[@]}" | mask ;;
    apply)
        bootstrap; init_base; base_vars
        echo "== base: models bucket, image registry, GitHub release role"
        plan_apply base "${BASE_VARS[@]}" ;;
    github)
        init_base
        tf base output -raw github_role_arn | gh secret set AWS_ROLE_ARN --repo "$REPO"
        echo "secret AWS_ROLE_ARN set on $REPO: the next release also pushes its images to ECR" ;;
    outputs)
        init_base
        for o in models_bucket ecr_repository_url github_role_arn; do
            printf '%-20s %s\n' "$o" "$(tf base output -raw "$o")"
        done | mask ;;
    images)
        # shellcheck disable=SC2016  # backticks are JMESPath literals, not shell
        aws ecr describe-images --repository-name batch-scoring-lab --region "$REGION" --output table \
            --query 'imageDetails[].{pushed: imagePushedAt, tags: join(`,`, imageTags || `["untagged"]`), manifest: imageManifestMediaType, artifact: artifactMediaType, bytes: imageSizeInBytes}' \
            | mask ;;
    destroy)
        init_base; base_vars
        tf base destroy "${BASE_VARS[@]}" ;;
    *) sed -n '2,10p' "$0"; exit 1 ;;
esac
