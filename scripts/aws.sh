#!/usr/bin/env bash
# AWS for batch-scoring-lab, with Terraform. Sign in first: aws login --remote
# Permanent layer (infra/base: buckets, ECR, GitHub role; a few cents a month):
#   scripts/aws.sh apply     plan, show it, and apply it only after you type yes
#   scripts/aws.sh plan      show what would change; changes nothing
#   scripts/aws.sh github    give the release workflow its AWS role (a repository secret)
#   scripts/aws.sh outputs   bucket, registry and role names
#   scripts/aws.sh images    what the registry holds: tags (or untagged), kind, size
#   scripts/aws.sh destroy   delete what infra/base created (asks first); the state bucket stays
# Practice sessions (infra/cluster: network, EKS, RDS; about $0.20 an hour while up):
#   scripts/aws.sh up        create a session (asks first), deploy the chart from ECR, run the checks
#   scripts/aws.sh deploy    deploy the chart again, e.g. after a release, and run the checks
#   scripts/aws.sh check     the checks alone
#   scripts/aws.sh down      delete the session (asks first), then look for anything left that costs
#   scripts/aws.sh status    is a session running, and is anything billable left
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
CTX="eks-bsl"                       # kubectl context of a session's cluster
TRIP='{"pickup_datetime":"2026-12-14T08:30:00","pickup_zone":161,"dropoff_zone":132,"passenger_count":1}'
k() { kubectl --context "$CTX" -n bsl "$@"; }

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
    if [ -n "${PRE_APPLY:-}" ]; then "$PRE_APPLY"; fi   # a step that must wait for the yes
    tf "$dir" apply -input=false tfplan | mask
    rm -f "infra/$dir/tfplan"
}

bootstrap() {   # the state bucket must exist before infra/base can keep its state in it
    if aws s3api head-bucket --bucket "$STATE_BUCKET" >/dev/null 2>&1; then return 0; fi
    echo "== state bucket (once)"
    tf bootstrap init -input=false >/dev/null
    plan_apply bootstrap -var "region=$REGION" -var "bucket=$STATE_BUCKET"
}

init_stack() {   # base or cluster: each keeps its own state file in the state bucket
    tf "$1" init -input=false -reconfigure \
        -backend-config="bucket=$STATE_BUCKET" -backend-config="region=$REGION" >/dev/null
}
init_base() { init_stack base; }

base_vars() {
    local sp
    sp=$(sub_prefix) || exit 1
    echo "GitHub OIDC subject for $REPO: $sp:ref:refs/tags/v*"
    BASE_VARS=(-var "region=$REGION" -var "github_repo=$REPO" -var "github_sub_prefix=$sp")
}

# ---------------------------------------------------------------------------------------------
# Practice sessions
# ---------------------------------------------------------------------------------------------
session_up() {
    aws eks describe-cluster --name bsl --region "$REGION" >/dev/null 2>&1
}

deploy() {
    local ecr endpoint secret
    init_stack base; init_stack cluster
    ecr=$(tf base output -raw ecr_repository_url)
    endpoint=$(tf cluster output -raw db_endpoint)
    secret=$(tf cluster output -raw db_secret_arn)
    aws eks update-kubeconfig --name bsl --region "$REGION" --alias "$CTX" >/dev/null
    kubectl --context "$CTX" create namespace bsl --dry-run=client -o yaml | kubectl --context "$CTX" apply -f - >/dev/null
    # RDS keeps the password in Secrets Manager. It reaches the cluster as the Secret bsl-db through this
    # script's memory only: no file, no command line, never Terraform's state.
    aws secretsmanager get-secret-value --secret-id "$secret" --query SecretString --output text \
        | python3 -c 'import json, sys, urllib.parse
s = json.load(sys.stdin)
sys.stdout.write("postgresql+psycopg://%s:%s@%s:5432/bsl?sslmode=require"
                 % (s["username"], urllib.parse.quote(s["password"], safe=""), sys.argv[1]))' "$endpoint" \
        | k create secret generic bsl-db --from-file=url=/dev/stdin --dry-run=client -o yaml | k apply -f - >/dev/null
    echo "== deploy the chart: images from ECR, database on RDS"
    helm upgrade --install bsl deploy/chart --kube-context "$CTX" -n bsl \
        -f deploy/chart/values-eks.yaml --set image.repository="$ecr" --wait --timeout 15m | mask
}

requests() {   # $1: the API's address. Explicit checks: errexit does not apply in a function called with ||
    local url=$1 tmp key code1 code2 id1 id2
    curl -fsS "$url/health" || return 1; echo
    echo "== an estimate"
    curl -fsS -X POST "$url/predict" -H 'content-type: application/json' -d "$TRIP" || return 1; echo
    echo "== a booking in RDS, a retry with the same key, an outcome"
    tmp=$(mktemp -d)
    key="eks-check-$(date +%s)"
    code1=$(curl -sS -o "$tmp/1.json" -w '%{http_code}' -X POST "$url/bookings" \
        -H 'content-type: application/json' -H "idempotency-key: $key" -d "$TRIP")
    code2=$(curl -sS -o "$tmp/2.json" -w '%{http_code}' -X POST "$url/bookings" \
        -H 'content-type: application/json' -H "idempotency-key: $key" -d "$TRIP")
    id1=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("booking_id"))' "$tmp/1.json")
    id2=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("booking_id"))' "$tmp/2.json")
    if [ "$code1" != 201 ] || [ "$code2" != 200 ] || [ "$id1" != "$id2" ]; then
        echo "FAIL: booking answered $code1, the retry $code2"; cat "$tmp/1.json" "$tmp/2.json"; return 1
    fi
    echo "booked $id1 (201); the retry returned the same booking (200)"
    curl -fsS -o /dev/null -X POST "$url/bookings/$id1/outcome" -H 'content-type: application/json' \
        -d '{"actual_min": 35}' || return 1
    curl -fsS "$url/accuracy" || return 1; echo
    rm -rf "$tmp"
}

check() {
    local pf rc=0
    aws eks update-kubeconfig --name bsl --region "$REGION" --alias "$CTX" >/dev/null
    echo "== nodes and pods"
    kubectl --context "$CTX" get nodes -o wide | mask
    k rollout status deploy/bsl-serve --timeout=10m
    k get pods -o wide | mask
    echo "images:"
    k get pods -l app.kubernetes.io/component=serve \
        -o jsonpath='{range .items[*].spec.containers[*]}{.image}{"\n"}{end}' | sort -u | mask
    echo "== migrations on RDS"
    k logs job/bsl-migrate --tail=3
    echo "== the API, through kubectl port-forward (no load balancer)"
    k port-forward svc/bsl-serve 18080:80 >/dev/null 2>&1 &
    pf=$!
    for _ in $(seq 1 30); do curl -fsS -o /dev/null http://localhost:18080/health 2>/dev/null && break; sleep 1; done
    requests http://localhost:18080 || rc=$?
    kill "$pf" 2>/dev/null || true
    [ "$rc" -eq 0 ] && echo "== all session checks passed" || echo "== session checks FAILED"
    return "$rc"
}

leftovers() {   # what is still in this region that costs money; 0 if nothing
    local eks rds ec2 alb clb vol nat eip
    count() { local v; v=$("$@" --region "$REGION" --output text 2>/dev/null) || v="?"; echo "${v:-0}"; }
    eks=$(count aws eks list-clusters --query 'length(clusters)')
    rds=$(count aws rds describe-db-instances --query 'length(DBInstances)')
    ec2=$(count aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running,stopping,stopped \
        --query 'length(Reservations[].Instances[])')
    alb=$(count aws elbv2 describe-load-balancers --query 'length(LoadBalancers)')
    clb=$(count aws elb describe-load-balancers --query 'length(LoadBalancerDescriptions)')
    vol=$(count aws ec2 describe-volumes --filters Name=status,Values=creating,available,in-use,error \
        --query 'length(Volumes)')                     # disks of deleted nodes are already 'deleting'
    nat=$(count aws ec2 describe-nat-gateways --filter Name=state,Values=pending,available --query 'length(NatGateways)')
    eip=$(count aws ec2 describe-addresses --query 'length(Addresses)')
    printf '  %-26s %s\n' "EKS clusters" "$eks" "RDS databases" "$rds" "EC2 machines" "$ec2" \
        "load balancers" "$alb + $clb" "EBS disks" "$vol" "NAT gateways" "$nat" "Elastic IPs" "$eip"
    [ "$eks$rds$ec2$alb$clb$vol$nat$eip" = "00000000" ]
}

uninstall() {   # the release first, after the yes: anything it made in AWS goes with it
    if session_up; then
        aws eks update-kubeconfig --name bsl --region "$REGION" --alias "$CTX" >/dev/null
        helm uninstall bsl --kube-context "$CTX" -n bsl --wait --timeout 5m >/dev/null 2>&1 || true
    fi
}

down() {
    echo "== delete the session: the plan should only destroy; then type yes"
    init_stack cluster
    PRE_APPLY=uninstall plan_apply cluster -destroy -var "region=$REGION"
    kubectl config delete-context "$CTX" >/dev/null 2>&1 || true
    echo "== anything left that costs money? ($REGION)"
    if leftovers; then
        echo "nothing left: only the permanent layer remains (buckets, ECR; a few cents a month)"
    else
        echo "something is still there: run scripts/aws.sh down again, or look in the AWS console"; return 1
    fi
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
        session_up && { echo "a practice session is running: scripts/aws.sh down first"; exit 1; }
        init_base; base_vars
        tf base destroy "${BASE_VARS[@]}" ;;
    up)
        bootstrap
        echo "== session: network, EKS cluster, RDS PostgreSQL (about 15 minutes; billed by the hour until 'down')"
        init_stack cluster
        plan_apply cluster -var "region=$REGION"
        deploy
        check ;;
    deploy)
        session_up || { echo "no session running: scripts/aws.sh up"; exit 1; }
        deploy
        check ;;
    check)
        session_up || { echo "no session running: scripts/aws.sh up"; exit 1; }
        check ;;
    down)
        down ;;
    status)
        if session_up; then echo "a practice session is running (about \$0.20 an hour): scripts/aws.sh down ends it"
        else echo "no practice session running"; fi
        leftovers || true ;;
    *) sed -n '2,17p' "$0"; exit 1 ;;
esac
