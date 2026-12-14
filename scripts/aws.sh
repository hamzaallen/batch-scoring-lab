#!/usr/bin/env bash
# AWS for batch-scoring-lab, with Terraform. Sign in first: aws login --remote
# Permanent layer (infra/base: buckets, ECR, GitHub role; a few cents a month):
#   scripts/aws.sh apply     plan, show it, and apply it only after you type yes
#   scripts/aws.sh plan      show what would change; changes nothing
#   scripts/aws.sh github    give the release workflow its AWS role (a repository secret)
#   scripts/aws.sh outputs   bucket, registry and role names
#   scripts/aws.sh images    what the registry holds: tags (or untagged), kind, size
#   scripts/aws.sh models    publish the state branch's models to the bucket (the champion pointer last)
#   scripts/aws.sh logs      download the API's request log from the bucket to data/live-eks
#   scripts/aws.sh destroy   delete what infra/base created (asks first); the state bucket stays
# Practice sessions (infra/cluster: network, EKS, RDS; about $0.20 an hour while up):
#   scripts/aws.sh up        create a session (asks first), deploy the chart from ECR, run the checks
#   scripts/aws.sh deploy    deploy the chart again, e.g. after a release, and run the checks
#   scripts/aws.sh check     the checks alone
#   scripts/aws.sh replay    real unseen trips through the API in the cluster: parity, live accuracy, load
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

models_bucket() { init_base; tf base output -raw models_bucket; }

publish_models() {   # the state branch's models -> s3://<bucket>/models/: bundles first, the pointer last
    local bucket=$1 tmp
    tmp=$(mktemp -d)
    echo "== models: from the state branch on GitHub to S3"
    BSL_MODELS="$tmp/models" BSL_SYNC_SECONDS=0 BSL_MODELS_SOURCE='' uv run --quiet python src/bsl/sync_models.py
    if [ ! -f "$tmp/models/CHAMPION" ]; then echo "could not fetch the models from GitHub"; rm -rf "$tmp"; return 1; fi
    # bundles never change, so a file of the same size is already there
    aws s3 sync "$tmp/models/" "s3://$bucket/models/" --exclude CHAMPION --exclude '.*' --size-only --only-show-errors | mask
    aws s3 cp "$tmp/models/CHAMPION" "s3://$bucket/models/CHAMPION" --only-show-errors | mask
    echo "s3://<bucket>/models: $(find "$tmp/models" -mindepth 1 -maxdepth 1 -type d | wc -l) bundles, champion $(cat "$tmp/models/CHAMPION")"
    rm -rf "$tmp"
}

addons() {   # the EKS add-ons the chart relies on, each ACTIVE; Terraform adds any that are missing
    local a s rc=0
    for a in eks-pod-identity-agent metrics-server; do
        s=$(aws eks describe-addon --cluster-name bsl --addon-name "$a" --region "$REGION" \
            --query addon.status --output text 2>/dev/null) || s=MISSING
        printf '  %-24s %s\n' "$a" "$s"
        [ "$s" = ACTIVE ] || rc=1
    done
    return "$rc"
}

spread() {   # which nodes the API's pods run on: more than one, or a node failure takes the API down
    local placed
    placed=$(k get pods -l app.kubernetes.io/component=serve --no-headers \
        -o custom-columns=NODE:.spec.nodeName,GONE:.metadata.deletionTimestamp | awk '$2 == "<none>" {print $1}' | sort | uniq -c)
    echo "$placed"
    [ "$(grep -c . <<<"$placed")" -ge 2 ] || { echo "FAIL: every API pod is on the same node"; return 1; }
}

log_objects() {   # request-log files written today (UTC)
    # shellcheck disable=SC2016  # backticks are JMESPath literals, not shell
    aws s3api list-objects-v2 --bucket "$1" --prefix "live/date=$(date -u +%F)/" \
        --query 'length(Contents || `[]`)' --output text
}

# ---------------------------------------------------------------------------------------------
# Practice sessions
# ---------------------------------------------------------------------------------------------
session_up() {
    aws eks describe-cluster --name bsl --region "$REGION" >/dev/null 2>&1
}

deploy() {
    local ecr endpoint secret bucket
    init_stack base; init_stack cluster
    ecr=$(tf base output -raw ecr_repository_url)
    bucket=$(tf base output -raw models_bucket)
    endpoint=$(tf cluster output -raw db_endpoint)
    secret=$(tf cluster output -raw db_secret_arn)
    aws eks update-kubeconfig --name bsl --region "$REGION" --alias "$CTX" >/dev/null
    echo "== EKS add-ons the chart needs"
    if ! addons; then
        echo "an add-on is missing or not ready, so the API could not start: scripts/aws.sh up lets Terraform finish the session"
        return 1
    fi
    kubectl --context "$CTX" create namespace bsl --dry-run=client -o yaml | kubectl --context "$CTX" apply -f - >/dev/null
    # RDS keeps the password in Secrets Manager. It reaches the cluster as the Secret bsl-db through this
    # script's memory only: no file, no command line, never Terraform's state.
    aws secretsmanager get-secret-value --secret-id "$secret" --query SecretString --output text \
        | python3 -c 'import json, sys, urllib.parse
s = json.load(sys.stdin)
sys.stdout.write("postgresql+psycopg://%s:%s@%s:5432/bsl?sslmode=require"
                 % (s["username"], urllib.parse.quote(s["password"], safe=""), sys.argv[1]))' "$endpoint" \
        | k create secret generic bsl-db --from-file=url=/dev/stdin --dry-run=client -o yaml | k apply -f - >/dev/null
    publish_models "$bucket"
    echo "== deploy the chart: images from ECR, database on RDS, models and request log in S3"
    if ! helm upgrade --install bsl deploy/chart --kube-context "$CTX" -n bsl \
        -f deploy/chart/values-eks.yaml --set image.repository="$ecr" --set aws.region="$REGION" \
        --set serve.modelsFrom="s3://$bucket/models" --set serve.requestLog="s3://$bucket/live" \
        --wait --timeout 15m | mask; then
        echo "the API did not become ready. Its pods, and what the model sync says:"
        k get pods | mask || true
        k logs deploy/bsl-serve -c sync --tail=5 2>&1 | mask || true
        return 1
    fi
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

permissions() {   # run inside an API pod, with the pod's own credentials
    k exec -i deploy/bsl-serve -c serve -- uv run --no-sync python - <<'PY' | mask
import os, sys
import boto3, botocore.exceptions
via = os.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI")
keys = "AWS_ACCESS_KEY_ID" in os.environ
print(f"  credentials from      {via or 'NOT Pod Identity'}{'   (and keys in the environment!)' if keys else ''}")
print(f"  identity              {boto3.client('sts').get_caller_identity()['Arn']}")
bucket = os.environ["BSL_LOG_DIR"].split("/")[2]
s3, ok = boto3.client("s3"), bool(via) and not keys
def attempt(what, call, expected):
    global ok
    try:
        call(); got = "allowed"
    except botocore.exceptions.ClientError as e:
        if e.response["Error"]["Code"] not in ("AccessDenied", "403"): raise
        got = "denied"
    ok &= got == expected
    print(f"  {what:22}{got}{'' if got == expected else '   <- expected ' + expected}")
probe = f"_checks/{os.environ.get('HOSTNAME', 'pod')}"
attempt("read a model", lambda: s3.get_object(Bucket=bucket, Key="models/CHAMPION"), "allowed")
attempt("add to the log", lambda: s3.put_object(Bucket=bucket, Key=f"live/{probe}", Body=b"check"), "allowed")
attempt("write a model", lambda: s3.put_object(Bucket=bucket, Key=f"models/{probe}", Body=b"check"), "denied")
attempt("read the log back", lambda: s3.list_objects_v2(Bucket=bucket, Prefix="live/"), "denied")
attempt("delete an object", lambda: s3.delete_object(Bucket=bucket, Key=f"live/{probe}"), "denied")
sys.exit(0 if ok else 1)
PY
    return "${PIPESTATUS[0]}"
}

request_log() {   # $1: the API's address, $2: the bucket
    local before now batch
    before=$(log_objects "$2")
    batch=$(python3 -c 'import json, sys; print(json.dumps({"trips": [json.loads(sys.argv[1])] * 100}))' "$TRIP")
    curl -fsS -o /dev/null -X POST "$1/predict/batch" -H 'content-type: application/json' -d "$batch" || return 1
    for _ in $(seq 1 20); do
        now=$(log_objects "$2")
        if [ "$now" -gt "$before" ]; then echo "a new request-log file in S3 (today: $now)"; return 0; fi
        sleep 3
    done
    echo "FAIL: no new request-log file in S3 after a minute"; k logs deploy/bsl-serve -c serve --tail=5; return 1
}

check() {
    local pf bucket rc=0
    init_base
    bucket=$(tf base output -raw models_bucket)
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
    echo "== EKS add-ons"
    addons || rc=1
    echo "== API pods per node"
    spread || rc=1
    echo "== Pod Identity: the API's ServiceAccount has an IAM role, and no keys"
    aws eks list-pod-identity-associations --cluster-name bsl --region "$REGION" \
        --query 'associations[].[namespace, serviceAccount]' --output text
    echo "model sync (sidecar):"
    k logs deploy/bsl-serve -c sync --tail=2
    echo "what the role allows, tried from inside an API pod:"
    permissions || rc=1
    echo "== the API, through kubectl port-forward (no load balancer)"
    k port-forward svc/bsl-serve 18080:80 >/dev/null 2>&1 &
    pf=$!
    for _ in $(seq 1 30); do curl -fsS -o /dev/null http://localhost:18080/health 2>/dev/null && break; sleep 1; done
    requests http://localhost:18080 || rc=1
    echo "== the request log in S3: 100 trips, about 10% of them logged"
    request_log http://localhost:18080 "$bucket" || rc=1
    kill "$pf" 2>/dev/null || true
    [ "$rc" -eq 0 ] && echo "== all session checks passed" || echo "== session checks FAILED"
    return "$rc"
}

replay() {   # src/bsl/replay.py as a Job next to the API: real trips the model never saw, then load
    local image job=bsl-replay t0 now last=0 line prev="" state="" rc=0
    aws eks update-kubeconfig --name bsl --region "$REGION" --alias "$CTX" >/dev/null
    image=$(k get deploy bsl-serve -o jsonpath='{.spec.template.spec.containers[?(@.name=="serve")].image}')
    image=${image/:serve-/:}          # the batch image of the running release: it has the batch code to compare with
    k delete job "$job" --ignore-not-found --wait=true >/dev/null
    k apply -f - >/dev/null <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: $job
  labels: {app.kubernetes.io/name: bsl, app.kubernetes.io/component: replay}
spec:
  backoffLimit: 0
  activeDeadlineSeconds: 2400
  ttlSecondsAfterFinished: 3600
  template:
    metadata:
      labels: {app.kubernetes.io/name: bsl, app.kubernetes.io/component: replay}
    spec:
      restartPolicy: Never
      automountServiceAccountToken: false   # it talks to the API over HTTP only, never to Kubernetes or AWS
      securityContext: {runAsNonRoot: true, runAsUser: 1000, runAsGroup: 1000, fsGroup: 1000,
                        seccompProfile: {type: RuntimeDefault}}
      containers:
        - name: replay
          image: $image
          command: ["uv", "run", "--no-sync", "python", "-u", "src/bsl/replay.py"]
          args: ["--url", "http://bsl-serve", "--month", "${REPLAY_MONTH:-latest}",
                 "--trips", "${REPLAY_TRIPS:-2000}", "--load", "${REPLAY_LOAD:-4:60,32:240}"]
          env:
            - {name: HOME, value: /tmp}
            - {name: UV_CACHE_DIR, value: /tmp/uv-cache}
            - {name: BSL_REPO, value: "$REPO"}
            - {name: BSL_STATE_BRANCH, value: state}
          securityContext: {allowPrivilegeEscalation: false, readOnlyRootFilesystem: true,
                            capabilities: {drop: ["ALL"]}}
          resources:
            requests: {cpu: 250m, memory: 384Mi}
            limits: {memory: 1Gi}
          volumeMounts:
            - {name: models, mountPath: /app/models}
            - {name: data, mountPath: /app/data}
            - {name: tmp, mountPath: /tmp}
      volumes:
        - {name: models, emptyDir: {}}
        - {name: data, emptyDir: {sizeLimit: 2Gi}}
        - {name: tmp, emptyDir: {}}
EOF
    echo "== replay Job: $(mask <<<"$image")"
    echo "   about 10 minutes: state and a month of TLC data, 2,000 bookings, then 5 minutes of load."
    echo "   The autoscaler, every 15 s while it runs (a line when something changes, or each minute):"
    printf '   %6s  %-9s  %-8s  %-6s  %s\n' time job "API pods" ready "CPU of request (a pod is added above 70%)"
    t0=$(date +%s)
    while :; do
        now=$(( $(date +%s) - t0 ))
        state=$(k get job "$job" -o jsonpath='{.status.succeeded}/{.status.failed}' 2>/dev/null || true)
        line=$(printf '%-9s  %-8s  %-6s  %s%%' \
            "$(k get pods -l job-name="$job" -o jsonpath='{.items[0].status.phase}' 2>/dev/null || true)" \
            "$(k get hpa bsl-serve -o jsonpath='{.status.currentReplicas}->{.status.desiredReplicas}' 2>/dev/null || true)" \
            "$(k get deploy bsl-serve -o jsonpath='{.status.readyReplicas}' 2>/dev/null || true)" \
            "$(k get hpa bsl-serve -o jsonpath='{.status.currentMetrics[0].resource.current.averageUtilization}' 2>/dev/null || true)")
        if [ "$line" != "$prev" ] || [ $(( now - last )) -ge 60 ]; then
            printf '   %3d:%02d  %s\n' $(( now / 60 )) $(( now % 60 )) "$line"
            prev=$line last=$now
        fi
        [ "$state" != "/" ] && break
        if [ "$now" -gt 2460 ]; then echo "   still running after 41 minutes: stopping it"; rc=1; break; fi
        sleep 15
    done
    echo "== replay report"
    k logs "job/$job" --tail=-1 2>&1 | grep -v '^skip ' | mask || true
    echo "== API pods per node after the load"
    spread || true
    [ "$(k get job "$job" -o jsonpath='{.status.succeeded}' 2>/dev/null)" = 1 ] || rc=1
    [ "$rc" -eq 0 ] || echo "== the replay Job did not succeed: its report is above"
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
    models)
        publish_models "$(models_bucket)"
        session_up && echo "the running session's pods pick up a new champion within 5 minutes" || true ;;
    logs)
        bucket=$(models_bucket)
        mkdir -p data/live-eks
        aws s3 sync "s3://$bucket/live/" data/live-eks/ --exclude '_checks/*' --only-show-errors | mask
        echo "$(find data/live-eks -name 'part-*.parquet' | wc -l) request-log files in data/live-eks"
        echo "live drift on them:  BSL_LOG_DIR=data/live-eks uv run python src/bsl/live_drift.py 7" ;;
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
    replay)
        session_up || { echo "no session running: scripts/aws.sh up"; exit 1; }
        replay ;;
    down)
        down ;;
    status)
        if session_up; then echo "a practice session is running (about \$0.20 an hour): scripts/aws.sh down ends it"
        else echo "no practice session running"; fi
        leftovers || true ;;
    *) sed -n '2,19p' "$0"; exit 1 ;;
esac
