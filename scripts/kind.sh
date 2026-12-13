#!/usr/bin/env bash
# batch-scoring-lab on a local Kubernetes cluster (kind = Kubernetes in Docker). Free; nothing leaves the laptop.
#   scripts/kind.sh up       create the cluster and metrics-server (autoscaling needs CPU metrics)
#   scripts/kind.sh images   build both images and load them into the cluster
#   scripts/kind.sh deploy   install or upgrade the Helm chart
#   scripts/kind.sh check    health, a booking, self-healing, a rollout under traffic, one cycle
#   scripts/kind.sh down     delete the cluster
#   scripts/kind.sh all      up, images, deploy, check
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=${CLUSTER:-bsl}
NS=${NS:-bsl}
URL=${URL:-http://localhost:8080}
CTX="kind-$CLUSTER"
METRICS=https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
TRIP='{"pickup_datetime":"2026-12-14T08:30:00","pickup_zone":161,"dropoff_zone":132,"passenger_count":1}'

k() { kubectl --context "$CTX" -n "$NS" "$@"; }

up() {
    kind get clusters 2>/dev/null | grep -qx "$CLUSTER" || kind create cluster --name "$CLUSTER" --config deploy/kind.yaml
    kubectl --context "$CTX" apply -f "$METRICS"
    # kind's kubelets use self-signed certificates: let metrics-server accept them (once)
    kubectl --context "$CTX" -n kube-system get deploy metrics-server -o jsonpath='{.spec.template.spec.containers[0].args}' \
        | grep -q kubelet-insecure-tls \
        || kubectl --context "$CTX" -n kube-system patch deploy metrics-server --type=json \
            -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
}

images() {
    # plain single-platform images (no attestations), which `kind load` imports reliably
    docker build -q --provenance=false -t bsl:local .
    docker build -q --provenance=false --target serve -t bsl:serve-local .
    kind load docker-image bsl:local bsl:serve-local --name "$CLUSTER"
}

deploy() {
    # the image id as a pod annotation: pods restart when the image changed, not otherwise
    local id
    id=$(docker image inspect -f '{{.Id}}' bsl:serve-local | cut -d: -f2 | cut -c1-12)
    if [ -n "${GITHUB_TOKEN:-}" ]; then   # optional: lifts GitHub's anonymous rate limit (CI sets it)
        kubectl --context "$CTX" create namespace "$NS" --dry-run=client -o yaml | kubectl --context "$CTX" apply -f -
        k create secret generic bsl-github --from-literal=token="$GITHUB_TOKEN" --dry-run=client -o yaml \
            | k apply -f - >/dev/null
    fi
    helm upgrade --install bsl deploy/chart --kube-context "$CTX" -n "$NS" --create-namespace \
        -f deploy/chart/values-kind.yaml --set-string "serve.podAnnotations.bsl-image-id=$id" \
        --wait --timeout 10m
}

ready() {   # wait until every wanted API pod is ready (and, if given, a pod is gone)
    local gone=${1:-} i want have
    for i in $(seq 1 150); do
        want=$(k get deploy bsl-serve -o jsonpath='{.spec.replicas}')
        have=$(k get deploy bsl-serve -o jsonpath='{.status.readyReplicas}')
        if [ "$have" = "$want" ] && { [ -z "$gone" ] || ! k get pod "$gone" >/dev/null 2>&1; }; then
            echo "$have/$want API pods ready after $((i * 2)) s"; return 0
        fi
        sleep 2
    done
    echo "API pods not ready after 300 s"; k get pods; return 1
}

check() {
    echo "== API pods"
    ready
    k get pods -l app.kubernetes.io/component=serve -o wide

    echo "== health"
    curl -fsS "$URL/health"; echo

    echo "== a booking: Midtown to JFK, Monday 08:30"
    curl -fsS -X POST "$URL/predict" -H 'content-type: application/json' -d "$TRIP"; echo

    echo "== self-healing: delete a pod, Kubernetes replaces it"
    local pod
    pod=$(k get pod -l app.kubernetes.io/component=serve -o jsonpath='{.items[0].metadata.name}')
    k delete pod "$pod" --wait=false
    ready "$pod"

    echo "== rolling restart while bookings keep coming"
    k rollout restart deploy/bsl-serve
    k rollout status deploy/bsl-serve --timeout=5m >/dev/null &
    local watcher=$! total=0 failed=0
    while kill -0 "$watcher" 2>/dev/null; do
        curl -fsS -o /dev/null -m 5 -X POST "$URL/predict" -H 'content-type: application/json' -d "$TRIP" \
            || failed=$((failed + 1))
        total=$((total + 1))
    done
    wait "$watcher"
    echo "$total bookings during the rollout, $failed failed"

    echo "== the monthly cycle, once, on a copy of the state"
    local job status
    job="cycle-check-$(date +%s)"
    k create job "$job" --from=cronjob/bsl-cycle
    for _ in $(seq 1 360); do
        status=$(k get job "$job" -o jsonpath='{.status.succeeded}/{.status.failed}')
        case "$status" in
            1/*) break ;;
            */[1-9]*) k logs "job/$job" --all-containers --tail=50; echo "cycle job failed"; return 1 ;;
        esac
        sleep 5
    done
    [ "${status%%/*}" = 1 ] || { echo "cycle job did not finish in 30 min"; return 1; }
    k logs "job/$job" -c restore
    k logs "job/$job" -c cycle --tail=20

    [ "$failed" -eq 0 ] || { echo "FAIL: $failed bookings failed during the rollout"; return 1; }
    echo "== all checks passed"
}

down() { kind delete cluster --name "$CLUSTER"; }

case "${1:-}" in
    up) up ;;
    images) images ;;
    deploy) deploy ;;
    check) check ;;
    down) down ;;
    all) up; images; deploy; check ;;
    *) sed -n '2,8p' "$0"; exit 1 ;;
esac
