# batch-scoring-lab

![ci](https://github.com/hamzaallen/batch-scoring-lab/actions/workflows/ci.yml/badge.svg)

A production-style **batch ML inference pipeline** on NYC Yellow Taxi data. Every month it ingests the newly published trips, validates them against a data contract, scores them with the current champion model, monitors drift, trains a challenger and promotes it only if it is clearly better. It runs unattended on GitHub Actions.

**Task:** predict trip duration using only information known at pickup.

**Assumptions**

- The destination zone (`DOLocationID`) is treated as known at pickup, as it is for app and dispatch bookings; for a street hail it is not. The route-median and zone-distance features, and their gains, depend on this. TLC records where a trip ended, not where the customer asked to go, so the model learns from actual destinations. In live accuracy, a passenger who changes destination counts as model error; measuring it would need the actual drop-off zone in `outcomes`.
- The model uses only what a booking knows: pickup time and zone, destination zone and passengers. `RatecodeID` ("the final rate code in effect at the end of the trip") and `VendorID` (known once a cab is assigned) stay in the data contract and drift checks but are not model inputs since `v0.17.0`.
- Trips shorter than 1 or longer than 120 minutes are dropped as broken records before scoring and evaluation. That filter uses the dropoff time, so a live system would score every trip and apply it only when measuring error.

## Architecture

```mermaid
flowchart TD
    A[Ingest<br/>raw Parquet, ym= partitions] --> B[Build features<br/>pickup-time only, row_id]
    B --> C[Validate contract<br/>errors refuse, warnings flag]
    C --> D[Batch score<br/>chunked, atomic, idempotent]
    D --> E[Predictions + run manifest]
    E --> F[Drift report<br/>PSI, bias, MAE]
    B --> T[Train challenger]
    T --> M[Model bundles<br/>immutable versions]
    M --> P[CHAMPION pointer]
    P --> D
    E --> X[Champion vs challenger<br/>promote if MAE gain >= 2%]
    X --> P
```

Online, on AWS (a practice session; the batch side above runs on GitHub Actions):

```mermaid
flowchart LR
    GH[GitHub Actions<br/>monthly cycle] --> ST[state branch<br/>models, reports]
    GH -->|release tag, OIDC| ECR[ECR images]
    ST -->|scripts/aws.sh models| S3M[S3 models/]
    subgraph EKS["EKS session: two t3.small nodes"]
        API[FastAPI pods<br/>autoscaled 2 to 3]
        SYNC[model sync sidecar]
        JOB[replay Job]
    end
    ECR --> API
    S3M --> SYNC --> API
    JOB -->|real trips| API
    API -->|sampled request log| S3L[S3 live/]
    API --> RDS[(RDS PostgreSQL<br/>bookings, outcomes,<br/>live accuracy)]
```

## Design decisions

| Decision | Why |
|---|---|
| Features limited to what is known at pickup | Trip distance, fares and dropoff time would leak the target |
| Write to `.tmp`, then atomic rename | A crash never leaves a half-written file that downstream steps trust |
| Skip partitions already processed | Every stage is idempotent, so reruns and retries are safe |
| Data contract with errors and warnings | Broken data is refused; shifting data is scored but flagged |
| Explicit missingness column | PSI drops nulls, so a null-rate shift is only visible through the mask |
| Immutable model bundles (weights, feature spec, metadata, git commit) | Every prediction is traceable to the exact model and code |
| Champion as a pointer file | Promotion and rollback are a one-line atomic switch |
| Promotion margin of 2% MAE on an unseen month | Avoids switching models on noise |
| State = last successful cycle | A failed month is retried automatically |
| Code on `main`, state on a `state` branch | Ephemeral runners stay stateless; only `main` writes production state |
| Route medians (overall and by time band) built from the training window and shipped in the bundle | No leakage from the scored month; training and scoring use the same lookup table |
| Lookups by a sorted integer key instead of joins | A join hashes the whole table per call: ~4 ms per request saved online with production-size tables |
| Zone centres (TLC shapefile) copied into every bundle; one `add_derived` for training, batch and online | A later change to the centres never changes an existing model's inputs; no train/serve skew |
| Train with absolute-error loss | The gate judges MAE; squared error learns the mean of a right-skewed target |

## Results (MAE in minutes)

| Month (2024 unless noted) | Champion MAE | Bias | Decision |
|---|---|---|---|
| Feb | 5.04 | -0.52 | v1 (trained on Jan) |
| Mar | 5.30 | -0.99 | Null-rate warning |
| Apr | 5.42 | -1.23 | Challenger +1.1%: kept v1 |
| May | 6.02 | -2.11 | Challenger +2.4%: **promoted v3** |
| Jun | 5.74 | -0.76 | Kept v3 |
| Jul | 5.56 | +0.08 | Kept v3 |
| Aug | 5.57 | +0.16 | Kept v3 |
| Sep | 6.27 | -1.78 | Kept v3 |
| Oct | 5.96 | -1.38 | Kept v3 |
| Dec | | | Challenger +2.5%: **promoted v202411** |
| Jan 2025 | 5.60 | +2.47 | 3-month challenger -2.7%: kept v202411 |
| Feb 2025 | 5.54 → 5.11 | +1.99 → +0.38 | 12-month + month feature +7.8%: **promoted v202501w12** |

The median-duration baseline scores about 8-9 minutes. The January-May rise in error looked like a trend but was seasonal: summer trips got shorter again, and single-month challengers overfit their own month. The promotion gate prevented those unnecessary switches.

### 2025–2026: a decay that retraining could not fix

After the catch-up to October 2026, the production history showed `v202501w12` decaying slowly:

| Signal | Value |
|---|---|
| Champion MAE, same month year on year (Jan–Oct 2026 vs 2025) | +8.0% on average |
| Skill against the median baseline (Oct 2025 → Oct 2026) | 33.9% → 26.7% |
| Monthly challengers, Jul 2025 – Oct 2026 | 13 of 16 worse than the champion, best +0.4% |

Each hypothesis was tested before any change:

| Hypothesis | Test | Result |
|---|---|---|
| Stale champion | 16 retrained challengers | Rejected: retraining did not help |
| More missing values (10% → 31% of trips) | `slices.py`, Oct 2025 vs Oct 2026 | Rejected: the mix explains 0.05 of the 0.46 min rise; error grew in every slice |
| Loss/metric mismatch (mean vs median) | `backtest_loss.py`, absolute-error loss | Minor: −0.2% to +1.0% |
| No route-level travel-time signal | `backtest_loss.py`, + route median | **Root cause: +31.8%, +32.0%, +37.2%** (Oct 2025, Apr 2026, Oct 2026) |

Pickup and dropoff zones were separate ID columns, so the trees had to assemble about 14,000 routes from splits on each zone. A route-level median gives the model that signal directly. On October 2026 the MAE falls from 6.88 to 4.32 minutes; a dry run of the production code on a copy of production state reproduced the +37.2%. Shipped in `v0.11.0`.

## Model evolution

| Challenger design | Evidence | Outcome |
|---|---|---|
| Single month | Lagged the Jan-May trend; overfit its own month in summer | Replaced |
| 3-month window | Backtest Sep-Nov 2024: beat single-month challengers 3/3 (+1.6% avg) | Missed the Jan 2025 seasonal break (bias +2.8) |
| 12-month window + `pickup_month` | Backtest Jan 2025: +11.5%, bias +2.57 → +0.46. Production Feb 2025: +7.8% | Champion Feb 2025 – Oct 2026 |
| + absolute-error loss | Backtests: −0.2%, +0.3%, +1.0% | Below the gate on its own |
| + route median (training-window lookup) | Backtests: +31.8%, +32.0%, +37.2%; MAE 6.88 → 4.32 | Shipped in `v0.11.0` |
| + zone-centre distance | Backtests over the route model: +1.9%, +1.9%, +2.1% (Aug–Oct 2026); rare-route MAE about −29% | Shipped in `v0.15.0` |
| + route median by time band (weekday/weekend × 5 parts of the day) | Backtests over route + distance: +1.1%, +1.6%, +2.1% (Aug–Oct 2026) | Shipped in `v0.16.0` |
| Booking-time inputs only: no final rate code, no vendor | MAE 0.2–0.5% lower than with them; the previous model called without a rate code, as a booking must, was 1.4–6.6% worse (Aug–Oct 2026) | **Current design** (`v0.17.0`) |
| + pickup and dropoff zone medians | +0.2%, +0.2%, +0.0%: within noise (rare routes −3.5%, 2% of trips) | Not adopted |
| + US federal holiday flag | −0.2%, +0.9%, +0.2%; Labor Day −28% but Columbus Day +5% | Not adopted: mixes real days off with working holidays |

Each change was backtested offline first, shipped through a release, and confirmed in production by the promotion gate.

## Repository layout

```
src/bsl/
  ingest.py     download a month of raw Parquet (idempotent, atomic)
  features.py   pickup-time features, row_id, missingness mask, to_matrix
  validate.py   data contract: errors and warnings in one pass
  train.py      temporal validation, immutable model bundle
  score.py      chunked batch scoring, run manifests, champion resolution
  drift.py      PSI per feature and prediction, bias, MAE
  compare.py    champion vs challenger, atomic promotion
  cycle.py      sensor, full monthly cycle, backfill
  routes.py     route-median lookups, overall and by time band (shipped in the bundle)
  zones.py      zone-centre distance (derived feature; centres shipped in the bundle)
  history.py    production history table from cycle logs and drift reports
  slices.py     error by missing values and vendor (diagnosis)
  backtest_loss.py  loss and route-feature backtest (diagnosis)
  backtest_distance.py  zone-distance backtest
  backtest_derived.py   time-band, zone-median and holiday backtest
  db.py         PostgreSQL prediction store: bookings, predictions, outcomes
  migrate.py    schema migrations (Alembic, src/bsl/migrations), run once per deployment
  s3store.py    S3 locations (s3://bucket/prefix) and one client per process
  replay.py     real unseen trips through the deployed API: parity, live accuracy, load
scripts/zone_centroids.py            zone centres from the TLC shapefile (run once)
scripts/run_cycle.sh                  local cron alternative (lock, logging)
scripts/kind.sh                       local Kubernetes: cluster, images, chart, checks
scripts/aws.sh                        AWS with Terraform: permanent layer, practice sessions, models and logs in S3
infra/                                Terraform: state bucket (bootstrap); models bucket, ECR, GitHub role (base);
                                      practice session: VPC, EKS, RDS, Pod Identity (cluster)
deploy/chart/                         Helm chart: API + model-sync sidecar, autoscaling, cycle CronJob,
                                      migration Job, PostgreSQL for kind
.github/workflows/monthly-cycle.yml   scheduled production run
.github/workflows/ci.yml              tests on every PR
.github/workflows/release-image.yml   publish Docker image on release tags
.github/workflows/cycle-alert.yml     open an issue when a production cycle fails
Dockerfile                            container image (uv, non-root)
tests/                                73 tests, incl. an end-to-end cycle and online/batch parity
```

## Run locally

```bash
uv sync
uv run python src/bsl/ingest.py 2024-01 2024-02
uv run python src/bsl/features.py 2024-01 2024-02
uv run python src/bsl/train.py 2024-01 2024-02 v1
echo v1 > models/CHAMPION
uv run python src/bsl/score.py champion 2024-02
uv run python src/bsl/cycle.py        # process the next published month
uv run python src/bsl/cycle.py 12     # backfill: up to 12 months, stops at the first failure
uv run pytest -q
```

## Production

The `monthly-cycle` workflow runs daily at 06:17 UTC from `main`. A sensor checks whether TLC has published the next month (data appears with about a two-month delay); if so, it runs the full cycle inside the released Docker image and commits the updated state to the `state` branch. Each cycle also rebuilds `data/reports/production_history.csv`, one row per month (MAE, missing values, drift, challenger result, baseline, decision). A failed run opens a `cycle-failure` issue and the next success closes it. A manual run accepts `months` to backfill several months at once. Predictions are uploaded as a workflow artifact.

```bash
git fetch origin state
git show origin/state:models/CHAMPION      # current champion
git show origin/state:data/reports/production_history.csv
```

## Online serving

The champion is also served behind FastAPI (`src/bsl/serve.py`): `POST /predict` for one trip, `POST /predict/batch` for up to 1,000, `GET /health`, interactive docs at `/docs`, and a booking page at `/` that asks only what a booking knows and shows the estimate with the route's typical duration behind it. It uses the same feature code (`pickup_features`, `add_derived`) and `to_matrix` as the batch pipeline, and a CI test demands identical predictions online and in batch. A newly promoted champion is hot-reloaded without a restart; if it fails to load, the old one keeps serving.

```bash
cp .env.example .env             # once: set the database password
docker compose up -d --build     # postgres + migrate, sync (models from the state branch), serve (4 workers)
curl localhost:8000/health
uv run python scripts/loadtest.py  # p50/p95/p99 and throughput against a 50 ms p95 budget
```

Every response is fast because monitoring is off the request path: a sample of trips (10% by default) is queued and written to daily Parquet files by a background thread, and `docker compose run --rm drift` compares the last 7 days of live traffic with the training profile saved in the model bundle (frequency tables and prediction bins, a few KB) and with the 7 days before, using the batch PSI code.

Measured with the production model on 12 cores: p95 10 ms for a single caller; about 145 trips/s per worker (one OpenMP thread per prediction: 3.4x over the default under concurrency); about 14,700 trips/s through `/predict/batch`.

## Bookings and live accuracy (PostgreSQL)

A booking is a business record, so it lives in PostgreSQL rather than in a log file. `POST /bookings` saves the trip and the prediction the customer was shown in one transaction, before answering. A retry with the same `Idempotency-Key` header returns the first booking (200) instead of creating a second one, and the same key with a different trip is refused (409). When the trip is over, `POST /bookings/{id}/outcome` records how long it really took, and `GET /accuracy` reads MAE and bias per day and model version from the `live_accuracy` view: the live counterpart of the monthly batch evaluation.

| Table | Holds |
|---|---|
| `bookings` | pickup time and zones, passengers, the idempotency key (unique) |
| `predictions` | one row per booking and model version, so a shadow model can sit next to the champion |
| `outcomes` | the real duration, recorded later |

The schema changes only through migrations (Alembic, `src/bsl/migrations`), run by `src/bsl/migrate.py` as their own step: a Compose service, a Kubernetes Job after each install and upgrade. The API never changes the schema. The database is optional: without it, or when it is down, `/predict` keeps working and only the booking endpoints answer 503; `/health` reports the last database state seen without querying it. `tests/test_db.py` runs against a real PostgreSQL (a service container in CI), checks that the migrations create exactly the tables the code uses, and runs them down and up again.

```bash
docker compose up -d postgres
BSL_TEST_DATABASE_URL=postgresql+psycopg://bsl:$(grep BSL_DB_PASSWORD .env | cut -d= -f2)@localhost:55432/bsl_test uv run pytest -q tests/test_db.py
```

## Kubernetes

`deploy/chart` runs the same system on Kubernetes. Each API pod has two containers sharing a `models/` folder: the model sync as a native sidecar, which starts first, and the API, which starts only once a champion is there. Two pods at least, more under CPU load (HorizontalPodAutoscaler), spread across nodes, rolling updates that never drop below the wanted number of ready pods, and health checks that take a pod out of traffic before it is restarted. Containers run as a normal user on a read-only filesystem. The monthly cycle is a CronJob that copies the production state into its pod and runs the batch image; nothing is pushed back, so production stays on GitHub Actions. On kind the chart also runs PostgreSQL as a one-pod StatefulSet with its own disk, its password in a Secret that `scripts/kind.sh` creates; on AWS that stays off and the API uses RDS.

```bash
scripts/kind.sh all    # local cluster (kind), images, chart, then the checks:
                       # health, an estimate, a deleted pod replaced, a rollout under traffic,
                       # a booking and its retry in PostgreSQL, one cycle
                       # booking page: http://localhost:8080
scripts/kind.sh down
```

CI runs the same `scripts/kind.sh all` on a throwaway cluster for every pull request.

## AWS foundations

`infra/` describes the AWS side in Terraform (region `eu-west-1`): a private, versioned S3 bucket for model bundles and the API's request log, an ECR registry with immutable release tags, basic vulnerability scanning and a cap on stored images, and an IAM role for GitHub Actions. Each release pushes both images to ECR as well as GHCR. The workflow signs in through OIDC: GitHub signs a short-lived token for the job, AWS checks that it comes from this repository and a release tag, and grants one hour of push rights to that one registry. No AWS keys are stored anywhere. Terraform keeps its state in S3 with native locking; `scripts/aws.sh` applies a saved plan only after a typed yes and masks the account number in its output.

```bash
aws login --remote         # short-lived credentials for the command line
scripts/aws.sh apply       # plan, review, apply
scripts/aws.sh github      # hand the role to the release workflow
```

### Practice sessions on EKS and RDS

`infra/cluster` is billed by the hour (about $0.20), so it exists only while it is used: `scripts/aws.sh up` creates it after a reviewed plan, deploys the chart and runs the checks; `scripts/aws.sh down` deletes it and then lists anything in the region that could still cost money (clusters, databases, machines, load balancers, disks, NAT gateways, IP addresses). It has its own Terraform state, so a session never touches the permanent layer.

- **Network:** a VPC with two public subnets for the nodes (they reach ECR and GitHub without a NAT gateway) and two private subnets for the database, which has no route to the internet.
- **EKS:** the newest Kubernetes version EKS offers, standard support only, two `t3.small` nodes (eligible on the Free account plan) that pull from ECR, and Metrics Server as an EKS add-on for autoscaling. The person who runs Terraform is the cluster's administrator.
- **RDS PostgreSQL 18:** encrypted, private, reachable only from the cluster's security group, TLS required. AWS generates the password and keeps it in Secrets Manager, so it never appears in Terraform's state; `scripts/aws.sh` passes it to the cluster as a Kubernetes Secret, through memory only.
- **The chart** runs with the release's images from ECR and `postgres.enabled: false`. The API is reached with `kubectl port-forward`, so there is no load balancer to pay for or to forget; the migration Job builds the schema on RDS.
- **Models and the request log in S3, with EKS Pod Identity:** `scripts/aws.sh` publishes the state branch's models to the bucket, bundles first and the `CHAMPION` pointer last. The sidecar copies the champion's bundle from there, and the API writes its sampled request log there by day, so the log outlives the pods. The pods run as the ServiceAccount `bsl-serve`, which a Pod Identity association links to an IAM role: read `models/`, add to `live/`, nothing else. The pods hold no keys; the node's Pod Identity agent hands them short-lived credentials and renews them. The checks try each permission from inside a pod, the forbidden ones included. A deploy first confirms that the EKS add-ons the chart needs (Pod Identity agent, Metrics Server) are active, and stops with the reason if not; the checks also confirm that the API pods run on different nodes. On EKS that is a rule: with one node ready, a second API pod waits for the next node instead of sharing it. S3 traffic goes through a free gateway endpoint, and request logs expire after 90 days.

```bash
scripts/aws.sh up          # about 15 minutes; asks before creating anything
scripts/aws.sh status      # is a session running?
scripts/aws.sh models      # publish a new champion; running pods pick it up within 5 minutes
scripts/aws.sh replay      # real unseen trips through the API in the cluster (below)
scripts/aws.sh logs        # the request log, downloaded to data/live-eks for live drift
scripts/aws.sh down        # asks, deletes, then checks that nothing billable is left
```

### Replay: real trips through the deployed API

The checks above send made-up trips. `scripts/aws.sh replay` runs `src/bsl/replay.py` as a Job next to the API, with the batch image of the same release, and sends it real trips the champion never saw: 2,000 from the newest month in the production history, cleaned as the batch pipeline cleans them and sent with only what a booking knows. Each trip is booked, then closed with its real duration, as a driver's app would report it. The Job then answers three questions and fails if any answer is wrong:

- **Parity:** the API's prediction for each trip against the batch code's, from the same bundle (state branch) the API loads from S3. A difference is train/serve skew or a different bundle.
- **Live accuracy:** MAE from PostgreSQL's `live_accuracy` view against the batch MAE of the same trips. It also scores those trips with the vendor and the final rate code, which the monthly batch has and a booking does not, so the cost of those fields at booking time is measured on identical trips.
- **Load:** `/predict` through the Service, a light step for latency, then a heavy one meant to make the autoscaler add a pod; the script prints the autoscaler every 15 s. Each response names the pod that served it. A Service balances connections, not requests, so the callers reconnect every 10 s, as new clients would, or the added pod would get nothing.

Each booking's Idempotency-Key comes from its trip, so a second replay books nothing twice. The load runs inside the cluster, on the same two small nodes as the API, so its numbers are a lower bound.

**Results** (14 December 2026, release `v0.23.0`, champion `v202501w12`, 2,000 trips from October 2026):

| Check | Result |
|---|---|
| Parity, API against batch code | 0 of 2,000 predictions differ |
| Live accuracy (PostgreSQL) | MAE 6.99 min, bias −1.61: the batch figures for the same trips |
| Same trips with the vendor and the final rate code | MAE 6.89 min: the fields a booking lacks cost 0.10 min |
| Whole month, production batch | MAE 6.88 min: the sample is representative |
| Load, 4 callers, 60 s | 224 predictions/s, p50 16 ms, p95 33 ms, p99 46 ms, 0 errors |
| Load, 32 callers, 240 s | 205 predictions/s, p50 153 ms, p95 236 ms, p99 315 ms, 0 errors |

The bias is negative by design: the model predicts the median duration, and durations are skewed to the right, so the mean error falls below zero.

Two API pods top out near 220 predictions a second. With 32 callers the extra requests only wait: 32 callers at 205 per second is 156 ms each, the measured p50, and the time inside the API rose from 11 to 120 ms. The autoscaler asked for a third pod one minute into the run, but the scheduler could not place it: "0/2 nodes are available: 2 Insufficient memory". Placement goes by requests, not by use. Two `t3.small` nodes held the two API pods (512 Mi each), the system pods and the replay Job (384 Mi), with no room left for a third API pod. It started the moment the Job ended, 4.5 minutes later, too late for the load, and the autoscaler removed it 5 minutes after that. On a real cluster the fix is room to grow (a third node, or a node autoscaler such as Karpenter) and a load generator that does not share the API's nodes.

A replay session, from `up` to `down`, takes about 45 minutes and costs about $0.15. Deleting usually takes 10–15 minutes, but once the managed node group alone took 74 minutes; `down` waits, then lists anything left that costs money.

## Docker

The image holds the code only; state is mounted from outside. Each release tag publishes it to GitHub Container Registry.

```bash
docker pull ghcr.io/hamzaallen/batch-scoring-lab:latest
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" \
  ghcr.io/hamzaallen/batch-scoring-lab:latest
```

## Incidents

| Incident | Caught by | Resolution |
|---|---|---|
| A champion trained on a 12-month window stored the whole window as its reference month; the next cycle would have failed | Running a copy of production state in the Docker image | Hotfix `v0.5.2` + regression test |
| Null rate in `passenger_count` / `RatecodeID` rose across all vendors to 27% (May 2025), above the 25% limit | The data contract refused the month | Per-vendor investigation showed a systemic change; limits raised deliberately to warn 30%, error 40% (`v0.6.1`) |
| `pickup_month` showed permanent MAJOR drift | Review of the drift report | Calendar columns excluded from PSI (`v0.6.2`) |
| Champion error up 8% year on year while no challenger passed the gate | Production history table and dashboard | Slice analysis and backtests found the missing route signal; route-median feature (`v0.11.0`) |

## Branching

Gitflow: `feature/*` into `develop`, `release/*` into `main` with a tag, back-merged into `develop`. CI runs on every pull request. `main` is protected: it requires the `test`, `docker` and `version` checks, and a release must bump the version in `pyproject.toml`. `scripts/release.sh X.Y.Z` runs the whole release.

## Roadmap

- The production cycle publishing models to S3 itself (today the state branch is the source and `scripts/aws.sh models` copies it)
- Linting (ruff) in CI
- Drift reference: previous month or same month last year, instead of the champion's training month
- Promotion on decay: deferred, since retraining alone could not fix the 2025–2026 decay
- Room to scale on EKS: a third node or a node autoscaler, so the autoscaler's extra API pod can be placed under load

Data: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
