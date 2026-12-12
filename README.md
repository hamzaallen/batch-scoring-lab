# batch-scoring-lab

![ci](https://github.com/hamzaallen/batch-scoring-lab/actions/workflows/ci.yml/badge.svg)

A production-style **batch ML inference pipeline** on NYC Yellow Taxi data. Every month it ingests the newly published trips, validates them against a data contract, scores them with the current champion model, monitors drift, trains a challenger and promotes it only if it is clearly better. It runs unattended on GitHub Actions.

**Task:** predict trip duration using only information known at pickup.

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

## Results (MAE in minutes)

| Month | Champion MAE | Bias | Decision |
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

## Model evolution

| Challenger design | Evidence | Outcome |
|---|---|---|
| Single month | Lagged the Jan-May trend; overfit its own month in summer | Replaced |
| 3-month window | Backtest Sep-Nov 2024: beat single-month challengers 3/3 (+1.6% avg) | Missed the Jan 2025 seasonal break (bias +2.8) |
| 12-month window + `pickup_month` | Backtest Jan 2025: +11.5%, bias +2.57 → +0.46. Production Feb 2025: +7.8% | **Current design** |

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
  cycle.py      sensor + full monthly cycle
scripts/run_cycle.sh                  cron wrapper (lock, logging)
.github/workflows/monthly-cycle.yml   scheduled production run
.github/workflows/ci.yml              tests on every PR
.github/workflows/release-image.yml   publish Docker image on release tags
Dockerfile                            container image (uv, non-root)
tests/                                21 unit tests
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
uv run pytest -q
```

## Production

The `monthly-cycle` workflow runs daily at 06:17 UTC from `main`. A sensor checks whether TLC has published the next month (data appears with about a two-month delay); if so, it runs the full cycle and commits the updated state to the `state` branch. Predictions are uploaded as a workflow artifact.

```bash
git fetch origin state
git show origin/state:models/CHAMPION      # current champion
```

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

## Branching

Gitflow: `feature/*` into `develop`, `release/*` into `main` with a tag, back-merged into `develop`. CI runs on every pull request.

## Roadmap

- Zone-centroid distance and historical zone-pair features
- Object storage (S3/R2) instead of the state branch and artifacts
- Required status checks on `develop` and `main`
- Drift reference: previous month or same month last year, instead of the champion's training month
- Run the production cycle inside the published image

Data: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
