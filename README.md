# shield-plan

> Work in progress. This repository is at an early stage and does not contain results yet.

Closed-loop motion planning for autonomous driving. A learned policy proposes the ego
trajectory, and a safety shield checks each proposal against kinematic limits, predicted
collisions with other agents, and the drivable area before it is executed. If no safe
proposal exists, the shield falls back to a conservative braking maneuver.

Planners are evaluated in closed loop on Argoverse 2 Motion Forecasting logs: the ego vehicle
is simulated with a kinematic bicycle model for 6 s while surrounding traffic is replayed from
the log, either as recorded or with simple reactive braking for vehicles following the ego.
The comparison covers a rule-based baseline, the pure learned policy, and the learned policy
with the shield, measured on collision rate, off-road rate, route progress, comfort, and
per-tick planning latency.

The evaluation setup, metrics, and pass/fail gates are defined in
[docs/protocol.md](docs/protocol.md).

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

## Data

Argoverse 2 Motion Forecasting can be downloaded from the public bucket without an account.
Each scenario is a directory with a track parquet file and a map JSON file:

```
https://argoverse.s3.amazonaws.com/datasets/av2/motion-forecasting/val/<scenario_id>/scenario_<scenario_id>.parquet
https://argoverse.s3.amazonaws.com/datasets/av2/motion-forecasting/val/<scenario_id>/log_map_archive_<scenario_id>.json
```

Place scenarios under `data/av2/<split>/<scenario_id>/`. The data is not included in this
repository.

## Tests

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest
```

Tests that read real Argoverse 2 scenarios run only when `data/av2_sample/val/` exists and are
skipped otherwise.

## Layout

```
src/shield_plan/data/   scenario, track, and HD map loading; deterministic splits; validation
tests/                 unit tests with synthetic fixtures and optional real-data checks
docs/protocol.md       dataset, splits, rollout, metrics, and gates
```

## License

Code license to be decided. Argoverse 2 data is released under CC BY-NC-SA 4.0.
