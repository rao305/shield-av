# Closed-loop evaluation protocol

Status: frozen at CP0. Changes after this point are recorded in the changelog at the end of this
file, with the reason.

## 1. Dataset

Argoverse 2 Motion Forecasting (AV2 MF), public S3 bucket, no account or approval needed.

- Bucket listing: `https://argoverse.s3.amazonaws.com/?list-type=2&prefix=datasets/av2/motion-forecasting/`
- Scenario files: `https://argoverse.s3.amazonaws.com/datasets/av2/motion-forecasting/<split>/<scenario_id>/scenario_<scenario_id>.parquet`
- Map files: `https://argoverse.s3.amazonaws.com/datasets/av2/motion-forecasting/<split>/<scenario_id>/log_map_archive_<scenario_id>.json`
- License: CC BY-NC-SA 4.0 (Argoverse 2 terms). Data is not redistributed in this repository.

Verified on 2026-12-22 by anonymous HTTPS listing and download:

| Official split | Scenarios | Files | Size | Timesteps per scenario |
|---|---|---|---|---|
| train | 199,908 | 399,816 | 50.46 GB | 110 (0..109) |
| val | 24,988 | 49,976 | 6.31 GB | 110 (0..109) |
| test | 24,984 | 49,968 | 4.40 GB | 50 (0..49), future withheld |

The bucket stores one directory per scenario with two files. There are no split-level `.tar`
archives (`val.tar` returns 404), so any subset can be downloaded scenario by scenario. The
official test split only contains the 5 s history, so it cannot be used for closed-loop
rollouts. The three official splits share no scenario ids.

Each scenario is 11.0 s at 10 Hz: 110 timesteps indexed 0..109, from 0.0 s to 10.9 s.

Track columns: `observed`, `track_id`, `object_type`, `object_category`, `timestep`,
`position_x`, `position_y`, `heading`, `velocity_x`, `velocity_y`, `scenario_id`,
`start_timestamp`, `end_timestamp`, `num_timestamps`, `focal_track_id`, `city`.

- Coordinates are in the city map frame, metres. Heading is in radians.
- `object_category`: 0 fragment, 1 unscored, 2 scored, 3 focal.
- The recording vehicle is the track with `track_id == "AV"`. It is present at all 110
  timesteps in every scenario checked. The focal track is another agent and is never the AV.
- Object types seen in the sample: vehicle, bus, pedestrian, cyclist, motorcyclist,
  riderless_bicycle, static, construction, background, unknown.

Map JSON keys: `lane_segments` (centerline, left and right boundaries, predecessors,
successors, neighbors, lane type, intersection flag), `drivable_areas` (`area_boundary`
polygon), `pedestrian_crossings` (`edge1`, `edge2`).

Local sample used for CP0 checks: `data/av2_sample/val/` (40 scenarios) and
`data/av2_sample/train/` (10 scenarios), drawn with `random.Random(2026).sample` over the
sorted scenario ids. In all 50 scenarios the AV is present for 110 steps, the AV center stays
inside the drivable-area union at every step, and no track has a timestep gap. In 11 of the 40 sampled val scenarios the logged AV travels less than 5 m over
timesteps 49..109.

### Ego vehicle

The ego vehicle is the `AV` track. AV2 MF does not store box sizes, so fixed sizes are used:

| Object type | Length (m) | Width (m) |
|---|---|---|
| ego (AV) | 4.877 | 1.967 |
| vehicle, unknown | 4.7 | 2.0 |
| bus | 12.0 | 2.6 |
| cyclist, motorcyclist, riderless_bicycle | 1.8 | 0.7 |
| pedestrian | 0.7 | 0.7 |
| static, construction | 1.0 | 1.0 |

The ego size is the Ford Fusion Hybrid used to record Argoverse 2. Ego and agent positions are
treated as box centers. `background` tracks are ignored for collisions.

## 2. Splits

Seed: 2026. Scenario ids are ranked by the hex digest of `SHA-256("<seed>:<scenario_id>")`,
and splits take consecutive ranges of that ranking (`shield_plan.data.splits.build_splits`).
This does not depend on the Python or NumPy version.

| Split | Source | Rank range | Scenarios | Use |
|---|---|---|---|---|
| train | official train | 0..19,999 | 20,000 | training the learned policy |
| dev | official val | 0..999 | 1,000 | model selection, shield tuning, gate thresholds |
| test | official val | 1,000..2,999 | 2,000 | final closed-loop benchmark, run once per configuration |

Training uses official train and evaluation uses official val, so there is no overlap by
construction. `dev` and `test` are disjoint ranges of the same ranking. Split id lists are
written to `data/splits/` (gitignored) with a SHA-256 checksum recorded in the results.

The train subset is capped at 20,000 scenarios (about 5 GB) to keep download and training
inside the compute budget. It can be raised later if training is clearly data limited; that
would be a recorded protocol change.

Stationary logs are kept. Scenarios are not filtered by AV motion, but progress is reported
separately for moving and stationary references (section 4.3).

## 3. Closed-loop rollout

- Step: `dt = 0.1 s` (10 Hz).
- History: timesteps 0..49 (5.0 s). The planner may use logged states up to and including
  timestep 49, and the map.
- Rollout start: the logged ego state at timestep 49.
- Rollout: 60 steps. Step k (k = 1..60) produces the ego state at timestep 49 + k, so the
  rollout covers timesteps 50..109 (6.0 s), matching the AV2 MF future horizon.
- The planner replans at every step from the current simulated ego state and the traffic
  state at that step.

### Ego dynamics

Kinematic bicycle model at the rear axle, integrated with forward Euler at `dt = 0.1 s`:

```
x'     = x + v cos(theta) dt
y'     = y + v sin(theta) dt
theta' = theta + v tan(delta) / L_wb dt
v'     = clip(v + a dt, 0, v_max)
```

with wheelbase `L_wb = 2.85 m`, rear-axle to center offset 1.422 m, `|a| <= 4.0 m/s^2`,
`|delta| <= 0.6 rad`, `|d(delta)/dt| <= 0.6 rad/s`, `v_max = 25 m/s`, no reverse. The initial
rear-axle state is computed from the logged AV pose at timestep 49, and the initial steering is
estimated from the logged heading change over timesteps 47..49.

### Traffic modes

1. **Non-reactive (log replay).** Every other agent follows its logged trajectory. Agents are
   present only at timesteps where they are logged.
2. **Reactive.** Same as log replay, except agents that follow the ego: a vehicle whose logged
   path passes within 2.0 m of the ego's logged future path behind the ego at the start of the
   rollout, heading within 30 degrees of the ego. These agents keep their logged path but their
   speed along it is controlled by the Intelligent Driver Model (IDM) with the simulated ego as
   leader, so they brake when the ego slows in front of them. IDM parameters: desired speed =
   max logged speed of that agent in the scenario, time headway 1.5 s, minimum gap 2.0 m,
   max acceleration 1.5 m/s^2, comfortable deceleration 2.0 m/s^2.

Both modes are reported for every planner. The headline comparison uses non-reactive mode,
with reactive mode as a robustness check.

## 4. Metrics

All rates are fractions of scenarios unless stated otherwise, reported as percentages.
Confidence intervals are 95% bootstrap intervals over scenarios (1,000 resamples, seed 2026).

### 4.1 Collision rate

A scenario has a collision if at any rollout timestep 50..109 the ego oriented bounding box
(OBB) intersects the OBB of any present agent whose type is in the collision set (vehicle,
bus, pedestrian, cyclist, motorcyclist, riderless_bicycle, static, construction, unknown).
Intersection uses the separating axis test.

```
collision_rate = (# scenarios with >= 1 collision) / (# scenarios)
```

Collisions are also split into at-fault and passive: a collision is passive when the other
agent's box overlaps the rear third of the ego box and the agent approaches from behind
(relative position behind the ego center along the ego heading). Both total and at-fault
rates are reported; gates use the total rate in non-reactive mode.

### 4.2 Off-road rate

Let `D` be the union of the scenario's drivable-area polygons, buffered by 0.25 m. A scenario
is off-road if at any rollout timestep the ego center or any of the four ego OBB corners lies
outside `D`.

```
offroad_rate = (# scenarios off-road) / (# scenarios)
```

### 4.3 Route progress

The reference path is the logged AV polyline from timestep 49 to 109, with arc length `L_ref`.
The simulated ego positions from timestep 49 to 109 are projected onto the reference path, and
`s_end` is the arc length of the projection of the final position.

```
progress = clip(s_end / L_ref, 0, 1.5)
```

Scenarios with `L_ref >= 5 m` (moving reference) are averaged for the headline progress.
Scenarios with `L_ref < 5 m` are reported separately as the mean distance travelled by the
simulated ego, since a ratio is not meaningful there. Unclipped progress is also reported.

### 4.4 Comfort and dynamics

From the simulated ego states over the rollout:

- longitudinal acceleration `a_lon = (v[k] - v[k-1]) / dt`
- lateral acceleration `a_lat = v[k]^2 tan(delta[k]) / L_wb`
- longitudinal jerk `j_lon = (a_lon[k] - a_lon[k-1]) / dt`
- lateral jerk `j_lat = (a_lat[k] - a_lat[k-1]) / dt`

Reported: RMS and p95 of `|a_lon|`, `|a_lat|`, `|j_lon|`, `|j_lat|` over all rollout ticks.

A scenario is uncomfortable if any of these hold at any rollout tick (nuPlan comfort bounds):

- `a_lon < -4.05` or `a_lon > 2.40` m/s^2
- `|a_lat| > 4.89` m/s^2
- `|j_lon| > 4.13` m/s^3
- magnitude of the jerk vector `> 8.37` m/s^3
- `|yaw rate| > 0.95` rad/s

The comfort violation rate is the fraction of uncomfortable scenarios.

### 4.5 Shield intervention rate

A tick is an intervention if the control executed after the shield differs from the learned
policy's proposed control by more than 1e-3 in acceleration (m/s^2) or steering (rad), or if
the fallback is used.

```
intervention_rate_ticks     = (# intervention ticks) / (# rollout ticks)
intervention_rate_scenarios = (# scenarios with >= 1 intervention tick) / (# scenarios)
fallback_rate_ticks         = (# ticks using the fallback) / (# rollout ticks)
```

### 4.6 Real-time latency

Per-tick wall-clock time of the full planner call (feature building, policy inference, shield,
fallback), measured with `time.perf_counter` on CPU.

- Single process, thread counts of the numeric libraries fixed to 1 (`OMP_NUM_THREADS=1` and
  equivalents), CPU model and core count recorded.
- 20 warm-up ticks per scenario, excluded from timing.
- Timed over all 60 rollout ticks of every test scenario.
- Report p50, p95, p99, and max in ms/tick.
- Target: p95 < 20.0 ms/tick for the learned policy with the safety shield.

### 4.7 Open-loop metrics (policy training checks)

ADE and FDE of the policy's 6 s ego forecast from timestep 49 against the logged AV future,
compared with a constant-velocity baseline that extrapolates the AV velocity at timestep 49.

## 5. Compared planners

1. **Log replay**: ego follows the logged AV states. Sanity check; should have near-zero
   collisions and off-road events.
2. **Constant velocity**: hold speed and heading from timestep 49.
3. **Rule-based**: lane-following IDM along the route centerline built from the logged AV path
   and the lane graph.
4. **Pure learned policy**: imitation policy trained on the train split.
5. **Learned policy + safety shield**: the same policy filtered by the shield.

All planners share the simulator, traffic modes, scenario list, and metrics.

## 6. Pass/fail gates

| Gate | Check | Pass condition |
|---|---|---|
| G0 | Dataset schema and split integrity | Loader parses the real sample; every sampled scenario has 110 timesteps, a full AV track, lane segments and drivable areas; AV center inside the drivable area; train/dev/test ids disjoint; split checksums stable across runs |
| G1 | Dynamics and geometry | Unit tests pass: bicycle integration matches analytic straight and constant-steer arcs; OBB overlap agrees with shapely polygons; drivable-area checks agree with shapely; log replay ego reproduces the logged AV path within 0.5 m mean error |
| G2 | Shield invariants | On synthetic adversarial cut-in, lead braking, and off-road scenarios, learned + shield has zero collisions and zero off-road events where a safe action exists; fallback triggers when no candidate is safe; shield never outputs controls outside the kinematic limits |
| G3 | Learned policy quality | Open-loop ADE and FDE better than constant velocity on dev; closed-loop progress on moving-reference dev scenarios higher than constant velocity |
| G4 | Collision reduction | Learned + shield reduces total collision rate vs pure learned by at least 50% relative on test, non-reactive mode, and the 95% bootstrap interval of the difference excludes zero |
| G5 | Off-road reduction | Learned + shield off-road rate on test is lower than pure learned, and the 95% bootstrap interval of the difference excludes zero |
| G6 | Progress and comfort | Learned + shield progress on moving-reference test scenarios is at least 90% of the pure learned progress; comfort violation rate no more than 5 percentage points above pure learned; shield does not stop in more than 10% of moving-reference scenarios where the logged AV keeps moving |
| G7 | Latency | Learned + shield p95 < 20.0 ms/tick on CPU under section 4.6 |
| G8 | Honest reporting | README of 400-600 words plus `docs/report.md` report every planner and both traffic modes, all gates with pass/fail, and failure cases; no scenario filtering beyond this protocol |
| G9 | Viewer | `viewer/index.html` loads from a static file server in headless Chrome with 0 console errors and 0 failed asset requests |

A gate that fails is reported as failed with the measured numbers.

## Changelog

- CP0: initial frozen version.
