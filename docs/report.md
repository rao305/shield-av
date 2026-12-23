# Technical report: closed-loop motion planning with a safety shield

## 1. Problem and motivation

An imitation policy trained on logged driving learns to predict what the human driver did next
from states that the human driver visited. In open loop this looks accurate. In closed loop the
policy controls the car, so small errors move it into states that are rare in the logs, and the
next prediction is made from a state the policy was not trained on. The errors compound, and
the result is collisions and departures from the drivable area that open-loop metrics such as
ADE and FDE do not show.

The question in this project is whether a hard, model-based safety filter placed after a small
learned policy can remove most of those failures without giving up route progress or real-time
performance. The filter, called the safety shield, does not learn. It checks the policy's
proposal against kinematic limits, predicted collisions, and the drivable area, and replaces
unsafe proposals with verified alternatives.

## 2. Evaluation protocol

The frozen protocol is [docs/protocol.md](protocol.md). The main points:

- **Data.** Argoverse 2 Motion Forecasting, downloaded from the public bucket without an
  account. Each scenario is 11.0 s at 10 Hz. The ego is the recording vehicle (AV track).
- **Splits.** Scenario ids are ranked by SHA-256 of `2026:<scenario_id>`. Train is ranks
  0..19,999 of official train (20,000 scenarios), dev is ranks 0..999 of official val (1,000),
  and test is ranks 1,000..2,999 of official val (2,000). Training and evaluation come from
  different official splits, and dev and test are disjoint.
- **Split checksums.** SHA-256 over the sorted scenario ids joined by newlines:
  - train: `f4cf8655576b41dc099458dc6333cb61ae7249c6985dbd947c4d2d64ba26604b`
  - dev: `55a5cd27f31ac8fedb72c87230e98f4d6e7b43acda9228d61442ccf1939986ac`
  - test: `782c613e711bb07b6347eaf95c1a6963a3b8f1f8b8e7e39bdae12d36bf2657a1`
- **Policy weights.** SHA-256 `382f22d8fb0c548c45bc880fc71e00af5ed05f627b89171c39fcfed700834bd7`.
- **Rollout.** The planner sees history up to timestep 49 and controls the ego for 60 steps
  (6.0 s), replanning at every step from the simulated ego state.
- **Ego dynamics.** Kinematic bicycle model, wheelbase 2.85 m, |a| <= 4.0 m/s^2,
  |steer| <= 0.6 rad, steer rate <= 0.6 rad/s, no reverse.
- **Traffic modes.** Log replay (non-reactive) is the headline mode. Reactive mode gives
  IDM braking to vehicles that follow the ego.
- **Metrics.** Collision rate (split into at-fault and passive), off-road rate, route progress
  on moving-reference scenarios, comfort violation rate using nuPlan bounds, shield
  intervention rate, and per-tick latency. Rates use 95% paired percentile bootstrap intervals
  over scenarios (1,000 resamples, seed 2026).

The shield was tuned on dev only. The test benchmark was then run for all planners and
ablations.

## 3. Architecture and algorithms

### 3.1 Learned behavior cloning policy

The policy is ego-centric. Its inputs are the ego speed, acceleration and yaw rate, the last
10 ego poses, 20 route centerline points up to 50 m ahead, the 16 nearest agents, and
drivable-area probe distances. Separate encoders process the ego, centerline, agent, and probe
features, a single attention layer pools the agent encodings, and the head regresses 30 future
ego waypoints (3.0 s). The model has 110,972 parameters.

Training used 700,000 samples from the 20,000 train scenarios (every second timestep from
t = 10 to 79), 40 epochs, batch size 1,024, Adam with cosine decay, seed 2026, on CPU. The best
epoch was 37 with dev ADE 0.305 m and FDE 0.938 m over the 3 s horizon. On the 1,000 dev
scenarios the policy beats constant velocity on ADE and FDE at both 3 s and 6 s (6 s uses
extrapolation, since the policy predicts 3 s).

Closed-loop inference uses a NumPy forward pass. The predicted waypoints are blended with the
previous prediction (weight 0.15), tracked with pure pursuit, and followed in speed with
jerk-limited acceleration (at most 3.0 m/s^3 change per second). The planner returns the
control and the trajectory produced by rolling that controller forward, so the shield checks
the motion the controller intends.

### 3.2 Rule-based baseline

The rule-based planner follows the route centerline built from the logged AV path and the lane
graph, and uses IDM car-following for the lead vehicle in its corridor. It returns a
trajectory, which the simulator converts to controls with its tracker.

### 3.3 Safety shield

At every tick the shield rolls the base planner's proposal forward for 30 steps (3.0 s) with
the same tracker and bicycle model as the simulator, then runs three checks:

1. **Kinematic check.** Commands and the resulting motion must stay within the protocol
   acceleration, steering, and steering-rate limits.
2. **Collision check.** Surrounding agents are predicted with constant velocity. Ego and agent
   boxes are inflated by 0.3 m plus 0.1 m per second of prediction horizon, and overlap is
   tested with a vectorized separating axis test on oriented boxes.
3. **Drivable-area check.** The ego footprint must stay inside the drivable-area union, using a
   prepared Shapely geometry with a 0.1 m margin inside the protocol boundary.

If the proposal passes, it is executed unchanged. Otherwise the shield builds a Frenet lattice
of 27 candidates: five longitudinal profiles (keep the proposal speed, -1.5, -3.0, -4.5, and
-4.0 m/s^2) crossed with five lateral offsets (0, +/-0.6, +/-1.2 m), plus two centerline
acceleration profiles (+2.0 and +4.0 m/s^2) that let the ego pull away from a vehicle closing
in from behind. Each candidate is rolled out and checked the same way, and the verified-safe
candidate closest to the proposal is selected, with costs for progress, lateral offset, and
braking. If no candidate is collision-free over the horizon, a minimum-risk maneuver (MRM)
brakes along the route.

## 4. Held-out test results

All numbers below are from `results/cp3/benchmark_test_2000.json` (2,000 test scenarios).
Progress is the mean clipped route progress over moving-reference scenarios (1,447 in both
modes). Intervals are 95% bootstrap CIs where the benchmark stores them.

### 4.1 Log-replay traffic (headline)

| Planner | Collision | At-fault | Passive | Off-road | Comfort violation | Progress | Intervention ticks |
|---|---|---|---|---|---|---|---|
| Constant Velocity | 19.00% [17.40, 20.75] | 10.80% | 8.20% | 6.85% [5.75, 7.95] | 58.35% | 0.890 | n/a |
| Rule-Based | 13.80% [12.35, 15.35] | 3.75% | 10.05% | 0.70% [0.35, 1.10] | 69.20% | 0.801 | n/a |
| Pure Learned | 23.75% [22.05, 25.65] | 14.20% | 9.55% | 13.05% [11.65, 14.60] | 21.45% | 0.922 | n/a |
| Learned + Shield | 4.40% [3.55, 5.30] | 1.15% | 3.25% | 0.15% [0.00, 0.35] | 74.25% | 0.950 | 23.08% |
| Logged Human AV | 1.40% [0.90, 1.95] | 0.40% | 1.00% | 0.25% [0.05, 0.50] | 82.15% | 1.007 | n/a |

Paired differences, Learned + Shield minus Pure Learned:

| Metric | Difference | 95% CI |
|---|---|---|
| Collision rate | -19.35 points | [-21.15, -17.75] |
| At-fault collision rate | -13.05 points | [-14.65, -11.65] |
| Off-road rate | -12.90 points | [-14.45, -11.50] |
| Comfort violation rate | +52.80 points | [+50.65, +55.00] |
| Progress | +0.0278 | [+0.0135, +0.0415] |

The relative collision reduction is 81.47%. Learned + Shield also improves on the rule-based
baseline: collision difference -9.40 points [-11.00, -8.05], at-fault -2.60 points
[-3.60, -1.70], off-road -0.55 points [-0.90, -0.25], progress +0.1486 [+0.1302, +0.1666].
The shield intervenes on 23.08% of ticks and in 77.65% of scenarios; 2.24% of ticks use a
fallback. It stops in 7.68% of the 716 moving-reference scenarios where the logged AV keeps
moving.

### 4.2 Reactive traffic

| Planner | Collision | At-fault | Passive | Off-road | Comfort violation | Progress |
|---|---|---|---|---|---|---|
| Constant Velocity | 12.80% [11.25, 14.40] | 10.80% | 2.00% | 6.85% [5.75, 7.95] | 58.35% | 0.890 |
| Rule-Based | 6.05% [5.05, 7.15] | 3.95% | 2.10% | 0.70% [0.35, 1.10] | 69.00% | 0.803 |
| Pure Learned | 16.25% [14.70, 17.90] | 14.30% | 1.95% | 13.00% [11.65, 14.50] | 21.40% | 0.922 |
| Learned + Shield | 2.55% [1.85, 3.25] | 1.15% | 1.40% | 0.20% [0.05, 0.45] | 72.60% | 0.917 |
| Logged Human AV | 1.35% [0.85, 1.90] | 0.40% | 0.95% | 0.25% [0.05, 0.50] | 82.15% | 1.007 |

Against Pure Learned, the collision difference is -13.70 points [-15.30, -12.25], a relative
reduction of 84.31%, and the off-road difference is -12.80 points [-14.35, -11.40]. Progress
is slightly lower than Pure Learned (-0.0052 [-0.0177, +0.0069], interval includes zero),
because reactive followers brake instead of running into a slowing ego, so passive collisions
drop for every planner.

![Benchmark and ablations](figures/benchmark_and_ablations.png)

## 5. Safety shield ablations

Each ablation disables one part of the shield. Differences are relative to the full shield in
log-replay mode.

| Variant | Collision | At-fault | Off-road | Comfort violation | Progress | Collision diff vs full | Off-road diff vs full |
|---|---|---|---|---|---|---|---|
| Full Shield | 4.40% | 1.15% | 0.15% | 74.25% | 0.950 | n/a | n/a |
| No Collision Check | 22.65% | 13.70% | 0.20% | 52.55% | 0.943 | +18.25 [+16.55, +19.95] | +0.05 [0.00, +0.15] |
| No Drivable Check | 4.65% | 1.15% | 9.05% | 67.75% | 0.941 | +0.25 [-0.20, +0.65] | +8.90 [+7.65, +10.15] |
| MRM-Only (No Lattice) | 17.70% | 1.80% | 2.05% | 72.55% | 0.704 | +13.30 [+11.80, +14.90] | +1.90 [+1.35, +2.50] |
| No Kinematic Check | 4.60% | 1.35% | 0.20% | 73.15% | 0.944 | +0.20 [-0.20, +0.65] | +0.05 [0.00, +0.15] |

Interpretation:

- **Collision check.** Removing it raises collisions from 4.40% to 22.65%, close to the pure
  learned 23.75%, while off-road stays low. It is responsible for almost all of the collision
  reduction. It also accounts for much of the comfort cost: comfort violations fall to 52.55%
  without it.
- **Drivable check.** Removing it raises off-road from 0.15% to 9.05% and barely changes
  collisions. The off-road protection comes from this check.
- **Lattice fallback.** Replacing the lattice with MRM braking only raises collisions to
  17.70%, almost all passive (15.90%), and off-road to 2.05%. Progress falls to 0.704
  (-0.2456 [-0.2608, -0.2290]), and the ego stops in 38.27% of scenarios where the logged AV
  keeps moving. The lattice matters because it can brake, offset laterally, or accelerate
  away, instead of only stopping.
- **Kinematic check.** Removing it changes collisions by +0.20 points (interval includes zero)
  and off-road by +0.05 points (interval includes zero). Its effect is small on test.

Reactive mode shows the same pattern: no collision check gives 15.35% collisions, no drivable
check gives 8.65% off-road, MRM-only gives 4.85% collisions and progress 0.718, and no
kinematic check gives 3.00% collisions.

## 6. Latency

The latency benchmark follows protocol section 4.6: single process, `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, 20 warm-up ticks per scenario, 100 test
scenarios, 60 timed ticks each (6,000 ticks per planner), log-replay traffic. Hardware:
Intel(R) Xeon(R) Processor, 8 logical CPUs, Python 3.12.16, NumPy 2.5.5.

| Planner | Mean | p50 | p90 | p95 | p99 | Max |
|---|---|---|---|---|---|---|
| Constant Velocity | 0.015 | 0.015 | 0.017 | 0.018 | 0.025 | 0.046 |
| Rule-Based | 1.021 | 0.983 | 1.186 | 1.263 | 1.522 | 13.901 |
| Pure Learned | 1.858 | 1.828 | 1.907 | 1.954 | 2.234 | 20.863 |
| Learned + Shield | 3.694 | 2.512 | 7.157 | 8.023 | 10.120 | 39.067 |

All values are ms per tick. Learned + Shield has p95 8.023 ms, below the 20 ms budget, so
gate G7 passes. Its maximum is 39.067 ms, so some individual ticks exceed the budget even
though the p95 does not. The protocol target is defined on p95.

![Latency profile](figures/latency_profile.png)

## 7. Gate scorecard

| Gate | Check | Result | Evidence |
|---|---|---|---|
| G0 | Dataset schema and split integrity | Pass | Dataset and split tests pass; split checksums above |
| G1 | Dynamics and geometry | Pass | Kinematics, geometry, and simulator tests pass |
| G2 | Shield invariants | Pass | Safety shield invariant tests pass |
| G3 | Learned policy quality | Pass | Dev open-loop ADE/FDE better than constant velocity; dev closed-loop progress above constant velocity |
| G4 | Collision reduction | Pass | 81.47% relative reduction, difference CI [-21.15, -17.75] points |
| G5 | Off-road reduction | Pass | 13.05% to 0.15%, difference CI [-14.45, -11.50] points |
| G6 | Progress and comfort | Partial | Progress ratio 1.030 (pass); comfort 74.25% vs 21.45%, gap 52.80 points (fail); stop rate 7.68% (pass) |
| G7 | Latency | Pass | p95 8.023 ms < 20.0 ms |
| G8 | Honest reporting | Pass | This report and the README cover every planner, both modes, all gates, and failure cases |
| G9 | Viewer | Pass | Headless Chrome loads `viewer/index.html` with 0 console errors and 0 failed asset requests |

G0 to G3 are covered by the unit tests in `tests/`. G6 fails only on comfort, so it is
reported as partial rather than passed.

## 8. Curated replays and failure modes

Eight held-out test scenarios are bundled in `viewer/data/` and listed in
`viewer/data/manifest.json`. Outcomes are for log-replay traffic unless noted.

![Side-by-side BEV](figures/bev_side_by_side.png)

| # | Category | City | Pure Learned | Learned + Shield |
|---|---|---|---|---|
| 01 | Collision avoided, lead vehicle | Miami | At-fault collision at 5.6 s | No collision, shield intervened |
| 02 | Collision avoided, crossing vehicle | Dearborn | At-fault collision at 5.4 s | No collision, shield intervened |
| 03 | Collision avoided, side vehicle | Washington, DC | At-fault collision at 2.8 s | No collision, shield intervened |
| 04 | Off-road prevented | Washington, DC | Off-road at 3.1 s | No collision, on road |
| 05 | Off-road prevented | Austin | Off-road at 2.8 s | No collision, on road |
| 06 | Safe, high progress | Miami | Safe | Safe, no shield intervention |
| 07 | Reactive vs log replay | Austin | Safe | Passive collision at 5.3 s in log replay; safe in reactive mode |
| 08 | Shield failure | Pittsburgh | Off-road at 2.3 s, no collision | Passive collision at 4.5 s |

In scenario 01 the pure learned ego runs into a lead vehicle at 5.6 s, and its progress is
clipped at 1.50 because it drives past the reference end. The shielded ego brakes and follows
with progress 0.957. On the right panel of the figure, the orange segments mark ticks where
the shield changed the policy's control.

In scenario 04 the pure learned ego leaves the drivable area at 3.1 s and keeps going. The
shielded ego stays inside, with minimum drivable clearance 5.07 m.

**Scenario 07.** In log replay the shielded ego is hit from behind (passive collision at
5.3 s), and the rule-based planner is also hit from behind at 4.2 s. In reactive mode the
following vehicles brake, and Learned + Shield finishes without a collision.

**Scenario 08, failure case.** The pure learned ego leaves the drivable area at 2.3 s, which
takes it away from the traffic behind, and it has no collision (progress 0.348). The shield
keeps the ego on the road but changes its speed, with shield intervention on 66.7% of ticks
and RMS longitudinal jerk 23.97 m/s^3. A following vehicle hits it from behind at 4.5 s
(passive collision, minimum agent gap -2.10 m). The rule-based planner is also hit from behind,
at 3.1 s. The shield has no model of how a following driver reacts in log replay, and its
constant-velocity predictions treat the follower as moving at its current speed, so braking
can create a rear-end conflict that the metric counts as passive. This is the main remaining
failure mode.

## 9. Limitations and future work

- **Comfort.** The comfort violation rate is 74.25% for Learned + Shield against 21.45% for
  Pure Learned. Mean RMS longitudinal jerk is 9.642 m/s^3 against 1.969 m/s^3. Shield
  interventions switch controls abruptly, and the comfort bound on jerk is 4.13 m/s^3. The
  logged human AV has 82.15%, so the shielded result is below the human logs but far above the
  pure policy. Smoothing transitions into and out of interventions is the most direct next
  step.
- **Simulation.** The simulator is 2D and kinematic with fixed box sizes, and it has no
  perception noise or actuation delay.
- **Prediction.** Constant-velocity agent predictions cannot anticipate turning or braking
  agents, and in log replay followers never react.
- **Remaining collisions.** At-fault collisions remain in 1.15% of test scenarios in both
  modes. Total collisions are 4.40% (log replay) and 2.55% (reactive), above the logged human
  AV at 1.40% and 1.35%.
- **Latency tail.** The maximum tick time of 39.067 ms exceeds 20 ms even though p95 is
  8.023 ms.
- **Future work.** Jerk-limited shield transitions, predictions that model reactive followers,
  a check for rear threats that does not rely on braking, and evaluation with learned traffic
  agents.
