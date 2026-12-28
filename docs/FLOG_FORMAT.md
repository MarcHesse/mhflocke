# FLOG Binary Format — Structure Documentation

**MH-FLOCKE Level 15 v0.8.4.4**
**Document Version:** 1.9 — December 28, 2026

Changelog:
- 1.9 (December 2026, v0.8.4.4): `snn_weights_frozen` and `cb_weights_frozen` added; `weights_frozen` is
  1 only if both parts are held (before, it reported the SNN alone). `snn_pe_threshold` added. The
  learning signal and the thresholds are written in every record; before, they were absent in about
  5 % of the records of a dense log, those right after the window of the firing rates was reset.
- 1.8 (December 2026, v0.8.4.3): `snn_pe_in`, `snn_reward_in`, `snn_combined` and `snn_modulator` are
  those of the waking network. Before, with the default `--log-every 1000`, every record fell on a step
  of the periodic dream and held the values of the dream. `version` in the header is the package
  version (it was fixed at v0.8.1). `best_upright_streak` added.
- 1.7 (December 2026, v0.8.4.2): `actor_competence`, `cpg_weight` and `snn_mix` described as what they
  measure. None of them is a share of the network or evidence of learning.
- 1.6 (December 2026, v0.8.4.1): `dream_error` added, `c_level` described as what it is: a checklist.
- 1.5 (December 2026, v0.8.4): FRAME_TRAINING gains the state of every Purkinje and DCN cell
  (`cb_*`), the number of incoming synapses per population, checksums of the weights and two
  error counters. FRAME_CREATURE gains the fields of the new switches (course zone, avoidance,
  centres, needs and sleep); they are present only when the switch is on. No format change.
- 1.4 (August 2026, v0.8.2): Substrate telemetry added to FRAME_TRAINING
  (`snn_*` group, §4.2). Firing rates, threshold quantiles, homeostasis counts,
  prediction error, adaptation, and the split of the learning signal into its
  reward and prediction-error parts. No format change: these are ordinary
  optional keys, older readers ignore them and older logs render a missing
  field as `—`.
- 1.3 (June 2026, v0.8.1): Binary header version (LOG_VERSION) bumped 1 → 2.
  FRAME_TRAINING may carry real per-neuron `spike_raster` and real neuromodulators
  (`serotonin` / `noradrenaline` / `acetylcholine`) from `snn.neuromod_levels`,
  replacing the placeholder overlay values used through v0.8.0. Backward compatible:
  older v1 logs read normally; a missing field renders as `—`, never a fabricated value.
- 1.2 (May 2026): Phototaxis navigation fields added to FRAME_CREATURE
  (`dist_to_light`, `intent_yaw_rate`) and FRAME_TRAINING (`pos_x/y`,
  `dist_to_light`, `heading_to_light`, `intent_yaw_rate`, `brain_pos_x/y`,
  `brain_pos_error`, `brain_landmarks_json`, `brain_visit_grid_b64`,
  `brain_grid_shape`).
- 1.1 (April 2026): Initial v0.5.0 documentation.

---

## 1. File Structure

```
┌─────────────────────────────────────────────────┐
│  HEADER                                          │
│  ├── Magic:     4 bytes  "FLOG" (0x464C4F47)    │
│  ├── Version:   uint16 LE (2 since v0.8.1)       │
│  ├── Phase:     uint8 (0 = training)             │
│  ├── Meta Len:  uint32 LE (JSON metadata size)   │
│  └── Meta JSON: variable (UTF-8 JSON string)     │
├─────────────────────────────────────────────────┤
│  FRAMES (repeated until EOF)                     │
│  ├── Timestamp: float64 LE (seconds since start) │
│  ├── Type:      uint8 (frame type)               │
│  ├── Data Len:  uint32 LE (payload size)         │
│  └── Payload:   variable (MessagePack-encoded)   │
└─────────────────────────────────────────────────┘
```

### Header: 11 + meta_len bytes

| Field     | Type      | Bytes | Description                           |
|-----------|-----------|-------|---------------------------------------|
| magic     | char[4]   | 4     | Always `FLOG` (0x464C4F47)           |
| version   | uint16 LE | 2     | Format version (1 through v0.5.x, 2 from v0.8.1) |
| phase     | uint8     | 1     | Training phase (0 = standard)         |
| meta_len  | uint32 LE | 4     | Length of JSON metadata in bytes      |
| meta_json | UTF-8     | var   | JSON metadata (see §2)                |

### Frame: 13 + data_len bytes

| Field     | Type      | Bytes | Description                           |
|-----------|-----------|-------|---------------------------------------|
| timestamp | float64 LE| 8     | Seconds since training start          |
| type      | uint8     | 1     | Frame type constant (see §3)          |
| data_len  | uint32 LE | 4     | Length of MessagePack payload         |
| payload   | msgpack   | var   | MessagePack-encoded dict              |

---

## 2. Header Metadata (JSON)

Example below shows a Go2 run for illustration; values are per-run (the Bittle
release writes `"creature": "bittle"`).

```json
{
  "creature": "go2",
  "task": "dog plays with ball on grass",
  "scene": "flat",
  "difficulty": 0.0,
  "steps": 50000,
  "device": "cpu",
  "version": "v0.3.4"
}
```

---

## 3. Frame Types

| Constant         | Value | Description                              | Frequency        |
|------------------|-------|------------------------------------------|------------------|
| FRAME_EVOLUTION  | 1     | CPG evolution data (gen, fitness)         | Per generation    |
| FRAME_TRAINING   | 2     | Training stats (reward, distance, etc.)   | Every 1000 steps  |
| FRAME_EVENT      | 3     | Milestone events (skill_start, etc.)      | Sparse            |
| FRAME_CREATURE   | 4     | Physics snapshot (qpos, qvel, com)        | Every 10 steps    |

---

## 4. Frame Payloads (MessagePack Dict)

### 4.1 FRAME_CREATURE (type=4) — Physics Snapshot

Recorded every 10 simulation steps. Contains full MuJoCo state.

| Key             | Type         | Description                                  |
|-----------------|--------------|----------------------------------------------|
| step            | int          | Training step number                         |
| heading         | float        | Forward heading (0-1, dot product)           |
| speed           | float        | Forward velocity (m/s)                       |
| x               | float        | Creature X position (world coords)           |
| y               | float        | Creature Y position (world coords)           |
| ball_pos        | [f, f, f]    | Ball position [x, y, z] (world coords)       |
| pos             | [f × 26]     | Full qpos array (Go2: 7 root + 12 joints + 7 ball) |
| vel             | [f × 24]     | Full qvel array (Go2: 6 root + 12 joints + 6 ball) |
| com             | [f, f, f]    | Center of mass [x, y, z]                     |
| dist_to_light   | float        | Distance to light body (m), -1 if no light (v0.5.x) |
| intent_yaw_rate | float        | Current motor steering command (v0.5.x) |

**Fields of switches (v0.8.4), present only when the switch is on:**

| Key | Type | Switch | Description |
|-----|------|--------|-------------|
| heading_reward | float | `--heading-reward` | Reward for keeping the goal heading |
| cb_course_steer | float | `--cb-course` | Steering command of the cerebellar course zone |
| cb_course_err | float | `--cb-course` | Error signal of the course zone |
| course_command | float | `--cb-course` | Deliberate steering, without the share of the course zone |
| course_hold | int | `--cb-course` | 1 while the zone pauses (fallen, walking backwards, turning on the spot) |
| course_integral | float | `--course-integral` | Steering command of the plain integral controller |
| avoid_steer | float | `--obstacle-course` | Steering command of the avoidance zone, or of the fixed rule |
| avoid_reflex | float | `--obstacle-course` | Steering command of the emergency reflex |
| avoid_trial | int | `--obstacle-course` | Number of the approach |
| centre_action | string | `--centres on` | `walk`, `turn`, `back` or `stay` |
| centre_target | string | `--centres on` | Name of the chosen target, empty if none |
| centre_fear | float | `--centres on` | What a close echo means to it, 0 to 1, learned |
| centre_pains | int | `--centres on` | Painful events so far (effort without effect, contact) |
| centre_map | [float × 36] | `--centres on` | Target map, one value per 10 degrees of heading |
| centre_visit | int | `--centres-memory` | 1 while the target is a remembered or planned place |
| centre_surprise | string | `--centres-memory` | Last surprise, shown for 8 s |
| centre_surprises | int | `--centres-memory` | Number of surprises so far |
| centre_favourite | string | `--centres-memory` | Kind of thing it likes best so far |
| centre_known | int | `--centres-memory` | Number of things it knows |
| centre_lost | int | `--centres-memory` | 1 while it has a loaded map but does not know where it is |
| auto_phase | string | `--wire needs,sleep` | Phase of the rhythm, e.g. `wake`, `drowsy`, `sleep` |
| auto_goal | string | `--wire needs,sleep` | Current goal, empty if none |
| auto_sleeps | int | `--wire needs,sleep` | Number of sleeps so far |
| need_{name} | float | `--wire needs,sleep` | Needs that build up over time: curiosity, boredom, knowledge, order, fatigue |

**qpos layout (26 values):**
- `[0:3]` — root position (x, y, z)
- `[3:7]` — root quaternion (w, x, y, z)
- `[7:19]` — 12 joint angles (FL_hip, FL_thigh, FL_calf, FR_*, RL_*, RR_*)
- `[19:26]` — ball free joint (x, y, z, qw, qx, qy, qz)

*Bittle: 16 qpos = 7 root (3 pos + 4 quat) + 8 leg joints + 1 neck joint; no ball joint, 8 actuators.*

### 4.2 FRAME_TRAINING (type=2) — Training Stats

Recorded every 1000 steps. Contains all brain/body metrics.

**Core Metrics:**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| step               | int    | Training step                              |
| distance           | float  | Distance traveled since last reset         |
| max_distance       | float  | Max distance ever traveled                 |
| falls              | int    | Cumulative fall count                      |
| reward             | float  | Current reward signal                      |
| upright            | float  | Uprightness (0-1)                          |
| is_fallen          | int    | Currently fallen? (0/1)                    |
| recoveries         | int    | Recovery count                             |
| best_upright_streak| int    | Longest time without a fall, in steps      |
| vel_mps            | float  | Velocity in m/s                            |
| behavior           | string | Current behavior (see §5)                  |

**Brain / SNN:**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| gwt                | string | Global Workspace broadcast winner          |
| c_level            | int    | Integration level (0-12): a checklist of modules, no measure of consciousness |
| dream_error        | float  | Prediction error of the last dream, measured on replayed steps; absent if none |
| pci                | float  | Perturbational Complexity Index            |
| spike_count        | int    | SNN spike count this interval              |
| spike_raster       | [int]  | Per-neuron binary spikes (v0.8.1, LOG_VERSION 2). Length = total neuron count; population order input→granule→golgi→purkinje→dcn→motor_hidden→output. Absent in older logs (overlay shows `—`) |
| phase              | string | Dev phase (e.g. "level15")                 |
| actor_competence   | float  | Stability gate (0-1): time upright, no evidence of learning |
| cpg_weight         | float  | Stroke of the innate gait (1.0 = full). The rest is no share of the SNN |
| snn_mix            | float  | Upper bound of the cerebellar correction, ramped up at the start; no measured share |

**Neuromodulation:**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| da_reward          | float  | Dopamine reward signal                     |
| emotion_dominant   | string | Dominant emotion (content, neutral, etc.)  |
| valence            | float  | Emotional valence (-1 to 1)                |
| arousal            | float  | Arousal level (0-1)                        |
| drive_dominant     | string | Dominant drive (exploration, play, etc.)   |
| curiosity_reward   | float  | Curiosity-driven reward                    |
| serotonin          | float  | Real serotonin (5-HT) level from `snn.neuromod_levels` (v0.8.1); absent in older logs |
| noradrenaline      | float  | Real noradrenaline (NE) level (v0.8.1); absent in older logs |
| acetylcholine      | float  | Real acetylcholine (ACh) level (v0.8.1); absent in older logs |

**Substrate Telemetry (v0.8.2):**

Written per logged step from `SNNController.get_health()`. These describe the
state of the spiking substrate itself rather than the behaviour it produces, so
a run that walks badly can be told apart from a run whose neurons are silent,
saturated, or whose thresholds have drifted.

Rates are measured over `snn_rate_window`, the steps accumulated since the last
homeostatic interval. That window is **reset after every homeostatic update**,
so right after a reset the rates are noise — which is why the window length is
logged alongside them. If the window is empty there is no rate, and `snn_rate_mean`,
`snn_rate_med`, `snn_silent_frac` and `snn_sat_frac` are absent. All other fields are
written in every record.

| Key                 | Type   | Description                                       |
|---------------------|--------|---------------------------------------------------|
| snn_rate_mean       | float  | Mean firing rate over the window                  |
| snn_rate_med        | float  | Median firing rate                                |
| snn_rate_window     | int    | Steps the rates are measured over (see above)     |
| snn_silent_frac     | float  | Fraction of neurons that did not fire at all      |
| snn_sat_frac        | float  | Fraction with a firing rate above 0.9             |
| snn_thr_p10         | float  | 10th percentile of the adaptive thresholds        |
| snn_thr_med         | float  | Median threshold                                  |
| snn_thr_p90         | float  | 90th percentile threshold                         |
| snn_thr_uniq        | int    | Number of distinct threshold values. Measured at 4 across 535 neurons — the thresholds form a few clusters, which is why the quantiles are logged and not just the median: a median jumps when a cluster crosses the 50 % mark and does not track a population |

*Homeostatic controller self-report — what the regulator actually applied:*

| Key                 | Type   | Description                                       |
|---------------------|--------|---------------------------------------------------|
| snn_homeo_n         | int    | Cumulative number of homeostatic updates so far   |
| snn_err_mean        | float  | Mean deviation of the firing rate from the target, last update |
| snn_err_max         | float  | Largest such deviation (signed max, not absolute) |
| snn_adapt_mean      | float  | Mean threshold adjustment applied, last update    |
| snn_adapt_max       | float  | Largest absolute adjustment applied               |

*Learning signal — what actually enters the weight update:*

| Key                 | Type   | Description                                       |
|---------------------|--------|---------------------------------------------------|
| snn_reward_in       | float  | `reward_signal` argument of the last `apply_rstdp` |
| snn_pe_in           | float  | `prediction_error` argument of the last `apply_rstdp`. NOT necessarily the same quantity as the `pred_error` field above, which comes from the forward model |
| snn_pe_blend        | float  | Blend weight w. Above the PE threshold the signal is `(1-w)·R + w·(-PE)` |
| snn_pe_threshold    | float  | At or below this `abs(PE)` the signal is `R` alone |
| snn_pe_branch_hits  | int    | Cumulative count of steps that took the PE branch. Compare against `snn_rstdp_calls`: if the ratio is near 1, the reward term carries only `1-w` of the learning |
| snn_combined        | float  | Resulting combined signal before the baseline      |
| snn_reward_ema      | float  | Running expectation E[R]. Only updated while `--reward-baseline` is on |
| snn_baseline_on     | int    | Whether the reward baseline is active (0/1)       |
| snn_modulator       | float  | Modulator actually multiplied into the weight update: the combined signal, minus E[R] if the baseline is on |
| snn_rstdp_calls     | int    | Cumulative number of `apply_rstdp` calls          |

**Cerebellum:**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| grc_sparseness     | float  | Granule cell sparseness                    |
| cf_magnitude       | float  | Climbing fiber error signal magnitude      |
| pf_pkc_weight      | float  | Parallel fiber → Purkinje cell weight      |
| correction_mag     | float  | Cerebellar correction magnitude            |
| dcn_activity       | float  | Deep cerebellar nuclei activity            |
| pred_error         | float  | Forward model prediction error             |
| cb_steer_correction| float  | Cerebellar steering correction             |
| cb_heading_gain    | float  | Cerebellar heading gain                    |

**Ball Interaction:**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| ball_dist          | float  | Current ball distance (m)                  |
| ball_heading       | float  | Ball heading relative to creature          |
| ball_salience      | float  | Ball salience (attention weight)           |
| ball_approach_reward| float | Ball approach reward component             |
| ball_episode       | int    | Current ball episode number                |
| task_pe            | float  | Task-specific prediction error             |
| steering_offset    | float  | Steering offset toward ball                |

**Curriculum Learning:**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| cl_adaptations     | int    | Number of curriculum adaptations           |
| cl_best_ball_dist  | float  | Best ball distance achieved (m)            |
| cl_consec_improve  | int    | Consecutive improvement count              |
| cl_consec_fail     | int    | Consecutive failure count                  |
| cl_vor_hip_gain    | float  | VOR hip gain                               |

**Locomotion / CPG:**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| freq_scale         | float  | CPG frequency scale                        |
| amp_scale          | float  | CPG amplitude scale                        |
| posture_state      | string | Posture state                              |
| reflex_active      | bool   | Righting reflex active?                    |
| reflex_magnitude   | float  | Reflex magnitude                           |
| foot_contact_count | int    | Number of feet on ground                   |
| foot_FL/FR/RL/RR   | float  | Individual foot contact forces             |

**Terrain:**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| terrain_type       | string | Terrain type (flat, hilly, etc.)           |
| terrain_difficulty | float  | Terrain difficulty (0-1)                   |
| terrain_reflex_mag | float  | Terrain reflex magnitude                   |
| terrain_pitch_ema  | float  | Terrain pitch EMA                          |
| terrain_roll_ema   | float  | Terrain roll EMA                           |

**IMU / Vestibular (v0.5.0, Issues #121, #122):**

| Key                   | Type   | Description                                |
|-----------------------|--------|--------------------------------------------|
| yaw_rate              | float  | Gyroscope Z raw (rad/s, >0 = turning left) |
| yaw_rate_ema          | float  | Smoothed yaw rate (Mogli only, EMA α=0.98) |
| vestibular_correction | float  | L/R tonic drive correction (Mogli only)    |
| pitch_rate            | float  | Gyroscope Y (rad/s)                        |
| roll_rate             | float  | Gyroscope X (rad/s)                        |
| yaw                   | float  | Orientation yaw (Euler, rad)               |
| pitch                 | float  | Orientation pitch (Euler, rad)             |
| roll                  | float  | Orientation roll (Euler, rad)              |
| y                     | float  | Y position (for drift/circle detection)    |

**Obstacle Avoidance (v0.5.0, Issue #121):**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| obstacle_distance  | float  | HC-SR04 / rangefinder distance (m, -1=none)|

**v0.7.0 Pillars — Body Awareness, Spatial Map, Gait Quality, Directed Learning:**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| gait_quality       | float  | Composite gait quality score (0-1)         |
| gait_periodicity   | float  | Joint autocorrelation score (0-1)          |
| gait_jitter        | float  | Joint velocity std (lower = smoother)      |
| gait_height_ratio  | float  | Current / standing height ratio            |
| gait_step_amplitude| float  | Average joint range of motion              |
| body_dead_limbs    | int    | Number of limbs detected as dead           |
| body_degraded_limbs| int    | Number of limbs detected as degraded       |
| body_responsiveness| float  | Minimum limb responsiveness score          |
| spatial_x          | float  | Estimated X position (path integration)    |
| spatial_y          | float  | Estimated Y position (path integration)    |
| spatial_heading    | float  | Estimated heading (radians)                |
| spatial_total_dist | float  | Odometer: total distance traveled (m)      |
| spatial_max_excursion| float | Max distance from start point (m)          |
| spatial_explored   | float  | Fraction of grid cells visited (0-1)       |
| spatial_landmarks  | int    | Number of known landmarks                  |
| dl_tried           | int    | Directed Learning: hypotheses tested       |
| dl_successful      | int    | Directed Learning: successful adaptations  |
| dl_success_rate    | float  | Success rate (0-1)                         |
| dl_memory_size     | int    | Adaptation memory entries                  |
| dl_testing         | string | Currently testing hypothesis (or empty)    |
| dl_best_known      | int    | Number of best-known adaptations           |
| dl_freq_mod        | float  | Frequency modifier from DL                 |

**v0.7.0 Motor Hidden (motorcortex activity):**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| mh_spike_count     | int    | Total MH neuron spikes this interval       |
| mh_spike_rate      | float  | MH spikes per neuron (activity level)      |
| mh_n_neurons       | int    | Number of motor hidden neurons             |

**Header Metadata — population_sizes (v0.7.0):**

| Key              | Type   | Description                                |
|------------------|--------|--------------------------------------------|
| n_input          | int    | Input (mossy fiber) neuron count           |
| n_output         | int    | Output (motoneuron) count                  |
| n_granule        | int    | Granule cell count                         |
| n_golgi          | int    | Golgi cell count                           |
| n_purkinje       | int    | Purkinje cell count                        |
| n_dcn            | int    | Deep cerebellar nuclei count               |
| n_motor_hidden   | int    | Motor hidden (motorcortex) count           |
| n_total          | int    | Total neuron count                         |

**Cerebellum, state per cell (v0.8.4):**

One entry per Purkinje or DCN cell, copied from the cells, nothing recomputed.

| Key                      | Type    | Description                                   |
|--------------------------|---------|-----------------------------------------------|
| cb_pkc_soma              | [float] | Potential of the soma                         |
| cb_pkc_apical            | [float] | Apical compartment (parallel-fibre drive)     |
| cb_pkc_basal             | [float] | Basal compartment (climbing-fibre drive)      |
| cb_pkc_calcium           | [float] | Calcium                                       |
| cb_pkc_threshold         | float   | Threshold of a simple spike                   |
| cb_pkc_complex_threshold | float   | Threshold of a complex spike                  |
| cb_pkc_simple_count      | [int]   | Simple spikes since the previous record       |
| cb_pkc_complex_count     | [int]   | Complex spikes since the previous record      |
| cb_steps_since_record    | int     | Control steps these counts cover              |
| cb_cf                    | [float] | Climbing-fibre input in the last step         |
| cb_pf                    | [float] | Parallel-fibre input in the last step         |
| cb_dcn                   | [float] | Output of the deep cerebellar nuclei          |
| cb_rebound               | [float] | Rebound burst of the nuclei                   |
| cb_corrections           | [float] | Correction per joint                          |
| cb_output_mode           | string  | `legacy` or `pf` (`--cb-output`)              |

**Integrity (v0.8.4):**

| Key                 | Type   | Description                                             |
|---------------------|--------|---------------------------------------------------------|
| pop_synapses_in     | dict   | Incoming SNN synapses per population of the raster      |
| snn_weights_frozen  | int    | 1 while `--freeze-weights` holds the SNN                |
| cb_weights_frozen   | int    | 1 while it holds the cerebellum; absent without one     |
| weights_frozen      | int    | 1 only if everything that learns is held                |
| snn_weights_crc     | int    | CRC32 over the synapses and weights of the SNN          |
| cb_weights_crc      | int    | CRC32 over everything the cerebellum learns             |
| flog_raster_errors  | int    | Failed raster records, present only after a failure     |
| flog_creature_errors| int    | Failed body frames, present only after a failure        |

**Mogli Oscillator (v0.5.0, --neural-cpg only):**

Per-leg keys prefixed `mogli_` from `MogliCPG.get_stats()`:

| Key                       | Type   | Description                          |
|---------------------------|--------|--------------------------------------|
| mogli_gain                | float  | CPG gain modulation                  |
| mogli_{leg}_hip_flex_rate | float  | Flexor firing rate (per leg)         |
| mogli_{leg}_hip_ext_rate  | float  | Extensor firing rate (per leg)       |
| mogli_{leg}_hip_output    | float  | Half-center output EMA (per leg)     |
| mogli_{leg}_hip_phase     | float  | Extracted phase in radians (per leg) |
| mogli_coupling_mean       | float  | Mean abs coupling weight             |
| mogli_coupling_contra     | float  | Contralateral coupling weight        |
| mogli_coupling_ipsi       | float  | Ipsilateral coupling weight          |
| mogli_coupling_diag       | float  | Diagonal coupling weight             |
| mogli_yaw_rate_ema        | float  | Vestibular smoothed yaw rate         |
| mogli_vestibular_correction| float | Vestibular L/R drive correction      |

Where `{leg}` is one of: `FL`, `FR`, `RL`, `RR`.

**Olfactory / Sensory:**

| Key                | Type   | Description                                |
|--------------------|--------|--------------------------------------------|
| smell_strength     | float  | Olfactory signal strength                  |
| smell_direction    | float  | Olfactory signal direction                 |
| sound_intensity    | float  | Auditory signal intensity                  |
| sound_direction    | float  | Auditory signal direction                  |
| scents_found       | int    | Number of scent sources found              |
| olfactory_steering | float  | Olfactory steering contribution            |
| scent_0_x/y        | float  | First scent source position                |

**Phototaxis Navigation (v0.5.x):**

Ground-truth fields written when phototaxis scene is active. On hardware
the ground-truth fields use sentinel values (`dist_to_light=-1.0`,
`heading_to_light=-999.0`) because the world-frame light position is
not known to the robot — only the brain-map fields contain meaningful
data there.

| Key               | Type   | Description                                |
|-------------------|--------|--------------------------------------------|
| pos_x             | float  | Creature X position, world coords (canonical) |
| pos_y             | float  | Creature Y position, world coords (canonical) |
| dist_to_light     | float  | Distance to light body (m), -1 if no light or unknown |
| heading_to_light  | float  | Angle to light from creature (world rad), -999 if unknown |
| intent_yaw_rate   | float  | Current motor steering command (`creature._steering_offset`) |

**Brain Map (v0.5.x) — What the Dog Believes:**

Snapshot of the creature's internal `SpatialMap` state, written at
`log_every` interval (~1.5 KB per snapshot). Renderer uses this to
draw the second "what the dog knows" minimap, separate from the
ground-truth outer minimap. Persists across the run via
`spatial_map.state_dict()` in the checkpoint, so a re-loaded brain
starts with its accumulated landmark and visit-grid memory intact.

| Key                  | Type    | Description                                          |
|----------------------|---------|------------------------------------------------------|
| brain_pos_x          | float   | Dead-reckoned X position from path integration       |
| brain_pos_y          | float   | Dead-reckoned Y position from path integration       |
| brain_pos_error      | float   | Drift between brain belief and ground truth (m)      |
| brain_landmarks_json | string  | JSON list of known landmarks (see schema below)      |
| brain_visit_grid_b64 | string  | Base64-encoded uint8 visit grid (clamped 0–255)      |
| brain_grid_shape     | [int,int] | Shape of decoded visit grid, e.g. `[20, 20]`      |

*Landmark JSON schema (one element per landmark with confidence ≥ 0.05):*
```json
{
  "name":     "light",        // Landmark identifier
  "x":        2.34,           // World-X position (brain-frame)
  "y":        -0.12,          // World-Y position (brain-frame)
  "cat":      "goal",         // 'home' | 'goal' | 'obstacle' | 'object' | 'danger'
  "conf":     0.873,          // Confidence (0–1), decays over time without re-observation
  "val":      0.8,            // Valence (-1 to +1), emotional association
  "visits":   42,             // How often the dog has seen / been at this landmark
  "last_seen": 12340          // Step when last observed
}
```

*Decoding the visit grid in Python:*
```python
import base64, numpy as np
shape = tuple(frame['brain_grid_shape'])     # e.g. (20, 20)
raw   = base64.b64decode(frame['brain_visit_grid_b64'])
grid  = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
# grid[gy, gx] = visit count at that cell (saturated at 255)
```

### 4.3 FRAME_EVENT (type=3) — Milestone Events

| Key  | Type   | Description                     |
|------|--------|---------------------------------|
| type | string | Event type (skill_start, etc.)  |
| msg  | string | Human-readable message          |

### 4.4 FRAME_EVOLUTION (type=1) — CPG Evolution

| Key          | Type  | Description                 |
|--------------|-------|-----------------------------|
| gen          | int   | Generation number           |
| best_fitness | float | Best fitness this gen       |
| avg_fitness  | float | Average fitness             |
| best_distance| float | Best distance traveled      |
| upright      | float | Uprightness score           |
| stood        | bool  | Successfully stood up?      |

---

## 5. Behavior States

Behavior states selected during training by the drive-based BehaviorPlanner:

| Behavior         | Description                                |
|------------------|--------------------------------------------|
| motor_babbling   | Random motor exploration (early training)   |
| sniff            | Low-speed orientation / sensory sampling    |
| walk             | Relaxed forward locomotion                  |
| trot             | Faster rhythmic gait                        |
| chase            | High-speed pursuit toward target            |
| alert            | Stationary, heightened sensory attention     |
| play             | Exploratory interaction with objects         |
| investigate      | Standing close to a thing (`--centres on`)   |
| retreat          | Walking backwards (`--centres on`)           |
| rest             | Asleep (`--wire sleep`)                      |

---

## 6. Reading a FLOG file (Python)

```python
import struct, json, msgpack

with open('training_log.bin', 'rb') as f:
    magic = f.read(4)  # b'FLOG'
    version = struct.unpack('<H', f.read(2))[0]
    phase = struct.unpack('<B', f.read(1))[0]
    meta_len = struct.unpack('<I', f.read(4))[0]
    meta = json.loads(f.read(meta_len))

    frames = []
    while True:
        header = f.read(13)
        if len(header) < 13:
            break
        ts, frame_type, data_len = struct.unpack('<dBI', header)
        payload = f.read(data_len)
        data = msgpack.unpackb(payload, raw=False)
        frames.append({'timestamp': ts, 'type': frame_type, 'data': data})
```

See also: `src/viz/flog_replay.py` (FlogReplay class)

---

## 7. Dependencies

- **msgpack** — Frame payload encoding (pip install msgpack)
- Fallback: JSON encoding (if msgpack not available)
- Written by: `src/body/creature_store.py`
- Read by: `src/viz/flog_replay.py`, `flog_server.py`
