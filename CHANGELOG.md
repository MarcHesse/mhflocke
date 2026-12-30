# CHANGELOG

All notable changes to MH-FLOCKE. Dates are YYYY-MM-DD.

## Unreleased

### License notices

- `creatures/bittle/LICENSE_OPENCAT.txt` is new: the full MIT text for the parts of the OpenCat firmware
  (Copyright (c) 2021 Rongzhong Li) and the list of files that use them. Until now the text was missing, and
  `opencat_balance.py`, a port of `adjust()` from `motion.h`, was named as such only in the file itself.
- `creatures/bittle/LICENSE_BITTLE.txt` gave the wrong origin for the meshes. All 41 are the STL meshes of
  PetoiCamp/ros_opencat (MIT, Copyright (c) 2018 Toshinori Kitamura), converted to OBJ, and not the OBJ files of
  gravesreid/mujoco_mpc_bittle. Checked mesh by mesh: triangles, area, volume and size agree.
- The README names all three sources. `tests/test_licences.py` fails when a notice is missing.
- Only comments changed in the code.

## v0.8.4.4 — The analysis scripts checked against the code they describe (2026-12-28)

A fourth outside review found an analysis script that credited the prediction error with a share of
learning in steps where the network does not use it. The other scripts that judge a log were then
checked for the same kind of mistake, and the candidate of this release went through three more reviews
before it was published. Behaviour is unchanged: the 10k run is identical in its results
and in the checksums of the weights.

### Analysis scripts, repaired

- **`analyze_reward_gradient.py`** applied the weights of the prediction-error branch to every step,
  also where `abs(PE)` is at or below the threshold and the reward alone counts. It now follows
  `apply_rstdp` step by step. The published shares stand: 37.5 % reward and 62.5 % prediction error
  in 1,428 logged learning calls, because the branch is taken in 98.7 % of all calls.
- The same script concluded from a constant reward that R-STDP cannot shape anything. The modulator is
  what enters the weight change, and it varies through the prediction error too. The script now judges
  the modulator, reports whether the weights changed, and says that the eligibility traces are not in
  the log. A learning call that shows up in several log lines counts once. With fewer than 30 frames
  there is no reading. The counters of the branch count from the start of the run, and a reward of 0
  throughout counts as constant.
- **`analyze_who_steers.py`** compared the correction with the gait before damping, although the damped
  gait is what is applied. The share came out too small: 1.7 % instead of 3.7 % in the 10k run. A missing field
  was filled in with 0, which could produce a share out of nothing; such logs are now reported as not
  measurable. Without any asymmetry the share is not defined, and no longer 0.
- **`analyze_substrate_health.py`** could say that the homeostasis regulates or "did apply
  adjustments" in runs where it applied none. On the Bittle it never applies any. Missing fields are
  shown as a dash.
- **`analyze_locomotion.py`** gave a straightness that depended on the log interval: 1.000 or 0.813
  for the same run. It now reads the position once per gait cycle from the body frames.
- **`diagnose_homeostasis.py`** and **`analyze_cerebellum_benefit.py`** state what they measured. Verdicts
  that the numbers do not carry are gone.
- **`check_flog.py`** calls `actor_competence` what it is, time upright, and `cpg_weight` the stroke
  of the gait.

### Log and dashboards

- `weights_frozen` reported the SNN alone. New fields `snn_weights_frozen` and `cb_weights_frozen`;
  `weights_frozen` is 1 only if both are held. New field `snn_pe_threshold`.
- The learning signal is written in every record. Before, it was missing in 71 of 1,428 records of a
  dense log, those right after the window of the firing rates was reset. Such records held rates of 0
  that nobody had measured; now the rates are absent there.
- `flog_dashboard.html` and `bridge_live.html` show a missing number as a dash and leave a gap in the
  curve, instead of 0. `flog_server.py` sends no 0 for a missing number.

### README, Paper 1 table: the note in v0.8.4.3 was wrong

It said that B adds the drives and the behaviour planner. The script that started the runs had both
switched off in B. It also shows that A was not the gait alone: the raw output of the SNN went to the
joints. The gait alone was never measured. The README says so now.

### Known and not changed

`flocke_editor.py`, the CSV export of `flog_replay.py` and the replay messages of `dashboard_views.py`
still write 0 for a missing number. They belong to an older video path that the Bittle renderers do
not use.

`tests/test_real_values.py` covers the analysis scripts with logs whose right answer is known.

Package version stamps: all eight markers now carry `0.8.4.4`.

## v0.8.4.3 — Every display and claim checked against its source (2026-12-28)

After two outside reviews had found wrong displays, every number in the renderers and every claim in
the README was checked against the code and a real log. Behaviour is unchanged: the 10k run is
identical in its results and in the checksums of the weights.

### Wrong texts, removed

- The reel renderer had "THIS ROBOT TAUGHT ITSELF TO WALK" and "A robot dog that taught itself to
  walk" built in, whatever the run showed. The gait is innate. It now says so. "No external reward"
  appears only if the log says that the run had none. Reels rendered before carry the old text.
- The start banner of `train_baby.py` said that a puppy learns to walk.
- README, Paper 1 table: the 11 % between A and B were credited to SNN and cerebellum. B also adds
  drives and the behaviour planner, and in the code of that tag the output trained by R-STDP does not
  reach the joints. A note says so now.
- README: the claim that every overlay value was real since v0.8.1 was not true.

### Wrong or invented numbers, repaired

- **Learning signal in the log.** With the default `--log-every 1000` every record fell on a step of
  the periodic dream and held the signal of the dream instead of that of the waking network. The
  same run looked like "reward 100 %, modulator always positive"; in truth the prediction error
  makes up about 62 %, and the modulator is negative in 83 % of steps. `analyze_reward_gradient.py`
  drew the wrong conclusion from it. Conclusions from older logs about `snn_pe_in`,
  `snn_reward_in`, `snn_combined` and `snn_modulator` have to be checked again.
- **Version.** Every log since v0.8.1 carried `v0.8.1` in its header. It is the package version now.
- **"Learning" in the overlay** showed the prediction error of the body's forward model. The label is
  "Body PE" now.
- **Best upright streak** on the end card was always 0, because the log did not hold it.
- **Missing numbers** are written as a dash, not as 0.0000. Placeholder names and versions
  ("Freenove", "Go2", "v0.4.3", 50000 steps) are gone.

### Fixed: `--same-start` together with `--synaptic-scaling`

Found by a third outside review of v0.8.4.2. A frozen run applied the scaling twice, a learning run
once, so the start weights differed (by at most 2.4e-07, in 244 of 8,251 synapses). They are identical
now, and the test covers every combination of `--freeze-weights` with the scaling switches.

New tests in `tests/test_real_values.py`: the log reports the waking network, missing numbers show as
a dash, and no display contains one of the removed claims.

Package version stamps: all eight markers now carry `0.8.4.3`.

## v0.8.4.2 — Two displays that claimed too much, and finer control runs (2026-12-28)

A second outside review showed that `actor_competence` reaches 100 % with frozen weights. Following
it up brought to light a worse mistake in the displays. Behaviour is unchanged: the 10k run is
identical in its results and in the checksums of the weights.

- **"CPG 40 % / SNN 60 %" was wrong.** The video overlay and the reel renderer showed
  `1 - cpg_weight` as the share of the network, the reel with the caption "the brain takes over".
  Nothing takes over. The gate lowers the stroke of the innate gait, and by default the R-STDP output
  does not even reach the simulated joints. Videos rendered with earlier versions carry the wrong
  bar. The displays now show the stroke of the innate gait and no share of the network.
- **Actor competence is time upright.** The gate never asks whether the network learned or helped.
  A frozen network reaches 1.0 in the same 2,000 steps. The name stays in code and logs, the
  displays say "Stability". The version on the title card now follows the package. The README listed the handoff to the actor among the learned parts;
  that was wrong and is corrected.
- **What the gate does** (10,000 steps, one seed, Linux): 0.53 m with the gate, 1.14 m without it
  (`--no-competence-gate`), 0.54 m with the gate and frozen weights. In the default configuration
  learning does not make the simulated Bittle walk farther.

New switches for control runs, off by default: `--freeze-weights snn` and `--freeze-weights
cerebellum` hold one part while the other learns. `--same-start` applies the weight bounds of the
first learning step before the run. Without it a learning run starts with about one synapse in eight
above the bound (they are cut after two control steps), so its first checksum differs from that of a frozen
run. World model, memory, neuromodulators and the gate keep adapting in frozen runs: they are a
control for the weights, not an animal that cannot learn.

Tests: three new ones in `tests/test_freeze_weights.py`.

Package version stamps: all eight markers now carry `0.8.4.2`.

## v0.8.4.1 — A placeholder removed, the integration level named as what it is (2026-12-28)

An outside review of the code found a value that was not measured, and a label that promised too
much. Behaviour is unchanged: a 10k run is identical in every log field and in the checksums of the
weights, and the reference values of v0.8.4 stay valid.

- **Dream error.** `DreamEngine.dream()` always reported a prediction error of 0.0, a placeholder.
  Nothing read the value, so learning, logs and displays were not affected. It is now measured on
  the replayed steps, against the state that followed each of them. A dream without such steps
  reports nothing. The new FLOG field `dream_error` carries it. In a 10k run it lies between 0.19
  and 0.23. This defect was known and should have been listed in v0.8.4.
- **Integration level.** The number called consciousness level (`c_level`, 0 to 12) is a checklist of
  modules and no evidence of consciousness. Six modules count as present because they are always
  part of the build. Measured are the accuracy of the world model, the confidence of the body
  schema, and the number of behaviours and skills. The displays now say "Integration", the code
  describes each step. The field name stays, so old logs remain readable.
- **PCI.** The line at 0.31 in the displays comes from human EEG. It says nothing about this network
  and serves as orientation only.

Known and not changed here, because it would alter every run: without `--whole` the old dream still
runs every 500 steps. It feeds the network raw sensor values, which is not the code used awake, and
part of its steps start from random input. With `--whole`, sleep replaces it and replays what the
network really received.

New test: `tests/test_real_values.py`.

Package version stamps: all eight markers now carry `0.8.4.1`.

## v0.8.4 — Loose ends connected, targets of its own, and a new reference (2026-12-28)

Many modules of this project computed something that no other part read, or read the wrong thing.
This release connects them, and adds the parts that let the simulated Bittle choose for itself
where to go. All of it is opt-in: `--whole` switches everything on. Without a switch only bug fixes
change anything, and one of them gives new reference values.

### New reference values (bug fix, not a switch)

The profiling block in `CognitiveBrain.process` called 13 modules a second time every 5000 steps,
among them the R-STDP step, the Hebbian step and the training of the world model, three of them
with invented inputs. Measuring the run changed the learning. It now times the sections that run
anyway. Up to step 4999 old and new runs are identical.

| 10k run, Windows | distance | PCI | PF->PkC | correction |
|---|---|---|---|---|
| canonical, v0.8.3 | 0.535 m | 0.0339 | 0.4394 | 0.0225 |
| canonical, v0.8.4 | 0.527 m | 0.1186 | 0.4321 | 0.0141 |
| `--snn-substeps 6 --snn-io hardware --no-competence-gate`, v0.8.3 | 1.158 m | 0.4066 | 0.0658 | 0.0291 |
| same, v0.8.4 | 1.140 m | 0.3049 | 0.0655 | 0.0245 |

The values are exact per platform. Linux gives slightly different ones.

### Errors are visible now

- Fall detection, empowerment and fitness components pass an error on instead of returning a
  plausible value. Unknown fitness components are refused.
- A saved cerebellum is loaded completely or not at all, and a mismatch is reported.
- If the drive loop fails to start, the run ends. `--no-drives` runs without it on purpose.
- Failed FLOG records are reported and counted (`flog_raster_errors`, `flog_creature_errors`).

### Defects also present in v0.8.3, repaired by `--wire`

Default behaviour is unchanged, so runs without `--wire` still have them.

- The sense of the body read the wrong input channels.
- The world model took its prediction from the membrane potential of its output cells. With
  `prediction` a readout learns it from the spikes of the hidden cells instead.
- On the Bittle each command was compared with the angle of another joint, because actuators and
  joints are numbered differently. With the right order the limb monitor finds a paralysed leg
  in simulation, given servos that report their position.
- The Purkinje and nucleus cells inside the SNN received no current and no synapses (`nuclei`).
- The terrain reflex used the wrong sign of the slope and did not reach the Bittle's joints
  (`slopes`).
- Signals such as boredom, serotonin, learning progress and attention were computed and then
  read by nobody.

Fixed for everybody: ball, hills and light now appear in scenes whose file has no `worldbody` of
its own, such as the Bittle's. Before, only the message appeared.

### The whole animal: `--whole`

One switch for the Bittle that turns on everything below, with the settings that were measured.
See the README for the command.

- **`--wire all`** connects the outputs listed above. Single entries can be named.
- **`--centres on`** gives curiosity, play and learned fear a common map of directions. One target
  is chosen, and one action: walk, turn on the spot, back off, or stay and look.
- **`--centres-memory [FILE]`** remembers what was where, expects it, is surprised when it is gone
  or new, plans a way there, and learns what it likes. With FILE it survives the run.
- **Needs and sleep** (`--wire needs,sleep`): needs build up over time, a tired animal lies down,
  the network replays the day, and it wakes up knowing the place.
- **`--honest-body`** lets the brain know only what the real Bittle can feel. Its servos report
  nothing and it has no foot sensors, so it knows its own commands and its inertial sensor.
  Without joint angles there is no limb monitor and no forward model of the joints.
  `--joint-feedback` is for robots whose servos report their position.
- **`--yard`** builds a play yard with boxes, scent spots, objects and a ball; `--yard-renew`
  exchanges an object from time to time.

### The cerebellar course zone

`--cb-course` steers against a steady drift. The first learning rule did not pass its test. With
`--cb-course-rule balanced` (potentiation and depression cancel at the resting rate of the
climbing fibre) and `--steering-mode stride` (steering by unequal strides), the simulated Bittle
unlearned the drift of a weakened side. The conditions were fixed before the runs:

| Test | Result |
|---|---|
| turns less than without the zone | 10 of 10 seeds (median 0.08 against 1.91 deg/s) |
| turns less than with frozen weights | 9 of 10 seeds |
| still works with the weights frozen after learning | 16 of 20 seeds |
| after-effect to the other side once the servos are healthy | 18 of 20 seeds |

A plain integral controller (`--course-integral`) does equally well in the last two tests. The
result shows that the learning rule works in the body, not that it is needed for this task.

### Not shown

- That `--whole` makes the animal cope better than the default. So far there are single arena runs
  and short checks. The dogs find things, avoid boxes, notice when a thing is gone and sleep, but
  they turn on the spot for more than a third of their waking time and slide a little in sleep.
- That choosing is learned. The rules of the centres are built in; learned are fear, the map, the
  expectations and the likings.
- That the network carries the gait. SNN and cerebellum together contribute about 8 % of the joint
  command in this configuration, the rest is the innate gait.
- That avoidance is learned. The pre-test of `--obstacle-course` with `--avoid learn` showed no
  saving of emergency reflexes; the main test was not run. The switches are experimental.
- That the terrain reflex helps on hills. No benefit was found.
- Anything on the real robot. `--steering-mode stride` and `--whole` ran in simulation only.
  Smell, camera and recognising another dog are simulated senses.
- PF->PkC is not a measure of learning under the default rule: the weights grow without an error
  signal, because potentiation outweighs depression.

### Further switches (all off by default)

`--heading-reward`, `--heading-reward-start`, `--heading-reward-sham`, `--cb-course-gain`,
`--cb-course-tau`, `--cb-course-lr`, `--cb-course-efference`, `--freeze-weights`,
`--freeze-weights-at`, `--servo-gain-until`, `--range-input`, `--avoid-lr`, `--avoid-gain`,
`--avoid-olive`, `--centres-without`, `--wake-minutes`, `--sleep-minutes`, `--plasticity-genome`.
`--freeze-weights` holds every connection and proves it with a checksum: a control group for any
claim that something was learned. The heading reward did not pass its test either. Every switch of
`train_baby.py` now has a help text.

### Tests and tools

New folder `tests/` with 12 files. Each runs alone, for example `python tests/test_whole.py`, or
with pytest. New scripts: `check_joint_limits.py`, `analyze_course_zone.py`,
`evaluate_course_decision.py`, `evaluate_heading_decision.py`. The FLOG gains the state of every
Purkinje and nucleus cell; `docs/FLOG_FORMAT.md` lists all new fields.

Comments and docstrings of every file changed in this release are in English now. Some older,
unchanged files still have German ones, and the prompt and keywords of
`src/bridge/instruction_parser.py` stay German because they are part of its function.

Package version stamps: all eight markers now carry `0.8.4`.

## v0.8.3 — Shared SNN I/O, diagnostics, and known defects in the learning path (2026-11-28)

No default changes: every new switch is off unless set, and the canonical 10k run reproduces the
v0.8.2.4 reference exactly (0.535 m / PCI 0.0339 / PF->PkC 0.4394 / correction 0.0225). What this
release adds is a set of measurements that show where the learning path does not do what it is
described to do, and opt-in switches that repair each point. The repairs are not defaults yet:
they change every run and the hardware bridge, and need a new reference and a hardware test first.

**Note on v0.8.2.4:** the published v0.8.2.4 tree did not reproduce its own reference. Several
modules (among them `mujoco_creature.py`, `opencat_controller.py`, `opencat_data.py`,
`spatial_map.py` and `creatures/bittle/profile.json`) had not been carried over from the
development tree, and the canonical 10k run gave 0.537 m / PCI 0.1186 instead of
0.535 m / 0.0339. v0.8.3 is synced in full; the canonical run reproduces the reference in both
trees.

### Known defects found (not fixed by default)

1. **The simulator discarded the decoded SNN output** (since v0.4.1). In the motor path,
   `CerebellarLearning.compute_corrections()` receives the decoded R-STDP output but never uses
   it, so in simulation only the cerebellar correction reached the joints. The Bittle hardware
   bridge adds the decoded output directly and is not affected. `--snn-io hardware` runs the
   simulator with the bridge's encoding, decoding and motor path (new shared module
   `src/brain/snn_io.py`); `--snn-motor-path add` connects the output without the rest.
2. **The STDP timing sign in the eligibility trace is inverted.** `d_elig = s[pre]*trace[post] -
   s[post]*trace[pre]` potentiates post-before-pre and depresses pre-before-post, the reverse of
   causal STDP. Measured with `scripts/probe_rstdp.py` (network only, known reward for one joint's
   push neuron): the rewarded neuron's inputs fell by 30-44 %, the unrewarded one's by 5-7 %; with
   the sign reversed the picture mirrors (rewarded -2 to -4 %, unrewarded -26 to -47 %). R-STDP so
   far learned against its own learning signal. `--rstdp-causal` uses the causal sign
   (`SNNConfig.stdp_causal`).
3. **The R-STDP pathway barely reaches the output.** The Bittle network has one push and one pull
   output neuron per joint; under normal input they fire about once in 30 control steps, mostly
   from noise, and `motor_hidden` fires in ~0.2 % of substeps. The R-STDP weight bound of 1.0
   clips `motor_hidden -> output` weights created at 0.8-1.5. And the push-pull decoder counts
   one spike per substep as full scale, which Izhikevich neurons do not reach (about one in five
   under very strong drive), so the bridge's 0.3 rad maximum was in practice 0.06 rad.
   Switches: `--mh-tonic`, `--rstdp-w-max` with `--rstdp-w-max-mh-out`, `--snn-io-full-scale`.
   With these and `--rstdp-causal`, the isolated test shows R-STDP moving the rewarded joint and
   only that joint, with a sham reward moving nothing.
4. **The cerebellum passes its own error signal to the joints.** Purkinje calcium from each
   climbing-fibre pulse enters the output to the deep nuclei, and the rebound follows a few steps
   later: the joints receive a kick and a counter-kick at 20 Hz (balance pulse and forward-model
   pulse), larger than anything learned. The legacy climbing-fibre joint mapping also swaps roll
   and pitch on the Bittle. Switches: `--cb-output pf` (output from the learned parallel-fibre
   drive only), `--cb-leg-map bittle`, `--cb-output-gain`, `--cb-highpass-steps`,
   `--cb-attitude-only`. On the Bittle, no tested cerebellum variant made the torso calmer than no
   cerebellum (3 seeds); running the bridge without `--cerebellum` is recommended for now.
5. **The default simulator input code carries no gait phase.** With one rate-coded neuron per
   channel the mossy fibres hold almost no information about the gait (R^2 0.01, measured with
   `scripts/probe_granule_phase.py`). The bridge code reaches the granule cells (0.58); a new
   ON/OFF code, rest = silence and each sign on its own neuron, reaches 0.75-0.80:
   `--snn-io hardware --snn-io-encoding onoff`.

Not shown: that the system learns something useful from its intrinsic signal. With all repairs
on, the R-STDP output changes the simulated gait, but in a drift test (one side weakened with
`--servo-gain`, 3 seeds) it did not learn to walk straighter from vestibular discomfort.

### New switches (all off by default)

`--snn-io {sim,hardware}`, `--snn-io-encoding {raw,unsigned,onoff}`, `--snn-io-gain`,
`--snn-io-ramp-s`, `--snn-io-full-scale`, `--snn-motor-path {off,add}`, `--snn-motor-weight`,
`--snn-decoder {step,ema}`, `--input-encoding {gauss,linear}`, `--synaptic-scaling`,
`--symmetric-output-init`, `--rstdp-causal`, `--rstdp-w-max`, `--rstdp-w-max-mh-out`,
`--mh-tonic`, `--cb-leg-map`, `--cb-cf-sign`, `--cb-output`, `--cb-output-gain`,
`--cb-highpass-steps`, `--cb-attitude-only`, `--vestibular-yaw-threshold`,
`--vestibular-yaw-gain`, `--vestibular-yaw-tau`. Model perturbations for tests:
`--servo-offset IDX:DEG` (servo calibration error) and `--servo-gain IDX:FACTOR` (weak servo),
both applied to the loaded model only.

### Run records

Every run writes `run_config.json` into its directory: command line, all parameters, and any
model perturbation with the values the model holds afterwards. Dense FLOG frames gain
`cb_corr`, `rstdp_corr` (per-joint corrections) and `cpg_sc` (CPG phase); rich frames gain
`asym_rstdp`.

### New analysis tools

`probe_rstdp.py` (R-STDP with a known reward), `probe_granule_phase.py`, `probe_output_drive.py`,
`probe_joint_to_attitude.py`, `analyze_correction_timing.py`, `analyze_cerebellum_benefit.py`,
`analyze_course_drift.py`, `analyze_output_symmetry.py`, `count_population_synapses.py`,
`evaluate_cb_decision.py`, `evaluate_drift_decision.py`; `analyze_who_steers.py` now labels the
cerebellar share correctly.

Package version stamps: all eight markers now carry `0.8.3`.

## v0.8.2.4 — Bittle knee conversion corrected (2026-10-10)

One change to how OpenCat angles become MuJoCo joint targets, and it alters every gait and pose
the Bittle runs: results recorded before it are not comparable with later ones.

The knee rest angle goes from -55 deg (OpenCat's boot value in `currentAng[]`) to -80 deg, in
`src/body/opencat_controller.py` (`REST_LOWER`), `src/body/bittle.py` (`rest_knee_deg`) and
`src/brain/opencat_gait.py`. The stand pose follows: knees 85 -> 110 deg in `STAND_CTRL` and in
the `stand` keyframe of `creatures/bittle/bittle.xml`.

Why: with -55 the simulated Bittle stood 11 mm lower than a real Bittle X in `kbalance`
(shoulder axis 79 vs 90 mm, knee 39 vs 50 mm above the floor). The shoulder-to-knee height
matched, so the whole difference was below the knee, and a constant +25 deg on every knee command
reproduced both heights. Measured upstream with the corrected model: shoulder 90.3 mm, knee
50.4 mm, shank 20.7 deg from vertical; the open-loop trot `trF` travels 1162 mm instead of
729 mm over 10 cycles, with 0.2 deg yaw drift instead of 39.4 deg. Details:
`docs/CONTACT_DIAGNOSTIC.md` in bittle-mujoco.

The conversion back to OpenCat angles uses the same constant, so the angles a real robot receives
are unchanged; `kbalance` is still 30 deg on every joint.

Regression (canonical 10k run, `scene flat`, 10,000 steps): 0 falls, upright throughout.

| metric | before | after |
|---|---|---|
| max distance | 0.292 m | 0.535 m |
| PCI | 0.0678 | 0.0339 |
| PF->PkC weight | 0.3378 | 0.4394 |
| cerebellar correction | 0.0049 | 0.0225 |

The new values are the reference for later changes.

Known limit, not changed: the knee upper limit of 2.6 rad (149 deg) was sized under the old
conversion. With -80 the rear knees of the `lifted` pose ask for 155 deg and are clipped; gaits
stay well inside the limit.

Package version stamps: all eight markers now carry `0.8.2.4`.

In sync with the standalone model repository at `github.com/MarcHesse/bittle-mujoco`.

## v0.8.2.3 — Bittle contact solver: impratio (2026-09-19)

One change to `creatures/bittle/bittle.xml`, and it alters the physics: contact results recorded
before it are not comparable with later ones.

`<option>` gains `impratio="100"`. MuJoCo treats contacts as soft constraints; with elliptic
friction cones the normal and friction forces are solved together, so a loaded foot can creep
regardless of the friction coefficient. The MuJoCo documentation recommends the Newton solver
with elliptic cones and a large `impratio`; the quadrupeds in MuJoCo Menagerie use 100. The
model already had the Newton solver (default) and elliptic cones, only `impratio` was at its
default of 1.

Measured upstream with `diagnose_contact.py` (bittle-mujoco) on the open-loop trot `trF`,
10 cycles: total slip about 13 % lower. The same investigation found larger sim-to-real
differences that are **not** part of this change: the stand pose sits 11 mm lower than the
real robot (consistent with a ~25° knee offset in the OpenCat angle conversion, not yet
confirmed on hardware), and the joint model (damping 1.5, armature 0.01, no force limit) does
not behave like a micro servo. Details: `docs/CONTACT_DIAGNOSTIC.md` in bittle-mujoco.

Regression (canonical 10k run, `scene flat`, 10,000 steps): 0 falls, upright throughout.

| metric | before | after |
|---|---|---|
| max distance | 0.282 m | 0.292 m |
| PCI | 0.0847 | 0.0678 |
| PF->PkC weight | 0.3343 | 0.3378 |
| cerebellar correction | 0.0099 | 0.0049 |

The new values are the reference for later changes. Standing and settling are unchanged
(dz -13.0 mm, no self-contact over 2000 free steps).

Package version stamps: `src/__init__.py` and the seven subpackage markers now all carry
`0.8.2.3`. Until now the root stood at `0.8.2` and the subpackages still at `0.8.0-dev`.
No code changes.

In sync with the standalone model repository at `github.com/MarcHesse/bittle-mujoco`.

## v0.8.2.2 — The Bittle's head is solid (2026-09-03)

One change to `creatures/bittle/bittle.xml`, and it alters the physics: anything that measures
how close the robot gets to an obstacle reads differently after this release, and results
recorded before it are not comparable with later ones.

`jaw_1` and `head__1` carried `class="visual"` geometry only. The snout therefore passed
straight through walls while the body was stopped by whatever came next behind it — and in the
stand pose that was a front shank, not the chest. Both bodies now carry a matching
`class="collision"` geom on the same mesh and position.

Measured by sweeping the body towards a wall face at 0.250 m in 1 mm steps and asking MuJoCo
who touches first: `head__1` at a torso origin of 0.148 m, `jaw_1` at 0.153, the front shanks at
0.182, the torso at 0.187. The head reaches 34 mm further forward than any other part, and until
now none of that reach existed physically. A head-on approach stops that much earlier.

The reach depends on the neck. `neck_joint` is unactuated but not fixed: it swings within its
±0.5 rad limits, and its axis is tilted, so turning the head also moves the snout fore and aft.
Swept against the same wall the head reaches 102.0 mm ahead of the torso origin at −0.48 rad,
96.0 mm at 0 and 84.0 mm at +0.5 — an 18 mm spread. The figures above are quoted at −0.48 rad,
which is what the `stand` keyframe sets and also close to the maximum.

`c_neck__1` and `servo_neck__1` deliberately stay visual-only. They sit within the torso
silhouette and are not the contact point, and collision geometry there risks standing contacts
against `cover_1` and `front__1`, which are grandparent pairs and therefore not removed by
`filterparent`.

Verified before release: no self-contact in the stand pose or over 2000 free steps; settling
unchanged at −13.0 mm; a 10,000-step regression on `scene flat` identical in every reported
metric with and without the geoms; open-loop trot and the pose sequence clean in the viewer;
recovery from supine still rights the body, with the head touching the floor three times during
the roll without blocking it.

In sync with the standalone model repository at `github.com/MarcHesse/bittle-mujoco`.

## v0.8.2.1 — Bittle joint limits widened to the hardware's range (2026-08-22)

Shoulder limits go from ±1.5708/1.6 rad to ±2.6, knees from 1.5708 to 2.6 at the upper end, and
the actuator `ctrlrange` from ±1.57 to ±2.6. This is required for OpenCat's own recovery skill
(`rc`), which the firmware runs on `IMU_EXCEPTION_FLIPPED`: its roll phase swings the legs flat
out to one side, well past ±90°, to lever the chassis over. With the narrower limits the model
could not reproduce it and the robot stayed on its back.

Gaits are unaffected — the gait tables never approach either limit. The limits are not a
measurement of where the physical linkage collides; they are what the firmware asks for.

In use in development since 2026-08-22 and only now reaching this repository. In sync with
`github.com/MarcHesse/bittle-mujoco`.

## v0.8.2 — Substrate telemetry and learning-signal controls (2026-08-02)

The R-STDP learning signal was a single opaque number: when a run learned badly there was no
way to tell a bad gait from a substrate that had gone silent, saturated or drifted. This
release makes the substrate observable and the signal itself configurable. Every new flag
defaults to what the previous version did, and a regression run is bit-identical.

What the telemetry showed on the default settings, measured on a 20,000-step run: the
prediction-error branch of `apply_rstdp` is taken in 98.7 % of steps, so the reward term
contributes only `1 - pe_blend` = 10 % of the learning signal, and the threshold that is
supposed to select between the two branches separates nothing (mean |PE| is 0.204 against a
threshold of 0.05). Without the baseline the modulator is positive in 6.9 % of steps — a signal
with the same sign almost everywhere cannot distinguish a synapse that contributed from one that
did not. The new flags exist to change that; the defaults do not.

### Learning-signal controls (`scripts/train_baby.py` → 0.8.3)
- `--reward-baseline` / `--reward-baseline-alpha` — modulate with `R - E[R]` instead of the raw
  reward (Schultz 1997).
- `--pe-blend` — weight of the prediction error in the learning signal,
  `combined = (1-w)·R + w·(-PE)`. Default 0.9, which is the previous behaviour.
- `--eligibility-decay` — separate time constant for the eligibility trace. Default `None`
  keeps it tied to the STDP trace (0.95).
- `--eligibility-consume` — consumption factor after each `apply_rstdp`. Default 0.3.

### Substrate telemetry in the training log
Firing rates, threshold quantiles, silent and saturated fractions, homeostasis counts, error
and adaptation magnitudes, the reward baseline, and the split of the learning signal into its
reward and prediction-error parts are now written per logged step. The `snn_*` group in
`docs/FLOG_FORMAT.md` (doc version 1.4) lists them. No format change — these are optional keys,
older readers ignore them and older logs show a missing field as `—`.

### SNN controller (`src/brain/snn_controller.py` → 0.5.3)
- `get_health()` — controller self-report.
- Reward baseline and configurable PE/R mixing.
- Eligibility trace separated from the STDP trace, with its own decay and consumption.

### New analysis entry points
- `scripts/diagnose_homeostasis.py` — threshold distribution and weight growth from a saved
  `snn_state.pt`, without running training. Reports how much of the threshold range sits at the
  upper clamp, i.e. whether the homeostatic controller has run out of room.
- `scripts/analyze_substrate_health.py` — firing rates and threshold quantiles over time.
- `scripts/analyze_reward_gradient.py` — spread and structure of the learning signal.
- `scripts/analyze_locomotion.py` — path length vs. straight-line distance, speed over time.
- `scripts/smoke_test_release.py` — runs every entry point in the release once, in order: two
  short training runs (one with the new flags), the log check, the four analyses, the renderers
  and sonification, the dashboard server, and the hardware bridge's imports. It verifies that
  the new flags demonstrably change the modulator rather than just being accepted, and scans
  every output for leftover German text and private paths. A PASS means the release runs, not
  that a run learned anything.

### Fixed
- `--resume` crashed on a forward reference while restoring the spatial map (#231).

### What the new instrumentation shows

These are open findings, not fixes. They are listed because the tools exist to make them
visible, and because a run that looks healthy from the outside can be none of these things:

- **The threshold homeostasis is asymmetric.** `rate_error = actual - target` with a target of
  0.05 reaches +0.95 upward but only −0.05 downward, since a firing rate cannot go negative — a
  19:1 ratio. The controller corrects overactivity quickly and underactivity barely, so its
  fixed point sits below the target.
- **On the Bittle it does not correct at all.** `_homeostatic_update` zeroes its adjustment for
  Izhikevich neurons, and every Bittle population is Izhikevich — so the rate homeostasis is
  inert by construction. Measured over a 20,000-step run: the controller ran 1001 update cycles,
  reported a rate error of −0.039 throughout, and applied exactly 0.000000 every time. The
  firing rate sat at 0.005 against a target of 0.05, with 28–35 % of neurons silent. The
  thresholds still rose from 0.50 to 1.58 over the run, but that is `cerebellar_learning.py`
  writing granule-cell thresholds directly, not the homeostasis. `analyze_substrate_health.py`
  now reports this case explicitly instead of comparing the movement against a rule that was
  never applied.
- **The learning signal has a gradient; the modulator does not.** A first reading was that the
  intrinsic reward is close to constant on flat ground and therefore shapes nothing. Measured on
  a 20,000-step run, that is wrong: R has a coefficient of variation of 0.64 and a lag-one
  autocorrelation of 0.9965 — plenty of spread, and structure rather than noise. The problem is
  one stage later. What actually multiplies into the weight update is positive in only 6.9 % of
  steps, so in 93 % of steps it carries the same sign and cannot distinguish a synapse that
  contributed from one that did not. `--reward-baseline` addresses exactly this and is off by
  default.
- **Speed is not rewarded.** `corr(v, R) = +0.065` over the same run — walking faster does not
  make the reward better, which is consistent with a speed that stays flat.
- **The prediction-error branch is not a branch.** Independently reproduced on that run: the PE
  path is taken in 98.7 % of `apply_rstdp` calls, mean |PE| is 0.204 against a threshold of
  0.05, and the contributions split 29.6 % reward to 70.4 % prediction error. The threshold
  separates nothing and the reward-only path is effectively dead code.
- **Consistent with that, speed does not improve over a long run.** Measured on a 20,000-step
  flat run: 0.068 m/s in the first tenth, then 0.050–0.054 m/s for the remaining nine, with no
  upward trend. Nothing in the reward rewards being faster, and the robot does not get faster.
- **Two suspicions did not survive the measurement.** The concern that unchecked weight growth
  drives the thresholds into their upper clamp, leaving the short eligibility trace as the only
  brake, is not supported: on a 20,000-step network no threshold sits at either clamp and 90.9 %
  of weights lie between the bounds rather than pinned at them. Nor is the network saturated —
  the opposite: 0 % of neurons fire above 0.9, 28.6 % do not fire at all, the median rate is
  0.005 against a target of 0.05, and only 15 of 535 neurons sit in the target band.
- **Purkinje cells do not fire.** Over a 20,000-step run not one of the 16 Purkinje neurons
  spiked; over a 500-step run neither Purkinje nor DCN did. Every other population fires
  (input 19/19, Golgi 49/49, motor hidden 141/141, output 16/16, granule 172/278). Purkinje
  cells are the sole output of the cerebellar cortex, so this concerns the stage where
  Marr-Albus-Ito learning is supposed to take effect — while in the same run the parallel-fibre
  to Purkinje weight grew from 0.10 to 0.44. Whether the cerebellar correction is therefore
  inert depends on whether `cerebellar_learning` works on spikes or on membrane potential, which
  is not yet established. `check_flog.py` now reports this; the previous version passed it
  silently.
- **Distance figures need reading carefully.** "Max distance" does not distinguish walking in a
  circle from walking in a straight line. `analyze_locomotion.py` reports path length against
  straight-line displacement so the two cases can be told apart. On the same 20,000-step run:
  2.161 m of path for 1.039 m of displacement, a straightness of 0.48 — about half the distance
  walked goes sideways, and the lateral offset drifts steadily in one direction rather than
  oscillating.

### Also in this release

Modules that grew alongside the work since v0.8.1 and are shipped here without being broken out
individually: `mujoco_creature.py`, `mujoco_world.py`, `opencat_controller.py`, `terrain.py`,
`curiosity.py`, `spatial_map.py`, `drives.py`, `cognitive_brain.py`, `config.py`. The bulk of
`train_baby.py`'s diff is likewise wider than the flags described above. These were not tracked
change by change, so this entry names them rather than claiming a completeness it does not have.

- `scripts/render_bittle.py` → 0.1.1: the wall is drawn at the distance the run actually used,
  read from the log's meta, instead of a hardcoded 0.8 m — otherwise the robot appears to avoid
  empty space. The temporary scene XML is now written next to the original so the relative
  `<include>` and `meshdir` still resolve.

### Build
- `scripts/check_flog.py` → 0.2.0: per-population spike coverage is now counted over the whole
  run instead of the first frame. A first-frame count says nothing at a target rate of 0.05,
  where most neurons are silent in any given step — it read as if a population never fired. A
  population that stays silent for an entire run is now a WARN.
- The manifest generator now carries the version as a constant, lists `check_flog.py` as an
  entry point, and pins the two static HTML assets (`flog_dashboard.html`, `bridge_live.html`).
  All three had to be patched in by hand before, and the HTML files dropped out on every
  rebuild — the reason for the two hotfixes after v0.8.0.

---

## v0.8.1 — Real data in the video dashboard overlay (2026-06-20)

A few readouts in the rendered dashboard overlay were still placeholders, shown for
demonstration. As of v0.8.1 they are all wired through to the real values from the training
log — no placeholder values remain in the overlay. A reading that genuinely isn't available in a
run is shown as `—` rather than a stand-in.

- **New:** `scripts/check_flog.py` — a post-run check that a training log is well-formed and
  carries real values.
- Training-log format bumped, backward compatible (older logs still read fine).
- `src/viz/go2_dashboard.py` → `src/viz/bittle_dashboard.py`; package version → `0.8.1`.

---

## v0.8.0 — Bittle-only Public Release (2026-06-18)

The public `main` branch is now scoped to the Petoi Bittle X. The earlier Go2 and Freenove
platforms are preserved as tags, not deleted, and dropped from `main`.

### Platform freeze (preserve ≠ delete)
- **Go2 + Freenove kept as paper checkpoints**: `v0.4.1-paper1` (Go2 ablation), `v0.4.3-paper2`
  (Freenove sim-to-real). Reproduce either with `git checkout <tag>`.
- **Snapshot tag `v0.7-go2-freenove-final`** captures the last `main` that still carried both
  platforms (creatures, bridges, benchmarks) before the Bittle-only trim.
- 39 Go2/Freenove sources removed from `main`: `creatures/go2/`, `creatures/freenove/`, the Go2/
  Freenove renderers and bridges, the PPO baseline, the PCI benchmark, and `FREENOVE_PI_DEPLOY.md`.

### Manifest-driven public sync
- The public file set is now resolved from an explicit, generated manifest
  (`scripts/build_v080_manifest.py`): the transitive `import src.*` closure of the Bittle entry
  points plus the static Bittle assets — no wildcard copy, no Go2/Freenove code dragged along.
- Sync runs from that manifest (`scripts/sync_from_manifest.py`) with a private-pattern leak
  scan and an orphan report. Run outputs, checkpoints (`*.pt`/`*.bin`), the raw STL set, bridge
  telemetry, `*.bat`, and internal docs stay private.
- `.gitignore` extended for the Bittle-only split (raw `creatures/*/meshes/`, `creatures/*/bridge_*/`,
  `*.stl`, `*.bin`, `*.bat`).

### README rewritten Bittle-first + honest-claims sweep
- README is now Bittle-first; Go2/Freenove appear only as referenced paper tags.
- Overclaim language removed. The headline no longer says "no end-to-end RL required". The
  published B benchmark (Go2, 45.15 m) is now framed honestly: it trains on an external shaped
  reward `R_ext = 0.8·v_forward + 0.2·upright` via R-STDP on top of an innate CPG gait; the SNN +
  cerebellum's own marginal contribution over CPG-only is ≈+11% distance plus a variance collapse
  and zero falls. "From scratch / no reward shaping / no external reward" describe only the
  separate intrinsic-reward (`train_baby --reward-blend 0`) line, never the benchmark numbers.

### Package version
- `src/__init__.py` → `0.8.0` (closes the prior drift where `__init__` and tags disagreed with
  the CHANGELOG prose).

---

## v0.5.1 — PID Steering + Meta-Learning Loop (2026-05-05)

### Asymmetric Stride Steering (replaces Z-offset)
- **Z-offset steering proven useless** — Hardware isolation Test B: ±5mm Z-offset produces <5° effect against 70° mechanical drift. One measurement killed weeks of assumptions.
- **Asymmetric stride steering** — differential hip amplitude (left/right). Left legs longer stride → dog curves right. Biology: reticulospinal tract modulates stride asymmetry (Grillner 2003).
- **Hardware Test C validated**: Kp=0.03, Kd=0.015 reduces drift from 70° to 8.5°.
- **SpinalCPG v0.5.0**: `stride_scale = 1.0 ± steering_clamped` per side. Abduction stays symmetric.

### PID Closed-Loop Steering
- **IMU PID controller** replaces VOR-based steering in both sim and bridge. Camera provides target heading, PID on yaw error drives stride asymmetry. Closed loop — automatically compensates any mechanical drift, any surface, any battery level.
- **I-term added** — eliminates steady-state drift offset. Like cerebellar LTD accumulating corrections over time. Anti-windup ±30°.
- **Sign convention**: Sim negates PID output (`_steering = -_steering`) because MuJoCo yaw positive=left, CPG steering positive=right. Bridge does NOT negate (MPU6050 matches CPG, validated by Test C).
- **Sim gains**: Kp=0.08, Ki=0.005, Kd=0.02. **Bridge gains**: Kp=0.05, Ki=0.01, Kd=0.015.
- Sim result: dog navigates to 3 lights with measured drift profile, 0 falls, 0 resets.
- Hardware result: dog approaches light source from 0.52m to 0.17m in 60s with active drift compensation.

### CompetenceGate v0.5.0 — Stability-Primary
- **Gate no longer requires speed** — stability alone (upright + no falls) grows actor competence at 0.5× rate. Speed adds 1.5× bonus. Old speed-only gate blocked handoff when drift consumed locomotion energy.
- Actor reaches competence 1.0, CPG drops to 40% by step ~9k even with drift.

### Meta-Learning Loop (Phase A–D)
- **Phase A: EpisodeAnalyzer** (`src/brain/episode_analyzer.py`) — Compares successful vs unsuccessful navigation events. Identifies correlations between context variables (GQ, heading error, velocity, steering offset) and navigation success. Generates insights with confidence scores.
- **Phase B: StrategyAdapter** (`src/brain/strategy_adapter.py`) — Converts insights into parameter adjustments. Modulates RT run/tumble duration, PID Kp scaling, and exploration bias. Conservative: bounded changes, confidence-gated.
- **Phase C: CuriosityExplorer** (`src/brain/curiosity_hypothesis.py`) — World Model prediction error drives exploration. High PE → shorter runs, more tumbles (explore). Low PE → longer runs (exploit). Also uses SpatialMap grid coverage.
- **Phase D: HypothesisGenerator** (`src/brain/curiosity_hypothesis.py`) — Generates testable hypotheses from insights (e.g. "increase CPG frequency to 112%"). Designed to feed into DirectedLearning for autonomous testing.
- All four phases integrated in `train_baby.py`, logged via FLOG, with save/load persistence.
- Design reference: `docs/DESIGN_AUTONOMOUS_LOOP.md`.

### Renderer Fixes
- **World-centered minimaps** — trail shows actual path in world coordinates. Old robot-centered map was confusing.
- **FLOG format fix** — brain map reads `brain_visit_grid_b64` (base64) and `brain_landmarks_json` (JSON).
- **Reach radius circle** — shows 2m light detection radius on WORLD minimap.

### Bridge v4.4
- PID closed-loop phototaxis: Z-offset removed, asymmetric stride via `set_steering()`.
- `_pd_yaw_target` initialized to current IMU yaw (was 0.0 — caused saturation on startup).
- Salience threshold lowered to 0.02 (was 0.05).
- Stride and lift scale with `--speed` parameter (was hardcoded 12mm).
- PID gains tuned on hardware: Kp=0.05, Ki=0.01 (increased from 0.03/0.005 — hardware drift stronger than measured).

### Drift Profile Update
- `creatures/freenove/drift_profiles/measured_marc_01.json` updated to v3.
- Yaw drift rate corrected from -0.4 to -1.5 deg/s based on walking-load measurements.
- Under walking load, servo asymmetry creates stronger drift than at rest.
- Added `pid_gains_hardware` section documenting tuned PID parameters.

### Bug Fixes (9 found this session)
1. Z-offset too weak (hardware Test B)
2. Bridge comment wrong ("Z+ turns left" — actually turns right)
3. `compute_tendon()` routing — steering never reached CPG
4. VOR display showed proxy, not actual `_steering_offset`
5. CompetenceGate speed-only blocked actor handoff with drift
6. Bridge PD init `_pd_yaw_target = 0.0` instead of current yaw
7. MuJoCo yaw sign inverted vs CPG — needed `_steering = -_steering` in sim only
8. `abs(olf_steer) > 0.05` threshold prevented target updates near light
9. Renderer FLOG format mismatch (grid_visited_X_Y vs brain_visit_grid_b64)

### New Files
- `src/brain/episode_analyzer.py` — Meta-Learning Loop Phase A
- `src/brain/strategy_adapter.py` — Meta-Learning Loop Phase B
- `src/brain/curiosity_hypothesis.py` — Meta-Learning Loop Phase C+D

### Changed Files
- `src/brain/spinal_cpg.py` v0.4.1 → v0.5.0
- `scripts/freenove_bridge.py` v4.3 → v4.4
- `scripts/train_baby.py` — PID, stability gate, Meta-Learning Loop A-D
- `scripts/render_freenove.py` — world-centered maps, FLOG fix, reach radius
- `creatures/freenove/drift_profiles/measured_marc_01.json` — v3

---

## v0.5.0 — Sim-to-Real + LightMemory + Hardware Drift (2026-05-02)

### LightMemory — Spatial Yaw Recall
- **LightMemory class** in `freenove_bridge.py` — when light disappears, dog remembers last known yaw angle and steers back. Three states: TRACKING → RETURNING → LOST.
- **`z_sign` parameter** — hardware Z-convention is inverted vs simulator. `z_sign=+1.0` for Freenove hardware, `-1.0` for MuJoCo. Measured empirically from hardware CSV data.
- **Target yaw includes heading offset** — stores direction TO the light, not just body orientation. `target_yaw = body_yaw + heading * HALF_FOV`.
- Biology: Head Direction cells in postsubiculum maintain heading representation without visual landmarks.

### Hardware Drift Simulation
- **`src/body/hardware_drift.py`** — injects measured mechanical drift into MuJoCo via `xfrc_applied`. No-op without profile (zero cost). Public feature: any user can create drift profiles for their robot.
- **Drift profiles** in `creatures/freenove/drift_profiles/`: measured (Marc's unit), synthetic (left drift), control (no drift).
- **Calibrated**: `_TORQUE_PER_DEG_S = 0.05` (empirically measured via `calibrate_drift.py`). Produces -2.25 deg/s in simulator.
- **Hardware measurement**: actual drift is -0.4 deg/s (previous -2.0 estimate was inflated by accumulated drift_bias). Steering effectiveness: -0.22 deg/s per mm Z-offset.

### Neuron Alignment (232 → 560)
- **`topology.py` v0.7.1** — continuous scaling, 70% cerebellum / 30% motorcortex split. No more n_hidden>=500 cliff. Same formula for simulator and hardware.
- **Bridge v4.2**: `build_freenove_snn()` now uses n_hidden=500 = 560 total neurons. Motor Hidden (136 neurons) for R-STDP learning. Bilateral MH→Output symmetry enforced.
- **Per-population Izhikevich** on all populations including Output (RS, not FS).

### Spatial Map Persistence
- **`spatial_map.py`** — `state_dict()` / `load_state_dict()` methods. Grid, landmarks, trail, position, heading all persisted.
- Saved in checkpoint.pt, restored on `--resume`.
- Light source observed as landmark with `valence=1.0`.
- **Bridge v4.3**: hardware also runs SpatialMap. Path integration from CPG-derived velocity proxy (~0.04 m/s at full output, scaled by inhibition) and IMU yaw. Map state persisted to `~/spatial_map.pt`, restored on next run unless `--fresh`.

### FLOG Format v1.2 — Phototaxis Navigation Fields
- **FRAME_CREATURE** (every 10 steps) gains `dist_to_light` (m, sentinel `-1.0` if no light) and `intent_yaw_rate` (current motor steering command). Lets a renderer draw a per-frame heading-to-target arrow on the world minimap.
- **FRAME_TRAINING** (every `log_every` steps) gains:
  - Ground truth from physics: `pos_x`, `pos_y`, `dist_to_light`, `heading_to_light` (sentinel `-999.0` if no light), `intent_yaw_rate`.
  - Brain map snapshot from `SpatialMap`: `brain_pos_x`, `brain_pos_y`, `brain_pos_error` (drift between belief and ground truth), `brain_landmarks_json` (list of known landmarks with `confidence`, `valence`, `visit_count`, `last_seen_step`), `brain_visit_grid_b64` (uint8-quantized 20×20 visit heatmap, base64-encoded), `brain_grid_shape`.
- On hardware no ground truth exists; the ground-truth fields use sentinel values and only the brain-map fields contain meaningful data.
- Approx. 1.5 KB added per training-stats snapshot. ~150 KB per 100k-step run — negligible.
- **`docs/FLOG_FORMAT.md`** bumped to v1.2 with new sections "Phototaxis Navigation" and "Brain Map" (landmark JSON schema + Python decode snippet for the visit grid).
- **Bridge v4.3 CSV**: hardware CSV gets the same fields (`pos_x/y` and `dist_to_light` use sentinel values; `brain_pos_x/y` from SpatialMap). Brain-map snapshots written every 1000 steps to a JSONL sidecar (`<csv_stem>.brain.jsonl`), one snapshot per line, identical schema to the FLOG brain-map fields.

### Bug Fixes
- **Duplicate `step+=1`** in Bridge v4.1 — steps were counted double. Fixed.
- **Drift-bias accumulation** — old bias (+5.7) was itself a drift source. Must be reset between experiments.
- **VOR drift-learning loop**: `_YAW_PER_MM` was `+0.15` (guessed); hardware measurement gives `-0.22 deg/s/mm`. Sign was inverted, magnitude was off. Loop now also subtracts the expected steering rotation from the measured yaw delta before averaging — it learns only the *unmodelled* drift, not its own commanded rotation.

### New Tools
- `scripts/calibrate_drift.py` — measures actual yaw drift rate in simulator
- `scripts/smoke_test_phototaxis.py` — 18-point integration test for new components

### Files Changed
- `scripts/freenove_bridge.py` v4.1 → v4.3 (LightMemory, SpatialMap on hardware, CSV phototaxis fields, JSONL brain-map sidecar)
- `scripts/train_baby.py` — --drift-profile, LightMemory, spatial map checkpoint, light landmark, FLOG phototaxis/brain-map fields
- `src/brain/topology.py` v0.7.0 → v0.7.1
- `src/brain/spatial_map.py` — persistence
- `src/body/hardware_drift.py` — NEW
- `creatures/freenove/drift_profiles/` — NEW (3 profiles)
- `docs/FLOG_FORMAT.md` v1.1 → v1.2 — phototaxis navigation + brain map sections
- `.gitignore` — cleaned

---

## v0.4.8 — Phototaxis Navigation + 6× Performance Fix (2026-04-25)

### Phototaxis Navigation
- **VOR (Vestibulo-Ocular Response) steering** — hardwired reflex turns dog toward light source
- **Waypoint system** — fixed positions with relative spawning, respawn on miss (4.5m)
- **Run-and-Tumble integration** — RT state machine triggers Tumbles during navigation
- **Geometric light gradient** — `1/(0.5+dist)²` bilateral brightness computation
- **First successful navigation**: sf:2 (two waypoints reached), VOR up to +0.54
- **MuJoCo light body** — emissive sphere with spotlight injected into scene

### Performance (6× Speedup)
- **Root cause found**: Synaptogenesis `ExperienceBuffer` O(N²) clustering over 5000 entries
- **Fix**: `buffer.clear()` after consolidation, max_size 5000→500
- **Dense SNN threshold**: 500→600 (Freenove 560 neurons now uses fast dense path)
- **R-STDP lazy dirty flag**: dense matrix rebuilt only in next forward(), not after every update
- **Memory fixes**: deque replacements for list.pop(0) in world_model, spatial_map, directed_learning, embodied_emotions
- **Result**: 7 sps → 54 sps stable over 100k steps. 100k run in 30 min instead of 5+ hours.

### Video Rendering
- **Mini-map overlay** in render_freenove.py — bottom-left, shows trail + light waypoints
- **Instagram Reel renderer** (render_insta_reel.py) — 3:4 format
- **Thumbnail generator** (render_phototaxis_thumb.py)

### Documentation
- **HONEST_CLAIMS.md** — complete documentation of hardwired vs. learned components

---

## v0.4.5 — Baby-KI Autonomous Learning (2026-04-21)

- **`train_baby.py` v0.8.0-alpha** — autonomous learning without external reward
- **Arousal Drive (RAS)** in CognitiveBrain — `get_intrinsic_reward()` with `--reward-blend`
- **Drift root cause identified**: bilateral MH→Output weight asymmetry amplified by R-STDP
- **Fix**: bilateral symmetry enforcement at initialization (v0.5.2)
- **Cognitive brain v0.4.3**: intrinsic reward, Arousal Drive, deque fixes

---

## v0.4.2 — Freenove Sim-to-Real Unified Codebase (2026-04-11)

- **Bridge v4.0**: `freenove_bridge.py` imports `src/brain/` directly. Same PyTorch SNN on Pi and simulator.
- **`topology.py`**: Shared cerebellar population computation without MuJoCo dependency.
- **Brain3D visualization**: Population-aware layout from actual SNN topology.
- **Live dashboard**: Web-based real-time display of cerebellar populations on Pi.
- **Pi deployment guide**: `docs/FREENOVE_PI_DEPLOY.md`, `requirements-pi.txt`

---

## v0.4.0 — Freenove Hardware Integration (2026-04-06)

- Initial Freenove integration: Bridge v2.5, IMU support
- First real-world run: 8.2m, 0 falls
- Brain persistence across sessions (18,746 steps over 3 sessions)
- A/B test: fresh vs loaded brain — key paper finding
- Demo video: [youtube.com/watch?v=7iN8tB2xLHI](https://youtube.com/watch?v=7iN8tB2xLHI)

---

## v0.3.4 — Go2 Ablation Study (2026-03-28)

- **10-seed ablation**: B1 (SNN+Cerebellum) 45.15±0.67m vs PPO 12.83±7.78m (3.5×, low variance)
- B=C identity confirmed as honest architectural result
- Recovery Learning (4-phase RightingReflex, always-on)
- Ball interaction: asymmetric prediction error (loss aversion) + CPG proximity brake
- arXiv submission prepared (cs.NE + cs.RO + cs.AI)
- aiXiv preprint: [aixiv.science/abs/aixiv.260301.000002](https://aixiv.science/abs/aixiv.260301.000002)

---

## v0.3.0 — Go2 Integration (2026-02)

- Go2 integrated from MuJoCo Menagerie
- PD controller bridge (CPG outputs as torques)
- SNN spectral entropy analysis (3.9→6.9 bits)
- Hesse Neuron prototype (phase-coupled oscillator + Phase-STDP)

---

## v0.2.0 — Mogli Quadruped (2026-01)

- Custom quadruped model (Mogli) in MuJoCo
- 15-step cognitive cycle fully operational
- Global Workspace, episodic memory, drives, metacognition
- Video pipeline (Playwright renderer)

---

## v0.1.0 — Initial Release (2025-12)

- 100k-neuron SNN with STDP, homeostatic plasticity, neuromodulators
- Astrocyte gating, Phase 10 CognitiveBrain
- Integrity-OS hallucination prevention (Zenodo DOI 10.5281/zenodo.18450340)
