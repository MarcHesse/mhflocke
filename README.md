# MH-FLOCKE

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.19336894-blue.svg)](https://doi.org/10.5281/zenodo.19336894)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](http://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

**Biologically Grounded Embodied Cognition for Quadruped Locomotion Learning**

A simulated quadruped walks with an innate gait. On top of it runs a 15-step closed-loop cognitive
architecture that is meant to refine this gait through experience. It integrates spiking neural networks, a cerebellar forward model, a central
pattern generator, embodied emotions, and reward-modulated spike-timing-dependent plasticity
(R-STDP). The system is a **hybrid by design**: an innate CPG provides the base gait, and the
SNN + cerebellum are designed to refine it on top — closer to how a young animal's brainstem and
spinal cord come pre-wired while the cerebellum and cortex calibrate them with experience.

> **This `main` branch is the Bittle-only public release (v0.8.4.4).** The active hardware
> platform is the [Petoi Bittle X](https://www.petoi.com/products/petoi-bittle-x). Earlier
> platforms (Unitree Go2 ablation, Freenove sim-to-real) are preserved as paper checkpoints —
> see the tags below.

> **Status in v0.8.4.4.** In the default configuration the learning path does not yet do what the
> architecture describes: in simulation the decoded R-STDP output does not reach the joints, the
> R-STDP timing rule has an inverted sign, several modules compute values that nobody reads, and
> on the Bittle the cerebellum did not make the torso calmer. Each defect has an opt-in repair;
> `--whole` turns on the connections, the centres, the memory and sleep (see Quick Start). It has
> run in simulation only, and that it copes better than the default is not shown. See
> [CHANGELOG.md](CHANGELOG.md).

> **📄 Paper Checkpoints**
>
> | Paper | Focus | Tag | Preprint |
> |-------|-------|-----|----------|
> | **Paper 1** — Ablation study | Go2 10-seed validation, B vs PPO | `v0.4.1-paper1` | [aiXiv 260301.000002](https://aixiv.science/abs/aixiv.260301.000002) |
> | **Paper 2** — Sim-to-Real | Freenove hardware transfer, Bridge v4.4, phototaxis | `v0.4.3-paper2` | [aiXiv 260409.000002](https://aixiv.science/abs/aixiv.260409.000002) |
>
> Use `git checkout v0.4.1-paper1` or `git checkout v0.4.3-paper2` to reproduce the paper
> results with their original Go2 / Freenove assets. A further snapshot of the last `main`
> that still carried both platforms is tagged `v0.7-go2-freenove-final`.

## What is hardwired vs. learned

MH-FLOCKE is explicitly a hybrid. Being clear about which parts are programmed and which parts
adapt is central to the project:

**Hardwired (programmed, present "from birth"):** the CPG gait oscillator, spinal reflexes
(righting, cross-extension, terrain), vestibular/light reflexes, the run-and-tumble navigation
state machine, the drive/behaviour planner, and the stability gate that lowers the stroke of the
gait. The SNN does **not** generate the gait — the CPG does.

**Learned (adapts through experience):** the SNN weights via R-STDP, the cerebellar correction
(Marr-Albus-Ito, climbing-fibre error → Purkinje learning), Hebbian co-activation, world-model
prediction, emotional state, and activity-dependent synaptogenesis.

**Changing weights are not a learned skill.** In the default run the weights change, but the R-STDP
output does not reach the joints, and a run with frozen weights walks as far (0.54 m against 0.53 m
in 10,000 steps, one seed, Linux). Whether a part adds something has to be shown against a control
run: `--freeze-weights` holds all weights, `--freeze-weights snn` or `cerebellum` holds one part, and
`--same-start` gives both runs identical weights at the start.

**With `--whole`:** the rules by which the animal picks a target (curiosity, play, fear, one action
at a time) are hardwired. Learned are what it fears, the map of the place, what it expects where,
what it likes, and the steering against a steady drift. SNN and cerebellum contribute about 8 % of
the joint command; the rest is the innate gait.

**No claim of consciousness:** the integration level shown in the displays (`c_level`, 0 to 12) is a
checklist of modules, and the PCI is a complexity measure of the network. Neither is evidence that
the system experiences anything.

The design idea is that reflexes provide the scaffold and learning refines it. How far this works
today is in the status note above.

## Architecture

A 15-step closed-loop processing cycle runs at every simulation timestep:

```
SENSE → BODY SCHEMA → WORLD MODEL → EMOTIONS → MEMORY →
DRIVES → GLOBAL WORKSPACE → METACOGNITION → CONSISTENCY →
COMBINED REWARD → R-STDP LEARNING → SYNAPTOGENESIS →
HEBBIAN → DREAM MODE → NEUROMODULATION
```

Operating across nested timescales:

- **Spinal reflexes** (every step) — posture maintenance, stretch reflexes
- **Central Pattern Generator** — innate gait, its stroke set by a stability gate
- **Cerebellar forward model** — Marr-Albus-Ito framework, prediction-error-driven corrections
- **SNN with R-STDP** — Izhikevich neurons (≈535–756 depending on sensor configuration), reward-modulated STDP
- **Cognitive layers** — Global Workspace Theory, embodied emotions, episodic memory, drives
- **Meta-learning loop** — EpisodeAnalyzer, StrategyAdapter, CuriosityExplorer, HypothesisGenerator

The CPG provides a locomotion prior from step 1. A gate lowers the CPG command from ≈90% to 40% of
its full stroke while the body stays upright. In code and logs its value is called
`actor_competence`; it measures time upright, reaches 1.0 with a frozen network too, and nothing
takes over the stroke that the gait gives up. `--no-competence-gate` keeps the full stroke, as the
hardware bridge does. The network adds a correction on top, scaled by `motor_scale` (0.3 on the
Bittle). Stroke and correction are not shares of one whole —
`scripts/analyze_who_steers.py` measures who actually steers. The creature walks from the start;
whether the added correction improves the gait is measured, not assumed (see the status note
above).

## Quick Start

```bash
# Clone
git clone https://github.com/MarcHesse/mhflocke.git
cd mhflocke

# Install dependencies
pip install -r requirements.txt

# Train the Bittle on flat ground (OpenCat Trot gait, SNN + cerebellum on top; see the status note)
# --neural-cpg is REQUIRED for the Bittle: it loads the OpenCat Trot controller.
# Without it the SpinalCPG path is used and the robot falls immediately.
python scripts/train_baby.py --creature-name bittle --neural-cpg \
    --scene flat --steps 25000 --hardware-sensors --fresh --snn-substeps 10

# Analyze training data
python flog_server.py
# Open http://localhost:5050 for the dashboard
```

### The whole animal

`--whole` connects all modules and gives the Bittle a place to explore. It chooses targets itself,
remembers them, gets tired and sleeps. The brain gets no more about its body than the real Bittle
can feel: its own commands and the inertial sensor. The ultrasonic sensor on the head is an add-on
that the stock robot does not have. Ball, objects and smells come from simulated senses.

```bash
python scripts/train_baby.py --creature-name bittle --neural-cpg --scene flat \
    --hardware-sensors --fresh --snn-substeps 6 --snn-io hardware --snn-io-encoding onoff \
    --cb-output pf --cb-leg-map bittle --whole --yard --steps 150000   # 5 minutes of its life
```

`--wake-minutes` and `--sleep-minutes` set its rhythm, `--centres-memory FILE` keeps its memory
for the next run. `python scripts/train_baby.py --help` explains every switch.

### Requirements

- Python 3.11+
- MuJoCo (via the `mujoco` pip package)
- PyTorch
- NumPy, msgpack

### Check that it runs

One command runs every entry point once — two short training runs, the log check, the four
analyses, the renderers, the dashboard server — and reports what worked:

```bash
python scripts/smoke_test_release.py --steps 300 --skip-render   # ~5 min
python scripts/smoke_test_release.py                             # everything, slower
```

The tests in `tests/` check single parts, each file on its own:

```bash
python tests/test_whole.py
```

A PASS means the code runs on your machine. It says nothing about whether a run learned
anything — that is what the analysis tools below are for.

## Hardware — Petoi Bittle X

MH-FLOCKE targets the [Petoi Bittle X](https://www.petoi.com/products/petoi-bittle-x)
(BiBoard V0, ESP32, MPU6050 IMU, 8 leg servos). The brain runs on a host PC and talks to the
robot over a WiFi WebSocket, using the **same `src/brain/` code** as the simulator — one
codebase, two platforms. OpenCat's onboard balance is disabled so the motor commands pass
through unmodified.

The bridge needs `websocket-client`; the live `--dashboard` additionally needs `websockets`
(both are in `requirements.txt`). Each run writes per-step telemetry and the learned weights to
`creatures/bittle/bridge_<timestamp>/`.

```bash
# 1) Verify the WiFi / IMU channel — no motion, just reads the IMU.
#    Replace <robot-ip> with the Bittle's address on your network.
python scripts/bridge_bittle_wifi.py --ip <robot-ip>

# 2) Live gait: the innate OpenCat Trot with a fresh SNN running on top via R-STDP
#    (subject to the learning-rule defect in the status note above).
#    No pre-trained brain needed — intrinsic drives (vestibular, curiosity) supply the reward.
python scripts/bridge_bittle_wifi.py --ip <robot-ip> --gait-loop --snn --duration 30

# 3) Same run, plus the live telemetry dashboard. Open the local file
#    src/viz/bridge_live.html directly in a browser (double-click or a file:// URL);
#    it connects to the bridge's WebSocket. Do NOT browse to localhost:5001 — that
#    port is a raw WebSocket, not a web page.
python scripts/bridge_bittle_wifi.py --ip <robot-ip> --gait-loop --snn --dashboard --duration 30
```

To load a simulation-trained brain instead of learning fresh, pass `--snn-brain <path/to/brain.pt>`
(sim-to-real transfer is active research — see the note below); `--cerebellum` adds the cerebellar
module (in the v0.8.3 measurements on the Bittle it did not make the torso calmer than running
without it, so leave it off for now — see CHANGELOG), and `--yaw-pid` closes an IMU yaw loop so the robot compensates mechanical
drift, surface, and battery level. The Bittle does **not** self-right from a supine fall — set it
upright by hand, or pass `--recover` to drive the OpenCat stand posture on side/forward falls
(learned weights are kept).

> **Sim-to-real note.** Closing the simulation-to-hardware gap on the Bittle is an active
> research arc, not a solved benchmark. Distances and roll amplitudes differ between sim and
> hardware, and the public code reflects work in progress rather than a finished result.
> A comparison of the Bittle model with the real robot (September 2026) found the simulated
> stand pose about 11 mm lower than the hardware and a joint model that is stiffer than the
> real servos. The stand pose was fixed in v0.8.2.4 (knee conversion corrected; stand height
> now matches the hardware); the joint stiffness is documented upstream in
> [bittle-mujoco/docs/CONTACT_DIAGNOSTIC.md](https://github.com/MarcHesse/bittle-mujoco/blob/main/docs/CONTACT_DIAGNOSTIC.md)
> and not yet changed in the model.

## Published result (Paper 1, Unitree Go2)

The 10-seed ablation in Paper 1 was run on the Unitree Go2 (reproducible at tag
`v0.4.1-paper1`):

| Config | Distance (m) | Falls | Variance |
|--------|-------------|-------|----------|
| **B — SNN + Cerebellum** | **45.15 ± 0.67** | **0** | σ = 0.67 |
| A — CPG only | 40.73 ± 6.14 | 0.2 | σ = 6.14 |
| PPO baseline | 12.83 ± 7.78 | 0 | σ = 7.78 |

**How to read this honestly.** The B configurations train on an external, shaped reward —
`R_ext(t) = 0.8·v_forward + 0.2·upright` — applied via R-STDP on top of the innate CPG gait.
The large gap over PPO is **mostly the CPG locomotion prior**, not the SNN learning to walk by
itself: going from A to B adds about **11 % distance**, together with a smaller seed-to-seed variance
(σ 6.14 → 0.67) and no falls. The
phrases "from scratch", "no reward shaping", and "no end-to-end RL" do **not** apply to these
numbers.

**Note of December 2026, corrected in v0.8.4.4.** The labels of the table do not describe what ran.
The script behind it started A with `--no-cerebellum --no-drives` and B with `--no-drives`. Drives and
behaviour planner were therefore off in B, although the paper and this note in v0.8.4.3 say otherwise.
A was not the gait alone either: without a cerebellum, `apply_motor_output()` at the tag
`v0.4.1-paper1` sends the decoded spikes of the SNN straight to the joints, weighted with up to 60 %.
In B the cerebellum takes that place, and the decoded spikes are not used. So the table compares raw
SNN output with cerebellar output on top of the same gait. The gait alone was not measured, and
the 11 % and the smaller variance of B do not show that the cerebellum improves the gait. That
comparison still has to be measured.

A separate **intrinsic-reward line** (`train_baby.py --reward-blend 0`) learns from body signals
alone — vestibular comfort, curiosity, proprioceptive prediction error — with no external
reward. That configuration trades distance for autonomy and is **not** the source of the
benchmark numbers above.

## Ablation Design

Three configurations, as the ablation script started them (see the note above):

- **A (called "CPG only")** — gait and reflexes, with the raw SNN output on the joints. No cerebellum,
  no drives.
- **B (SNN + Cerebellum)** — the cerebellar correction takes the place of the raw SNN output. No drives.
- **C (Full system)** — adds drives, behaviour planner and sensory environment; the paper lists all 15 cognitive steps including GWT, metacognition, dream mode, synaptogenesis.

## FLOG Dashboard

The training logger writes binary FLOG files (msgpack-encoded frames at 10-step intervals). The
standalone dashboard provides real-time analysis:

```bash
python flog_server.py
```

Features: distance/velocity charts, fall detection, stroke of the innate gait, cerebellar
prediction error, behavioural state timeline.

## Looking at the substrate (v0.8.2)

The training log carries the state of the spiking network itself, not just the behaviour it
produces — firing rates, threshold quantiles, the silent and saturated fractions, and the parts
the learning signal is assembled from. Without this a network in which a large share of neurons
never fires looks the same from the outside as one that is learning: R-STDP needs coincidences,
and coincidences need spikes.

```bash
# Substrate over the course of a run: firing rates, threshold quantiles
python scripts/analyze_substrate_health.py creatures/bittle/<run>/training_log.bin

# What the learning signal is actually made of: reward vs. prediction error, modulator spread
python scripts/analyze_reward_gradient.py creatures/bittle/<run>/training_log.bin

# Thresholds and weight distribution from a saved network, without running training
python scripts/diagnose_homeostasis.py creatures/bittle/<run>/snn_state.pt

# Path length vs. straight-line distance, speed over time
python scripts/analyze_locomotion.py creatures/bittle/<run>/training_log.bin
```

On the default settings the learning signal is dominated by the prediction-error branch: it is
taken in more than 98 % of the learning calls. There the reward is weighted with `1 - pe_blend` = 0.1; it makes up
about 38 % of the magnitude of the signal, and without a baseline the modulator has the same sign in
83 % of the 1,428 logged learning calls (10,000 steps, seed 42, v0.8.4.4, Linux, every 7th step logged). Four flags on
`train_baby.py` change this — `--reward-baseline`, `--pe-blend`, `--eligibility-decay`,
`--eligibility-consume` — and all of them default to the previous behaviour. The field list is
in `docs/FLOG_FORMAT.md`.

## Video Rendering

Render training runs with the full dashboard overlay and data-driven sonification:

```bash
# Render a Bittle training video
python scripts/render_bittle.py creatures/bittle/<run>/training_log.bin

# Instagram-format reel
python scripts/render_insta_reel_bittle.py creatures/bittle/<run>/training_log.bin

# Add data-driven audio (SNN crackle, CPG heartbeat, cerebellum tones, DA melody)
python scripts/sonify_flog.py --flog creatures/bittle/<run>/training_log.bin --speed 2 --mux output.mp4
```

> **Requires `ffmpeg`** on your PATH (external tool, not a pip package) for video
> encoding and audio muxing — install via `apt install ffmpeg`, `brew install ffmpeg`,
> or the Windows build from [ffmpeg.org](https://ffmpeg.org/download.html).

The Brain3D visualization in rendered videos shows actual SNN topology and spike activity from
the training data.

> **v0.8.1 — real overlay data.** A few readouts in the rendered dashboard overlay were still
> placeholders, shown for demonstration. v0.8.1 replaced most of them, but not all: until v0.8.4.2
> a missing number could still appear as 0.0000, and some labels said something else than the value
> behind them. Since v0.8.4.3 a number that is not in the log is shown as `—`, and a test checks it. You can verify a log carries real values with
> `python scripts/check_flog.py <run>/training_log.bin`.

## Project Structure

```
mhflocke/
├── scripts/
│   ├── train_baby.py               # Baby-KI training loop (intrinsic + shaped reward)
│   ├── bridge_bittle_wifi.py       # Bittle hardware bridge (WiFi/WebSocket, same src/brain/)
│   ├── render_bittle.py            # Bittle training-video renderer (dashboard overlay)
│   ├── render_insta_reel_bittle.py # Instagram-format renderer
│   ├── smoke_test_release.py       # Runs every entry point once
│   └── sonify_flog.py              # Data-driven audio from FLOG
├── src/
│   ├── body/                       # MuJoCo creature, terrain, OpenCat balance/controller
│   │   ├── bittle.py               # Bittle body model
│   │   ├── hardware_drift.py       # Mechanical-drift simulation (robot-agnostic, no-op without profile)
│   │   └── ...
│   ├── brain/                      # SNN, cerebellum, CPG, cognitive brain
│   │   ├── snn_controller.py       # Izhikevich SNN with R-STDP
│   │   ├── cerebellar_learning.py  # Marr-Albus-Ito cerebellum
│   │   ├── spinal_cpg.py           # Central pattern generator
│   │   ├── topology.py             # Shared population sizing (no MuJoCo dep)
│   │   ├── spatial_map.py          # Path integration + landmarks
│   │   ├── episode_analyzer.py     # Meta-learning: episode comparison
│   │   ├── strategy_adapter.py     # Meta-learning: parameter adaptation
│   │   ├── curiosity_hypothesis.py # Meta-learning: exploration + hypothesis generation
│   │   ├── action_centres.py       # Curiosity, play, fear: one target, one action
│   │   ├── place_memory.py         # What was where, surprise, planned ways, likings
│   │   ├── autonomy.py             # Needs, goals and sleep in the body
│   │   └── ...
│   ├── bridge/                     # Task parsing, scene generation, curriculum
│   ├── viz/                        # Brain3D, dashboard overlay
│   └── behavior/                   # Drive-based behaviour planner
├── creatures/
│   └── bittle/                     # Petoi Bittle X configuration
│       ├── bittle.xml              # MJCF (measured masses, impratio 100)
│       ├── scene_mhflocke.xml      # Training scene
│       ├── profile.json            # Robot profile + SNN topology
│       ├── cpg_config.json         # Evolved CPG parameters
│       └── meshes_obj/             # Collision/visual meshes
├── tests/                          # One file per topic, runnable alone or with pytest
├── docs/
│   └── FLOG_FORMAT.md
├── flog_server.py                  # FLOG analysis + dashboard
├── requirements.txt                # Simulator dependencies
└── requirements-pi.txt             # On-device dependencies (CPU-only)
```

## Documentation

Full documentation with architecture details, API references, mathematical formulations, and
biological background:

**[mhflocke.com/docs](https://mhflocke.com/docs/)**

## Papers

> **Paper 1 — Ablation Study:**
> MH-FLOCKE: Biologically Grounded Embodied Cognition Through a 15-Step Closed-Loop Architecture
> for Quadruped Locomotion Learning. Marc Hesse (2026).
> Preprint: [aiXiv 260301.000002](https://aixiv.science/abs/aixiv.260301.000002)

> **Paper 2 — Sim-to-Real:**
> MH-FLOCKE: Sim-to-Real Transfer of Biologically Grounded Spiking Neural Networks for Quadruped
> Locomotion. Marc Hesse (2026).
> Preprint: [aiXiv 260409.000002](https://aixiv.science/abs/aixiv.260409.000002)

## Videos

- [YouTube Channel: @mhflocke](https://www.youtube.com/@mhflocke)

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for full version history.

## License

This project is licensed under the [Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0).

It builds on the work of others, with thanks:

| Part | Author and source | License |
|---|---|---|
| Bittle meshes, URDF geometry | Toshinori Kitamura, [PetoiCamp/ros_opencat](https://github.com/PetoiCamp/ros_opencat) | MIT, [text](creatures/bittle/LICENSE_BITTLE_URDF.txt) |
| Gait and pose tables, playback timing, balance reflex | Rongzhong Li, [PetoiCamp/OpenCatEsp32](https://github.com/PetoiCamp/OpenCatEsp32) | MIT, [text and list of files](creatures/bittle/LICENSE_OPENCAT.txt) |
| Structure of the MuJoCo model | [gravesreid/mujoco_mpc_bittle](https://github.com/gravesreid/mujoco_mpc_bittle) | Apache 2.0, [details](creatures/bittle/LICENSE_BITTLE.txt) |

The Unitree Go2 MJCF model used in the Paper 1 ablation (available at tag `v0.4.1-paper1`) is
from the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) project (Google
DeepMind), derived from [Unitree Robotics](https://www.unitree.com/) URDF descriptions and
licensed under BSD-3-Clause.

## Named After

MH-FLOCKE is named after the author's late dog Flocke. The current test pilot is Mogli.

## Citation

```bibtex
@article{hesse2026mhflocke,
  title={MH-FLOCKE: Biologically Grounded Embodied Cognition Through a 15-Step Closed-Loop Architecture for Quadruped Locomotion Learning},
  author={Hesse, Marc},
  year={2026},
  note={Independent Researcher, Potsdam, Germany}
}
```

## Contact

- Website: [mhflocke.com](https://mhflocke.com)
- Email: info@mhflocke.com
- Reddit: [u/mhflocke](https://reddit.com/u/mhflocke)
