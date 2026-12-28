#!/usr/bin/env python3
"""
MH-FLOCKE — Baby-KI Training
============================
"Falling feels bad and moving feels good." The gait is innate; what is learned lies on top of it.

Based on train_v032.py v0.4.3 with ONE surgical change:
  The reward signal sent to creature.step() is replaced by intrinsic reward
  from CognitiveBrain.get_intrinsic_reward(). External reward is still
  computed for FLOG logging and metrics but NOT used for learning.
  --reward-blend controls the mix (0.0 = pure intrinsic, 1.0 = pure external).

v0.4.3: Obstacle avoidance, graded DCN, additive CPG blending.
v0.4.8: Run-and-Tumble chemotaxis replaces continuous olfactory steering.
v0.5.x: Phototaxis navigation logging — ground truth pos/dist plus the
  creature's own SpatialMap snapshot (landmarks + visit grid) so a
  renderer can show both the world view and the dog's internal map.
#   v0.4.2: Scalable SNN for hardware brain transfer.
  - --n-hidden: SNN hidden neuron count (default from profile.json)
  - --hardware-sensors: Bridge v2.5 sensor layout (12 servo + 2 CPG + 4 IMU)
  - --no-vision: Disable visual channels for camera-less robots
  - Cerebellar populations scale proportionally for small neuron counts
  - Full 15-step cognitive loop runs with 232 neurons (Freenove)

The creature learns WHAT to do (knowledge), WHY (drives), and HOW (actor + cerebellum).

Full pipeline:
  User: "walk on hilly grassland"
    -> TaskParser -> UnderstandEngine (LLM or builtin)
    -> SceneInstruction (auto-generated from knowledge)
    -> Terrain (real MuJoCo heightfield)
    -> CPG baseline + SNN Actor (R-STDP) + Cerebellum (Marr-Albus-Ito)
    -> Reward -> DA -> reinforces good patterns
    -> Balance errors from terrain -> CF -> cerebellum corrects
    -> Competence gate: CPG fades only when actor proves speed

What's new vs v0.3.2:
  - Issue #57: Autonomous Drive Loop — BehaviorPlanner + MotorPattern → CPG modulation
    Drives decide behavior (walk/trot/sniff/rest/alert), MotorPattern scales CPG freq/amp.
    The creature has its own motivation instead of relying purely on external reward.
  - CPG loads evolved params from creatures/{name}/cpg_config.json (if present)
  - creatures/ directory is the central registry for all creature data

Usage:
  python scripts/train_v032.py --scene "walk on hilly grassland"
  python scripts/train_v032.py --scene "run on rocky terrain" --steps 200000
  python scripts/train_v032.py --scene "walk on flat meadow" --no-terrain
  python scripts/train_v032.py --steps 50000 --difficulty 0.4

  # Freenove brain transfer (232 neurons, hardware-matched sensors):
  python scripts/train_v032.py --creature-name freenove \\
    --scene "walk on flat meadow" --steps 50000 --no-terrain --no-sensory \\
    --no-vision --hardware-sensors --auto-reset 500

Author: MH-FLOCKE Level 15 v0.4.3
"""

__version__ = "0.8.27"    # module version (MAJOR.MINOR.PATCH); Baby-KI trainer
#   0.8.27 (28.12.2026, PATCH: recording only): FLOG fields snn_weights_frozen and cb_weights_frozen.
#   weights_frozen is 1 only if both are (#466).
#   0.8.26 (28.12.2026, PATCH): --same-start holds with --synaptic-scaling too (#464); log and checkpoint carry the package version instead
#   of a fixed v0.8.1, FLOG field best_upright_streak (#463).
#   0.8.25 (28.12.2026, PATCH: new switches, default off = bit-identical): --freeze-weights snn or
#   cerebellum, --same-start (#462). The gate is described as what it is: a measure of time upright.
#   0.8.24 (28.12.2026, PATCH: recording only): FLOG field dream_error (#461).
#   0.8.23 (28.12.2026, PATCH: text only): help for every switch, the banner shows the package version.
#   0.8.22 (27.12.2026, PATCH: new switches, default off = bit-identical):
#   --whole, --wire limbs, slopes, nuclei, experience, --plasticity-genome (#451),
#   --centres-memory and --yard-renew (#445).
#   0.8.21 (27.12.2026, PATCH: new entries of --wire, default off = bit-identical):
#   body, prediction, attention, concepts, units, forward, needs, sleep, self (#450, src/brain/autonomy.py).
#   0.8.20 (26.12.2026, PATCH: new switch, default off = bit-identical):
#   --wire connects outputs that nobody read (#447); ball, hills and light reach the Bittle scene.
#   0.8.19 (25.12.2026, PATCH: new switches, default off = bit-identical):
#   --centres, --centres-without and --yard (#439, #440).
#   0.8.18 (24.12.2026, PATCH: new switches, default off = bit-identical):
#   --range-input, --obstacle-course and --avoid (#434, #435).
#   0.8.17 (24.12.2026, PATCH: new switch, default off = bit-identical):
#   --cb-course-efference, and --steering-mode stride works with --imu-obstacle when the
#   reflex uses its own gaits (#428).
#   0.8.16 (23.12.2026, PATCH: new switches, default off = bit-identical):
#   --freeze-weights-at, --servo-gain-until and --course-integral (#425).
#   0.8.15 (23.12.2026, PATCH: new switches, default off = bit-identical):
#   --cb-course-rule balanced (#416) and --steering-mode stride (#421).
#   0.8.14 (23.12.2026, PATCH: new flag, default off = bit-identical): --freeze-weights,
#   control group without learning (#376). FLOG fields weights_frozen, snn_weights_crc
#   and cb_weights_crc in every run.
#   0.8.13 (23.12.2026, PATCH: error handling only, bit-identical without an error):
#   a failing drive loop ends the run instead of training without drives (#402); errors
#   while writing the body frame are counted in the FLOG field flog_creature_errors
#   instead of going silent after step 100 (#405); two calls of dream_step removed, a
#   method that never existed (#393), and two silent handlers around
#   synaptogenesis.consolidate(). 0.8.12 was never released.
#   0.8.11 (19.12.2026, PATCH: training log only, bit-identical to both 10k references):
#   FLOG fields cb_* with the real per-cell cerebellar state (cerebellar_learning 0.5.4,
#   #383-#387) and pop_synapses_in (incoming SNN synapses per raster population).
#   The handler around spike_raster no longer swallows errors silently: the first one is
#   printed with its traceback, all are counted in the FLOG field flog_raster_errors
#   (rule "real or not at all", #394).
#   0.8.10 (stamp 06.12.2026, PATCH: new flags only, all default off = bit-identical
#   to the 10k reference 0.535 / 0.0339 / 0.4394 / 0.0225). Closes a gap: flags
#   added after the 0.8.9 note were not stamped. Among them (Oct/Nov, #324-#343):
#   --snn-io-encoding, --cb-output, --cb-attitude-only, --servo-offset/--servo-gain,
#   --rstdp-causal, --rstdp-w-max, --rstdp-w-max-mh-out, --mh-tonic,
#   --snn-io-full-scale, run_config.json; 29.11.2026: --heading-reward /
#   --heading-reward-start / --heading-reward-sham (#361) and --cb-course /
#   --cb-course-gain / --cb-course-tau / --cb-course-lr with FLOG fields
#   heading_reward, cb_course_steer, cb_course_err (#363). The date of each flag
#   is in the logbook entry named; this note does not reconstruct it.
#   0.8.9 (10.10.2026): --input-encoding {gauss,linear} and --snn-decoder {step,ema}
#   (#312), defaults gauss/step = off, bit-identical. Applied in the Bittle block next
#   to motor_scale. 11.10.2026: --snn-motor-path {off,add} + --snn-motor-weight (#318),
#   default off; FLOG field asym_rstdp (R-STDP part, after motor_scale);
#   --synaptic-scaling (motor_hidden -> output after each R-STDP step), default off;
#   --symmetric-output-init (input/granule -> output sums equalised per mirror pair
#   at start, src/brain/output_symmetry.py), default off;
#   --snn-io {sim,hardware} + --snn-io-ramp-s: SNN input/output exactly like the
#   Bittle bridge via src/brain/snn_io.py (shared code), default sim;
#   --cb-leg-map {legacy,bittle} + --cb-cf-sign: climbing-fibre joint mapping of
#   the cerebellum (#323), default legacy. Dense FLOG frames carry cb_corr and
#   rstdp_corr (per-joint corrections, instrumentation only, #324).
#   MINOR rises only when robot behaviour changes or a flag goes live (0.8.6 = BACKUP
#   state, 0.8.7 = honest forward velocity behind --honest-velocity, 0.8.8 = honest
#   map behind --honest-map (#301 B1 / #303) and the dropped rangefinder behind
#   --honest-obstacle (#301 A3); both default off, so off = bit-identical). PATCH is
#   for instrumentation with no behavioural effect: 0.8.6.1 honest stuck trigger,
#   .2 baseline warm-up, .3 phase-locked thrust + wall-contact truth, .4 joint
#   tracking error, .5 its actuator mapping, .8.8.1 the Nav2-pattern blocked detector
#   (#304, logged only, never steers). 1.0 stays reserved for the finished system.
#   NOTE (03.09.2026): the stamp had stood at 0.8.7 while the file already carried
#   two "v0.8.8" comments in the body (ACC_BASE_WARM warm-up, coord buffer computed
#   always). 0.8.8 is therefore adopted, not invented.
__logbook__ = 63          # mh-logbuch module entry
__status__  = "active"     # active | veraltet | neu

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
if sys.platform != 'win32':
    os.environ.setdefault('MUJOCO_GL', 'egl')

import argparse
import time
import json
import base64
import logging
import numpy as np
import torch
import mujoco
from collections import deque
import gc as _gc

from src import __version__ as _PACKAGE_VERSION
from src.body.genome import Genome
from src.body.mujoco_creature import MuJoCoCreature, MuJoCoCreatureBuilder
from src.body.mujoco_world import MuJoCoWorld
from src.brain.cerebellar_learning import CerebellarLearning, CerebellarConfig
from src.brain.spinal_reflexes import SpinalReflexes, ReflexConfig, SpinalSegments, SpinalSegmentConfig
from src.brain.spinal_cpg import SpinalCPG, SpinalCPGConfig
from src.brain.mogli_oscillator import MogliCPG, MogliConfig
from src.brain.developmental_schedule import DevelopmentalSchedule, DevelopmentalConfig
from src.brain.gait_quality import GaitQualityAnalyzer, GaitQualityConfig, GAIT_QUALITY_VERSION
from src.brain.body_awareness import BodyAwareness, BODY_AWARENESS_VERSION
from src.brain.spatial_map import SpatialMap, SPATIAL_MAP_VERSION
from src.brain.directed_learning import DirectedLearning, DIRECTED_LEARNING_VERSION
from src.brain.episode_analyzer import EpisodeAnalyzer
from src.brain.strategy_adapter import StrategyAdapter
from src.brain.curiosity_hypothesis import CuriosityExplorer, HypothesisGenerator
from src.body.terrain import (
    TerrainConfig, generate_heightfield, inject_terrain, inject_terrain_geoms,
    terrain_type_from_scene, difficulty_from_scene, inject_ball, inject_wall,
    inject_light,
)

logger = logging.getLogger(__name__)


# === SNN DIAGNOSTICS (temporary, remove after debugging) ===
def diagnose_snn(creature, step):
    """Full SNN signal chain diagnosis."""
    snn = creature.snn
    n = snn.config.n_neurons
    pops = snn.populations

    print(f'\n{"="*70}')
    print(f'  SNN DIAGNOSIS — Step {step}')
    print(f'{"="*70}')

    # 1. Topology
    pop_sizes = {name: len(ids) for name, ids in pops.items()}
    print(f'  Topology: {n} total | {pop_sizes}')
    print(f'  hardware_sensors={creature._hardware_sensors} | '
          f'n_sensors={creature._n_sensor_channels} | '
          f'n_motors={creature._n_motors}')
    print(f'  qpos_offset={creature._qpos_offset} | '
          f'qvel_offset={creature._qvel_offset} | '
          f'motor_scale={getattr(creature, "motor_scale", "N/A")}')

    # 2. Sensor Input
    sensor_input = creature.get_sensor_input()
    si_nz = (sensor_input.abs() > 1e-6).sum().item()
    print(f'\n  SENSOR INPUT [{n}]:')
    print(f'    nonzero={si_nz}/{n} min={sensor_input.min().item():.4f} '
          f'max={sensor_input.max().item():.4f}')
    for pname in ['input', 'motor_hidden', 'output']:
        ids = pops.get(pname, [])
        if len(ids) > 0:
            vals = sensor_input[ids]
            nz = (vals.abs() > 1e-6).sum().item()
            print(f'    {pname:20s}: nonzero={nz}/{len(ids)} '
                  f'max={vals.max().item():.4f}')
    inp_ids = pops.get('input', [])
    if len(inp_ids) > 0:
        first20 = sensor_input[inp_ids[:20]].tolist()
        print(f'    First 20 input: {[f"{v:.3f}" for v in first20]}')

    # 3. Membrane Potentials
    V = snn.V
    u = snn._u
    print(f'\n  MEMBRANE V & RECOVERY u:')
    for pname, ids in pops.items():
        if len(ids) > 0 and pname != 'mossy_fibers':
            Vp = V[ids]; up = u[ids]
            print(f'    {pname:20s}: V [{Vp.min().item():7.1f}, {Vp.max().item():7.1f}] '
                  f'mean={Vp.mean().item():7.1f} | u mean={up.mean().item():7.1f}')

    # 4. Spike threshold proximity
    print(f'\n  THRESHOLD PROXIMITY (Izh fires at V>=30):')
    for pname in ['input', 'motor_hidden', 'output', 'granule_cells', 'dcn']:
        ids = pops.get(pname, [])
        if len(ids) > 0:
            Vp = V[ids]
            at_rest = ((Vp > -70) & (Vp < -60)).sum().item()
            rising = (Vp > -20).sum().item()
            spiking = (Vp >= 30).sum().item()
            print(f'    {pname:20s}: rest={at_rest} rising={rising} spiking={spiking}')

    # 5. Accumulated Spikes
    acc = getattr(creature, '_accumulated_spikes', None)
    if acc is not None:
        print(f'\n  SPIKES (last frame, {creature.SNN_SUBSTEPS} substeps):')
        for pname, ids in pops.items():
            if len(ids) > 0 and pname != 'mossy_fibers':
                ps = acc[ids].sum().item()
                rate = ps / (len(ids) * creature.SNN_SUBSTEPS) if ps > 0 else 0
                print(f'    {pname:20s}: {ps:6.0f} spikes '
                      f'(rate={rate:.4f}/neuron/substep)')

    # 6. Connectivity per pathway
    print(f'\n  CONNECTIVITY ({snn._n_synapses} synapses):')
    if snn._weight_values is not None:
        wv = snn._weight_values
        idx = snn._weight_indices
        for src_n, tgt_n in [('input','motor_hidden'), ('input','granule_cells'),
                             ('motor_hidden','output'), ('motor_hidden','motor_hidden'),
                             ('dcn','output'), ('granule_cells','output')]:
            src_ids = pops.get(src_n, [])
            tgt_ids = pops.get(tgt_n, [])
            if len(src_ids) > 0 and len(tgt_ids) > 0:
                src_s = set(src_ids.tolist()) if torch.is_tensor(src_ids) else set(src_ids)
                tgt_s = set(tgt_ids.tolist()) if torch.is_tensor(tgt_ids) else set(tgt_ids)
                mask = torch.zeros(idx.shape[1], dtype=torch.bool)
                for i in range(idx.shape[1]):
                    if idx[0,i].item() in src_s and idx[1,i].item() in tgt_s:
                        mask[i] = True
                nc = mask.sum().item()
                if nc > 0:
                    pw = wv[mask]
                    print(f'    {src_n}->{tgt_n}: {nc} syn '
                          f'w=[{pw.min().item():.3f},{pw.max().item():.3f}] '
                          f'abs_mean={pw.abs().mean().item():.3f}')
                else:
                    print(f'    {src_n}->{tgt_n}: NO CONNECTIONS!')

    # 7. Tonic current bug check
    tonic = getattr(snn, '_hidden_tonic_current', 0.0)
    has_hidden = 'hidden' in pops
    has_mh = 'motor_hidden' in pops
    print(f'\n  TONIC CURRENT: {tonic:.4f}')
    print(f'    pop "hidden" exists: {has_hidden}')
    print(f'    pop "motor_hidden" exists: {has_mh}')
    if not has_hidden and has_mh and tonic > 0:
        print(f'    >>> BUG: tonic={tonic} set but code checks for "hidden"!')
        print(f'    >>> motor_hidden gets ZERO tonic current!')

    # 8. Neuromodulation
    ne = snn.neuromod_levels.get('ne', 0.0)
    da = snn.neuromod_levels.get('da', 0.0)
    print(f'\n  NEUROMOD: DA={da:.3f} NE={ne:.3f}')

    # 9. Critical analysis
    si_max = sensor_input.max().item()
    print(f'\n  CRITICAL:')
    print(f'    max sensor_input={si_max:.4f} -> after *10 = {si_max*10:.1f} mV')
    print(f'    Izh RS at rest: dV = -3 + I   (need I > 3 mV for dV > 0)')
    print(f'    Input neurons: direct I={si_max*10:.1f} mV -> should fire')
    print(f'    Motor_hidden: synaptic only (w=0.5-1.5 * 10 = 5-15 mV/spike)')
    print(f'{"="*70}\n')
# === END SNN DIAGNOSTICS ===


def resolve_creature_paths(creature_name: str, xml_arg: str):
    """
    Resolve creature file paths from the creatures/ registry.

    Search order for XML:
      1. Explicit --xml argument (if not default)
      2. creatures/{name}/scene_mhflocke.xml (Go2 / Menagerie models)
      3. creatures/{name}/creature.xml
      4. editor/creatures/{name}_creature.xml (legacy)
      5. Fall back to --xml default

    Search order for CPG config:
      1. creatures/{name}/cpg_config.json
      2. checkpoints/{name}/cpg_config.json (legacy)
      3. None (use defaults)

    Returns:
        (xml_path, cpg_config_path_or_None, profile_or_None)
    """
    name_lower = creature_name.lower()
    default_xml = 'creatures/dm_quadruped/creature.xml'

    # --- XML ---
    if xml_arg != default_xml and os.path.exists(xml_arg):
        xml_path = xml_arg
    elif os.path.exists(f'creatures/{name_lower}/scene_mhflocke.xml'):
        # Menagerie / external MJCF with <include> — must use from_xml_path
        xml_path = f'creatures/{name_lower}/scene_mhflocke.xml'
    elif os.path.exists(f'creatures/{name_lower}/creature.xml'):
        xml_path = f'creatures/{name_lower}/creature.xml'
    elif os.path.exists(f'editor/creatures/{name_lower}_creature.xml'):
        xml_path = f'editor/creatures/{name_lower}_creature.xml'
    else:
        xml_path = xml_arg

    # --- CPG Config ---
    cpg_config_path = None
    candidates = [
        f'creatures/{name_lower}/cpg_config.json',
        f'checkpoints/{name_lower}/cpg_config.json',
    ]
    for path in candidates:
        if os.path.exists(path):
            cpg_config_path = path
            break

    # --- Profile (Go2 etc.) ---
    profile = None
    profile_path = f'creatures/{name_lower}/profile.json'
    if os.path.exists(profile_path):
        with open(profile_path) as f:
            profile = json.load(f)

    return xml_path, cpg_config_path, profile


# Phase 0: Knowledge Engine
def acquire_knowledge(scene_text, creature_type='dog', use_llm=True):
    try:
        from src.bridge.llm_bridge import TaskParser
        from src.bridge.understand import UnderstandEngine
    except ImportError:
        TaskParser = None
        UnderstandEngine = None
    from src.behavior.scene_instruction import SceneInstruction, SCENE_INSTRUCTIONS

    result = {'scene_instruction': None, 'terrain_config': None,
              'behaviors': [], 'understand_result': None, 'source': 'builtin'}

    # Fallback if bridge modules not available (public release)
    if TaskParser is None or UnderstandEngine is None:
        print('  Bridge modules not available — using builtin defaults')
        terrain_type = terrain_type_from_scene(scene_text)
        difficulty = difficulty_from_scene(scene_text)
        terrain_cfg = TerrainConfig(terrain_type=terrain_type, difficulty=difficulty)
        result['terrain_config'] = terrain_cfg
        si = SceneInstruction(text=scene_text,
                              description=f'Default: {scene_text}',
                              drive_biases={'exploration': 0.7, 'play': 0.5},
                              behavior_weights={'walk': 1.0, 'trot': 0.6})
        result['scene_instruction'] = si
        print(f'  Terrain: {terrain_type} (difficulty={difficulty:.2f})')
        return result

    parser = TaskParser()
    task = parser.parse(scene_text)
    print(f'  TaskParser: type={task.task_type.value} '
          f'env={task.environment_hints} diff={task.difficulty:.2f} '
          f'conf={task.confidence:.2f}')

    llm_adapter = None
    if use_llm:
        try:
            from src.utils.config import LLM_API_KEYS
            from src.llm.llm_adapter import MultiLLMAdapter
            llm_adapter = MultiLLMAdapter(keys=LLM_API_KEYS)
            if llm_adapter.enabled:
                stats = llm_adapter.get_statistics()
                active = [p['name'] for p in stats['providers'] if p['enabled']]
                print(f'  LLM: {len(active)} providers active: {", ".join(active)}')
            else:
                print(f'  LLM: no API keys configured, using builtin knowledge')
                llm_adapter = None
        except Exception as e:
            print(f'  LLM: init failed ({e}), using builtin knowledge')
            llm_adapter = None

    # dm_quadruped IS a dog — all knowledge/behavior lookup uses 'dog'
    knowledge_type = 'dog'

    engine = UnderstandEngine(llm_adapter=llm_adapter)
    understand = engine.understand(task, creature_type=knowledge_type)
    result['understand_result'] = understand
    result['behaviors'] = understand.behaviors
    result['source'] = understand.source

    print(f'  Knowledge: {len(understand.behaviors)} behaviors (source: {understand.source})')
    for b in understand.behaviors[:5]:
        print(f'    - {b.name} (p={b.priority:.1f}, drive={b.drive}): {b.description}')

    env_name = task.environment_hints[0] if task.environment_hints else ''
    preset = SCENE_INSTRUCTIONS.get(env_name)
    if preset:
        result['scene_instruction'] = preset
        print(f'  Scene: preset "{env_name}"')
    else:
        drive_biases = {}
        behavior_weights = {}
        for b in understand.behaviors:
            drive_biases[b.drive] = max(drive_biases.get(b.drive, 0.0), b.priority)
            behavior_weights[b.name] = b.priority
        si = SceneInstruction(text=scene_text,
                              description=f'Auto-generated from: {scene_text}',
                              drive_biases=drive_biases,
                              behavior_weights=behavior_weights)
        result['scene_instruction'] = si
        print(f'  Scene: auto-generated (drives: {drive_biases})')

    terrain_type = terrain_type_from_scene(scene_text)
    difficulty = difficulty_from_scene(scene_text)
    if task.difficulty > 0.5 and task.confidence > 0.5:
        difficulty = task.difficulty * 0.8
    terrain_cfg = TerrainConfig(terrain_type=terrain_type, difficulty=difficulty)
    result['terrain_config'] = terrain_cfg
    print(f'  Terrain: {terrain_type} (difficulty={difficulty:.2f})')

    try:
        from src.behavior.behavior_knowledge import BehaviorKnowledge
        bk = BehaviorKnowledge(creature_type=knowledge_type)
        injected = engine.inject_into_behavior_knowledge(understand, bk)
        if injected > 0:
            print(f'  Injected {injected} new behaviors into BehaviorKnowledge')
    except Exception as e:
        logger.debug(f'BehaviorKnowledge injection skipped: {e}')

    return result


def validate_morphology(xml_path, timestep=0.005):
    import re
    result = {'passed': False, 'errors': [], 'warnings': []}
    if not os.path.exists(xml_path):
        result['errors'].append(f'XML not found: {xml_path}')
        return result
    try:
        # Try from_xml_path first (handles <include>, meshdir, etc.)
        try:
            model = mujoco.MjModel.from_xml_path(xml_path)
        except Exception:
            # Fallback: load as string (legacy creatures without <include>)
            with open(xml_path, encoding='utf-8') as f:
                xml = f.read()
            xml = re.sub(r'timestep="[0-9.]+"', f'timestep="{timestep}"', xml)
            model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
    except Exception as e:
        result['errors'].append(f'XML parse error: {e}')
        return result
    result['n_actuators'] = model.nu
    mujoco.mj_forward(model, data)
    result['init_height'] = round(float(data.qpos[2]), 4)
    result['passed'] = len(result['errors']) == 0
    return result


def patch_xml_timestep(xml_path, new_timestep=0.005):
    import re
    with open(xml_path, encoding='utf-8') as f:
        xml = f.read()
    return re.sub(r'timestep="[0-9.]+"', f'timestep="{new_timestep}"', xml)


def inject_head_sensor(scene_xml, scene_path, pid, mass=0.010,
                       pos=(0.0330, 0.0084, 0.0049), site_name='us_mount'):
    """Mount an ultrasonic rangefinder on the front of the head.

    Marc's Bittle carries a Petoi RUS-04 on the head with the neck servo unplugged
    and the head mechanically fixed. That is a modification of ONE robot, so it
    must not reach creatures/bittle/bittle.xml, which is shared with the public
    bittle-mujoco repo and has to keep describing a stock Bittle X.

    Unlike the neck lock this cannot be a patch on the loaded model: sites and
    sensors have to exist at compile time. And it cannot be a patch on the scene
    string either, because scene_mhflocke.xml only <include>s bittle.xml -- the
    head body is not in the string. So: patch a temp COPY of bittle.xml, point the
    include at it, and let the caller delete both temp files.

    Geometry, measured with scripts/measure_head_mount.py and probe_head_wall.py at
    neck angle 0:
      - the head's collision mesh reaches 96.0 mm ahead of the TORSO origin, and
        the head body origin sits 55.7 mm ahead of it, so the front of the head is
        at head-local x = +40.3 mm. That is where the sensor goes.
      - do NOT use the 55.8 mm that geom_aabb reports for the same face. That box
        is axis-aligned in the geom's local frame and overstates the reach by
        15.5 mm (LESSONS_LEARNED 32). Placing the site there floats it in the air
        in front of the snout, and every reading comes back 15 mm too short.
      - at neck 0 the head frame is exactly the identity, so head-local +X is world
        forward and the site's zaxis is (1, 0, 0). Verified level to 0.00 deg.
      - default y = +17.2 mm puts the sensor on the BODY centreline. The head's
        bounding box is not symmetric (local y from -22.1 to +38.9), so its centre
        would sit 26 mm off. For a beam under 15 degrees that difference is
        irrelevant, but the choice should be deliberate rather than accidental.

    THE NECK MUST BE LOCKED for any of this to mean anything. Free, the head sits
    at -0.48 rad, which points the beam 23.7 degrees off the body axis.

    The mass rides on its own massless-geom child body at the mount point rather
    than being added to the head's inertial, which sits at the head origin 56 mm
    further back. No joint, so no new DOF and no qpos shift.

    KNOWN DIVERGENCE FROM THE REAL SENSOR, deliberately not modelled here:
      - MuJoCo's rangefinder is a single ray. The RUS-04 returns the nearest echo
        within a cone of about 15 degrees, so it sees thin obstacles a ray misses.
        The simulation is therefore the more BLIND of the two.
      - A real ultrasonic sensor loses the echo on surfaces angled beyond roughly
        30 degrees and reports maximum range instead of a wall. A ray always hits.
      Both belong with the --honest-* family (#301) rather than in this function.

    Returns (patched_scene_xml, temp_bittle_path).
    """
    import re   # imported locally, matching the two functions above

    m = re.search(r'<include\s+file="([^"]*bittle\.xml)"\s*/>', scene_xml)
    if not m:
        raise RuntimeError('inject_head_sensor: no <include ... bittle.xml> in the scene')
    inc_rel = m.group(1)
    scene_dir = os.path.dirname(scene_path)
    bittle_path = os.path.join(scene_dir, inc_rel)
    with open(bittle_path, encoding='utf-8') as f:
        bittle = f.read()

    # A thin box, 40 x 20 x 15 mm, is close enough to an RUS-04 board with its
    # bracket. Point masses with 1e-9 inertia and 10 g are numerically unpleasant.
    ix = mass / 12.0 * (0.020 ** 2 + 0.015 ** 2)
    iy = mass / 12.0 * (0.040 ** 2 + 0.015 ** 2)
    iz = mass / 12.0 * (0.040 ** 2 + 0.020 ** 2)

    anchor = ('<geom pos="-0.055711 0.017155 -0.060327" type="mesh" mesh="head__1"'
              ' class="collision"/>')
    if bittle.count(anchor) != 1:
        raise RuntimeError('inject_head_sensor: head collision geom not found exactly once '
                           '-- has bittle.xml changed?')
    block = (anchor + '\n'
             f'              <body name="us_sensor" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}">\n'
             f'                <inertial pos="0 0 0" mass="{mass}"'
             f' diaginertia="{ix:.4e} {iy:.4e} {iz:.4e}"/>\n'
             f'                <geom name="us_body" type="box" size="0.0050 0.0200 0.0110"'
             f' pos="0 0 0" class="visual" rgba="0.15 0.15 0.18 1"/>\n'
             f'                <geom name="us_eye_l" type="cylinder" size="0.0080 0.0035"'
             f' pos="0.0035 0.0085 0" euler="0 1.5708 0" class="visual"'
             f' rgba="0.75 0.75 0.78 1"/>\n'
             f'                <geom name="us_eye_r" type="cylinder" size="0.0080 0.0035"'
             f' pos="0.0035 -0.0085 0" euler="0 1.5708 0" class="visual"'
             f' rgba="0.75 0.75 0.78 1"/>\n'
             f'                <site name="{site_name}" size="0.002" zaxis="1 0 0"'
             f' rgba="0.9 0.2 0.2 1"/>\n'
             f'              </body>')
    bittle = bittle.replace(anchor, block)

    if '</sensor>' not in bittle:
        raise RuntimeError('inject_head_sensor: no <sensor> section in bittle.xml')
    bittle = bittle.replace(
        '</sensor>',
        f'    <rangefinder name="ultrasonic" site="{site_name}"/>\n  </sensor>', 1)

    tmp_name = f'_train_temp_bittle_{pid}.xml'
    tmp_path = os.path.join(os.path.dirname(bittle_path), tmp_name)
    with open(tmp_path, 'w', encoding='utf-8') as f:
        f.write(bittle)

    # Rewrite the include to the temp copy, keeping whatever relative prefix the
    # original had.
    inc_dir = os.path.dirname(inc_rel)
    new_rel = (inc_dir + '/' + tmp_name) if inc_dir else tmp_name
    scene_xml = scene_xml.replace(m.group(0), f'<include file="{new_rel}"/>')
    return scene_xml, tmp_path


def lock_neck_joint(model, data, angle=0.0):
    """Freeze neck_joint at `angle` in the LOADED model. Marc's Bittle has the neck
    servo disconnected, so the head is mechanically fixed; the stock model lets it
    swing within +-0.5 rad.

    This is a HARDWARE MODIFICATION of one specific robot, not a model fix, so it
    never touches creatures/bittle/bittle.xml -- that file is shared with the
    public bittle-mujoco repo and must keep describing a stock Bittle X. Same
    approach as --joint-range: patch the loaded model, leave the XML alone.

    NOT done as an XML string patch, for a concrete reason: scene_mhflocke.xml
    only <include>s bittle.xml, so neither the joint nor the keyframe appears in
    the string the trainer patches.

    Three edits, all needed:
      1. jnt_range -> [angle, angle], so the limit constraint pins the joint.
      2. The stand keyframe's neck value -> angle. It ships at -0.48 rad, close to
         the -0.5 limit, which cocks the head about 27 degrees to one side. Left
         alone, every keyframe reset would place the joint outside the new range.
      3. qpos of the live state, for the same reason.

    The DOF is kept rather than removed: dropping it would shorten qpos by one and
    shift every index behind it, and qpos offsets are assumed in several places.

    Measured consequence at angle 0 (scripts/probe_head_wall.py): the head reaches
    96.0 mm ahead of the torso origin instead of 102.0 mm at the shipped keyframe
    value, so a head-on stop moves from torso x 0.148 to 0.154. Physics change,
    needs its own baseline.

    Returns the joint's qpos address. Raises RuntimeError if the joint is absent --
    a silent no-op would look exactly like a working lock.
    """
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'neck_joint')
    if jid < 0:
        raise RuntimeError('lock_neck_joint: neck_joint not in model')
    lo, hi = float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])
    if not (lo - 1e-9 <= angle <= hi + 1e-9):
        raise RuntimeError(f'lock_neck_joint: angle {angle} outside limits {lo}..{hi}')

    qadr = int(model.jnt_qposadr[jid])
    shipped = float(model.key_qpos[0, qadr]) if model.nkey > 0 else float('nan')

    model.jnt_range[jid] = [angle, angle]
    model.jnt_limited[jid] = 1
    for k in range(model.nkey):
        model.key_qpos[k, qadr] = angle
    data.qpos[qadr] = angle
    mujoco.mj_forward(model, data)

    print(f'  Neck locked at {angle:+.3f} rad (was free {lo:+.2f}..{hi:+.2f},'
          f' keyframe shipped {shipped:+.3f}) -- hardware mod, XML untouched')
    return qadr


class CourseIntegral:
    """Plain integral controller against a steady turn, the comparison for the course zone (#425).

    steer = -KI x (angle turned so far), limited like stride steering. While held it keeps
    its last value, as the frozen zone keeps its weights.
    """
    LIMIT = 0.6

    def __init__(self, ki):
        self.ki, self.steer, self.held = float(ki), 0.0, False

    def update(self, yaw_rate, dt):
        if not self.held:
            self.steer = max(-self.LIMIT, min(self.LIMIT, self.steer - self.ki * yaw_rate * dt))
        return self.steer


def restore_servo_gain(model, interventions):
    """Undo every --servo-gain in the MuJoCo model. Returns the number of servos."""
    weak = [i for i in interventions if i['type'] == 'servo_gain']
    for i in reversed(weak):              # the same servo may have been weakened twice
        model.actuator_gainprm[i['actuator'], 0] = i['kp_before']
        model.actuator_biasprm[i['actuator'], :3] = i['biasprm_before']
    return len(weak)


class CompetenceGate:
    """Lowers the stroke of the innate gait while the body stays upright (Issue #45).

    The value is called actor_competence, but it measures time upright and nothing else: it does
    not ask whether the network learned or helped. An untrained, frozen network reaches 1.0 in the
    same 2000 steps (#462). It is no evidence of learning, and nothing takes over the stroke that
    the gait gives up. The hardware bridge has no such gate (--no-competence-gate).
    
    v0.6.0: Pure IMU gate. Only uses signals available on real hardware:
    upright (from IMU accelerometer) and fall detection. No velocity,
    no world position — the real robot doesn't have those.
    
    Biology: Motor competence in neonates is assessed by postural
    stability. A foal that stands steadily is ready to walk.
    The vestibular system (= IMU) is the primary feedback.
    
    Logic:
    - Upright and not fallen → competence grows
    - Fallen → competence shrinks (fast)
    - Not upright but not fallen → competence shrinks (slow)
    - CPG weight decreases as competence increases
    """

    def __init__(self, grow_rate=0.0002, shrink_rate=0.0003,
                 cpg_min=0.40, cpg_max=0.9, upright_threshold=0.6,
                 stability_window=1000, **kwargs):
        self.grow_rate = grow_rate
        self.shrink_rate = shrink_rate
        self.cpg_min = cpg_min
        self.cpg_max = cpg_max
        self.upright_threshold = upright_threshold
        self.actor_competence = 0.0
        self.cpg_weight = cpg_max
        # Stability tracking
        self.stability_window = stability_window
        self._recent_falls = 0
        self._window_step = 0
        self._fall_rate = 0.0        # falls per 1000 steps
        self._upright_ema = 1.0      # smoothed upright value
        # Keep for backward compat but unused in gate logic
        self.vel_ema = 0.0
        self.speed_threshold = kwargs.get('speed_threshold', 0.0)

    def update(self, step, vel_mps, is_fallen, upright=1.0):
        # Track upright EMA (IMU-derived, available on real hardware)
        self._upright_ema = self._upright_ema * 0.995 + upright * 0.005
        
        # Track fall rate in sliding window
        self._window_step += 1
        if is_fallen:
            self._recent_falls += 1
        if self._window_step >= self.stability_window:
            self._fall_rate = self._recent_falls / (self.stability_window / 1000.0)
            self._recent_falls = 0
            self._window_step = 0

        # Keep vel_ema updated for logging only (not used in gate logic)
        self.vel_ema = self.vel_ema * 0.99 + vel_mps * 0.01

        if is_fallen:
            # Fallen: fast shrink
            self.actor_competence = max(0.0, self.actor_competence - self.shrink_rate * 5)
            self._recompute_cpg()
            return
        
        # Pure IMU gate: only upright stability matters
        is_upright = upright > self.upright_threshold
        is_stable = self._fall_rate < 5.0 and self._upright_ema > self.upright_threshold
        
        if is_upright and is_stable:
            # Standing stably: competence grows
            self.actor_competence = min(1.0, self.actor_competence + self.grow_rate)
        elif is_upright:
            # Momentarily upright but recent instability: slow growth
            self.actor_competence = min(1.0, self.actor_competence + self.grow_rate * 0.3)
        else:
            # Not upright, not fallen (tilted, sliding): mild shrink
            self.actor_competence = max(0.0, self.actor_competence - self.shrink_rate)
        
        self._recompute_cpg()
    
    def _recompute_cpg(self):
        """CPG weight from actor competence. Higher competence = less CPG."""
        self.cpg_weight = max(self.cpg_min,
                              self.cpg_max - self.actor_competence * (self.cpg_max - self.cpg_min))

    def get_cpg_weight(self):
        return self.cpg_weight

    def get_stats(self):
        is_stable = self._fall_rate < 5.0 and self._upright_ema > self.upright_threshold
        return {'actor_competence': self.actor_competence, 'cpg_weight': self.cpg_weight,
                'vel_ema': self.vel_ema, 'fall_rate': self._fall_rate,
                'upright_ema': self._upright_ema, 'is_stable': is_stable}


def main():
    main._ball_ep = 0  # Ball episode counter (persists across resets)
    main._ball_stage = 0  # Curriculum stage (Issue #86)
    main._ball_best_dist = 99.0  # Best ball distance in current stage
    # Ball curriculum: start close and centered, progressively harder
    main._ball_positions = [
        (1.5, 0.0, 0.12),   # Stage 0: straight ahead, easy
        (2.0, 0.5, 0.12),   # Stage 1: slight lateral (~14°)
        (2.5, 1.0, 0.12),   # Stage 2: moderate (~22°)
        (3.0, 1.5, 0.12),   # Stage 3: significant (~27°)
        (3.0, 2.0, 0.12),   # Stage 4: original position (~34°)
    ]
    parser = argparse.ArgumentParser(description=f'MH-FLOCKE v{_PACKAGE_VERSION}')
    parser.add_argument('--scene', type=str, default='walk on hilly grassland',
                        help="Text that names the terrain and the task, e.g. 'flat' or 'walk on hilly grassland'.")
    parser.add_argument('--steps', type=int, default=200000,
                        help='Control steps of the run.')
    parser.add_argument('--xml', type=str, default='creatures/dm_quadruped/creature.xml',
                        help='MJCF model to use instead of the one in the folder of --creature-name.')
    parser.add_argument('--log-every', type=int, default=1000,
                        help='Steps between two lines of the console and two full FLOG frames.')
    parser.add_argument('--record-interval', type=int, default=10,
                        help='Cadence (steps) for logging the body POSE (qpos/qvel) used for MuJoCo '
                             'replay in render_bittle. Default 10 (~20 Hz, bit-identical). Set 1 for '
                             'smooth render-quality playback (denser FLOG; dynamics unchanged).')
    parser.add_argument('--coord-reward-weight', type=float, default=0.0,
                        help='Increment b (#208): weight of buffered IMU gait-band coordination '
                             'reward (acc_x+pitch concentration over ~2000-step rolling buffer). '
                             '0.0 = OFF (bit-identical baseline).')
    parser.add_argument('--block-aversion-weight', type=float, default=0.0,
                        help='#213/#206: weight of the INTRINSIC block-aversion term — a persistent '
                             'yaw-scrub (rolling yaw_rate std) added to vestibular_discomfort so that '
                             'being stuck against a wall becomes intrinsically aversive. NOT external '
                             'reward and NOT a hardcoded turn: it only makes the blocked state '
                             'unpleasant; the existing R-STDP/drive machinery must LEARN that turning '
                             'reduces it. 0.0 = OFF (bit-identical baseline).')
    parser.add_argument('--block-aversion-window', type=int, default=200,
                        help='Rolling window (steps) for the yaw-scrub block signal (default 200).')
    parser.add_argument('--imu-obstacle', action='store_true',
                        help='Blind-IMU obstacle avoidance via Run-and-Tumble (#108 RT): the IMU '
                             'block signal drives a discrete RUN (straight, full gait = kwkF) -> '
                             'SNIFF (evaluate block_aversion) -> TUMBLE (committed turn at full gait '
                             '= kwkL) cycle, mirroring the chemotaxis state machine. Replaces the '
                             'continuous throttle+bias reflex that traps the robot in slow-turn '
                             'limbo. No external reward (intrinsic). Default OFF (bit-identical).')
    parser.add_argument('--imu-ob-run', type=int, default=60,
                        help='Run-and-Tumble: straight RUN length (steps) between block evaluations (default 60).')
    parser.add_argument('--imu-ob-tumble', type=int, default=40,
                        help='Run-and-Tumble: committed TUMBLE (turn) length in steps (default 40).')
    parser.add_argument('--imu-ob-turn-gain', type=float, default=1.0,
                        help='Run-and-Tumble: committed turn steering magnitude during TUMBLE (kwkL strength, default 1.0).')
    parser.add_argument('--imu-ob-block-on', type=float, default=0.45,
                        help='Run-and-Tumble: block_aversion at a SNIFF above which the robot tumbles (default 0.45).')
    parser.add_argument('--joint-range', type=float, default=0.0,
                        help='TEST HOOK (21.08.2026): widen every hinge JOINT range to '
                             '+/- this value in radians, plus the matching actuator '
                             'ctrlrange, patched into the LOADED model in memory. '
                             'bittle.xml is shared with bittle-mujoco, the Godot viewer '
                             'and mhflocke, so nothing on disk is touched. '
                             'WHY: the MJCF gives the shoulders range="-1.5708 1.6" and '
                             'the knees "-1.22173 1.5708", about +/-90 deg, while '
                             "OpenCat's own angleLimit table allows -200..80 deg on the "
                             'front legs and -80..200 on the rear. Measured against the '
                             'gait tables: vtL (turn in place) has 52 values past the '
                             'model limit, trF has 12, gpF 29 -- so part of every stride '
                             'and most of the in-place turn is clipped away before it '
                             'reaches the joints. The fall-recovery behaviour rc does not '
                             'work at all under the model limit and works immediately '
                             'above it. 0.0 = off = bit-identical. Runs using this are NOT '
                             'comparable to runs without it, and this is a DIAGNOSTIC -- '
                             'the real fix is measuring the servo range and correcting '
                             'the MJCF.')
    parser.add_argument('--foot-torsion', type=float, default=0.0,
                        help='Test hook (15.08.2026): raise contact condim from 3 to 4 and set '
                             'torsional friction to this value, patched into the LOADED model in '
                             'memory. bittle.xml is shared with bittle-mujoco, the Godot viewer and '
                             'mhflocke, so nothing on disk is touched. Under condim=3 MuJoCo ignores '
                             'torsional friction entirely, so a trot can only turn via asymmetric '
                             'stride length -- a candidate for the 34 deg heading ceiling. Try 0.2. '
                             '0.0 = off = bit-identical. Runs using this are NOT comparable to runs '
                             'without it.')
    parser.add_argument('--imu-ob-side', type=str, default='fixed',
                        choices=['fixed', 'danger'],
                        help="Run-and-Tumble: WHICH WAY the committed tumble turns (Log #270). "
                             "'fixed' = the original constant gain, always the same direction "
                             "regardless of where the wall is. 'danger' = latch the geometric "
                             "evasion side (_danger_side) at tumble start, so the state machine "
                             "and the geometry add instead of cancelling. Evidence for the "
                             "change: under 'fixed', danger_steer opposed ob_steer in 90.8%% of "
                             "tumble frames, and removing danger_steer made the heading WORSE "
                             "(32.1 -> 17.4 deg) while tripling the summed command -- the "
                             "constant direction was wrong and danger_steer was correcting it. "
                             "Needs --danger-steer-weight > 0 to have a side to read. Default "
                             "'fixed' keeps earlier runs bit-identical.")
    parser.add_argument('--imu-ob-reverse', type=str, default='on',
                        choices=['on', 'off', 'signed', 'inplace', 'backgait'],
                        help="Run-and-Tumble: what the gait does during TUMBLE (Log #267/#269). "
                             "'on' = original, freq_scale flipped negative to unjam (kbk). "
                             "'signed' = same, plus mirrored steering. BOTH are refuted: playing "
                             "the turn table backwards produces almost NO rotation either way "
                             "(5.3 and 6.7 deg against 32.1 deg for 'off'), because a backwards "
                             "wkL is not a turn. "
                             "'off' = leave the gait alone; best measured so far. "
                             "'inplace' = switch the gait to vtF for the tumble, so gait_blend "
                             "reaches vtL -- OpenCat's turn-on-the-spot table. No forward thrust, "
                             "hence no restoring moment from the wall. "
                             "'backgait' = switch to bkF, so gait_blend reaches bkL -- OpenCat's "
                             "own backing-up-while-turning table, which is what 'back off and turn "
                             "away' actually means. Default 'on' keeps earlier runs bit-identical.")
    parser.add_argument('--honest-obstacle', action='store_true',
                        help='Sim-to-real (#301 A3): drop the rangefinder. '
                             'sensor_data["obstacle_distance"] is computed from the known wall '
                             'geometry and feeds both the cerebellar climbing-fibre path and a '
                             'reward of -15 below 0.15 m, graded out to 0.30 m. A hardware Bittle '
                             'has no distance sensor at all -- this channel never fires on it. '
                             'With the flag the value is forced to -1 (nothing measured), which '
                             'also removes the reward, because the reward is gated on it. '
                             'Expect the robot to walk into the wall: today it keeps 0.18 m away '
                             'from a face at 0.25 m and logs zero contact frames, which is why '
                             'the blocked detector had nothing to detect. OFF = bit-identical.')
    parser.add_argument('--honest-block-radius', type=float, default=0.02,
                        help='Blocked detector (#304), Nav2 SimpleProgressChecker pattern: the '
                             'minimum distance the robot must cover to count as progressing (m), '
                             'measured on its OWN map position, not the truth. Nav2 ships 0.5 m '
                             'in 10 s for wheeled robots; the Bittle covers about 0.01 m/s, so '
                             '0.02 m in 10 s is the equivalent scale.')
    parser.add_argument('--honest-block-seconds', type=float, default=10.0,
                        help='Blocked detector: time allowed to cover that distance before the '
                             'robot counts as stuck. Larger gives slow manoeuvres more room but '
                             'delays detection; smaller catches it sooner but interrupts valid '
                             'slow movement.')
    parser.add_argument('--honest-block-angle', type=float, default=0.35,
                        help='Blocked detector: rotation that also counts as progress (rad, '
                             'about 20 deg). From Nav2 PoseProgressChecker. Without it a robot '
                             'turning in place counts as stuck -- which the Bittle does often.')
    parser.add_argument('--honest-block-cycles', type=float, default=4.0,
                        help='Blocked detector (#304): window length in GAIT CYCLES over which '
                             'to compare the distance the robot believes it covered against the '
                             'distance the gait commanded. In cycles, not steps, because the '
                             'cycle lasts 591 steps in one run and 617 in another, so a fixed '
                             'step count measures different amounts of locomotion. Validated at '
                             '2 and 4 cycles on two configurations: hit rates 85.2 / 84.1 and '
                             '39.3 / 98.7 percent at a 10 percent false-positive rate, null test '
                             'p95 around 11-14, offset test decaying to zero beyond the window. '
                             '4 cycles is the more robust of the two.')
    parser.add_argument('--honest-block-ratio', type=float, default=0.35,
                        help='Blocked detector: believed distance over commanded distance below '
                             'which the window counts as blocked. Not calibrated from a sweep '
                             'yet -- the validation used a percentile threshold per run, which a '
                             'live robot cannot do. Start here and measure.')
    parser.add_argument('--honest-map', action='store_true',
                        help='Sim-to-real (#301 B1): advance the SpatialMap from estimated '
                             'motion instead of qpos. Two replacements, because the map needs '
                             'both: the forward step becomes the leg-odometry estimate, and the '
                             'heading becomes the INTEGRATED yaw rate from the IMU instead of the '
                             'quaternion. Yaw integration drifts and has no absolute reference on '
                             'a magnetometer-less IMU -- that drift is the point, it is what '
                             'brain_pos_error is supposed to measure. Today the map is fed the '
                             'truth, so the error compares the truth with itself and stays small. '
                             'Both headings are always logged (yaw_true, yaw_est). OFF = '
                             'bit-identical.')
    parser.add_argument('--honest-velocity', action='store_true',
                        help='Sim-to-real (#301 A1): feed the brain an ESTIMATED forward '
                             'velocity from leg odometry instead of the true one from qpos. '
                             'vel_mps is the root privileged input -- it reaches the SNN as a '
                             'sensor channel, the competence gate, the stuck detector and the '
                             'reward. The estimate is stride(cpg_weight) x gait cycles per '
                             'second: the controller knows its own phase and weight, and the '
                             'stride is calibrated once and stored, as it would be on hardware. '
                             'Both values are ALWAYS logged (vel_mps, vel_est), so any run shows '
                             'the error. OFF = bit-identical.')
    parser.add_argument('--stride-mm', type=float, default=15.7,
                        help='Leg odometry: stride per gait cycle at CPG weight 0, in mm. '
                             'Measured 44.45 mm at weight 0.40 and 80.34 mm at 0.90, which gives '
                             '15.7 + 71.8 x weight. Two points define a line, so this is a '
                             'starting value, not a settled constant.')
    parser.add_argument('--stride-mm-per-weight', type=float, default=71.8,
                        help='Leg odometry: additional stride per unit of CPG weight, in mm. '
                             'The actor damps the CPG, so the stride follows the weight.')
    parser.add_argument('--honest-odometry', action='store_true',
                        help='Sim-to-real honesty (#298): drive the wall-memory landmark from '
                             'IMU-only signals instead of privileged sim state. Replaces the '
                             '_stuck_truth trigger (windowed qpos displacement) with a collapse of '
                             'the gravity-removed accelerometer energy while the gait is driving, '
                             'and drops the _at_wall_zone guard, which tests cur_x against the '
                             'known wall coordinate and has no hardware equivalent. OFF = '
                             'bit-identical. The honest trigger is ALWAYS computed and logged as '
                             'stuck_honest, so a default-off run already shows how well it tracks '
                             'the privileged one.')
    parser.add_argument('--honest-stuck-frac', type=float, default=0.5,
                        help='Honest stuck trigger: fraction of the running baseline that the '
                             'dynamic accelerometer energy must fall below to count as contact. '
                             'Relative, not absolute, because the units depend on gait and scale.')
    parser.add_argument('--imu-ob-backup', type=int, default=0,
                        help='Run-and-Tumble: number of steps to BACK OFF (bkF, no steering) '
                             'between SNIFF and TUMBLE. 0 = off = bit-identical (original '
                             'SNIFF -> TUMBLE). Measured 28.08.2026: the front chassis geom '
                             '(front__1, x=+0.0617) touches the wall while the torso origin is '
                             'still 6.3 cm short, so the robot is pinned and cannot rotate -- the '
                             'heading stalls at 35.5 deg. Rotating the front corner clear needs '
                             'roughly 10 mm of clearance. --imu-ob-reverse already reverses DURING '
                             'the tumble, but only for imu_ob_tumble steps (default 40), which is '
                             'about a millimetre. This separates the two: back off first, with its '
                             'own duration, then turn.')
    parser.add_argument('--wall-memory-weight', type=float, default=0.0,
                        help='Task #84 step 2: weight of the anticipatory boundary-aversion term '
                             'added to block_aversion when near a remembered DANGER landmark (the '
                             'wall, anchored once at first contact in step 1). Reuses the existing '
                             'aversion+Run-and-Tumble machinery: in the canonical run (--imu-obstacle) '
                             'it makes the existing tumble fire EARLIER (anticipatory turn-away); with '
                             '--block-aversion-weight>0 it ALSO feeds the intrinsic learn signal. '
                             '0.0 = OFF (bit-identical). SCAFFOLD: the landmark geometry is read from '
                             'the dead-reckoned map (privileged vel_mps/cur_x); HW-honest IMU odometry '
                             'is the named follow-up.')
    parser.add_argument('--wall-memory-radius', type=float, default=0.25,
                        help='Task #84 step 2: anticipation radius (m) for the remembered-danger term; '
                             'aversion ramps from 0 at this distance to max at the landmark.')
    parser.add_argument('--danger-steer-weight', type=float, default=0.0,
                        help='Task #84 step 4: the missing ACTOR. Steps 1-3 all produce a SIGNAL '
                             '(block_aversion, wall_mem, curiosity) but the only thing that ever turns '
                             'the body is the Run-and-Tumble SNIFF -- a discrete check every ~40 steps. '
                             'Between SNIFFs the remembered wall has no path to the motor at all. This '
                             'term adds a quiet, CONTINUOUS away-from-danger steering bias straight into '
                             '_cpg_steering whenever a remembered DANGER landmark sits ahead and close. '
                             'It is neither reward nor curiosity -- it is a drive, and it acts every step. '
                             'Magnitude is constant (this weight), shaped only by proximity x aheadness. '
                             'Applied BEFORE the efference-copy buffer, so the yaw it generates is '
                             'subtracted out of block_aversion and cannot be mistaken for wall scrub. '
                             '0.0 = OFF (bit-identical). Suggested first probe: 0.15-0.30.')
    parser.add_argument('--danger-steer-radius', type=float, default=0.35,
                        help='Task #84 step 4: radius (m) within which the away-from-danger drive acts. '
                             'Slightly wider than --wall-memory-radius by default, so the body starts '
                             'drifting away before the aversion signal itself peaks.')
    parser.add_argument('--steering-mode', choices=('offset', 'gait_blend', 'stride'), default='offset',
                        help='Task #92: HOW a steering command turns the body (OpenCat creatures only). '
                             "'offset' (default) is the legacy path: a static bias on the shoulder joints. "
                             'Measured in isolation (knowledge #271): ~4 deg/s of steering span at full '
                             'lock, against a gait that drifts 2.84 deg/s on its own with no command. The '
                             'command is smaller than the drift it has to fight -- effectively inert. The '
                             'reason is structural: a trot turns by taking LONGER STRIDES on the outside '
                             'of the curve, and an offset to the rest pose leaves stride length symmetric. '
                             "'gait_blend' blends the whole stride toward OpenCat's own turning table "
                             '(trF -> trL, mirrored for right turns). Measured: 13.6 deg/s of span, 3.4x '
                             'the legacy path, and bit-identical to it at zero steering. Those tables come '
                             'from the OpenCat firmware, so this also works on the real Bittle. '
                             "'stride' makes the steps longer on the outside of the curve and "
                             'shorter on the inside (#421), limited to 0.6; forward gaits only, '
                             'not tried on the real Bittle. '
                             'Every recorded run predating task #92 used offset, which is why it stays '
                             'the default -- but no wall-avoidance mechanism can work with it.')
    parser.add_argument('--steering-constant', type=float, default=0.0,
                        help='Task #92/#94 DIAGNOSTIC: inject a constant steering command into '
                             '_cpg_steering every step (added AFTER all reflex/danger terms), so the '
                             'isolated turn test has a stimulus with no wall present. +left / -right, '
                             'magnitude ~0..1 (clamped by the controller). 0.0 = OFF (bit-identical). '
                             'This is a measurement scaffold, NOT a control mechanism -- it lets '
                             'analyze_turn_test.py measure the real deg/s that gait_blend produces.')
    parser.add_argument('--steer-undamped', type=float, default=0.0,
                        help='Task #92/#94 FIX: re-apply the pure turning component of gait_blend '
                             'UNDAMPED in apply_motor_output, so the steer survives the '
                             'cpg_weight*pd_scale damping that shrinks a 7.41 deg/s turn to ~1. '
                             'The forward gait stays damped (stability); only the turn-only delta '
                             'is added back at this weight. Needs --steering-mode gait_blend. '
                             '0.0 = OFF (bit-identical). First probe ~0.6 (fills the missing 60%%); '
                             'tune with analyze_turn_test.py. Joint deltas only -> HW-portable.')
    parser.add_argument('--curiosity-steer-weight', type=float, default=0.0,
                        help='Task #96 Weg 2: intrinsic curiosity steering. Every step, the SpatialMap '
                             'says which way the least-visited (unexplored) space lies '
                             '(direction_to_unexplored); this term steers the body that way, scaled by '
                             'the CuriosityExplorer drive (bored/high-PE = turn more) and by how '
                             'one-sided the novelty is. NOT external reward and NOT a hardcoded turn: '
                             'the robot turns toward where the world is still unknown. Wall avoidance '
                             'falls out for free -- behind a wall there is nothing new, so the vector '
                             'points away. Added into _cpg_steering; use with --steer-undamped so it '
                             'actually turns the body. 0.0 = OFF (bit-identical). First probe ~0.3-0.5.')
    parser.add_argument('--curiosity-steer-radius', type=float, default=2.0,
                        help='Task #96: radius (m) the unexplored-direction scan covers (default 2.0).')
    parser.add_argument('--wall-distance', type=float, default=0.0,
                        help='Override wall X distance in meters when scene contains a wall '
                             '(0.0 = use scene default 0.8/1.5/3.0). Used for the stuck/wall test.')
    parser.add_argument('--ob-source', dest='ob_source', choices=('imu', 'rangefinder'),
                        default='imu',
                        help='What triggers a TUMBLE at a SNIFF. "imu" (default) = the block '
                             'variance, as measured in #267/#269/#270 -- bit-identical to '
                             'earlier runs. "rangefinder" = the real distance from the head '
                             'sensor (#311), which needs --head-sensor. The rest of the cycle '
                             'is unchanged either way.')
    parser.add_argument('--ob-range-on', dest='ob_range_on', type=float, default=0.20,
                        help='With --ob-source rangefinder: distance in metres at or below '
                             'which a SNIFF commits to a turn (default 0.20). For scale: the '
                             'sensor sits at the tip of the snout, so this is clearance ahead '
                             'of the nose, and the wall penalty starts at 0.15.')
    parser.add_argument('--keep-patched-xml', dest='keep_patched_xml', action='store_true',
                        help='Do not delete the temporary patched model files at the end '
                             'of the run. Needed for rendering: the ultrasonic sensor and '
                             'the fixed neck exist only in the patched copy, so a viewer '
                             'that builds its rig from the unpatched scene shows a robot '
                             'without the sensor while the caption says it has one. Point '
                             'mjcf2rig.py at the kept file instead.')
    parser.add_argument('--head-sensor', dest='head_sensor', nargs='?', type=float,
                        const=0.010, default=None,
                        help='Mount an ultrasonic rangefinder (named "ultrasonic") on the '
                             'front of the head, with this mass in kg (default 0.010 = the '
                             'RUS-04 with its bracket). Requires --lock-neck to be '
                             'meaningful: with a free neck the head sits 23.7 deg off the '
                             'body axis. Patches a temp copy of bittle.xml; the shared file '
                             'is untouched.')
    parser.add_argument('--head-sensor-pos', dest='head_sensor_pos', type=float, nargs=3,
                        default=[0.0330, 0.0084, 0.0049], metavar=('X', 'Y', 'Z'),
                        help='Mount point in the head body frame, metres. Default puts the '
                             'board on the snout: x just behind the front of the head mesh, '
                             'y and z at the centre of the head\'s own bounding box. Note '
                             'this is NOT the geom_aabb front face, which overstates the '
                             'reach by 15.5 mm.')
    parser.add_argument('--lock-neck', dest='lock_neck', nargs='?', type=float,
                        const=0.0, default=None,
                        help='Freeze neck_joint at this angle in rad (default 0.0 = straight '
                             'ahead) to match the real robot, whose neck servo is '
                             'disconnected. The stock model leaves the joint free within '
                             '+-0.5 rad and the stand keyframe sets it to -0.48. Runtime '
                             'patch only; bittle.xml is untouched. Omit for the stock model.')
    parser.add_argument('--no-wall-reset', dest='no_wall_reset', action='store_true',
                        help='Do not teleport-reset on wall contact (Issue #103) — robot stays '
                             'blocked against the wall. For continuous learning / the wall test.')
    parser.add_argument('--timestep', type=float, default=0.005,
                        help='Physics timestep in seconds.')
    parser.add_argument('--snn-substeps', type=int, default=3,
                        help='Substeps of the spiking network per control step.')
    parser.add_argument('--no-flog', action='store_true',
                        help='Write no training_log.bin.')
    parser.add_argument('--dashboard', action='store_true',
        help='Live dashboard: push the real flog_data dict to the ws://localhost:5001 '
             'broadcaster (dashboard_views #61) for src/viz/sim_live.html. Default OFF = '
             'bit-identical. Live cadence follows --log-every (use 1 for a smooth view); '
             'needs FLOG on and `pip install websockets`. Pure observability, no SNN change.')
    parser.add_argument('--no-cerebellum', action='store_true',
                        help='Run without the cerebellum.')
    parser.add_argument('--no-terrain', action='store_true',
                        help='Flat floor, whatever --scene says.')
    parser.add_argument('--no-llm', action='store_true',
                        help='Do not ask a language model about the scene, use the built-in knowledge.')
    parser.add_argument('--no-drives', action='store_true', help='Disable autonomous drive loop')
    parser.add_argument('--no-sensory', action='store_true', help='Disable sensory environment (no scent/sound)')
    parser.add_argument('--phototaxis', action='store_true',
                        help='Use light-based navigation instead of scent (camera bilateral brightness)')
    parser.add_argument('--drift-profile', type=str, default=None,
                        help='Path to hardware drift profile JSON (e.g. creatures/freenove/drift_profiles/measured_marc_01.json)')
    parser.add_argument('--difficulty', type=float, default=None,
                        help='Difficulty of the terrain, 0 to 1. Default: from the scene.')
    parser.add_argument('--pci-interval', type=int, default=500,
                        help='Steps between two measurements of the PCI.')
    parser.add_argument('--resume', type=str, default=None,
                        help='Checkpoint to continue from.')
    parser.add_argument('--fresh', action='store_true',
                        help='Skip loading brain.pt — start with completely fresh SNN + cognitive state')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--skip-morph-check', action='store_true',
                        help='Do not check the MJCF model (actuators, height) before the run.')
    parser.add_argument('--creature-name', type=str, default='Mogli',
                        help='Folder in creatures/ with the model and profile.json.')
    parser.add_argument('--auto-reset', type=int, default=0,
                        help='Auto-reset after N consecutive fallen steps (0=disabled, 500=recommended for Go2). '
                             'Biology: mother helps fallen pup. SNN/cerebellum weights preserved.')
    parser.add_argument('--n-hidden', type=int, default=None,
                        help='Number of hidden neurons in SNN. Default: from profile.json or 1000. '
                             'Freenove: 172, Go2: 1000+')
    parser.add_argument('--input-encoding', choices=['gauss', 'linear'], default='gauss',
                        help='Input current code for --hardware-sensors (logbook #312). '
                             'gauss = rate_encode, unchanged default. linear = monotonic current '
                             'per channel that keeps the sign of the CPG phase and maps joint '
                             'angles over the actuator range, so the knee no longer clips. '
                             'Changes what the SNN sees: not comparable to gauss runs.')
    parser.add_argument('--snn-motor-path', choices=['off', 'add'], default='off',
                        help='Logbook #318: in simulation the decoded SNN output layer (the '
                             'pathway R-STDP trains) is passed to the cerebellum and ignored, '
                             'so it never reached the joints. add = add it to the cerebellar '
                             'correction before motor_scale, as both hardware bridges do. '
                             'off = unchanged default.')
    parser.add_argument('--snn-motor-weight', type=float, default=1.0,
                        help='Weight of the R-STDP output in --snn-motor-path add.')
    parser.add_argument('--snn-io', choices=['sim', 'hardware'], default='sim',
                        help='Logbook #318: hardware = encode the SNN input and decode its '
                             'output exactly like the Bittle bridge (src/brain/snn_io.py, the '
                             'same code the bridge calls): commanded joint angles, values as '
                             'direct current with sign, push-pull per step, ramped in, always '
                             'added to the joints. Overrides --input-encoding, --snn-decoder and '
                             '--snn-motor-path. Needs --hardware-sensors. sim = unchanged.')
    parser.add_argument('--cb-leg-map', choices=['legacy', 'bittle'], default='legacy',
                        help='Logbook #323: climbing-fibre joint mapping of the cerebellum. '
                             'legacy = by list position (on the Bittle: roll error -> front/rear '
                             'shoulders, pitch error -> right/left knees, i.e. each moves the other '
                             'axis). bittle = roll -> knees right/left, pitch -> knees front/rear, '
                             'as measured with scripts/probe_joint_to_attitude.py.')
    parser.add_argument('--cb-output', choices=['legacy', 'pf'], default='legacy',
                        help='Logbook #324: PkC output to the DCN. legacy = apical + calcium + '
                             'soma, so every climbing-fibre pulse kicks the joints and the rebound '
                             'kicks them back (20 Hz). pf = learned parallel-fibre drive only; '
                             'calcium still gates plasticity.')
    parser.add_argument('--cb-output-gain', type=float, default=1.0,
                        help='Logbook #329: multiplies the cerebellar corrections before the '
                             'clip. With --cb-output pf the learned gait-locked correction '
                             'plateaus at ~0.0025 rad; 1.0 = unchanged.')
    parser.add_argument('--cb-highpass-steps', type=float, default=0.0,
                        help='Logbook #330: subtract a slow moving average (time constant in '
                             'control steps) from each joint\'s cerebellar correction, so a static '
                             'offset cannot act; keep it well above the gait period (~480). '
                             '0 = off.')
    parser.add_argument('--servo-offset', action='append', default=[], metavar='IDX:DEG',
                        help='17.10.2026: simulated servo calibration error. Shifts the zero of '
                             'position actuator IDX by DEG degrees in the MJCF model '
                             '(actuator_biasprm[0] += kp * rad); commands and joint sensors are '
                             'unchanged, only the servo holds the wrong angle. Repeatable. '
                             'Bittle order: 0 RF_sh 1 RF_kn 2 LF_sh 3 LF_kn 4 RR_sh 5 RR_kn '
                             '6 LR_sh 7 LR_kn.')
    parser.add_argument('--servo-gain', action='append', default=[], metavar='IDX:FACTOR',
                        help='17.10.2026: simulated weak servo. Scales the stiffness (kp) of '
                             'position actuator IDX by FACTOR in the MJCF model (gainprm[0] and '
                             'biasprm[1]; a servo offset is kept). Repeatable. Bittle order as '
                             'for --servo-offset.')
    parser.add_argument('--servo-gain-until', type=int, default=0, metavar='N',
                        help='Logbook #425: the servos of --servo-gain get their full strength '
                             'back at step N. 0 = never.')
    parser.add_argument('--course-integral', type=float, default=0.0, metavar='KI',
                        help='Logbook #425, comparison only: a plain integral controller on the '
                             'gyro yaw rate steers against a turn, KI in steering units per rad. '
                             'Not a brain, not together with --cb-course. 0 = off.')
    # 29.11.2026 (logbook #363): cerebellar course zone. A separate pair of
    # Purkinje groups (turn left / turn right), taught by a climbing fibre from
    # the gait-cycle average of the yaw rate; its output steers the CPG. Needs
    # --steering-mode gait_blend (offset is inert, #282). Default off.
    parser.add_argument('--cb-course', action='store_true',
                        help='Cerebellar course zone: learned steering against a steady drift '
                             '(locomotor adaptation, #363). Needs --steering-mode gait_blend or stride.')
    parser.add_argument('--cb-course-rule', choices=('legacy', 'balanced'), default='legacy',
                        help="Course zone learning rule. 'balanced' (#416): spontaneous climbing-fibre "
                             'rate of 1 Hz, moved up or down by the error, LTP and LTD cancel at rest. '
                             'The parallel-fibre drive is small, so it needs a gain of about 30.')
    parser.add_argument('--cb-course-efference', type=float, default=0.0, metavar='K',
                        help='Course zone, rule balanced (#428): yaw rate in rad/s that the creature '
                             'expects per unit of its own deliberate steering. Taken off the error, so '
                             'turns it wants are not unlearned. 0 = off.')
    parser.add_argument('--cb-course-gain', type=float, default=1.0,
                        help='Course zone: DCN difference -> steering command (default 1.0).')
    parser.add_argument('--cb-course-tau', type=float, default=480.0,
                        help='Course zone: yaw-rate average in control steps (default 480).')
    parser.add_argument('--cb-course-lr', type=float, default=1.0,
                        help='Course zone: multiplier on the cerebellar LTD/LTP rates (default 1.0).')
    # 29.11.2026 (logbook #360/#361): goal-directed heading reward.
    # r = -K * e * w, e = yaw minus the goal heading (wrapped), w = yaw rate.
    # This is d/dt(-K/2 * e^2): positive while the heading error shrinks,
    # negative while it grows. Immediate (every step), signed, and blind to the
    # cause of a drift. Added to the learning signal on top of the intrinsic
    # blend. Default 0.0 -> bit-identical. Tested 29.11.: no effect (#361).
    parser.add_argument('--heading-reward', type=float, default=0.0,
                        help='Goal-directed heading reward gain K (default 0 = off).')
    parser.add_argument('--heading-reward-start', type=int, default=500,
                        help='Control step at which the goal heading is taken (default 500).')
    parser.add_argument('--heading-reward-sham', action='store_true',
                        help='Control: random sign on the heading reward every step '
                             '(same magnitude, no information).')
    parser.add_argument('--vestibular-yaw-threshold', type=float, default=0.3,
                        help='17.10.2026: yaw rate (rad/s) above which vestibular discomfort '
                             'starts. Default 0.3 (17 deg/s) = unchanged; a drift of ~2.5 deg/s '
                             '(0.044 rad/s) is invisible to it.')
    parser.add_argument('--vestibular-yaw-gain', type=float, default=2.0,
                        help='17.10.2026: discomfort per rad/s above the threshold. Default 2.0.')
    parser.add_argument('--vestibular-yaw-tau', type=float, default=0.0,
                        help='17.10.2026: EMA time constant (control steps) of the yaw rate used '
                             'for vestibular discomfort, so the trot wobble averages out. '
                             '0 = momentary rate (unchanged).')
    parser.add_argument('--rstdp-causal', action='store_true',
                        help='Logbook #339: causal STDP timing in the eligibility '
                             '(SNNConfig.stdp_causal). Default off = the old, anti-causal sign.')
    parser.add_argument('--rstdp-w-max', type=float, default=1.0,
                        help='Logbook #340/#341: bound of R-STDP weights; with '
                             '--rstdp-w-max-mh-out only on motor_hidden -> output. Default 1.0.')
    parser.add_argument('--rstdp-w-max-mh-out', action='store_true',
                        help='apply --rstdp-w-max only to motor_hidden -> output (#341)')
    parser.add_argument('--mh-tonic', type=float, default=0.0,
                        help='Logbook #341 (--snn-io hardware): constant current on '
                             'motor_hidden; 0.5 gives ~1.5 %% activity. Default 0.')
    parser.add_argument('--snn-io-full-scale', type=float, default=1.0,
                        help='Logbook #341 (--snn-io hardware): spike fraction per substep '
                             'that counts as full correction in the push-pull decoder; 0.2 = '
                             'reachable for Izhikevich. Default 1.0 = unchanged.')
    parser.add_argument('--cb-attitude-only', action='store_true',
                        help='Logbook #333 (requires --cb-leg-map bittle): climbing fibres only '
                             'from attitude errors (roll, pitch, lateral, vestibular, height); '
                             'forward-model, yaw, velocity and obstacle CF off; cerebellar '
                             'corrections only on the knees.')
    parser.add_argument('--cb-cf-sign', type=float, choices=[1.0, -1.0], default=1.0,
                        help='--cb-leg-map bittle: which way a climbing fibre turns into a joint '
                             'correction is tested, not derived; +1 or -1.')
    parser.add_argument('--snn-io-encoding', choices=['raw', 'unsigned', 'onoff'], default='raw',
                        help='--snn-io hardware: input code. raw = exactly the bridge. unsigned = '
                             'every channel in [0, 1] (signed phase/IMU via (v+1)/2, joints over '
                             '+-2.6 rad), logbook #322. onoff = rest is silence, positive halves '
                             'on channels 8-12, negative halves on the empty channels 14-18 '
                             '(snn_io.encode_onoff_bittle, logbook #325).')
    parser.add_argument('--snn-io-gain', type=float, default=1.0,
                        help='--snn-io-encoding unsigned/onoff: current gain on all channels '
                             '(1.0 = bridge scale).')
    parser.add_argument('--snn-io-ramp-s', type=float, default=40.0,
                        help='--snn-io hardware: seconds of body time until the SNN correction '
                             'reaches full size (bridge: 200 steps at ~5 Hz = ~40 s).')
    parser.add_argument('--symmetric-output-init', action='store_true',
                        help='Logbook #318: at start, equalise the summed excitatory and '
                             'inhibitory weights from input and granule cells into mirrored '
                             'output neurons (bilateral joint pairs). Both projections are '
                             'protected from R-STDP, so their birth asymmetry otherwise stays '
                             'for the whole run. Default off.')
    parser.add_argument('--freeze-weights', nargs='?', const='all', default=None, choices=['all', 'snn', 'cerebellum'],
                        help='Logbook #376: control group. All connections of the controlling '
                             'network keep their value for the whole run: SNN weights and '
                             'synapses, cerebellar PF-PkC and course weights, learned gains of '
                             'the olive. Checked by a checksum. World model, memory, '
                             'neuromodulators and the competence gate still adapt. With snn or cerebellum '
                             'only that part is held and the other one learns (#462).')
    parser.add_argument('--same-start', action='store_true',
                        help='Control experiments (#462): apply the bounds of the first learning step before the '
                             'run, as --freeze-weights does, so that learning and frozen runs start '
                             'from identical weights. Check the first checksum of both runs.')
    parser.add_argument('--freeze-weights-at', type=int, default=0, metavar='N',
                        help='Logbook #425: learn until step N, then hold every connection as '
                             '--freeze-weights does. Shows what was stored. 0 = off.')
    parser.add_argument('--synaptic-scaling', action='store_true',
                        help='Logbook #318: after each R-STDP step, scale the summed '
                             'excitatory and the summed inhibitory input from motor_hidden '
                             'to every output neuron to a common target (Turrigiano-type '
                             'homeostatic scaling). Stops R-STDP from pulling mirror-pair '
                             'outputs apart; relative weights are kept. Default off.')
    parser.add_argument('--snn-decoder', choices=['step', 'ema'], default='step',
                        help='SNN motor readout (logbook #312). step = push-pull of one control '
                             'step divided by substeps, unchanged default (needs 1000 Hz for '
                             'ctrl=1). ema = moving average over --snn-decoder-tau control steps, '
                             'divided by --snn-decoder-rref. Changes the SNN authority on the '
                             'joints: not comparable to step runs.')
    parser.add_argument('--snn-decoder-tau', type=float, default=30.0,
                        help='EMA time constant of --snn-decoder ema, in control steps.')
    parser.add_argument('--snn-decoder-rref', type=float, default=0.05,
                        help='Reference rate (spikes per neuron per substep) that maps to '
                             '|ctrl| = 1 in --snn-decoder ema.')
    parser.add_argument('--hardware-sensors', action='store_true',
                        help='Use hardware-matched sensor encoding (Bridge v2.5 layout). '
                             'Only channels available on real hardware: 12 servo + 2 CPG + 4 IMU. '
                             'Required for sim-to-real brain transfer.')
    parser.add_argument('--no-vision', action='store_true',
                        help='Disable visual heading/distance sensor channels. '
                             'Use for robots without camera/vision sensor.')
    parser.add_argument('--neural-cpg', action='store_true',
                        help='Use Mogli Oscillator (SNN half-center CPG) instead of '
                             'mathematical SpinalCPG.')
    parser.add_argument('--no-competence-gate', dest='no_competence_gate',
                        action='store_true',
                        help='Pin cpg_weight=1.0 (disable the CompetenceGate fade). '
                             'CPG/OpenCat gait then runs at FULL amplitude with '
                             'SNN/cerebellum corrections added on top -- identical in '
                             'form to the hardware bridge. A/B control for the '
                             'sim-cm-vs-hardware-m discrepancy (known_issue #60).')
    parser.add_argument('--no-balance', dest='no_balance',
                        action='store_true',
                        help='Disable the OpenCatBalance controller (IMU->servo '
                             'corrections) in simulation. Mirrors the hardware '
                             'bridge with balance OFF (gb). A/B control for the '
                             'sim ~38deg roll vs hardware ~10deg roll gap '
                             '(Task #51, known_issue #60).')
    parser.add_argument('--no-bilateral-symmetry', dest='no_bilateral_symmetry',
                        action='store_true',
                        help='Do not average MH->Output weights between bilateral leg '
                             'pairs at init (Issue #145). That averaging was added '
                             'against drift, but it sets the network\'s starting left/'
                             'right asymmetry to exactly zero -- and a turn IS that '
                             'asymmetry. Off = random init kept, so the network has '
                             'something to amplify. Expect drift to return; the question '
                             'is how it compares to the steering gained.')
    parser.add_argument('--legacy-cerebellum', action='store_true',
                        help='Disable Izhikevich on cerebellum AND allow R-STDP on '
                             'cerebellar weights. Reproduces v0.4.3 Go2 paper results '
                             '(45.15m, 0 falls). Use with --creature-name go2.')
    parser.add_argument('--leg-damage', type=str, default='',
                        choices=['', 'FL', 'FR', 'RL', 'RR'],
                        help='Disable one leg (zero its actuators). Biology: leg injury.')
    parser.add_argument('--pin-base-at', type=int, default=-1,
                        help='DIAGNOSTIC: from this step, viscously lock the base x/y '
                             'translation (true "wedged" stuck; legs keep gaiting). '
                             '-1 = off. Observation-only test for accel stuck detection.')
    parser.add_argument('--leg-damage-at', type=int, default=0,
                        help='Step at which leg damage occurs (0=from start). '
                             'Biology: injury during locomotion. The creature must '
                             'detect the change and adapt autonomously.')
    parser.add_argument('--reward-blend', type=float, default=0.0,
                        help='Baby-KI reward blend: 0.0 = pure intrinsic (default), '
                             '1.0 = pure external (v0.4.3 behavior). '
                             '0.1 = 10%% external + 90%% intrinsic (Stufe 1).')
    parser.add_argument('--snn-motor-scale', type=float, default=None,
                        help='How strongly the SNN overlays the CPG pattern on the '
                             'motors (creature.motor_scale). Default None = 0.3 '
                             '(unchanged => bit-identical). This is the LAST untested '
                             'link in the learning chain (26.07.2026): substrate, '
                             'reward, modulator and eligibility were all measured and '
                             'repaired without any behavioural change, so the open '
                             'question is whether the SNN reaches the motors at all. '
                             'Raising this is a direct test; 0.0 disables the SNN '
                             'overlay entirely (control: does behaviour change AT ALL?).')
    parser.add_argument('--eligibility-decay', type=float, default=None,
                        help='Own decay for the ELIGIBILITY trace, per SNN step. '
                             'Default None = same as the STDP trace (0.95) => '
                             'bit-identical. Finding 26.07.2026: one constant served '
                             'two biologically distinct roles -- the coincidence '
                             'window (~20 ms) and the reward-waiting window (0.3-2 s, '
                             'Yagishita 2014). At 0.95 with --snn-substeps 10 the '
                             'half-life is ~1.35 control steps, so delayed reward is '
                             'structurally unlearnable. 0.999 gives ~693 SNN steps.')
    parser.add_argument('--eligibility-consume', type=float, default=None,
                        help='Factor the eligibility is multiplied by after each '
                             'apply_rstdp (default 0.3). 1.0 = reward does not consume '
                             'the trace. Default None = unchanged => bit-identical.')
    parser.add_argument('--pe-blend', type=float, default=None,
                        help='Weight of the prediction error in the R-STDP learning '
                             'signal: combined = (1-w)*R + w*(-PE). Default None = '
                             'config value 0.9 (unchanged => bit-identical). Measured '
                             '26.07.2026: the PE branch fires 98.7%% of calls and '
                             'contributes 70.8%% of the signal magnitude, so the '
                             'intrinsic drives (curiosity, empowerment, vestibular, '
                             'proprioception) barely shape learning. Lower w gives them '
                             'more weight; w=0 learns from R alone.')
    parser.add_argument('--reward-baseline', action='store_true',
                        help='Schultz 1997: modulate R-STDP with the DEVIATION from '
                             'expected reward instead of the raw value. Measured '
                             '25.07.2026: R has mean +0.68 (min -0.16), so the raw '
                             'modulator is positive >90%% of the time and dw is almost '
                             'always positive -- every active synapse is strengthened '
                             'regardless of its contribution, i.e. reward-modulated '
                             'learning degenerates into plain Hebbian potentiation. '
                             'Subtracting a running expectation makes the modulator '
                             'zero-mean: better than expected strengthens, worse '
                             'weakens. Default OFF => bit-identical.')
    parser.add_argument('--reward-baseline-alpha', type=float, default=0.01,
                        help='EMA rate for the reward expectation (default 0.01, i.e. '
                             'time constant ~100 R-STDP calls). Only used with '
                             '--reward-baseline.')
    parser.add_argument('--empowerment-weight', type=float, default=None,
                        help="Override CognitiveBrain empowerment_weight_intrinsic (the "
                             "weight of empowerment in the intrinsic-reward sum). Default "
                             "None = config value (unchanged => bit-identical). Set 0 to "
                             "drop empowerment from R for the A/B (#230). Changes r when "
                             "set => behaviour A/B, not a bit-identical regression.")
    parser.add_argument('--curiosity-learning-progress', action='store_true',
                        help='Lever C (Task #84): switch the CuriosityDrive from rewarding raw '
                             'prediction-error surprise to rewarding learning PROGRESS (error '
                             'decreasing). Unlearnable chaos (a wall the world-model cannot '
                             'predict) stops being rewarded -> stops being a magnet. Default off '
                             '=> bit-identical. Changes behaviour when set => A/B, not a regression.')
    parser.add_argument('--curiosity-lp-scale', type=float, default=1.0,
                        help='Lever C: scale of the learning-progress reward (default 1.0).')
    parser.add_argument('--range-input', action='store_true',
                        help='Four extra SNN inputs tuned to ultrasonic distances (#432). Needs '
                             '--head-sensor, --lock-neck, --hardware-sensors and --snn-io hardware '
                             '--snn-io-encoding onoff.')
    parser.add_argument('--obstacle-course', default='', metavar='TRAIN:TEST',
                        help='Boxes appear one after the other in front of the robot (#434): TRAIN '
                             'approaches with learning, then TEST with the avoidance zone held. The '
                             'run ends after the last one. Needs --head-sensor and --lock-neck.')
    parser.add_argument('--avoid', choices=('off', 'learn', 'random', 'fixed'), default='off',
                        help='What turns the robot before the emergency reflex on the obstacle course: '
                             'learn = cerebellar zone taught by the reflex, random = same zone with '
                             'lessons at random times, fixed = always below 0.60 m, off = nothing.')
    parser.add_argument('--avoid-lr', type=float, default=3.0, help='Learning rate of the avoidance zone.')
    parser.add_argument('--avoid-gain', type=float, default=100.0, help='Output gain of the avoidance zone.')
    parser.add_argument('--avoid-olive', type=float, default=0.1,
                        help='Nucleo-olivary inhibition: unneeded avoidance fades. 0 = off.')
    parser.add_argument('--centres', choices=('off', 'on'), default='off',
                        help='Target map and selection (#440): curiosity, play and learned fear decide '
                             'where the robot goes and which one thing it does. Replaces the tempo of the '
                             'drive loop and the smell reflex. Needs --head-sensor, --lock-neck and '
                             '--steering-mode stride.')
    parser.add_argument('--centres-without', default='', metavar='PART[,PART]',
                        help='Leave out parts of --centres: curiosity, play, fear, habituation, selection, frustration.')
    parser.add_argument('--yard', action='store_true',
                        help='Play yard (#440): walls, boxes, scent spots, objects and a ball; one YARD '
                             'line per minute. Needs --head-sensor and --lock-neck.')
    _WIRES = ('boredom', 'neuromod', 'distance', 'window', 'behaviours', 'planner',
              'serotonin', 'golgi', 'progress', 'hypotheses', 'skills', 'others',
              'body', 'prediction', 'attention', 'concepts', 'units', 'forward', 'needs', 'sleep', 'self',
              'limbs', 'slopes', 'nuclei', 'experience', 'tempo')
    parser.add_argument('--wake-minutes', type=float, default=10.0,
                        help='--wire sleep: world minutes until a quiet animal is tired (default 10; moving makes tired sooner).')
    parser.add_argument('--sleep-minutes', type=float, default=1.5, help='--wire sleep: world minutes of a sleep (default 1.5).')
    parser.add_argument('--wire', default='', metavar='LIST',
                        help='Connect outputs that nobody read (#447), comma separated or all: ' + ', '.join(_WIRES))
    parser.add_argument('--centres-memory', nargs='?', const='', default=None, metavar='FILE',
                        help='Place memory for --centres on (#445): map, remembered things, surprise, planned '
                             'ways, learned liking. With FILE it is loaded if there, and saved every 10 s of life.')
    parser.add_argument('--yard-renew', type=float, default=0.0, metavar='SECONDS',
                        help='Play yard: every so many seconds one object is exchanged for a new one (#445).')
    parser.add_argument('--plasticity-genome', default='', metavar='FILE',
                        help='Learning rule from a genome: JSON with fields of PlasticityGenome (evolved_plasticity.py).')
    parser.add_argument('--honest-body', action='store_true',
                        help='Sim-to-real (#453): nothing about the body that the real Bittle cannot feel. Its servos report no '
                             'position (see --joint-feedback), so the brain knows only its own commands, as on the bridge: no limb '
                             'monitor, no forward model of the joints, the gait is rated by the inertial sensor. No height, no sideways '
                             'speed, a fall is a tilt. Bittle with --hardware-sensors only.')
    parser.add_argument('--joint-feedback', action='store_true',
                        help='With --honest-body: the servos do report their position (#454), as on a robot with feedback '
                             'servos. Limb monitor and forward model of the joints are on. Without it the profile of the '
                             'robot decides (src/body/bittle.py, FEELS); the Bittle has none.')
    parser.add_argument('--whole', action='store_true',
                        help='The whole animal (#451): --wire all, --centres on --centres-memory --steering-mode stride '
                             '--head-sensor --lock-neck and the cerebellar course zone as measured in #428. Bittle only.')
    args = parser.parse_args()
    if args.whole:
        args.wire, args.centres, args.steering_mode = args.wire or 'all', 'on', 'stride'
        args.centres_memory = args.centres_memory if args.centres_memory is not None else ''
        args.head_sensor = args.head_sensor if args.head_sensor is not None else parser.parse_args(['--head-sensor']).head_sensor
        args.lock_neck = args.lock_neck if args.lock_neck is not None else parser.parse_args(['--lock-neck']).lock_neck
        args.honest_body = True                          # the servos report nothing
        args.honest_velocity = args.honest_map = True      # speed and place from the own steps and the gyro, as on the real one (#301)
        if not args.cb_course:
            args.cb_course, args.cb_course_rule, args.cb_course_gain, args.cb_course_efference = True, 'balanced', 30.0, 0.17
    if args.honest_body and not (args.hardware_sensors and args.creature_name == 'bittle'):
        raise SystemExit('--honest-body is for --creature-name bittle with --hardware-sensors')
    if args.joint_feedback and not args.honest_body:
        raise SystemExit('--joint-feedback needs --honest-body or --whole')
    if args.honest_body:
        from src.body.bittle import FEELS
        args.joint_feedback = args.joint_feedback or 'joints' in FEELS
    _no_angles = args.honest_body and not args.joint_feedback      # the brain knows only what it told the servos
    if args.centres_memory is not None and args.centres != 'on':
        raise SystemExit('--centres-memory needs --centres on')
    if args.yard_renew < 0 or (args.yard_renew and not args.yard):
        raise SystemExit('--yard-renew needs --yard and a positive number of seconds')
    args.wire = sorted(_WIRES if args.wire == 'all' else {w for w in args.wire.split(',') if w})
    if set(args.wire) - set(_WIRES):
        raise SystemExit(f'--wire: unknown {sorted(set(args.wire) - set(_WIRES))}, there are {", ".join(_WIRES)}')
    if 'self' in args.wire and 'attention' not in args.wire:
        raise SystemExit('--wire self competes for attention: it needs attention, too')
    if args.no_drives and set(args.wire) & {'behaviours', 'planner'}:
        raise SystemExit('--wire behaviours and planner need the drive loop, not --no-drives')
    if args.centres == 'on' or args.yard:
        if args.head_sensor is None or args.lock_neck is None or args.obstacle_course or args.imu_obstacle:
            raise SystemExit('--centres and --yard need --head-sensor --lock-neck, and neither '
                             '--obstacle-course nor --imu-obstacle')
    if args.centres == 'on' and (args.steering_mode != 'stride' or args.no_drives):
        raise SystemExit('--centres on needs --steering-mode stride and the drives')
    if args.centres_without and args.centres != 'on':
        raise SystemExit('--centres-without needs --centres on')
    if args.range_input and not (args.head_sensor is not None and args.lock_neck is not None
                                 and args.hardware_sensors and args.snn_io == 'hardware'
                                 and args.snn_io_encoding == 'onoff'):
        raise SystemExit('--range-input needs --head-sensor --lock-neck --hardware-sensors '
                         '--snn-io hardware --snn-io-encoding onoff')
    if args.obstacle_course:
        try:
            args.obstacle_course = tuple(int(v) for v in args.obstacle_course.split(':'))
            _ok = len(args.obstacle_course) == 2 and min(args.obstacle_course) >= 0 and sum(args.obstacle_course) > 0
        except ValueError:
            _ok = False
        if not _ok:
            raise SystemExit('--obstacle-course needs TRAIN:TEST, for example 30:10')
        if args.head_sensor is None or args.lock_neck is None or args.imu_obstacle \
                or args.steering_mode != 'stride':
            raise SystemExit('--obstacle-course needs --head-sensor --lock-neck --steering-mode stride '
                             'and has its own reflex: not together with --imu-obstacle')
    if args.avoid != 'off' and not args.obstacle_course:
        raise SystemExit('--avoid needs --obstacle-course')
    if args.avoid in ('learn', 'random') and not args.range_input:
        raise SystemExit(f'--avoid {args.avoid} needs --range-input')
    if args.freeze_weights and args.freeze_weights_at:
        raise SystemExit('--freeze-weights already holds the weights from the start; '
                         '--freeze-weights-at would mean something else')
    if args.servo_gain_until and not args.servo_gain:
        raise SystemExit('--servo-gain-until needs --servo-gain')
    if args.course_integral and (args.cb_course or args.steering_mode == 'offset'):
        raise SystemExit('--course-integral is the comparison for --cb-course: use one of them, '
                         'with --steering-mode stride or gait_blend')
    for _flag, _at in (('--freeze-weights-at', args.freeze_weights_at),
                       ('--servo-gain-until', args.servo_gain_until)):
        if _at and not 0 < _at < args.steps:
            raise SystemExit(f'{_flag} {_at} lies outside the run of {args.steps} steps')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    total_steps = args.steps
    log_every = args.log_every
    # Reproducibility: same seed = same result, even on GPU
    seed = getattr(args, 'seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f'\n{"="*65}')
    print(f'  MH-FLOCKE -- Baby-KI v{_PACKAGE_VERSION} (train_baby {__version__})')
    print(f'  "Falling feels bad, moving feels good." The gait is innate.')
    _blend = args.reward_blend
    if _blend == 0.0:
        print(f'  Reward: PURE INTRINSIC (no external reward)')
    elif _blend == 1.0:
        print(f'  Reward: PURE EXTERNAL (v0.4.3 behavior)')
    else:
        print(f'  Reward: BLEND {_blend:.0%} external + {1.0-_blend:.0%} intrinsic')
    print(f'{"="*65}')
    print(f'  Scene: "{args.scene}"')
    print(f'  Steps: {total_steps:,}  Device: {device}')
    print(f'{"="*65}')

    # --- Resolve creature paths from creatures/ registry ---
    xml_path, cpg_config_path, profile = resolve_creature_paths(args.creature_name, args.xml)
    is_external_mjcf = xml_path.endswith('scene_mhflocke.xml')  # Go2 etc.
    print(f'\n  Creature: {args.creature_name}')
    print(f'  XML: {xml_path} ({"external MJCF" if is_external_mjcf else "inline"})')
    print(f'  CPG config: {cpg_config_path or "defaults (no evolved config found)"}')
    if profile:
        print(f'  Profile: {profile.get("n_joints", "?")} joints, '
              f'{profile.get("joints_per_leg", "?")} per leg, '
              f'standing_h={profile.get("standing_height", "?")}')
    # Go2 body name is 'base', dm_quadruped is '{name}_s0'
    root_body_name = profile.get('root_body', 'base') if profile else f'{args.creature_name.lower()}_s0'

    # --- Resolve n_hidden from CLI > profile > default ---
    n_hidden = args.n_hidden
    if n_hidden is None and profile and 'snn' in profile:
        n_hidden = profile['snn'].get('n_hidden', 1000)
    if n_hidden is None:
        n_hidden = 1000
    if args.hardware_sensors:
        print(f'  Hardware sensors: ON (Bridge v2.5 layout)')
    if args.no_vision:
        print(f'  Vision channels: DISABLED')
    print(f'  SNN hidden neurons: {n_hidden}')

    # Cerebellum mode flags
    _izh_cerebellum = not args.legacy_cerebellum
    _protect_cerebellum = not args.legacy_cerebellum
    _bilateral_symmetry = not getattr(args, 'no_bilateral_symmetry', False)
    if args.legacy_cerebellum:
        print(f'  Legacy cerebellum: ON (v0.4.3 compat — no Izhikevich, R-STDP on cerebellum)')

    print(f'\n  -- Phase 0: Knowledge Acquisition --')
    knowledge = acquire_knowledge(args.scene, creature_type='dog', use_llm=not args.no_llm)
    scene_inst = knowledge['scene_instruction']
    terrain_cfg = knowledge['terrain_config']
    if args.difficulty is not None:
        terrain_cfg.difficulty = args.difficulty
        print(f'  Difficulty override: {args.difficulty:.2f}')
    if args.no_terrain:
        terrain_cfg.terrain_type = 'flat'
        terrain_cfg.difficulty = 0.0
        print(f'  Terrain disabled (flat ground)')

    if not args.skip_morph_check:
        morph = validate_morphology(xml_path, args.timestep)
        if morph['passed']:
            print(f'\n  Morphology OK: {morph.get("n_actuators", "?")} actuators, h={morph.get("init_height", 0):.3f}m')
        else:
            print(f'  Morphology FAILED: {morph["errors"]}')
            sys.exit(1)

    print(f'\n  -- Phase 3: Building World --')

    genome = Genome()
    if args.plasticity_genome:
        from src.brain.evolved_plasticity import PlasticityGenome
        with open(args.plasticity_genome, encoding='utf-8') as _f:
            genome.plasticity_genome = PlasticityGenome(**json.load(_f)).__dict__      # unknown fields are an error
        print(f'  *** LEARNING RULE from {args.plasticity_genome} (#451) ***')
    world = MuJoCoWorld(render=False)

    # Detect ball scene from scene text (inject ball as scene object, not model part)
    _scene_has_ball = any(w in args.scene.lower() for w in ['ball', 'toy', 'fetch', 'spielzeug'])

    # Detect wall/obstacle scene (Issue #103: ultrasonic obstacle avoidance)
    _scene_has_wall = any(w in args.scene.lower() for w in ['wall', 'wand', 'obstacle', 'hindernis', 'barrier'])
    _scene_has_light = getattr(args, 'phototaxis', False)  # Phototaxis: inject light source
    _wall_distance = 0.8  # meters from origin — close for fast episodic learning
    if 'far' in args.scene.lower() or 'weit' in args.scene.lower():
        _wall_distance = 1.5
    elif 'very far' in args.scene.lower():
        _wall_distance = 3.0
    if getattr(args, 'wall_distance', 0.0) and args.wall_distance > 0.0:
        _wall_distance = float(args.wall_distance)
        print(f'  Wall distance override: {_wall_distance:.2f}m (--wall-distance)')

    if is_external_mjcf:
        # Go2 / Menagerie: load via from_xml_path (handles <include>, meshdir)
        # Terrain/Ball injection for external MJCF: write patched XML as temp file
        # Use PID in filenames to support parallel runs
        _pid = os.getpid()
        hfield_path = os.path.join('output', f'mhflocke_terrain_{_pid}.png')
        os.makedirs('output', exist_ok=True)
        _needs_temp_xml = (terrain_cfg.terrain_type != 'flat') or _scene_has_ball or _scene_has_wall or _scene_has_light
        _head_sensor_on = getattr(args, 'head_sensor', None) is not None
        _needs_temp_xml = _needs_temp_xml or _head_sensor_on
        _temp_bittle = None
        if _needs_temp_xml:
            with open(xml_path, encoding='utf-8') as f:
                xml_string = f.read()
            if terrain_cfg.terrain_type != 'flat':
                xml_string = inject_terrain_geoms(xml_string, terrain_cfg)
                print(f'  Terrain: 3D hill geoms (h_max={terrain_cfg.max_height * terrain_cfg.difficulty / 0.3:.3f}m)')
            else:
                print(f'  Terrain: flat (no heightfield)')
            if _scene_has_ball:
                _init_ball = main._ball_positions[0]  # Start at curriculum Stage 0
                xml_string = inject_ball(xml_string, pos=_init_ball)
                print(f'  Ball: injected at {_init_ball} -- curriculum Stage 0')
            if _scene_has_wall:
                xml_string = inject_wall(xml_string, distance=_wall_distance)
            if _scene_has_light:
                xml_string = inject_light(xml_string, pos=(2.0, 0.0, 0.02))
                print(f'  Light: injected at (2.0, 0.0) — 2m straight ahead')
            if _head_sensor_on:
                _hs_mass = float(args.head_sensor)
                _hs_pos = tuple(float(v) for v in args.head_sensor_pos)
                xml_string, _temp_bittle = inject_head_sensor(
                    xml_string, xml_path, _pid, mass=_hs_mass, pos=_hs_pos)
                print(f'  Head sensor: rangefinder "ultrasonic" at head-local '
                      f'({_hs_pos[0] * 1000:.1f}, {_hs_pos[1] * 1000:.1f}, '
                      f'{_hs_pos[2] * 1000:.1f}) mm, {_hs_mass * 1000:.1f} g, '
                      f'aimed along head +X')
                if getattr(args, 'lock_neck', None) is None:
                    print('    WARNING: --lock-neck is OFF. The neck is free and the stand '
                          'keyframe puts the head 23.7 deg off the body axis, so the beam '
                          'does not point where you think it does.')
            if args.obstacle_course:
                from src.body.obstacle_course import inject_box
                xml_string = inject_box(xml_string)
            if args.yard:
                if _scene_has_ball or _scene_has_wall or _scene_has_light:
                    raise SystemExit('--yard needs a scene without ball, wall or light')
                from src.body.play_yard import Yard
                args.yard = Yard(seed, args.yard_renew)
                xml_string = args.yard.inject(xml_string)
            # Write temp file next to original (so <include> paths resolve)
            temp_xml = os.path.join(os.path.dirname(xml_path), f'_train_temp_{_pid}.xml')
            with open(temp_xml, 'w') as f:
                f.write(xml_string)
            creature = MuJoCoCreatureBuilder.build(
                genome, world=world, device=device,
                creature_name=args.creature_name.lower(),
                xml_path=temp_xml,
                n_hidden_neurons=n_hidden,
                hardware_sensors=args.hardware_sensors,
                no_vision=args.no_vision,
                profile=profile,
                izh_cerebellum=_izh_cerebellum,
                protect_cerebellum=_protect_cerebellum,
                bilateral_symmetry=_bilateral_symmetry,
                range_input=args.range_input)
            # Clean up the temp files -- unless --keep-patched-xml is set.
            # The ultrasonic sensor exists ONLY in this patched copy, so a viewer
            # that builds its rig from the unpatched scene renders a robot with no
            # sensor while the caption says it has one (#163, #196). Point
            # mjcf2rig.py at the kept file to get it into the rig.
            # The neck lock does NOT need this: it is a patch on the loaded model,
            # and the neck angle a viewer shows comes from the trace's qpos anyway.
            if getattr(args, 'keep_patched_xml', False):
                print(f'  Patched model kept: {temp_xml}')
                if _temp_bittle:
                    print(f'  Patched body kept:  {_temp_bittle}')
                    print('    -> py -3.11 tools/mjcf2rig.py <that file> rig.json')
            else:
                os.remove(temp_xml)
                if _temp_bittle:
                    try:
                        os.remove(_temp_bittle)
                    except OSError:
                        pass
        else:
            creature = MuJoCoCreatureBuilder.build(
                genome, world=world, device=device,
                creature_name=args.creature_name.lower(),
                xml_path=xml_path,
                n_hidden_neurons=n_hidden,
                hardware_sensors=args.hardware_sensors,
                no_vision=args.no_vision,
                profile=profile,
                izh_cerebellum=_izh_cerebellum,
                protect_cerebellum=_protect_cerebellum,
                bilateral_symmetry=_bilateral_symmetry)
            print(f'  Terrain: flat (no heightfield)')
    else:
        # Legacy inline MJCF (dm_quadruped etc.)
        xml_string = patch_xml_timestep(xml_path, args.timestep)
        hfield_path = os.path.join('output', 'mhflocke_terrain.png')
        os.makedirs('output', exist_ok=True)
        if terrain_cfg.terrain_type != 'flat':
            xml_string = inject_terrain(xml_string, terrain_cfg, os.path.abspath(hfield_path))
            print(f'  Terrain injected: {terrain_cfg.terrain_type} (h_max={terrain_cfg.max_height * terrain_cfg.difficulty / 0.3:.3f}m)')
        else:
            print(f'  Terrain: flat (no heightfield)')
        if _scene_has_wall:
            xml_string = inject_wall(xml_string, distance=_wall_distance)
        if _scene_has_light:
            xml_string = inject_light(xml_string, pos=(2.0, 0.0, 0.02))
            print(f'  Light: injected at (2.0, 0.0) — 2m straight ahead')
        creature = MuJoCoCreatureBuilder.build(genome, world=world, device=device,
            creature_name=args.creature_name.lower(), xml_string=xml_string,
            n_hidden_neurons=n_hidden,
            hardware_sensors=args.hardware_sensors,
            no_vision=args.no_vision,
            profile=profile,
            izh_cerebellum=_izh_cerebellum,
            protect_cerebellum=_protect_cerebellum,
            bilateral_symmetry=_bilateral_symmetry)
    creature.SNN_SUBSTEPS = args.snn_substeps
    # Protect cerebellar populations from CognitiveBrain learning
    # (GrC patterns must stay stable for Marr-Albus learning)
    # With --legacy-cerebellum: R-STDP can modify cerebellar weights (v0.4.3 behavior)
    if _protect_cerebellum:
        creature.snn.protected_populations = {
            'mossy_fibers', 'granule_cells', 'golgi_cells',
            'purkinje_cells', 'dcn',
        }
    creature.brain.config.pci_interval = args.pci_interval
    # Eligibility-Zeitkonstante (#215). Default None => Config unberuehrt.
    _el_args = (getattr(args, 'eligibility_decay', None),
                getattr(args, 'eligibility_consume', None))
    if any(a is not None for a in _el_args):
        _snn_el = getattr(creature, 'snn', None)
        if _snn_el is not None and hasattr(_snn_el, 'config'):
            if _el_args[0] is not None:
                # local alias: further down main() contains an 'import math',
                # which makes 'math' local to the whole function and
                # not yet bound here (UnboundLocalError).
                import math as _math
                _snn_el.config.eligibility_decay = float(_el_args[0])
                _snn_el._elig_decay = float(_el_args[0])
                _d = float(_el_args[0])
                _hl = _math.log(0.5) / _math.log(_d) if 0 < _d < 1 else float('inf')
                print(f'  Eligibility decay: {_el_args[0]} per SNN step '
                      f'(half-life ~{_hl:.0f} SNN steps = ~{_hl/10:.0f} control steps '
                      f'at substeps 10; STDP coincidence trace unchanged at 0.95)')
            if _el_args[1] is not None:
                _snn_el.config.eligibility_consume = float(_el_args[1])
                print(f'  Eligibility consume: {_el_args[1]} after each reward')
        else:
            print('  WARNING: --eligibility-* requested but no SNN config found')
    # Mix of prediction error and reward in the learning signal (#215). Default None => config untouched.
    if getattr(args, 'pe_blend', None) is not None:
        _snn_pe = getattr(creature, 'snn', None)
        if _snn_pe is not None and hasattr(_snn_pe, 'config'):
            _snn_pe.config.pe_blend = float(args.pe_blend)
            print(f'  PE blend: {args.pe_blend} '
                  f'(learning signal = {1.0-float(args.pe_blend):.2f}*R + '
                  f'{float(args.pe_blend):.2f}*(-PE))')
        else:
            print('  WARNING: --pe-blend requested but no SNN config found')
    # Reward-Baseline (Schultz 1997) -- siehe SNNConfig.reward_baseline.
    # Default off => Config unberuehrt => bit-identisch.
    if getattr(args, 'reward_baseline', False):
        _snn = getattr(creature, 'snn', None)
        if _snn is not None and hasattr(_snn, 'config'):
            _snn.config.reward_baseline = True
            _snn.config.reward_baseline_alpha = float(args.reward_baseline_alpha)
            print(f'  Reward baseline: ON (alpha={args.reward_baseline_alpha}) '
                  f'-- R-STDP modulates with R - E[R], not raw R')
        else:
            print('  WARNING: --reward-baseline requested but no SNN config found')
    # Empowerment A/B (#230): override the intrinsic-sum weight of empowerment.
    # Default None => leave the config value (1.0) => bit-identical. The empowerment
    # term currently saturates at a constant +0.30 offset (dead weight); set 0 to
    # remove it and A/B distance/behaviour against the default run (same seed).
    if args.empowerment_weight is not None:
        creature.brain.config.empowerment_weight_intrinsic = float(args.empowerment_weight)
        print(f'  Empowerment weight (intrinsic sum): {args.empowerment_weight} (override; A/B #230)')
    # Lever C (Task #84): learning-progress curiosity. Set live on the already-built
    # CuriosityDrive config (compute_intrinsic_reward reads self.config every step).
    # Default off => untouched => bit-identical.
    if args.curiosity_learning_progress and hasattr(creature.brain, 'curiosity'):
        creature.brain.curiosity.config.learning_progress_mode = True
        creature.brain.curiosity.config.lp_scale = float(args.curiosity_lp_scale)
        print(f'  Curiosity: learning-progress mode ON (lp_scale={args.curiosity_lp_scale}; Lever C, Task #84)')
    # Dream consolidation: enabled for wall training (Issue #103).
    # Periodic dreams at interval=500 (~every 16s at 30ms/step).
    # Previous: interval=0 (disabled) or 100 (too expensive at 400ms/cycle).
    # At 500: ~40 dream cycles per 20k run, manageable overhead.
    creature.brain.config.dream_interval = 500
    # Baby-KI: arousal drive disabled (v0.4.3-v0.4.5 experiments showed
    # it hurts distance: 0.30m/0.47m/1.57m vs 3.37m baseline without it).
    # RAS modulation doesn't help when the fundamental problem is that
    # intrinsic reward is direction-agnostic. Stufe 3 (Sensory Environment)
    # addresses this by giving the creature scent targets to walk toward.
    # if args.reward_blend < 1.0:
    #     creature.brain.config.intrinsic_arousal_drive = True
    #     print(f'  Arousal Drive: INTERNAL (brain controls NE + tonic from arousal)')
    print(f'  Arousal Drive: DISABLED (v0.4.5 conclusion: use Sensory Environment instead)')
    print(f'  Olfactory: Run-and-Tumble v0.4.8 (RUN={40} TUMBLE={12} dead_zone={0.15:.2f}rad min_sm={0.10})')
    creature.per_joint_scale = None
    creature.body_name = root_body_name
    standing_h = profile.get('standing_height', 0.48) if profile else 0.48
    creature._fallen_height_threshold = standing_h * 0.45  # ~45% of standing height (Go2: 0.12m)

    # --- PD Controller for torque-actuated robots (Go2) ---
    pd_controller = None
    if is_external_mjcf:
        n_act = world.n_actuators
        # PD gains from profile or defaults
        kp_vals = profile.get('pd_kp', [60, 60, 80] * (n_act // 3)) if profile else [60] * n_act
        kd_vals = profile.get('pd_kd', [2, 2, 3] * (n_act // 3)) if profile else [2] * n_act
        pd_kp = np.array(kp_vals[:n_act], dtype=np.float64)
        pd_kd = np.array(kd_vals[:n_act], dtype=np.float64)
        ctrl_lo = world._model.actuator_ctrlrange[:, 0].copy()
        ctrl_hi = world._model.actuator_ctrlrange[:, 1].copy()
        print(f'  PD Controller: Kp={pd_kp[0]:.0f}/{pd_kp[1]:.0f}/{pd_kp[2]:.0f}  Kd={pd_kd[0]:.1f}/{pd_kd[1]:.1f}/{pd_kd[2]:.1f}')
        # Standing pose: must be in ACTUATOR order (not qpos order!)
        # qpos order follows body-tree traversal, actuator order follows <actuator> section.
        # These can differ (e.g. Bittle: qpos has RF,RR,LF,LR but ctrl has RF,LF,RR,LR).
        import mujoco
        standing_qpos = np.zeros(n_act)
        for i in range(n_act):
            joint_id = world._model.actuator_trnid[i, 0]
            qpos_addr = world._model.jnt_qposadr[joint_id]
            standing_qpos[i] = world._data.qpos[qpos_addr]
        print(f'  Standing pose (actuator order): {np.degrees(standing_qpos).round(1)}')
        # Attach PD controller to creature (runs inside apply_motor_output, BEFORE world.step)
        pd_scale = profile.get('pd_scale', 0.5) if profile else 0.5
        pd_fallen_scale = profile.get('pd_fallen_scale', 1.5) if profile else 1.5
        pd_controller = {
            'kp': pd_kp, 'kd': pd_kd, 'lo': ctrl_lo, 'hi': ctrl_hi,
            'standing': standing_qpos, 'scale': pd_scale, 'fallen_scale': pd_fallen_scale,
        }
        print(f'  PD scale: {pd_scale} (standing) / {pd_fallen_scale} (fallen)')

    # train_baby.py also needs to check native_position_control
    if pd_controller and profile and profile.get('native_position_control', False):
        pd_controller['native_position'] = True
        print(f'  Position control: NATIVE (MuJoCo position actuators, no PD torque conversion)')
    elif pd_controller:
        print(f'  Position control: CUSTOM PD (torque actuators)')
    if pd_controller:
        creature._pd_controller = pd_controller

    # --- Joint range test hook (21.08.2026) ---
    # See the flag help: the model's +/-90 deg hinge limits are narrower than the
    # servo range OpenCat itself assumes, and the gait tables run past them.
    # Patched in memory only; bittle.xml is shared with three repos.
    if float(getattr(args, 'joint_range', 0.0)) > 0.0:
        _jr = float(args.joint_range)
        _n_hinge = 0
        for _jid in range(world._model.njnt):
            if (world._model.jnt_type[_jid] == mujoco.mjtJoint.mjJNT_HINGE
                    and world._model.jnt_limited[_jid]):
                world._model.jnt_range[_jid, 0] = -_jr
                world._model.jnt_range[_jid, 1] = _jr
                _n_hinge += 1
        world._model.actuator_ctrlrange[:, 0] = -_jr
        world._model.actuator_ctrlrange[:, 1] = _jr
        print(f'  Joint range test: +/-{_jr:.2f} rad on {_n_hinge} hinges '
              f'+ matching ctrlrange (in-memory only, XML untouched)')
        print(f'    NOTE: this changes the mechanism, so runs with it are NOT comparable '
              f'to runs without it.')

    # Neck lock AFTER --joint-range on purpose: that flag widens every limited hinge,
    # neck_joint included, and would otherwise undo the lock.
    if getattr(args, 'lock_neck', None) is not None:
        lock_neck_joint(world._model, world._data, float(args.lock_neck))
        print(f'    NOTE: this changes the mechanism, so runs with it are NOT comparable '
              f'to runs without it. Head reach 96.0 mm at 0.0 rad vs 102.0 mm free.')

    # --- Contact torsional friction test hook (15.08.2026) ---
    # The 34-deg heading ceiling at the wall survived every steering-side change
    # (strength, sign, direction, contact, gait table, duty cycle). What remains is
    # the conversion of joint asymmetry into body rotation: asym_mixed holds steady
    # at ~0.035 through a whole tumble while r(asym, dyaw) is only 0.24.
    # bittle.xml uses condim="3", under which MuJoCo models NO torsional friction --
    # the 2nd and 3rd friction values are simply ignored. A trot can then only turn
    # through asymmetric stride length, never through the stance foot gripping.
    # This patches the LOADED model in memory instead of the XML, because bittle.xml
    # is shared with bittle-mujoco, the Godot viewer and mhflocke. Nothing on disk is
    # touched and no other repo is affected. Off by default -> bit-identical.
    if float(getattr(args, 'foot_torsion', 0.0)) > 0.0:
        _n_patched = 0
        for _g in range(world._model.ngeom):
            if world._model.geom_contype[_g] == 0 and world._model.geom_conaffinity[_g] == 0:
                continue                      # visual-only geom
            if world._model.geom_condim[_g] == 3:
                world._model.geom_condim[_g] = 4          # 4 = adds torsional friction
                world._model.geom_friction[_g, 1] = float(args.foot_torsion)
                _n_patched += 1
        print(f'  Foot torsion test: condim 3->4 on {_n_patched} collision geoms, '
              f'torsional friction={args.foot_torsion:.3f} (in-memory only, XML untouched)')
        print(f'    NOTE: this changes the physics, so runs with it are NOT comparable '
              f'to the 15.08. series.')

    # --- Dynamic reflex scaling based on creature mass ---
    total_mass = sum(world._model.body_mass)
    mass_factor = total_mass / 20.0
    creature._reflex_scale_standing = 0.15 * mass_factor
    creature._reflex_scale_fallen = 0.9 * mass_factor
    creature.reflex_scale = creature._reflex_scale_standing
    print(f'  Mass: {total_mass:.1f}kg  Reflex scale: standing={creature._reflex_scale_standing:.2f} fallen={creature._reflex_scale_fallen:.2f}')
    print(f'  {args.creature_name}: {creature.snn.config.n_neurons} neurons, {world.n_actuators} actuators')

    print(f'\n  -- Phase 1: Cerebellum + DA Reward --')
    cb = None
    if not args.no_cerebellum:
        cb_cfg = CerebellarConfig(snn_ramp_steps=2000, snn_mix_end=1.0, ltd_rate=0.001, ltp_rate=0.001)
        cb = CerebellarLearning(snn=creature.snn, n_actuators=world.n_actuators, config=cb_cfg, device=device)
        cb.set_populations(
            mf_ids=creature.snn.populations['mossy_fibers'],
            grc_ids=creature.snn.populations['granule_cells'],
            goc_ids=creature.snn.populations['golgi_cells'],
            pkc_ids=creature.snn.populations['purkinje_cells'],
            dcn_ids=creature.snn.populations['dcn'])
        creature.actor_critic = cb
        print(f'  Cerebellum ON: GrC={cb_cfg.n_granule} PkC={cb_cfg.n_purkinje} DCN={cb_cfg.n_dcn}')
        print(f'  DA modulation: reward -> LTP boost, LTD suppression')

    reflexes = SpinalReflexes(n_actuators=world.n_actuators)
    spinal_segments = SpinalSegments(n_actuators=world.n_actuators)

    # --- Terrain-Adaptive Locomotion (Phase A+B) ---
    from src.brain.terrain_reflex import FootContactSensor, TerrainReflex, TerrainReflexConfig
    foot_sensor = FootContactSensor()
    foot_sensor.initialize(world._model)
    terrain_reflex = TerrainReflex(config=TerrainReflexConfig(), n_actuators=world.n_actuators)
    print(f'  TerrainReflex: pitch_gain={terrain_reflex.config.pitch_gain} roll_gain={terrain_reflex.config.roll_gain}')

    # --- Issue #76d: Visual Orienting Response (VOR) ---
    # Biology: Superior Colliculus -> Tectospinal Tract -> asymmetric motor activation.
    # Hardwired reflex: creature turns toward visual target immediately.
    # The SNN vision channels (target_heading, target_distance) provide input for
    # LEARNING (what to do with the target), the VOR provides the immediate motor
    # response (turn toward it). Like vestibular reflexes: hardwired, not learned.
    from src.brain.visual_orienting import VisualOrientingResponse, VORConfig
    vor = VisualOrientingResponse(
        config=VORConfig(
            hip_gain=0.45,       # PD controller is more efficient, less raw gain needed
            abd_gain=0.25,
            smoothing=0.6,       # Slightly more responsive for PD damping to work
            max_output=0.55,     # Moderate: enough to turn, not enough to spin in place
            deadzone=0.05,       # ~5.4 degrees
        ),
        n_actuators=world.n_actuators,
    )
    print(f'  VOR: hip={vor.config.hip_gain} abd={vor.config.abd_gain} smooth={vor.config.smoothing} max={vor.config.max_output}')

    # --- Issue #78: Embodied Closed-Loop Adapter ---
    # THIS IS THE KEY: closes the loop between experience and adaptation.
    # The system evaluates its own progress and adjusts its own parameters.
    # No more manual gain tuning. The creature learns to navigate autonomously.
    from src.brain.embodied_closed_loop import EmbodiedClosedLoop, EmbodiedExperience
    closed_loop = EmbodiedClosedLoop(
        snn=creature.snn,
        vor=vor,
        eval_interval=2000,
    )
    print(f'  Closed-Loop: eval every {closed_loop.eval_interval} steps (autonomous adaptation)')
    creature._spinal_segments = spinal_segments
    creature._sim_dt = args.timestep
    # For external MJCF (Go2, Bittle): use the model's actual timestep,
    # not args.timestep which defaults to 0.005 and may differ.
    if is_external_mjcf and hasattr(world, '_model') and world._model:
        actual_dt = world._model.opt.timestep
        if abs(actual_dt - args.timestep) > 1e-6:
            print(f'  NOTE: Model timestep={actual_dt} differs from --timestep={args.timestep}, using model value')
            args.timestep = actual_dt
            creature._sim_dt = actual_dt
    print(f'  Spinal Segments: tone={spinal_segments.config.tone_gain:.2f}'
          f'  stretch={spinal_segments.config.stretch_gain:.2f}'
          f'  golgi@{spinal_segments.config.golgi_threshold:.2f}')

    # --- Load evolved CPG params or use defaults ---
    # CPG dimensions from profile (Bittle: 12/3 with abd=0; Freenove/Go2: 12/3)
    _cpg_n_act = 12
    _cpg_jpleg = 3
    if profile and 'cpg_config' in profile:
        _cpg_n_act = profile['cpg_config'].get('n_actuators', 12)
        _cpg_jpleg = profile['cpg_config'].get('joints_per_leg', 3)

    _use_opencat_gait = (getattr(args, 'neural_cpg', False)
                         and profile and profile.get('joints_per_leg', 3) == 2)

    if _use_opencat_gait:
        # Bittle: use OpenCat controller (firmware-level abstraction)
        from src.body.opencat_controller import OpenCatController
        if args.steering_mode == 'stride' and args.imu_obstacle and args.imu_ob_reverse in ('on', 'signed'):
            raise SystemExit('--steering-mode stride is measured for forward gaits only; --imu-obstacle '
                             'needs --imu-ob-reverse inplace, backgait or off with it (#421, #428)')
        if args.cb_course_efference and not (args.cb_course and args.cb_course_rule == 'balanced'
                                             and args.steering_mode == 'stride'):
            raise SystemExit('--cb-course-efference needs --cb-course --cb-course-rule balanced '
                             '--steering-mode stride')
        spinal_cpg = OpenCatController(steering_mode=args.steering_mode)
        spinal_cpg.set_gait('trot')
        print(f'  CPG: OPENCAT CONTROLLER (walk={spinal_cpg.cycle_time:.3f}s, '
              f'{len(spinal_cpg._gait_frames)} frames, 50 Hz interpolated)')
        print(f'    gaits: {spinal_cpg.available_gaits}')
        print(f'    poses: {spinal_cpg.available_poses}')
    elif getattr(args, 'neural_cpg', False):
        # Mogli Oscillator: SNN-based half-center CPG (Issue #111)
        mogli_cfg = MogliConfig()
        # Apply creature-specific CPG amplitudes from profile
        if profile and 'cpg_config' in profile:
            pcpg = profile['cpg_config']
            if 'hip_amplitude' in pcpg:
                mogli_cfg.hip_amplitude = pcpg['hip_amplitude']
            if 'knee_amplitude' in pcpg:
                mogli_cfg.knee_amplitude = pcpg['knee_amplitude']
            if 'abd_amplitude' in pcpg:
                mogli_cfg.abd_amplitude = pcpg['abd_amplitude']
            if 'maturation_steps' in pcpg:
                mogli_cfg.maturation_steps = pcpg['maturation_steps']
        spinal_cpg = MogliCPG(n_actuators=_cpg_n_act, joints_per_leg=_cpg_jpleg, config=mogli_cfg)
        print(f'  CPG: MOGLI OSCILLATOR v0.3.3 (8 Izhikevich neurons + dead-band vestibular + step-length steering)')
        print(f'    n_actuators={_cpg_n_act}  joints_per_leg={_cpg_jpleg}')
        print(f'    w_mutual={mogli_cfg.w_mutual}  w_contra={mogli_cfg.w_contralateral}'
              f'  drive={mogli_cfg.tonic_drive_base}  amp={mogli_cfg.base_amplitude}→{mogli_cfg.max_amplitude}'
              f'  mat={mogli_cfg.maturation_steps}')
        print(f'    vestibular: gain={mogli_cfg.vestibular_gain}  dead_band={mogli_cfg.vestibular_dead_band}  output_smoothing={mogli_cfg.vestibular_output_smoothing}')
    elif cpg_config_path:
        spinal_cpg = SpinalCPG.from_evolved(cpg_config_path, n_actuators=12, joints_per_leg=3)
        print(f'  CPG: evolved params from {cpg_config_path}')
        print(f'    freq={spinal_cpg.config.frequency:.3f}Hz  hip={spinal_cpg.config.hip_amplitude:.3f}'
              f'  knee={spinal_cpg.config.knee_amplitude:.3f}  abd={spinal_cpg.config.abd_amplitude:.3f}')
    else:
        cpg_cfg = SpinalCPGConfig(frequency=1.0, hip_amplitude=0.60, knee_amplitude=0.50,
                                   abd_amplitude=0.05, base_amplitude=0.50, max_amplitude=0.80,
                                   cpg_weight_start=0.9, cpg_weight_end=0.2, cpg_weight_fade_steps=999999999)
        spinal_cpg = SpinalCPG(n_actuators=12, joints_per_leg=3, config=cpg_cfg)
        print(f'  CPG: default params (no evolved config), freq={cpg_cfg.frequency}Hz')

    # OpenCatGait is self-stable — spinal reflexes destabilize the gait.
    # SNN/cerebellum corrections at reduced scale so the network can learn
    # without overwhelming the stable CPG pattern.
    _disable_reflexes = _use_opencat_gait
    if _disable_reflexes:
        # share of the SNN in the motor command. Was fixed at 0.3; since 26.07.2026
        # set by --snn-motor-scale, default unchanged.
        _ms = getattr(args, 'snn_motor_scale', None)
        _ms = 0.3 if _ms is None else float(_ms)
        # Input encoding (#312), applied where motor_scale is set. The summary
        # reports the value the creature actually uses, not the requested one.
        creature._input_encoding = getattr(args, 'input_encoding', 'gauss')
        if creature._input_encoding != 'gauss':
            print(f'  *** INPUT ENCODING: {creature._input_encoding} (logbook #312) -- '
                  f'NOT comparable to gauss runs ***')
            if not getattr(creature, '_hardware_sensors', False):
                print('      WARNING: only the --hardware-sensors path honours it; this run '
                      'uses the standard sensor path, so it has no effect.')
        creature._snn_decoder = getattr(args, 'snn_decoder', 'step')
        creature._snn_decoder_tau = float(getattr(args, 'snn_decoder_tau', 30.0))
        creature._snn_decoder_rref = float(getattr(args, 'snn_decoder_rref', 0.05))
        creature._snn_decoder_state = None
        if creature._snn_decoder != 'step':
            print(f'  *** SNN DECODER: {creature._snn_decoder} (tau={creature._snn_decoder_tau:g} '
                  f'steps, r_ref={creature._snn_decoder_rref:g}) (logbook #312) -- '
                  f'NOT comparable to step runs ***')
        creature._snn_motor_path = getattr(args, 'snn_motor_path', 'off')
        creature._snn_motor_weight = float(getattr(args, 'snn_motor_weight', 1.0))
        if creature._snn_motor_path != 'off':
            print(f'  *** SNN MOTOR PATH: {creature._snn_motor_path} '
                  f'(weight {creature._snn_motor_weight:g}) (logbook #318) -- the R-STDP output '
                  f'layer reaches the joints; NOT comparable to earlier runs ***')
        if cb is not None and getattr(args, 'cb_leg_map', 'legacy') != 'legacy':
            cb.config.leg_map = args.cb_leg_map
            cb.config.cf_sign = float(getattr(args, 'cb_cf_sign', 1.0))
            print(f'  *** CEREBELLUM CF MAPPING: {cb.config.leg_map}, sign {cb.config.cf_sign:+g} '
                  f'(logbook #323) -- NOT comparable to earlier runs ***')
        if cb is not None and getattr(args, 'cb_output', 'legacy') != 'legacy':
            cb.config.output_mode = args.cb_output
            print(f'  *** CEREBELLUM OUTPUT: {cb.config.output_mode} (logbook #324) -- '
                  f'NOT comparable to earlier runs ***')
        if cb is not None and float(getattr(args, 'cb_output_gain', 1.0)) != 1.0:
            cb.config.output_gain = float(args.cb_output_gain)
            print(f'  *** CEREBELLUM OUTPUT GAIN: {cb.config.output_gain:g} (logbook #329) -- '
                  f'NOT comparable to earlier runs ***')
        if cb is not None and float(getattr(args, 'cb_highpass_steps', 0.0)) > 0.0:
            cb.config.output_highpass_steps = float(args.cb_highpass_steps)
            print(f'  *** CEREBELLUM HIGH-PASS: {cb.config.output_highpass_steps:g} steps '
                  f'(logbook #330) -- NOT comparable to earlier runs ***')
        if cb is not None and getattr(args, 'cb_attitude_only', False):
            if getattr(cb.config, 'leg_map', 'legacy') != 'bittle':
                raise SystemExit('--cb-attitude-only requires --cb-leg-map bittle (#333)')
            cb.config.attitude_only = True
            print('  *** CEREBELLUM ATTITUDE-ONLY: attitude climbing fibres, knees only '
                  '(logbook #333) -- NOT comparable to earlier runs ***')
        if cb is not None and getattr(args, 'cb_course', False):
            cb.config.course_zone = True
            cb.config.course_gain = float(args.cb_course_gain)
            cb.config.course_tau = float(args.cb_course_tau)
            cb.config.course_lr = float(args.cb_course_lr)
            cb.config.course_rule = args.cb_course_rule
            cb.config.course_dt = float(args.timestep)
            cb.config.course_efference = float(args.cb_course_efference)
            print(f'  *** CEREBELLUM COURSE ZONE: gain {cb.config.course_gain:g}, '
                  f'tau {cb.config.course_tau:g}, lr x{cb.config.course_lr:g}, '
                  f'rule {cb.config.course_rule}, efference {cb.config.course_efference:g} '
                  f'(logbook #363) -- NOT comparable to earlier runs ***')
            if getattr(args, 'steering_mode', 'offset') == 'offset':
                print('  WARNING: --cb-course without --steering-mode gait_blend or stride: '
                      'the offset steering mode is inert (#282), the zone cannot act.')
        elif getattr(args, 'cb_course', False):
            print('  WARNING: --cb-course needs the cerebellum (--no-cerebellum is set).')
        if args.course_integral:
            print(f'  *** COURSE INTEGRAL: plain controller, KI {args.course_integral:g} per rad '
                  f'(logbook #425) -- comparison, not a brain ***')
        for _sg in getattr(args, 'servo_gain', []) or []:
            # Weak servo (17.10.2026): scale kp in the model, keep any offset.
            _idx_g, _fac_g = _sg.split(':')
            _idx_g, _fac_g = int(_idx_g), float(_fac_g)
            _mdl = creature.world._model
            _kp0 = float(_mdl.actuator_gainprm[_idx_g, 0])
            _bias0 = [float(x) for x in _mdl.actuator_biasprm[_idx_g, :3]]
            if abs(float(_mdl.actuator_biasprm[_idx_g, 1]) + _kp0) > 1e-6 * max(1.0, _kp0):
                raise SystemExit(f'--servo-gain: actuator {_idx_g} is not a plain '
                                 f'position actuator (biasprm[1] != -kp)')
            _mdl.actuator_gainprm[_idx_g, 0] = _kp0 * _fac_g
            _mdl.actuator_biasprm[_idx_g, 0] *= _fac_g
            _mdl.actuator_biasprm[_idx_g, 1] = -_kp0 * _fac_g
            print(f'  *** SERVO GAIN: actuator {_idx_g} kp {_kp0:g} -> {_kp0 * _fac_g:g} '
                  f'-- simulated weak servo ***')
            if not hasattr(args, '_interventions'):
                args._interventions = []
            args._interventions.append({
                'type': 'servo_gain', 'actuator': _idx_g, 'factor': _fac_g,
                'kp_before': _kp0, 'kp_after': float(_mdl.actuator_gainprm[_idx_g, 0]),
                'biasprm_before': _bias0, 'until_step': args.servo_gain_until or None,
                'biasprm_after': [float(x) for x in _mdl.actuator_biasprm[_idx_g, :3]]})
        for _so in getattr(args, 'servo_offset', []) or []:
            # Servo calibration error (17.10.2026): shift the position
            # actuator's zero in the model, leave ctrl and qpos untouched.
            _idx_s, _deg_s = _so.split(':')
            _idx_s, _deg_s = int(_idx_s), float(_deg_s)
            _mdl = creature.world._model
            _kp = float(_mdl.actuator_gainprm[_idx_s, 0])
            if abs(float(_mdl.actuator_biasprm[_idx_s, 1]) + _kp) > 1e-6 * max(1.0, _kp):
                raise SystemExit(f'--servo-offset: actuator {_idx_s} is not a plain '
                                 f'position actuator (biasprm[1] != -kp)')
            _mdl.actuator_biasprm[_idx_s, 0] += _kp * np.radians(_deg_s)
            print(f'  *** SERVO OFFSET: actuator {_idx_s} zero shifted by {_deg_s:+.1f} deg '
                  f'(kp {_kp:g}) -- simulated calibration error ***')
            if not hasattr(args, '_interventions'):
                args._interventions = []
            args._interventions.append({
                'type': 'servo_offset', 'actuator': _idx_s, 'deg': _deg_s, 'kp': _kp,
                'biasprm_after': [float(x) for x in _mdl.actuator_biasprm[_idx_s, :3]],
                'effective_zero_deg': float(np.degrees(
                    _mdl.actuator_biasprm[_idx_s, 0] / _kp)) if _kp else None})
        # R-STDP pathway repairs (17.10.2026, #339-#341), all default off.
        creature._mh_tonic = float(getattr(args, 'mh_tonic', 0.0))
        creature._snn_io_full_scale = float(getattr(args, 'snn_io_full_scale', 1.0))
        if getattr(args, 'rstdp_causal', False):
            creature.snn.config.stdp_causal = True
        if float(getattr(args, 'rstdp_w_max', 1.0)) != 1.0:
            creature.snn.config.rstdp_w_max = float(args.rstdp_w_max)
            if getattr(args, 'rstdp_w_max_mh_out', False):
                creature.snn.config.rstdp_w_max_projection = ('motor_hidden', 'output')
        if (getattr(args, 'rstdp_causal', False) or creature._mh_tonic > 0.0
                or creature._snn_io_full_scale != 1.0
                or float(getattr(args, 'rstdp_w_max', 1.0)) != 1.0):
            print(f'  *** R-STDP REPAIRS (#339-#341): causal={bool(getattr(args, "rstdp_causal", False))} '
                  f'w_max={float(getattr(args, "rstdp_w_max", 1.0)):g}'
                  f'{" (MH->output only)" if getattr(args, "rstdp_w_max_mh_out", False) else ""} '
                  f'mh_tonic={creature._mh_tonic:g} full_scale={creature._snn_io_full_scale:g} '
                  f'-- NOT comparable to earlier runs ***')
        creature._snn_io = getattr(args, 'snn_io', 'sim')
        creature._snn_io_ramp_s = float(getattr(args, 'snn_io_ramp_s', 40.0))
        creature._snn_io_encoding = getattr(args, 'snn_io_encoding', 'raw')
        creature._snn_io_gain = float(getattr(args, 'snn_io_gain', 1.0))
        if creature._snn_io != 'sim':
            print(f'  *** SNN IO: {creature._snn_io} (src/brain/snn_io.py, logbook #318) -- input '
                  f'and output as on the Bittle bridge, ramp {creature._snn_io_ramp_s:g} s; '
                  f'--input-encoding/--snn-decoder/--snn-motor-path are ignored; NOT comparable '
                  f'to earlier runs ***')
            if not getattr(creature, '_hardware_sensors', False):
                print('      WARNING: --snn-io hardware needs --hardware-sensors; this run uses '
                      'the standard sensor path, input is NOT hardware-like.')
            if int(getattr(creature, 'SNN_SUBSTEPS', 0)) != 6:
                print(f'      NOTE: bridge uses 6 SNN substeps, this run '
                      f'{getattr(creature, "SNN_SUBSTEPS", "?")}; control rate differs anyway '
                      f'(sim 500 Hz, bridge ~5 Hz).')
        if getattr(args, 'symmetric_output_init', False):
            from src.brain.output_symmetry import symmetrize_output_inputs, BITTLE_PAIRS
            _sym_rep = symmetrize_output_inputs(
                creature.snn, n_per_joint=int(creature.NEURONS_PER_MOTOR),
                pairs=BITTLE_PAIRS)
            creature._symmetric_output_report = _sym_rep
            print('  *** SYMMETRIC OUTPUT INIT (logbook #318): sum |R-L| before -> after: '
                  + ', '.join(f'{k} {b:.2f} -> {a:.2f}' for k, (b, a) in _sym_rep.items())
                  + ' -- NOT comparable to earlier runs ***')
        if getattr(args, 'synaptic_scaling', False):
            creature.snn._synaptic_scaling = True
            creature.snn._scaling_targets = None
            print('  *** SYNAPTIC SCALING: motor_hidden -> output after each R-STDP step '
                  '(logbook #318) -- NOT comparable to earlier runs ***')
        creature.motor_scale = _ms          # damped SNN — learn without destabilizing
        creature._spinal_segments = None    # disable: OpenCat position control, not torque
        _profile_balance = profile.get('opencat_balance', True) if profile else True
        if getattr(args, 'no_balance', False) or not _profile_balance:
            # A/B control (Task #51, #60) + profile default. Balance OFF mirrors the
            # hardware bridge (balance not run on HW). Measured (knowledge #88):
            # OpenCatBalance costs ~40% distance and is the only fall source in sim.
            # Bittle profile sets opencat_balance:false; default True keeps
            # Mogli/Freenove/Go2 behaviour unchanged.
            creature._opencat_balance = None
            _bal_why = '--no-balance' if getattr(args, 'no_balance', False) else 'profile'
            print(f'  Motor overlays: SNN at {_ms:.0%}, reflexes OFF, spinal segments OFF, '
                  f'OpenCat balance OFF ({_bal_why})')
        else:
            # OpenCat balance controller (IMU → servo corrections)
            from src.body.opencat_balance import OpenCatBalance
            creature._opencat_balance = OpenCatBalance(
                n_actuators=world.n_actuators,
                joint_mapping=[
                    4,   # servo 0: RF shoulder -> OC joint 4
                    8,   # servo 1: RF knee     -> OC joint 8
                    5,   # servo 2: LF shoulder -> OC joint 5
                    9,   # servo 3: LF knee     -> OC joint 9
                    6,   # servo 4: RB shoulder -> OC joint 6
                    10,  # servo 5: RB knee     -> OC joint 10
                    7,   # servo 6: LB shoulder -> OC joint 7
                    11,  # servo 7: LB knee     -> OC joint 11
                ],
                gain_scale=0.6,    # reduce gains for MuJoCo (real HW coefficients too aggressive)
            )
            print(f'  Motor overlays: SNN at {_ms:.0%}, reflexes OFF, spinal segments OFF, '
                  'OpenCat balance ON')

    print(f'\n  -- Phase 2: Stability Gate of the Innate Gait --')
    gate = CompetenceGate(grow_rate=0.0005, shrink_rate=0.0002,
                          cpg_min=0.40, cpg_max=0.9, upright_threshold=0.6)
    print(f'  Gate: CPG {gate.cpg_max:.0%} -> {gate.cpg_min:.0%} | pure IMU'
          f'  upright>{gate.upright_threshold}  grow={gate.grow_rate}  shrink={gate.shrink_rate}')
    if getattr(args, 'no_competence_gate', False):
        # A/B control (#60): pin the gate so the CPG never fades -> the OpenCat
        # gait runs at full amplitude + additive SNN/cerebellum, byte-for-form
        # identical to bridge_bittle_wifi.py. Competence is still tracked (logged)
        # but no longer attenuates the gait.
        gate.cpg_min = 1.0
        gate.cpg_max = 1.0
        gate.cpg_weight = 1.0
        print('  Gate: DISABLED via --no-competence-gate '
              '(cpg_weight pinned 1.0 -> full CPG, bridge-equivalent gait application)')

    # --- Leg damage (Issue #133: leg-loss survival) ---
    _damaged_actuators = []
    _leg_damage_applied = False
    _leg_damage_at_step = args.leg_damage_at  # 0 = from start
    _pin_applied = False  # --pin-base-at diagnostic (true wedged stuck)
    if args.leg_damage and _leg_damage_at_step == 0:
        # Immediate damage from start
        n_act = world.n_actuators
        leg_map = {'FL': 0, 'FR': 1, 'RL': 2, 'RR': 3}
        if 'limbs' in args.wire and n_act == 8:         # actuators of the Bittle: RF LF RR LR
            leg_map = {'FR': 0, 'FL': 1, 'RR': 2, 'RL': 3}
        leg_id = leg_map.get(args.leg_damage.upper())
        if leg_id is not None:
            jpleg = n_act // 4
            _damaged_actuators = list(range(leg_id * jpleg, (leg_id + 1) * jpleg))
            # Make leg physically limp: zero actuator gains + minimal joint damping
            # Biology: a paralyzed leg has no muscle tone — it hangs limp
            # and provides no support. MuJoCo position actuators with kp=0
            # exert zero torque; near-zero damping lets the joint swing freely.
            leg_prefix = args.leg_damage.lower()  # 'fl', 'fr', 'rl', 'rr'
            joint_names = [f'{leg_prefix}_hip_yaw', f'{leg_prefix}_hip_pitch', f'{leg_prefix}_knee']
            for jname in joint_names:
                jid = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jid >= 0:
                    world._model.jnt_stiffness[jid] = 0.0
                    world._model.dof_damping[world._model.jnt_dofadr[jid]] = 0.01  # near-zero, not zero (stability)
            for aid in _damaged_actuators:
                if aid < world._model.nu:
                    world._model.actuator_gainprm[aid, 0] = 0.0  # kp = 0 → no servo torque
                    world._model.actuator_biasprm[aid, 1] = 0.0  # kp bias = 0
            print(f'\n  -- Leg Damage: {args.leg_damage.upper()} LIMP (actuator kp=0, joint damping=0.01) --')
            print(f'     Actuators {_damaged_actuators} zeroed, joints {joint_names} freed')
            _leg_damage_applied = True
    elif args.leg_damage and _leg_damage_at_step > 0:
        print(f'\n  -- Leg Damage: {args.leg_damage.upper()} scheduled at step {_leg_damage_at_step} --')

    # --- Issue #57: Autonomous Drive Loop ---
    drive_bridge = None
    if not args.no_drives:
        # No fallback: a run without drives is a different experiment and has to be
        # asked for with --no-drives (#402).
        from src.behavior.drive_motor_bridge import DriveMotorBridge
        drive_bridge = DriveMotorBridge(
            creature_type='dog',
            scene_instruction=scene_inst,
            drive_limits=profile.get('drive_limits') if profile else None,
        )
        if 'behaviours' in args.wire:
            from src.bridge.understand import UnderstandEngine
            _n_new = UnderstandEngine().inject_into_behavior_knowledge(knowledge['understand_result'], drive_bridge.knowledge)
            print(f'  *** WIRE behaviours: {_n_new} from the scene text, the planner can choose them (#447) ***')
        print(f'\n  -- Drive Loop: ACTIVE --')
        print(f'  Behaviors: {", ".join(drive_bridge.knowledge.get_all_names())}')
        print(f'  Drive → BehaviorPlanner → MotorPattern → CPG freq/amp modulation')
        if profile and 'drive_limits' in profile:
            dl = profile['drive_limits']
            print(f'  Drive limits: freq={dl.get("freq_min", "none")}-{dl.get("freq_max", "none")} amp={dl.get("amp_min", "none")}-{dl.get("amp_max", "none")}')
    else:
        print(f'\n  -- Drive Loop: DISABLED (--no-drives) --')

    # --- Issue #75: Sensory Environment ---
    sensory_env = None
    visual_env = None  # Phototaxis mode
    # Pre-init light body IDs so they always exist (used in FLOG block).
    # The 'if visual_env:' branch overwrites these when phototaxis is active.
    _lt_body_id = -1
    _lt_jnt_id = -1
    _lt_qposadr = -1
    _lt_dofadr = -1
    if drive_bridge and not args.no_sensory:
        try:
            if _scene_has_light:
                # Phototaxis mode: VisualEnvironment with camera
                from src.body.visual_environment import VisualEnvironment
                visual_env = VisualEnvironment(
                    world_size=10.0, seed=args.seed,
                    cam_width=64, cam_height=48,
                )
                # Skip camera renderer in sim — use geometric fallback
                # Camera is only needed on real hardware (cv2)
                # visual_env.init_renderer(world._model, world._data)
                visual_env.spawn_lights(count=1, min_dist=1.5, max_dist=3.0)
                # Set light body position via qpos
                light_id = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'light_target')
                if light_id >= 0:
                    light_jnt_id = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_JOINT, 'light_joint')
                    light_qposadr = world._model.jnt_qposadr[light_jnt_id]
                    light_pos = visual_env.get_light_positions()[0]
                    world._data.qpos[light_qposadr:light_qposadr + 3] = light_pos
                    world._data.qpos[light_qposadr + 3:light_qposadr + 7] = [1, 0, 0, 0]
                    light_dofadr = world._model.jnt_dofadr[light_jnt_id]
                    world._data.qvel[light_dofadr:light_dofadr + 6] = 0.0
                    mujoco.mj_forward(world._model, world._data)
                print(f'  Sensory: PHOTOTAXIS MODE — 1 light source, camera {64}x{48}')
                # Cache MuJoCo IDs for light body (used every step)
                _lt_body_id = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'light_target')
                _lt_jnt_id = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_JOINT, 'light_joint')
                if _lt_body_id >= 0 and _lt_jnt_id >= 0:
                    _lt_qposadr = world._model.jnt_qposadr[_lt_jnt_id]
                    _lt_dofadr = world._model.jnt_dofadr[_lt_jnt_id]
                else:
                    _lt_qposadr = -1
                    _lt_dofadr = -1
            else:
                from src.body.sensory_environment import SensoryEnvironment, ScentSource
                sensory_env = SensoryEnvironment(
                    world_size=10.0, seed=args.seed,
                    sound_interval=2000, sound_duration=500,
                )
                # Check if ball exists in scene
                ball_id = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'ball')
                if ball_id >= 0:
                    # Ball scene: set ball qpos explicitly (freejoint ignores XML body pos=)
                    ball_jnt_id = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_JOINT, 'ball_joint')
                    ball_qposadr = world._model.jnt_qposadr[ball_jnt_id]
                    ball_target = np.array(main._ball_positions[main._ball_stage])
                    world._data.qpos[ball_qposadr:ball_qposadr + 3] = ball_target
                    world._data.qpos[ball_qposadr + 3:ball_qposadr + 7] = [1.0, 0.0, 0.0, 0.0]
                    ball_dofadr = world._model.jnt_dofadr[ball_jnt_id]
                    world._data.qvel[ball_dofadr:ball_dofadr + 6] = 0.0
                    mujoco.mj_forward(world._model, world._data)
                    ball_xpos = world._data.xpos[ball_id].copy()
                    print(f'  Ball qpos set: target=({ball_target[0]:.1f}, {ball_target[1]:.1f}, {ball_target[2]:.2f})'
                          f'  actual xpos=({ball_xpos[0]:.1f}, {ball_xpos[1]:.1f}, {ball_xpos[2]:.2f})')
                    # Ball as single scent source (visual salience proxy)
                    sensory_env._scents = [ScentSource(
                        position=ball_xpos.copy(), strength=3.0, radius=1.5,
                        name='ball_scent', fixed=True
                    )]
                    creature._steer_gain = 0.15
                    print(f'  Sensory: BALL MODE -- target at ({ball_xpos[0]:.1f}, {ball_xpos[1]:.1f})')
                else:
                    sensory_env.spawn_scent(count=2, min_dist=1.0, max_dist=2.0)
                    print(f'  Sensory: 2 scent sources (1-2m), sounds every ~2k steps')
        except Exception as e:
            print(f'  Sensory env: init failed ({e})')
            sensory_env = None

    # === v4.2: HardwareDrift — inject measured mechanical drift ===
    from src.body.hardware_drift import HardwareDrift
    if args.drift_profile:
        hardware_drift = HardwareDrift.from_profile(args.drift_profile)
    else:
        hardware_drift = HardwareDrift()  # No-op

    # === v4.2: LightMemory — return to last known yaw when light lost ===
    light_memory = None
    if _scene_has_light:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
        from freenove_bridge import LightMemory
        light_memory = LightMemory(return_gain=0.4, timeout_seconds=10.0,
                                   z_sign=-1.0)  # Simulator: +Z → turn left
        print(f'  LightMemory: enabled (gain=0.4, timeout=10s)')

    start_step = 0
    _resume_spatial_map = None   # spatial_map is built later (~L1524); stash + apply after creation
    if args.resume and os.path.exists(args.resume):
        print(f'\n  Resuming from {args.resume}...')
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        # SNN file: try stored path first, then relative to checkpoint dir
        snn_file = ckpt.get('snn_file')
        if snn_file and not os.path.exists(snn_file):
            # Path was absolute on different machine — try sibling
            snn_file = os.path.join(os.path.dirname(args.resume), 'snn_state.pt')
        if snn_file and os.path.exists(snn_file):
            creature.snn.load(snn_file)
            print(f'  SNN loaded: {snn_file}')
        else:
            print(f'  ⚠ SNN state not found, starting fresh weights')
        if cb and 'cerebellum_state' in ckpt:
            cb.load_state_dict(ckpt['cerebellum_state'])
        # v4.2: Restore spatial map — DEFERRED: the spatial_map object is built
        # later (~L1524). Stash the state now, load it right after creation.
        if 'spatial_map' in ckpt:
            _resume_spatial_map = ckpt['spatial_map']
        start_step = ckpt.get('step', 0)
        gate.actor_competence = ckpt.get('actor_competence', 0.0)
        gate.cpg_weight = ckpt.get('cpg_weight', gate.cpg_max)
        gate.vel_ema = ckpt.get('vel_ema', 0.0)
        cpg_phases = ckpt.get('cpg_phases', None)
        cpg_step = ckpt.get('cpg_step', 0)
        if cpg_phases is not None and hasattr(spinal_cpg, '_phases'):
            spinal_cpg._phases = np.array(cpg_phases)
        spinal_cpg._step = cpg_step
        max_dist = ckpt.get('max_dist', 0.0)
        fall_count = ckpt.get('falls', 0)
        recovery_count = ckpt.get('recoveries', 0)
        best_upright_streak = ckpt.get('best_upright_streak', 0)
        last_pci = ckpt.get('pci', 0.0)
        total_steps = start_step + args.steps
        print(f'  Resumed at step {start_step:,} (cpg_step={cpg_step}, '
              f'competence={gate.actor_competence:.3f}, cpg={gate.cpg_weight:.0%})')

    # ================================================================
    # BRAIN PERSISTENCE: Auto-load brain if it exists (Issue #85)
    # ================================================================
    # This runs ALWAYS — not just on --resume. The brain is the creature's
    # long-term memory. A new run without --resume still loads existing
    # knowledge (episodic memory, concept graph, world model, skills).
    # Only SNN weights are reset on a fresh run (no --resume).
    # With --resume: SNN weights + brain both loaded.
    # Without --resume: fresh SNN weights + existing brain knowledge.
    # This is biologically correct: a puppy born with fresh synapses
    # but inheriting the body schema and instincts of its species.
    creature_base = os.path.join('creatures', args.creature_name.lower())
    brain_file_auto = os.path.join(creature_base, 'brain', 'brain.pt')
    if args.fresh:
        print(f'\n  --fresh: Skipping brain.pt — completely fresh start')
    elif os.path.exists(brain_file_auto) and hasattr(creature, 'brain') and creature.brain:
        from src.brain.brain_persistence import load_brain, brain_info
        bi = brain_info(brain_file_auto)
        print(f'\n  Brain found: {bi.get("n_episodes", 0)} episodes, '
              f'{bi.get("n_concepts", 0)} concepts, '
              f'{bi.get("snn_steps", 0)} SNN steps')
        # TOPOLOGY CHECK: if saved SNN size != current SNN size,
        # strip the SNN state from brain.pt before loading.
        # Cognitive components (memory, concepts, world model) still load.
        _brain_state = torch.load(brain_file_auto, map_location='cpu', weights_only=False)
        _snn_mismatch = False
        if 'snn' in _brain_state:
            _saved_v = _brain_state['snn'].get('V', None)
            if _saved_v is not None and _saved_v.shape[0] != creature.snn.config.n_neurons:
                _snn_mismatch = True
                print(f'  ⚠ Brain topology mismatch: saved SNN={_saved_v.shape[0]} neurons, '
                      f'current SNN={creature.snn.config.n_neurons}. Stripping SNN state.')
                del _brain_state['snn']
        # Save stripped state to temp file, load via standard load_brain()
        _tmp_brain = brain_file_auto + '.tmp'
        torch.save(_brain_state, _tmp_brain)
        del _brain_state
        load_brain(creature.brain, creature.snn, _tmp_brain)
        os.remove(_tmp_brain)
        if _snn_mismatch:
            print(f'  Brain loaded (cognitive only, SNN fresh): {brain_file_auto}')
        else:
            print(f'  Brain loaded: {brain_file_auto}')
        print(f'  → Episodic memory, concept graph, world model, skills restored')
    else:
        print(f'\n  No brain.pt found — starting with fresh cognitive state')

    recorder = None
    flog_path = None
    # Known issue #279 (14.08.2026): int(time.time()) is second-granular, so two runs
    # started in the same second share a run directory -- both write the SAME
    # training_log.bin concurrently (interleaved frames, unusable) and overwrite each
    # other's snn_state.pt / checkpoint.pt. Cost 160 compute-minutes once. The pid makes
    # the id unique per process regardless of start time.
    run_id = f'v043_{int(time.time())}_{os.getpid()}'
    creature_dir = f'creatures/{args.creature_name.lower()}/{run_id}'
    if not args.no_flog:
        try:
            from src.brain.creature_store import TrainingRecorder
            os.makedirs(creature_dir, exist_ok=True)
            flog_path = os.path.join(creature_dir, 'training_log.bin')
            flog_meta = {
                'creature': args.creature_name.lower(),
                'task': args.scene,
                'scene': terrain_cfg.terrain_type,
                'difficulty': terrain_cfg.difficulty,
                'steps': total_steps,
                'record_interval': args.record_interval,   # pose-logging cadence; render_bittle reads this for sim_dt timing
                'device': device,
                'version': f'v{_PACKAGE_VERSION}',
                'n_neurons': creature.snn.config.n_neurons,
                'population_sizes': {
                    'n_input': creature.n_input_neurons,
                    'n_output': creature.n_output_neurons,
                    'n_granule': len(creature.snn.populations.get('granule_cells', [])),
                    'n_golgi': len(creature.snn.populations.get('golgi_cells', [])),
                    'n_purkinje': len(creature.snn.populations.get('purkinje_cells', [])),
                    'n_dcn': len(creature.snn.populations.get('dcn', [])),
                    'n_motor_hidden': len(creature.snn.populations.get('motor_hidden', [])),
                    'n_total': creature.snn.config.n_neurons,
                },
                # Observation-only: makes every FLOG self-describing so a
                # variance study can pair runs by seed + the gated knobs.
                # Metadata only — does NOT touch physics/learning (bit-identical).
                #
                # The behaviour-defining flags below were MISSING until task #95, and it
                # cost a full session: run B (v043_1782653493) turned out to have used
                # seed 4 rather than the default 42, and a different wall_memory_weight
                # than the log entries claimed.  Both had to be back-computed from the
                # measurements, and every A/B comparison made against it in the meantime
                # was void.  A run that cannot say how it was produced is not evidence.
                # If a flag changes behaviour, it belongs here.
                'config': {
                    'seed': args.seed,
                    'wall_distance': args.wall_distance,
                    'no_wall_reset': bool(args.no_wall_reset),
                    'no_balance': bool(args.no_balance),
                    'no_drives': bool(args.no_drives),
                    'coord_reward_weight': args.coord_reward_weight,
                    'reward_blend': args.reward_blend,
                    'snn_substeps': args.snn_substeps,
                    # The Bittle MJCF carries its own timestep and the trainer adopts it
                    # (0.002 instead of the 0.005 default). Without it in the header any
                    # offline analysis has to guess, and a factor of 2.5 looked like the
                    # robot slipping when it was a mismatched dt.
                    'timestep': float(args.timestep),
                    # --- task #84 wall avoidance -------------------------------------
                    'imu_obstacle': bool(getattr(args, 'imu_obstacle', False)),
                    'imu_ob_backup': int(getattr(args, 'imu_ob_backup', 0)),
                    'honest_odometry': bool(getattr(args, 'honest_odometry', False)),
                    'honest_velocity': bool(getattr(args, 'honest_velocity', False)),
                    'honest_map': bool(getattr(args, 'honest_map', False)),
                    'honest_obstacle': bool(getattr(args, 'honest_obstacle', False)),
                    'block_aversion_weight': float(getattr(args, 'block_aversion_weight', 0.0)),
                    'wall_memory_weight': float(getattr(args, 'wall_memory_weight', 0.0)),
                    'wall_memory_radius': float(getattr(args, 'wall_memory_radius', 0.0)),
                    'danger_steer_weight': float(getattr(args, 'danger_steer_weight', 0.0)),
                    'danger_steer_radius': float(getattr(args, 'danger_steer_radius', 0.0)),
                    # --- task #92 steering -------------------------------------------
                    'steering_mode': str(getattr(args, 'steering_mode', 'offset')),
                    # --- learning / curiosity ----------------------------------------
                    'curiosity_learning_progress': bool(getattr(args, 'curiosity_learning_progress', False)),
                    'curiosity_lp_scale': float(getattr(args, 'curiosity_lp_scale', 1.0)),
                    'neural_cpg': bool(getattr(args, 'neural_cpg', False)),
                    'hardware_sensors': bool(getattr(args, 'hardware_sensors', False)),
                    'fresh': bool(getattr(args, 'fresh', False)),
                    'steps': int(getattr(args, 'steps', 0)),
                    'scene': str(getattr(args, 'scene', '')),
                    'creature_name': str(getattr(args, 'creature_name', '')),
                },
            }
            recorder = TrainingRecorder(flog_path, meta=flog_meta)
            print(f'  FLOG: {flog_path}')
        except Exception as e:
            print(f'  FLOG init failed: {e}')

    try:
        knowledge_log = {
            'scene': args.scene, 'source': knowledge['source'],
            'behaviors': [{'name': b.name, 'priority': b.priority, 'drive': b.drive, 'description': b.description} for b in knowledge['behaviors']],
            'terrain': {
                'type': terrain_cfg.terrain_type,
                'difficulty': terrain_cfg.difficulty,
                'max_height': terrain_cfg.max_height,
                'size_x': terrain_cfg.size_x,
                'size_y': terrain_cfg.size_y,
                'resolution': terrain_cfg.resolution,
                'seed': terrain_cfg.seed,
            },
            'drives': scene_inst.drive_biases if scene_inst else {},
        }
        # Save knowledge log into the run directory (alongside FLOG)
        knowledge_dir = creature_dir if creature_dir else f'creatures/{args.creature_name.lower()}'
        os.makedirs(knowledge_dir, exist_ok=True)
        with open(os.path.join(knowledge_dir, 'knowledge.json'), 'w') as f:
            json.dump(knowledge_log, f, indent=2)
    except Exception:
        pass

    print(f'\n{"="*65}')
    print(f'  {args.creature_name} begins learning: "{args.scene}"')
    print(f'{"="*65}\n')

    # Training Loop
    t_start = time.perf_counter()

    # Step-time profiling (Issue: step-time explosion)
    _profile = {'sensor': 0.0, 'sensory_env': 0.0, 'creature_step': 0.0,
                'brain': 0.0, 'flog': 0.0, 'mujoco': 0.0, 'other': 0.0}
    _profile_window = 1000
    max_dist = 0.0
    fall_count = 0
    recovery_count = 0
    best_upright_streak = 0
    current_upright_streak = 0
    step_times = deque(maxlen=2000)  # Bounded — prevents O(N) growth over long runs
    last_pci = 0.0
    brain_result = {}

    # --- Stuck detection (Increment A2, observation only — Decision #203) ---------
    # Sim ground-truth label vs. hardware-available accelerometer proxy. Updated
    # every step (below); only the current value is written to FLOG at log_every.
    # Constants are starting points, to be tuned against the proxy<->label
    # correlation study. NOT used for learning or control (runs stay bit-identical).
    STUCK_WINDOW = 30          # ~1.9 s at ~16 sps (hardware-sensors run)
    STUCK_DISP_EPS = 0.002     # m net displ. over window; ~1/2 the observed steady-walk floor (~0.004, Run-D #95)
    STUCK_SPEED_EPS = 0.02     # m/s instantaneous (logged for comparison only)
    _acc_grav_ema = None        # lazy-init from first valid reading (avoids 9.81-vs-0 startup spike)
    _acc_dyn_ema = 0.0          # high-pass dynamic-acceleration energy (hardware-able proxy)
    _acc_dyn_base = 0.0         # slow baseline of the same signal while the gait drives (#298)
    # --- phase-locked forward thrust (#299) ----------------------------------
    # Measurement only in v0.8.9: nothing reads these, they are logged so the signal
    # can be judged against the stuck labels before anything depends on it.
    # Rationale: leg odometry alone CANNOT see a blocked robot. The servos are
    # position-controlled, so a body pinned against the wall still cycles its joints
    # and the feet simply slip -- forward kinematics would report motion that is not
    # happening. The IMU has to be the second source. Each gait cycle pushes the body
    # forward once, which leaves a pattern in accel_x anchored to the gait phase. Under
    # contact the legs keep thrashing (accel energy stays up -- measured ratio 0.721,
    # too weak to separate) but the PHASE-LOCKED component collapses, because the body
    # can no longer be pushed. This differs from coord_conc, which measures how sharp
    # the gait-band peak is with no reference to phase (ratio 0.899, weaker still).
    PLOCK_BINS = 16             # phase bins across one gait cycle
    # --- actuator -> qpos mapping for the joint tracking error (#299) ---------
    # v0.8.6.4 compared qpos[7:7+n_act] against ctrl[:n_act], assuming actuator i
    # drives joint i and both share a zero. Neither holds in MuJoCo. The result was a
    # near-constant 1.14 rad (65 deg) with a 3 % spread over the whole run -- a fixed
    # offset, not a tracking error. The real mapping goes through actuator_trnid
    # (which joint an actuator drives) and jnt_qposadr (where that joint sits in qpos).
    _act2qpos = []
    try:
        for _ai in range(n_act):
            _jid = int(world._model.actuator_trnid[_ai, 0])
            _act2qpos.append(int(world._model.jnt_qposadr[_jid]) if _jid >= 0 else -1)
    except Exception:
        _act2qpos = []
    print(f'  Joint tracking: actuator->qpos map {"built" if _act2qpos else "UNAVAILABLE"}'
          + (f' {_act2qpos}' if _act2qpos else ''))
    # --- wall contact, GROUND TRUTH for calibration only (#299) ---------------
    # Read straight from MuJoCo's contact list: is any body geom touching wall_geom.
    # This is privileged and stays privileged -- it is never read by a control path,
    # only logged, so the honest candidates can be judged against something that is
    # actually true. The existing 'stuck' label turned out to be useless as a target:
    # it fires in 54.6 % of all frames because STUCK_DISP_EPS (0.002 m over 30 steps)
    # dates from a run where the robot moved three times as fast, so today's normal
    # walking counts as stuck. Measuring candidates against it compared noise to noise.
    _wall_geom_id = -1
    try:
        _wall_geom_id = int(mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_GEOM, 'wall_geom'))
    except Exception:
        _wall_geom_id = -1
    if _scene_has_wall:
        print(f'  Wall contact truth: wall_geom id={_wall_geom_id} '
              f'({"available" if _wall_geom_id >= 0 else "NOT FOUND -- contact truth unavailable"})')
    _plock_bin = [0.0] * PLOCK_BINS     # per-bin running mean of forward acceleration
    _plock_seen = [0] * PLOCK_BINS      # samples per bin, for the warm-up guard
    _plock_amp = 0.0            # max-min across bins = strength of the phase-locked thrust
    _acc_base_n = 0             # samples in the baseline; warm-up guard before the trigger arms
    _acc_base_sum = 0.0         # warm-up accumulator: plain mean over the first samples, because
    ACC_BASE_WARM = 400         # an EMA seeded at 0 needs ~1000 steps to converge, and until then
                                # the trigger compares against a meaningless reference (v0.8.8 fix)
    _stuck_honest = False       # IMU-only stuck label; computed always, used when --honest-odometry
    _honest_odo = bool(getattr(args, 'honest_odometry', False))
    _honest_frac = float(getattr(args, 'honest_stuck_frac', 0.5))
    _horiz_speed = 0.0
    _progress = float('nan')
    _pos_window = deque(maxlen=STUCK_WINDOW)   # base (x,y) history for net-displacement label
    _stuck_truth = False

    # Drive loop state (for logging)
    current_behavior = 'walk'
    creature.brain.synaptogenesis.window_copies = 'window' in args.wire
    current_freq_scale = 1.0
    current_amp_scale = 1.0

    # Auto-reset state
    auto_reset_limit = args.auto_reset
    consecutive_fallen = 0
    reset_count = 0

    # Issue #110: Velocity-based stuck detection for Go2
    # The Go2 can lie on its side with upright ~0.35, which doesn't
    # trigger is_fallen() (threshold 0.3). It then lies motionless
    # for thousands of steps wasting training time.
    # Fix: if velocity ≈ 0 AND upright < 0.7 for 200+ steps → stuck.
    _stuck_counter = 0
    _STUCK_THRESHOLD_STEPS = 200  # ~6 seconds at 30ms/step
    _STUCK_VELOCITY_MAX = 0.005   # m/s — basically motionless
    _STUCK_UPRIGHT_MAX = 0.7      # below this = not standing properly

    # Issue #125: Progress-based stuck detection
    # The upright-based detector misses cases where the robot stands
    # upright (0.83) but walks in place or rolls without forward progress.
    # This detector resets if the robot makes zero forward progress
    # for an extended period, regardless of upright state.
    # Biology: a dog that isn't going anywhere needs help.
    _progress_stuck_counter = 0
    _PROGRESS_STUCK_STEPS = 500   # ~15 seconds — longer than upright detector
    _progress_last_max_dist = 0.0

    # --- Issue #103: Wall episode state ---
    wall_episode_count = 0
    _wall_last_obs_dist = 4.0  # hysteresis: remember last known distance
    _wall_obs_cooldown = 0     # steps since last wall detection
    _wall_pause_counter = 0    # steps to stand still after wall contact before reset
    _WALL_PAUSE_STEPS = 50     # ~1.5s at 33 sps — visible "perplex" moment

    # --- Run-and-Tumble chemotaxis state machine (v0.4.8) ---
    # Biology: chemotaxis is NOT continuous steering. It is discrete:
    #   SNIFF → TUMBLE (orient) → RUN (straight) → SNIFF again.
    # Ref: Berg & Brown 1972 (E. coli), Catania 2013 (star-nosed mole).
    # Continuous steering causes circling (v0.4.7 failure mode).
    _RT_STATE = 'RUN'          # Current state: 'RUN', 'SNIFF', 'TUMBLE'
    _RT_TIMER = 0              # Steps remaining in current state
    _RT_RUN_DURATION = 40      # Steps per RUN phase (~1.3s at 33sps, ~1.5 gait cycles)
    _RT_RUN_DURATION_BASE = 40 # Base value (adapts based on improvement)
    _RT_RUN_DURATION_MAX = 120 # Max extended RUN (was 200 — shorter to stay near scents)
    _RT_TUMBLE_DURATION = 12   # Steps per TUMBLE phase (~0.4s — quick head turn)
    _RT_TUMBLE_IMPULSE = 0.0   # Steering impulse computed during SNIFF
    _RT_SM_BEFORE = 0.0        # Smell strength at start of RUN (for improvement check)
    _RT_DEAD_ZONE = 0.15       # rad (~8.6°) — don't tumble if already aimed
    _RT_MIN_SM = 0.10          # Minimum smell strength to trigger steering

    # --- Issue #76d: Ball approach reward state ---
    # Biology: Dopamine burst on approach to salient stimulus (Schultz 1997).
    # The SNN learns to navigate toward ball via DA signal, not motor hacks.
    prev_ball_dist = None  # initialized on first step when ball exists
    ball_approach_reward = 0.0
    # Track best ball distance DURING episodes (not at reset time)
    # At reset, prev_ball_dist is >8m so we'd miss the actual minimum.
    main._ball_best_dist_running = 99.0  # Updated every step

    # --- Developmental Schedule (Issue #68b) ---
    # Biology: neonatal sensorimotor development.
    # Perturbation forces + forward model sensor augmentation.
    dev_schedule = DevelopmentalSchedule(
        total_steps=total_steps,
        config=DevelopmentalConfig(
            perturb_enabled=False,          # Disabled: perturbation hurts flat, not needed for hilly
            perturb_force_max=0.3,
            perturb_interval=100,
            perturb_duration=5,
            forward_model_warmup_steps=10000,
        )
    )
    print(f'  Developmental Schedule: perturbation 0.3N (competence-gated), FM warmup 10k steps')

    # --- Gait Quality Metrics (v0.7.0 Pillar 3) ---
    gait_cfg = GaitQualityConfig(standing_height=standing_h)
    gait_analyzer = GaitQualityAnalyzer(config=gait_cfg)
    print(f'  Gait Quality: {GAIT_QUALITY_VERSION} (analysis every {gait_cfg.analysis_interval} steps, buffer {gait_cfg.joint_buffer_size})')

    # --- Body Awareness (v0.7.0 Pillar 1) ---
    # Dead-leg threshold: tuned for 12-DOF quadrupeds (Freenove/Go2).
    # Smaller creatures (Bittle 8-DOF) have lower responsiveness due to
    # smaller joint amplitudes — use profile-aware threshold.
    _dead_thresh = 0.20  # default for 12-DOF
    _ba_enabled = True
    if profile and profile.get('joints_per_leg', 3) == 2:
        _ba_enabled = False  # Bittle: amplitudes too small for reliable limb detection
    body_awareness = BodyAwareness(
        joints_per_leg=world.n_actuators // 4,
        n_legs=4,
        detection_delay=500,
        dead_threshold=_dead_thresh,
        degraded_threshold=0.35,
    )
    body_awareness.enabled = _ba_enabled
    print(f'  Body Awareness: {BODY_AWARENESS_VERSION} (limb detection, auto-disconnect)'
          f'{" — DISABLED (small creature)" if not _ba_enabled else ""}')

    # --- Spatial Map (v0.7.0 Pillar 2) ---
    spatial_map = SpatialMap(world_size=10.0, grid_resolution=20)
    print(f'  Spatial Map: {SPATIAL_MAP_VERSION} (path integration, {spatial_map.grid_resolution}x{spatial_map.grid_resolution} grid)')
    if _resume_spatial_map is not None:
        spatial_map.load_state_dict(_resume_spatial_map)
        print(f'  Spatial map restored from checkpoint')

    # --- Directed Learning (v0.7.0 Pillar 5) ---
    directed_learning = DirectedLearning(
        eval_interval=2000,    # Evaluate every 2k steps (~60s at 33sps)
        test_duration=1000,    # Test each hypothesis for 1k steps (~30s)
    )
    print(f'  Directed Learning: {DIRECTED_LEARNING_VERSION} (eval every {directed_learning.eval_interval} steps, test {directed_learning.test_duration} steps)')

    # --- Episode Analyzer (Meta-Learning Loop Phase A) ---
    episode_analyzer = EpisodeAnalyzer(
        min_events_for_analysis=4,
        max_events=200,
        confidence_threshold=0.5,
    )
    print(f'  EpisodeAnalyzer: v0.1.0 (Phase A meta-learning loop)')

    # --- Strategy Adapter (Meta-Learning Loop Phase B) ---
    strategy_adapter = StrategyAdapter(
        confidence_threshold=0.5,
        max_adjustment_pct=0.3,
    )
    # Initialize with current RT parameters
    strategy_adapter.params['rt_run_duration'] = float(_RT_RUN_DURATION)
    strategy_adapter.params['rt_tumble_duration'] = float(_RT_TUMBLE_DURATION)
    print(f'  StrategyAdapter: v0.1.0 (Phase B meta-learning loop)')

    # --- Curiosity Explorer (Meta-Learning Loop Phase C) ---
    curiosity_explorer = CuriosityExplorer()
    print(f'  CuriosityExplorer: v0.1.0 (Phase C meta-learning loop)')

    # --- Hypothesis Generator (Meta-Learning Loop Phase D) ---
    hypothesis_generator = HypothesisGenerator(min_insight_confidence=0.5)
    print(f'  HypothesisGenerator: v0.1.0 (Phase D meta-learning loop)')
    creature.brain.drives.use_progress = 'progress' in args.wire
    _legs, _leg_qpos = None, None
    if set(args.wire) & {'limbs', 'slopes'} and world.n_actuators == 8:      # the Bittle: actuators RF LF RR LR, joints in another order
        from src.body import bittle as _bittle
        _legs = _bittle.LEG_ACTUATORS
        _leg_qpos = world._model.jnt_qposadr[world._model.actuator_trnid[_legs, 0]]
        if not args.hardware_sensors:                      # the real Bittle has no foot sensors (#389)
            foot_sensor.feel_with(world._model, _bittle.FOOT_BODIES)
    creature._honest_body, creature._no_angles = bool(args.honest_body), _no_angles
    if 'limbs' in args.wire and _legs:
        _ba_enabled = body_awareness.enabled = not _no_angles      # without a measured angle no leg can be found lame
        body_awareness.asked = 0.05
        spinal_cpg._leg_amplitude_scale = [1.0] * 4
        print('  *** LIMBS: joints and legs of the Bittle in the right order, limb monitor '
              + ('off, the servos report nothing' if _no_angles else 'on') + '; foot sensors '
              + ('none, like the real one' if args.hardware_sensors else 'on') + ' (#451, #389) ***')
    if 'slopes' in args.wire:
        terrain_reflex.for_small_body()
    if 'nuclei' in args.wire and cb is not None:
        cb.wake_cells()
    _experience = None
    if 'experience' in args.wire:
        from src.brain.experience import Experience
        _experience = Experience(episode_analyzer, strategy_adapter, curiosity_explorer)
        creature.brain.push = _experience.push
    if 'body' in args.wire and args.hardware_sensors:
        # the other sensor list has these values where the brain looks for them already
        _n = world.n_actuators
        creature.brain.sense_map = {'upright': 13, 'joints': _n} if _n <= 8 else {'upright': 17, 'joints': _n}
        _jm = world._model
        _js = [next(j for j in range(_jm.njnt) if _jm.jnt_qposadr[j] == creature._qpos_offset + k) for k in range(_n)]
        if _no_angles:                                # commands come in the order of the actuators
            _js = _jm.actuator_trnid[:_n, 0]
        creature.brain.joint_range = (_jm.jnt_range[_js, 0].copy(), _jm.jnt_range[_js, 1].copy())
    if 'prediction' in args.wire:
        creature.brain.world_model.enable_readout()
    creature.brain.synaptogenesis.completes = 'concepts' in args.wire
    if 'units' in args.wire:
        creature.brain.mv = 25.0
    if 'attention' in args.wire:
        creature.brain.enable_attention(seed)
    if 'forward' in args.wire and cb is not None:
        cb.inferior_olive.own_joints = not _no_angles   # nothing to compare a command with
        _by_motor = world._model.jnt_qposadr[world._model.actuator_trnid[:world.n_actuators, 0]]
    _autonomy, _rest = None, 0.0
    if set(args.wire) & {'needs', 'sleep', 'self'}:
        from src.brain.autonomy import Autonomy
        _parts = [p for p in ('needs', 'sleep', 'self') if p in args.wire]
        _autonomy = creature.brain.autonomy = Autonomy(creature.brain, args.timestep, args.wake_minutes, args.sleep_minutes, _parts)
        if 'sleep' in _parts:
            creature.brain.enable_sleep(int(creature.SNN_SUBSTEPS), float(args.timestep))
        if 'self' in _parts:
            from src.brain.gwt_bridge import GWTModule
            creature.brain.gwt.register_module(GWTModule('self', creature.brain.gwt.config.n_neurons, str(creature.brain.device)))
        print(f'  *** AUTONOMY: {", ".join(_parts)}; tired after about {args.wake_minutes:g} min, sleeps {args.sleep_minutes:g} min (#450) ***')
    creature.snn.serotonin_ahp = 0.5 if 'serotonin' in args.wire else 0.0
    creature.snn.golgi_current = 0.3 if 'golgi' in args.wire else 0.0
    if 'hypotheses' in args.wire:
        directed_learning.takes_suggestions = True
    if 'skills' in args.wire:
        creature.brain.skills.begin_skill('walk', 'the first gait')
        _walk_now, _walk_before = 0.0, 0.0
    if 'others' in args.wire:
        creature.brain.enable_tom()

    # Increment b (#208): buffered IMU coordination reward (flag-gated, default OFF).
    # Rolling ~2000-step buffer of acc_x + pitch_rate; every _COORD_K steps the gait-band
    # spectral concentration (peak/sum, periods 8..120, detrended) is recomputed and held.
    # Validated walk-vs-babble separation 1.69x @ W=2000 (substrate #207/#208). When the
    # weight is 0.0 the whole computation is gated out -> bit-identical to baseline.
    _coord_w = float(args.coord_reward_weight)
    _COORD_W = 2000          # buffer length (validated sweet spot)
    _COORD_K = 250           # recompute interval (value held between)
    _coord_buf_ax = deque(maxlen=_COORD_W)
    _coord_buf_pr = deque(maxlen=_COORD_W)
    _coord_concentration = 0.0
    # Block aversion (#213/#206): rolling yaw-scrub buffer. Intrinsic, flag-gated.
    _block_w = float(args.block_aversion_weight)
    _block_buf = deque(maxlen=args.block_aversion_window)
    _steer_buf = deque(maxlen=args.block_aversion_window)   # commanded steering, fed back into the variance (efference copy)
    _block_aversion = 0.0
    _wall_mem_w = float(args.wall_memory_weight)   # Task #84 step 2: anticipatory boundary-aversion weight (0.0=off=bit-identical)
    _wall_mem_r = float(args.wall_memory_radius)   # Task #84 step 2: anticipation radius (m)
    # Task #84 step 4: the away-from-danger DRIVE (the actor steps 1-3 never had).
    _danger_w = float(args.danger_steer_weight)    # 0.0 = off = bit-identical
    _danger_r = float(args.danger_steer_radius)
    _danger_steer = 0.0                            # steering contribution applied this step
    _danger_side = 0                               # committed evasion side: +1 = turn right, -1 = turn left, 0 = not committed
    _DANGER_HEADON_EPS = 0.15                      # |sin(bearing)| below this counts as head-on
    _danger_steps = 0                              # diagnostic: steps the drive was active
    if _danger_w > 0.0:
        print(f'  Danger steer drive: ON  weight={_danger_w:.3f}  radius={_danger_r:.2f}m  '
              f'(continuous away-from-danger actor, pre-efference)')
    _wall_anchored = False   # Task #84 step 1: latch -- danger landmark stamped ONCE at first wall contact (no per-step re-averaging -> no drift)
    # Task #84 step 1 fix: a progress-stall only counts as WALL contact once the robot has
    # walked INTO the wall zone (true fwd x). Without it the stall fires during the early
    # maturation/arc phase and anchors the danger landmark near home (observed: conf 0.37
    # => written ~step 57).
    # Known issue #281 (14.08.2026): this used to be the CONSTANT 0.15, calibrated for the
    # default wall face at 0.25. inject_wall() centres the wall on _wall_distance with
    # thickness 0.20, so the face sits at (_wall_distance - 0.10). At --wall-distance 1.5
    # the face is at 1.40 while the guard still opened at 0.15 -- effectively no guard, and
    # the first arbitrary stall past 15 cm got stamped and latched for the whole run
    # (observed: wall landmark at x=0.306 instead of ~1.40). Derive it from the actual wall
    # geometry instead, with a tolerance for the torso half-length in front of the face.
    _WALL_FACE_X = (_wall_distance - 0.10) if _scene_has_wall else 0.25
    # 03.09.2026, NOTE not a change: head collision geoms pushed the body's forward
    # reach from 68 mm to 102 mm, so at --wall-distance 0.35 this constant sits at
    # 0.15 while the head touches at 0.148. It still opens -- the robot approaches
    # yawed and gets closer than the head-on figure -- but the margin is now two
    # millimetres and does not track the model. A version deriving it from the loaded
    # model was built and reverted the same day (log #299): it changed nothing
    # measurable, and the case it was meant to cover does not arise, because the
    # rangefinder branch below is an elif -- once the ultrasonic sensor sees
    # something, this guard is not reached at all. It stays as the blind fallback
    # for out-of-range, the sub-2-cm dead zone and --honest-obstacle. If a later
    # model change moves the contact point again, this is the line that breaks
    # quietly: scripts/probe_head_wall.py measures the true value.
    _WALL_ANCHOR_MIN_X = max(0.15, _WALL_FACE_X - 0.12)
    if _scene_has_wall:
        print(f'  Wall anchor guard: face={_WALL_FACE_X:.2f}m  min_x={_WALL_ANCHOR_MIN_X:.2f}m')
    # Sim-side scaffold; HW-honest IMU-only blocked-detector is the deferred pre-step-2 audit.
    # Obstacle Run-and-Tumble (#108 RT, Marc): discrete RUN/SNIFF/TUMBLE driven by
    # the IMU block signal, mirroring the chemotaxis state machine. Active only under
    # --imu-obstacle. RUN = straight, full gait (kwkF); TUMBLE = committed turn at
    # full gait (kwkL); SNIFF = evaluate block_aversion, tumble again if still blocked.
    # Replaces the continuous throttle+bias reflex that trapped the robot in slow-turn
    # limbo. The primitives (forward, turn) already exist — this just sequences them.
    _OB_STATE = 'RUN'
    _ob_side = 1.0          # Log #270: latched turn direction for --imu-ob-side danger
                            # (+1 until the first geometric side is available; 'fixed' never
                            # changes it, which keeps earlier runs bit-identical)
    _OB_TIMER = int(args.imu_ob_run)
    _OB_STEER = 0.0                                   # steering applied this step (0 in RUN, committed in TUMBLE)
    _OB_RUN = int(args.imu_ob_run)
    _OB_TUMBLE = int(args.imu_ob_tumble)
    _OB_TURN_GAIN = float(args.imu_ob_turn_gain)
    _OB_BLOCK_ON = float(args.imu_ob_block_on)
    _OB_SOURCE = str(getattr(args, 'ob_source', 'imu'))
    _OB_RANGE_ON = float(getattr(args, 'ob_range_on', 0.20))
    _OB_BACKUP = int(getattr(args, 'imu_ob_backup', 0))   # 0 = no BACKUP state = original path
    _ob_tumbles = 0
    _ob_backups = 0
    _yaw_scrub_val = 0.0
    if _block_w > 0.0:
        print(f'  Block aversion: ON  weight={_block_w:.3f}  window={args.block_aversion_window}  '
              f'(intrinsic; the drive machinery must LEARN to avoid)')
    # known_issue #282: under 'offset' the steering command is computed, added and then
    # discarded by the controller (~2 deg/s against 2.84 deg/s trot self-drift). Costs
    # three 20k runs on 14.08. before it was noticed, so say it out loud.
    if args.steering_mode == 'offset':
        _steer_terms = []
        if float(args.danger_steer_weight) > 0.0:
            _steer_terms.append('--danger-steer-weight')
        if float(args.curiosity_steer_weight) > 0.0:
            _steer_terms.append('--curiosity-steer-weight')
        if float(getattr(args, 'steer_undamped', 0.0)) > 0.0:
            _steer_terms.append('--steer-undamped')
        if args.imu_obstacle:
            _steer_terms.append('--imu-obstacle (TUMBLE turn)')
        if _steer_terms:
            print('  \u26a0 steering-mode=offset: ' + ', '.join(_steer_terms) +
                  ' will have almost NO effect (known_issue #282).')
            print('    Use --steering-mode gait_blend for any run meant to measure turning.')
    if _coord_w > 0.0:
        print(f'  Coordination reward: ON  weight={_coord_w:.3f}  buffer W={_COORD_W} K={_COORD_K}')

    # ---- Live dashboard (Task #61/#70) ---------------------------------------
    # Push the REAL flog_data stats dict to the ws://localhost:5001 broadcaster
    # (dashboard_views #61); viewer = src/viz/sim_live.html. ECHTE WERTE ODER
    # NICHTS (#196): forward exactly the FLOG dict, never a derived value.
    # Default OFF => no call => bit-identical. ON => additive observability only
    # (no SNN/training touch, like the #152 logging fix). Live cadence follows
    # --log-every (the push sits in the flog gate); the wall test runs at 1.
    _dash_on = bool(getattr(args, 'dashboard', False))
    _dash_push = None
    if _dash_on:
        try:
            from src.viz.dashboard_views import start_websocket, update_training_state
            start_websocket()
            _dash_meta = {'source': 'sim', 'creature': args.creature_name,
                          'scene': args.scene, 'wall_distance': float(args.wall_distance),
                          'total_steps': total_steps, 'seed': args.seed}

            def _dash_push(_fd, _m=_dash_meta, _u=update_training_state):
                _u({**_fd, **_m})

            print('  \U0001f4e1 Live dashboard: ON  ws://localhost:5001  '
                  '(open src/viz/sim_live.html in a browser)')
            print(f'     live cadence = --log-every ({log_every}); use 1 for a smooth view')
            if recorder is None:
                print('     \u26a0 FLOG is OFF (--no-flog) -> no live data will be pushed')
        except Exception as _dash_e:
            _dash_on = False
            print(f'  \u26a0 Live dashboard disabled ({_dash_e}); run continues normally')

    # Control group (#376): after building, resuming and all init options, before step one.
    if args.freeze_weights == 'cerebellum' and not cb:
        raise SystemExit('--freeze-weights cerebellum: this run has no cerebellum')
    if args.same_start:
        creature.snn.bound_weights()
    if args.freeze_weights in ('all', 'snn'):
        creature.snn.freeze_weights(bounded=args.same_start)
    if args.freeze_weights in ('all', 'cerebellum') and cb:
        cb.freeze_weights()
    if args.freeze_weights:
        print('  Weights: FROZEN (--freeze-weights): ' + {
            'all': 'SNN, cerebellum, no synapse growth', 'snn': 'SNN, no synapse growth; the cerebellum learns',
            'cerebellum': 'cerebellum; the SNN learns'}[args.freeze_weights])
    _snn_crc_start = creature.snn.weights_checksum()
    _cb_crc_start = cb.weights_checksum() if cb else 0

    _course_integral = CourseIntegral(args.course_integral) if args.course_integral else None
    _course_command, _course_hold = 0.0, False
    _obstacles = _avoid_zone = None
    _avoid_steer = _avoid_reflex = 0.0
    if args.obstacle_course:
        from src.body.obstacle_course import ObstacleCourse
        _obstacles = ObstacleCourse(world._model, world._data, args.timestep, *args.obstacle_course,
                                    'random' if args.avoid == 'random' else 'paired', seed)
        if args.avoid in ('learn', 'random'):
            if not cb:
                raise SystemExit(f'--avoid {args.avoid} needs the cerebellum')
            from src.brain.avoidance_zone import AvoidanceZone
            _avoid_zone = AvoidanceZone(len(creature.snn.populations['granule_cells']), args.timestep, seed,
                                        args.avoid_lr, args.avoid_gain, args.avoid_olive)
            _avoid_crc = _avoid_zone.checksum()
        print(f'  *** OBSTACLE COURSE: {args.obstacle_course[0]} approaches to learn, '
              f'{args.obstacle_course[1]} to test, avoidance {args.avoid} (#434) ***')
    _yard, _centres = args.yard or None, None
    _centre_steer, _centre_amp, _centre_action, _centre_ball = 0.0, 1.0, 'walk', 0.0
    _CENTRE_GAIT = {'walk': 'trF', 'turn': 'vtF', 'back': 'bkF', 'stay': 'trF'}
    if _yard:
        if not isinstance(_yard, Yard):
            raise SystemExit('--yard needs an external scene, for example --creature-name bittle')
        _yard.attach(world._model, world._data, args.timestep)
        if sensory_env:                       # the nose of the drives smells the yard, nothing else
            from src.body.sensory_environment import ScentSource
            sensory_env._scents = [ScentSource(position=np.array([x, y, 0.0]), radius=0.18, name=n, fixed=True)
                                   for n, (k, x, y) in _yard.things.items() if k == 'scent']
        print(f'  *** PLAY YARD: {len(_yard.boxes)} boxes, {len(_yard.things)} things (#440) ***')
    if args.centres == 'on':
        if not _use_opencat_gait:
            raise SystemExit('--centres on needs the OpenCat gaits (Bittle, --neural-cpg)')
        from src.brain.action_centres import ActionCentres
        _without = [p for p in args.centres_without.split(',') if p]
        _memory = None
        if args.centres_memory is not None:
            from src.brain.place_memory import PlaceMemory
            _memory = PlaceMemory()
        _centres = ActionCentres(args.timestep, seed, _without, _memory)
        if args.centres_memory and os.path.exists(args.centres_memory):
            _memory.load(args.centres_memory, _centres)
            print(f'  *** PLACE MEMORY: {len(_memory.known)} things of a former life, {args.centres_memory} (#445) ***')
        elif _memory:
            print('  *** PLACE MEMORY: on, nothing known yet (#445) ***')
        print('  *** ACTION CENTRES: target map and selection on'
              + (f', without {", ".join(_without)}' if _without else '') + ' (#440) ***')

    for step in range(start_step, total_steps):
        if args.freeze_weights_at and step == args.freeze_weights_at:
            creature.snn.freeze_weights()
            if cb:
                cb.freeze_weights()
            if _course_integral:
                _course_integral.held = True
            print(f'  Weights: FROZEN from step {step} on (--freeze-weights-at)')
        if args.servo_gain_until and step == args.servo_gain_until:
            print(f'  *** SERVO GAIN: {restore_servo_gain(creature.world._model, args._interventions)} '
                  f'servos back to full strength at step {step} ***')
        t_step = time.perf_counter()
        _tp0 = t_step  # profile marker
        sensor_data = {}
        try:
            sensor_data = world.get_sensor_data(creature.body_name)
        except Exception:
            pass

        cur_x = float(world._data.qpos[0])
        prev_x = getattr(creature, '_prev_x', cur_x)
        forward_vel = cur_x - prev_x
        creature._prev_x = cur_x
        upright = sensor_data.get('upright', 1.0)
        height = sensor_data.get('height', 0.3)
        prev_upright = getattr(creature, '_prev_upright', upright)
        creature._prev_upright = upright
        is_fallen = creature.is_fallen()
        vel_mps = max(0.0, forward_vel / args.timestep)
        # --- honest forward velocity (#301 A1) -----------------------------------
        # vel_mps above comes from qpos: the true displacement, which no hardware
        # Bittle can read. It is the root privileged input -- it reaches the SNN as a
        # sensor channel, the competence gate, the stuck detector and the reward.
        # The estimate replaces it with leg odometry: how far the gait SHOULD have
        # carried the body. Phase and CPG weight come from the controller itself, the
        # stride is a stored constant, so nothing here is unavailable on hardware.
        # Slipping feet make the estimate too optimistic, which is the right direction:
        # the robot believes it walked and reality disagrees.
        _ph_now = getattr(spinal_cpg, 'phase', None)
        _ph_prev = getattr(creature, '_vel_prev_phase', None)
        _dphi = 0.0
        if _ph_now is not None and _ph_prev is not None:
            _dphi = float(_ph_now) - float(_ph_prev)
            if _dphi < -0.5:
                _dphi += 1.0          # unwrap the 1 -> 0 handover
            if _dphi < 0.0:
                _dphi = 0.0           # ignore resets from pose locks and behaviours
        if _ph_now is not None:
            creature._vel_prev_phase = float(_ph_now)
        _stride_m = (args.stride_mm + args.stride_mm_per_weight
                     * float(getattr(creature, '_cpg_weight', 0.0))) / 1000.0
        # Direction sign (#301 B1): gait cycles always count upward, but bkF carries the
        # body BACKWARD. Without the sign the estimate rectifies the torso's fore-and-aft
        # sway into forward march -- the same defect the 14.08.2026 comment recorded for
        # the old map (3.42 m mapped against 1.341 m travelled). Measured here: dead
        # reckoning from the SIGNED forward component reproduces the true path to 0.004 m,
        # from path length it misses by 1.490 m. The sign comes from the gait command, not
        # from a measurement, so it exists on hardware. Set one step late, like the weight.
        _vel_dir = float(getattr(creature, '_vel_dir', 1.0))
        vel_est_signed = _stride_m * _dphi / args.timestep * _vel_dir
        vel_est = max(0.0, vel_est_signed)   # sensor path stays non-negative as before
        if getattr(args, 'honest_velocity', False):
            vel_mps = vel_est
        # --- blocked detector (#304) ----------------------------------------------
        # Nav2's SimpleProgressChecker pattern, which is the established answer to this
        # exact question: keep a reference pose, and if the robot has not covered
        # required_movement_radius within movement_time_allowance, call it stuck. The
        # reference resets on every bit of progress. PoseProgressChecker adds rotation
        # as progress, which matters here because the Bittle turns in place a lot.
        #
        # This replaces a ratio-against-commanded-distance over a sliding window of
        # four gait cycles. That version needed the stride calibration to be right,
        # carried 2400 samples, and never fired: its separation was 0.688 during
        # contact against 0.826 free, with a guessed threshold of 0.35. The absolute
        # check needs no stride at all -- only the robot's own map position, which is
        # accurate to 0.136 m over a run, far better than the 0.02 m question asked here.
        _pc_pos = np.asarray(getattr(spatial_map, 'position', (0.0, 0.0)), dtype=np.float64)[:2]
        _pc_ref = getattr(creature, '_pc_ref', None)
        if _pc_ref is None:
            creature._pc_ref = _pc_pos.copy()
            creature._pc_ref_yaw = float(getattr(creature, '_yaw_integrated', 0.0))
            creature._pc_t0 = step
            _pc_ref = creature._pc_ref
        _pc_moved = float(np.linalg.norm(_pc_pos - _pc_ref))
        _pc_dyaw = float(getattr(creature, '_yaw_integrated', 0.0)) - creature._pc_ref_yaw
        _pc_dyaw = abs((_pc_dyaw + np.pi) % (2 * np.pi) - np.pi)
        _pc_secs = (step - creature._pc_t0) * args.timestep
        if _pc_moved >= args.honest_block_radius or _pc_dyaw >= args.honest_block_angle:
            creature._pc_ref = _pc_pos.copy()
            creature._pc_ref_yaw = float(getattr(creature, '_yaw_integrated', 0.0))
            creature._pc_t0 = step
            _blk_flag = False
        else:
            _blk_flag = _pc_secs > args.honest_block_seconds
        _blk_ratio = _pc_moved            # logged as the raw distance now, not a ratio
        if _blk_flag:
            creature._blk_fired = int(getattr(creature, '_blk_fired', 0)) + 1
        creature._blk_windows = int(getattr(creature, '_blk_windows', 0)) + 1

        # OpenCat recovery: runs the firmware's OWN get-up skill 'rc', the one
        # reaction.h invokes on IMU_EXCEPTION_FLIPPED, instead of a teleport reset.
        # 'rc' is a BEHAVIOUR (the third OpenCat skill format, knowledge #291): a
        # sequence of asymmetric whole-body frames. Frames 0-1 swing all four legs
        # flat out to one side and lever the body over its long edge; frames 2-4
        # bring the legs under the body and push it up. Filmed on the real robot
        # (Log #275) and reproduced in sim 22.08.2026 (upright from supine at step
        # 452). If it does not right the body, it is repeated after _OC_RC_RETRY
        # steps, so the robot keeps trying instead of freezing. The teleport
        # auto-reset below is only a FAR fallback for this path (#25/#58).
        _OC_DROP_HOLD = 80    # unused since 'rc' replaced the dropped/up fold
        _OC_CYCLE = 200       # unused since 'rc' replaced the dropped/up fold
        _OC_RC_RETRY = 20     # 'behaviour_done' ticks between attempts. NOT steps:
                              # the counter only advances while the sequence is
                              # finished, so 120 produced ~1560 steps between
                              # tries (measured 23.08.2026, v043_1787508571_11676).
        _OC_STAND_HOLD = 60   # steps holding the stand pose after getting up

        # Settling after a get-up: hold 'up' for a moment, then resume walking.
        # Counted down here so it runs whether or not the body is currently
        # flagged as fallen.
        _hold = getattr(creature, '_oc_stand_hold', 0)
        if _hold > 0:
            creature._oc_stand_hold = _hold - 1
            if creature._oc_stand_hold == 0:
                spinal_cpg.set_gait('trot')

        if _use_opencat_gait and is_fallen:
            _oc = getattr(creature, '_oc_recovery_step', 0)
            if _oc == 0:
                # Just fell — fold legs into the 'dropped' pose
                # lock=True (opencat_controller v2.0): the controller is driven
                # through compute(), which until then forced the mode back to
                # GAIT on the next tick, so none of these poses ever reached the
                # joints and the robot trotted on while lying down.
                # Which get-up depends on HOW the robot is down. is_fallen() is
                # two criteria ORed together (mujoco_creature.is_fallen):
                # height < threshold OR upright < 0.3 -- and they need different
                # skills.
                #   upright < 0.3  -> on its back or side. 'rc' rolls the body over
                #                     its long edge; that is exactly what it is for.
                #   upright >= 0.3 -> belly-down and simply too low. The body is
                #                     ALREADY the right way up; rolling it now would
                #                     put it on its back and create the harder
                #                     problem. 'dropRec' pushes up from the fold.
                # Measured 22.08.2026: 320 steps of F:Y at up:0.99 -- belly-down,
                # with 'rc' retrying against a body that did not need rolling.
                _oc_skill = 'rc' if upright < 0.7 else 'dropRec'
                creature._oc_mirror = False      # first try: unmirrored
                spinal_cpg.set_behaviour(_oc_skill)
                creature._oc_recovery_step = 1
                if step < 5000 or fall_count < 5:
                    print(f'  [OPENCAT RECOVERY at step {step}] {_oc_skill} '
                          f'(upright={upright:.2f})')
            elif spinal_cpg.behaviour_done:
                # 'rc' finished and the body is STILL down: wait out the retry
                # period, then run it again. Restarting every step would replay
                # frame 1 forever and never reach the part that does the work.
                # (Replaces the old dropped/up fold: every entry in POSES is
                # left-right symmetric and so produces no roll moment, whatever
                # the order or speed -- it could not right a supine robot at all.
                # 'rc' is OpenCat's own get-up, asymmetric, the one the firmware
                # invokes on IMU_EXCEPTION_FLIPPED. Log #275/#276.)
                creature._oc_recovery_step = _oc + 1
                if creature._oc_recovery_step % _OC_RC_RETRY == 0:
                    # Re-decide: a failed roll can leave the body on its back,
                    # which then needs 'rc' rather than 'dropRec'.
                    # And ALTERNATE the direction: from a body on its side there
                    # are two ways home and only one works. Repeating the same
                    # one is what left the robot on its back for 1500 steps at a
                    # time (23.08.2026). The firmware mirrors at random for this
                    # reason; alternating is the deterministic version.
                    _oc_skill = 'rc' if upright < 0.7 else 'dropRec'
                    _oc_mir = not getattr(creature, '_oc_mirror', False)
                    creature._oc_mirror = _oc_mir
                    spinal_cpg.set_behaviour(_oc_skill, mirror=_oc_mir)
                    if step < 5000 or fall_count < 5:
                        print(f'  [OPENCAT RECOVERY retry at step {step}] '
                              f'{_oc_skill}{" mirrored" if _oc_mir else ""} '
                              f'(upright={upright:.2f})')
            else:
                creature._oc_recovery_step = _oc + 1
        elif _use_opencat_gait and not is_fallen:
            if getattr(creature, '_oc_recovery_step', 0) != 0:
                # Was recovering, now upright — resume walking
                # abort_behaviour() first (opencat_controller v2.0): if a get-up
                # behaviour is mid-sequence, its remaining frames would otherwise
                # play out against a body that is already standing and push it
                # back over. The firmware breaks out of perform() the moment the
                # FLIPPED exception clears, for exactly this reason.
                # Then STAND before walking: 'rc' ends in a crouch (its last frame
                # is 15 deg on all eight joints) while the stand pose is 30 deg.
                # Starting a trot straight out of that crouch is what produced the
                # fall-get-up-fall series of 22.08.2026 -- seven falls in 300
                # steps, each within a few steps of standing up. Hold the stand
                # pose for _OC_STAND_HOLD steps first and let the body settle.
                spinal_cpg.abort_behaviour()
                spinal_cpg.set_pose('up', speed=3.0, lock=True)
                creature._oc_stand_hold = _OC_STAND_HOLD
                creature._oc_recovery_step = 0
                recovery_count += 1
                if step < 5000 or recovery_count < 5:
                    print(f'  [OPENCAT RECOVERED at step {step}]')

        # v0.7.0: Heading-aligned velocity (reward forward motion in ANY direction)
        # Biology: a dog wants to move in the direction it's facing.
        # Using X-axis velocity penalizes lateral or rotated movement
        # even when the CPG drives forward relative to the body.
        _cur_y = float(world._data.qpos[1])
        _prev_y = getattr(creature, '_prev_y', _cur_y)
        creature._prev_y = _cur_y
        _dx = cur_x - prev_x
        _dy = _cur_y - _prev_y
        _displacement = float(np.sqrt(_dx**2 + _dy**2))
        # Heading from quaternion
        _qw_h, _qx_h, _qy_h, _qz_h = world._data.qpos[3:7]
        _heading = float(np.arctan2(2.0 * (_qw_h * _qz_h + _qx_h * _qy_h),
                                    1.0 - 2.0 * (_qy_h**2 + _qz_h**2)))
        # Dot product: displacement direction vs heading
        if _displacement > 1e-5:
            _move_angle = float(np.arctan2(_dy, _dx))
            _heading_alignment = float(np.cos(_move_angle - _heading))
            # forward_vel_aligned: positive when moving in facing direction
            forward_vel_aligned = _displacement * _heading_alignment
        else:
            forward_vel_aligned = 0.0

        # Detect physics reset: large position jump means keyframe reset happened
        # Body Awareness buffers become invalid after reset
        if abs(cur_x - prev_x) > 0.2 and step > 100:
            body_awareness.reset_after_physics_reset()

        # --- Delayed leg damage: injury during locomotion ---
        if args.leg_damage and _leg_damage_at_step > 0 and not _leg_damage_applied and step >= _leg_damage_at_step:
            n_act = world.n_actuators
            leg_map = {'FL': 0, 'FR': 1, 'RL': 2, 'RR': 3}
            if 'limbs' in args.wire and n_act == 8:         # actuators of the Bittle: RF LF RR LR
                leg_map = {'FR': 0, 'FL': 1, 'RR': 2, 'RL': 3}
            leg_id = leg_map.get(args.leg_damage.upper())
            if leg_id is not None:
                jpleg = n_act // 4
                _damaged_actuators = list(range(leg_id * jpleg, (leg_id + 1) * jpleg))
                leg_prefix = args.leg_damage.lower()
                joint_names = [f'{leg_prefix}_hip_yaw', f'{leg_prefix}_hip_pitch', f'{leg_prefix}_knee']
                for jname in joint_names:
                    jid = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                    if jid >= 0:
                        world._model.jnt_stiffness[jid] = 0.0
                        world._model.dof_damping[world._model.jnt_dofadr[jid]] = 0.01
                for aid in _damaged_actuators:
                    if aid < world._model.nu:
                        world._model.actuator_gainprm[aid, 0] = 0.0
                        world._model.actuator_biasprm[aid, 1] = 0.0
                _leg_damage_applied = True
                print(f'\n  *** INJURY at step {step}: {args.leg_damage.upper()} leg FAILED ***')
                print(f'      The creature must detect and adapt autonomously.\n')

        # --- Diagnostic: pin base horizontally (true "wedged" stuck, observation only) ---
        # Viscously locks base x/y translation IN THE PHYSICS, so the accelerometer
        # reflects a body that cannot translate while the gait keeps churning. Only
        # active with --pin-base-at; runs without the flag are unchanged (bit-identical).
        # Decisive test for the hardware-stuck question (Lesson #205): does the accel
        # separate a body that is genuinely held? Fallback record before the forward-reward pivot.
        if args.pin_base_at >= 0 and not _pin_applied and step >= args.pin_base_at:
            _base_dof = 0
            for _j in range(world._model.njnt):
                if world._model.jnt_type[_j] == mujoco.mjtJoint.mjJNT_FREE:
                    _base_dof = int(world._model.jnt_dofadr[_j])
                    break
            world._model.dof_damping[_base_dof:_base_dof + 2] = 1000.0  # lock horizontal transl.
            _pin_applied = True
            print(f'\n  *** BASE PINNED at step {step}: horizontal translation locked (wedged) ***\n')

        ne_lvl_drive = creature.snn.neuromod_levels.get('ne', 0.2)
        desired_speed = max(0.15, ne_lvl_drive * 0.5)
        sensor_data['desired_velocity'] = desired_speed
        sensor_data['forward_velocity'] = vel_mps
        sensor_data['step'] = step
        sensor_data['standing_height'] = standing_h
        if args.honest_body:                            # as on the bridge
            sensor_data['height'], sensor_data['velocity'] = standing_h, np.zeros(3)

        # Efferenzkopie: joint positions + last motor commands for forward model
        n_act = world.n_actuators
        if not _no_angles:
            sensor_data['joint_positions'] = world._data.qpos[7:7+n_act].copy()
        sensor_data['motor_commands'] = getattr(creature, '_last_controls', np.zeros(n_act))
        if 'forward' in args.wire and not _no_angles:
            sensor_data['joint_angles_by_motor'] = world._data.qpos[_by_motor].copy()
            sensor_data['joint_targets'] = world._data.ctrl[:n_act].copy()

        # --- Stuck detection update (observation only; Decision #203) ------------
        # Label = gait commanded but NO NET PROGRESS over the window. Instantaneous
        # |xy-velocity| is fooled by in-place oscillation/babbling (#88), so the
        # label uses windowed net displacement of the base (framepos = sim-only
        # trainer ground truth, brain never sees it; #59). Proxy = dynamic
        # (gravity-removed) accelerometer energy, which DOES exist on hardware.
        _gait_active = _use_opencat_gait and not is_fallen
        _horiz_speed = float(np.linalg.norm(world._data.qvel[0:2]))   # instantaneous (oscillation-fooled)
        _xy = world._data.qpos[0:2].copy()                            # sim-only ground truth (#59)
        _pos_window.append(_xy)
        _progress = (float(np.linalg.norm(_xy - _pos_window[0]))
                     if len(_pos_window) == _pos_window.maxlen else float('nan'))
        _acc_vec = np.asarray(sensor_data.get('linear_acceleration', np.zeros(3)), dtype=np.float64)
        if _acc_grav_ema is None and float(np.linalg.norm(_acc_vec)) > 1.0:
            _acc_grav_ema = _acc_vec.copy()                           # lazy seed from first valid reading
        if _acc_grav_ema is not None:
            _acc_grav_ema = 0.98 * _acc_grav_ema + 0.02 * _acc_vec
            _acc_dyn = float(np.linalg.norm(_acc_vec - _acc_grav_ema))
            _acc_dyn_ema = 0.9 * _acc_dyn_ema + 0.1 * _acc_dyn
        # Increment b (#208): feed buffered IMU coordination signal.
        # Computed ALWAYS since v0.8.8 so it can be compared against the stuck labels in
        # any run. It stays out of the reward unless --coord-reward-weight > 0 (that gate
        # is untouched), so this is behaviour-neutral: buffers and FFT consume no RNG.
        if True:
            _coord_buf_ax.append(float(_acc_vec[0]))
            _coord_buf_pr.append(float(np.asarray(sensor_data.get('angular_velocity', (0.0, 0.0, 0.0)))[1]))
            if step % _COORD_K == 0 and len(_coord_buf_ax) == _COORD_W:
                _cc = []
                for _b in (_coord_buf_ax, _coord_buf_pr):
                    _x = np.asarray(_b, dtype=np.float64)
                    _x = _x - _x.mean()
                    _tt = np.arange(len(_x))
                    _x = _x - np.polyval(np.polyfit(_tt, _x, 1), _tt)
                    _sp = np.abs(np.fft.rfft(_x * np.hanning(len(_x)))) ** 2
                    _fr = np.fft.rfftfreq(len(_x))
                    _pe = np.where(_fr > 0, 1.0 / np.maximum(_fr, 1e-12), np.inf)
                    _bd = (_pe >= 8.0) & (_pe <= 120.0)
                    _s = _sp[_bd].sum()
                    _cc.append(float(_sp[_bd].max() / _s) if _s > 0 else 0.0)
                _coord_concentration = float(np.mean(_cc))
        _stuck_truth = bool(_gait_active
                            and len(_pos_window) == _pos_window.maxlen
                            and _progress < STUCK_DISP_EPS)
        # --- IMU-only stuck label (#298) -----------------------------------------
        # Same idea as above -- the gait drives but the body does not move -- read
        # from the gravity-removed accelerometer energy instead of qpos. Relative to
        # a slow baseline of itself, because the absolute level depends on gait,
        # frequency and robot scale; an absolute threshold would not survive either.
        # The baseline only learns while the gait drives and the robot is NOT already
        # judged stuck, so a long contact cannot drag the reference down to itself.
        if _gait_active and not _stuck_honest:
            _acc_base_n += 1
            if _acc_base_n <= ACC_BASE_WARM:
                _acc_base_sum += _acc_dyn_ema
                _acc_dyn_base = _acc_base_sum / _acc_base_n
            else:
                _acc_dyn_base = 0.999 * _acc_dyn_base + 0.001 * _acc_dyn_ema
        _stuck_honest = bool(_gait_active
                             and _acc_base_n >= ACC_BASE_WARM
                             and _acc_dyn_base > 1e-9
                             and _acc_dyn_ema < _honest_frac * _acc_dyn_base)
        # --- phase-locked forward thrust, measurement only (#299) ----------------
        # Bin forward acceleration by gait phase and keep a running mean per bin. A
        # freely walking robot builds a clear pattern across the bins; a blocked one
        # flattens it. Both inputs are hardware-available: the phase comes from the
        # controller's own cycle, accel_x from the IMU. No sim state is read.
        if _gait_active:
            _ph = getattr(spinal_cpg, 'phase', None)
            if _ph is not None:
                _pb = int(float(_ph) * PLOCK_BINS) % PLOCK_BINS
                _plock_seen[_pb] += 1
                _w = 1.0 / min(_plock_seen[_pb], 200)   # mean first, then a slow window
                _plock_bin[_pb] += _w * (float(_acc_vec[0]) - _plock_bin[_pb])
                if min(_plock_seen) >= 20:
                    _plock_amp = max(_plock_bin) - min(_plock_bin)

        # --- joint tracking error, measurement only (#299) -----------------------
        # The servos are position-controlled: they are given a target angle and drive
        # towards it. When the body is pressed against the wall, the loaded legs cannot
        # follow their target, because the reaction force holds them back. The gap
        # between commanded and actual joint angle is therefore a force measurement
        # without a force sensor -- the simplest form of the momentum-observer idea
        # from #299. Both sides are hardware-available: the command is what the robot
        # itself issues, the actual angle is servo feedback. No sim state is read.
        # This is the fourth candidate; energy, spectral sharpness, phase locking and
        # a novelty model over the full spectrum all failed on the IMU channel
        # (8.7 / 0.0 / 0.0 / 14.5 % hit rate at 10 % false positives).
        _track_err = 0.0
        _track_err_max = 0.0
        if _act2qpos:
            try:
                _q_act = np.array([world._data.qpos[_qi] if _qi >= 0 else 0.0
                                   for _qi in _act2qpos], dtype=np.float64)
                _q_cmd = np.asarray(world._data.ctrl[:len(_act2qpos)], dtype=np.float64)
                _te = np.abs(_q_act - _q_cmd)
                _track_err = float(_te.mean())
                _track_err_max = float(_te.max())
            except Exception:
                pass

        # --- wall contact truth, logged only (#299) ------------------------------
        _wall_touch = 0
        if _wall_geom_id >= 0:
            for _ci in range(world._data.ncon):
                _con = world._data.contact[_ci]
                if _con.geom1 == _wall_geom_id or _con.geom2 == _wall_geom_id:
                    _wall_touch = 1
                    break

        # Foot contact sensing (Phase A of Terrain-Adaptive Locomotion)
        foot_sensor.update(world._model, world._data, step)
        sensor_data.update(foot_sensor.get_data())

        # Gait quality: record joint positions + height + foot contacts every step
        _gait_joints = world._data.qpos[7:7+n_act].copy() if len(world._data.qpos) > 7+n_act else np.zeros(n_act)
        _gait_feet = foot_sensor.contacts.copy() if hasattr(foot_sensor, 'contacts') else None
        if _legs and 'limbs' in args.wire:              # the analysis expects yaw, hip, knee per leg
            _gait_joints = np.zeros(12)
            _gait_joints[[1, 2, 4, 5, 7, 8, 10, 11]] = world._data.ctrl[_legs] if _no_angles else world._data.qpos[_leg_qpos]
            if args.hardware_sensors:                   # no sensor for the feet
                _gait_feet = None
        gait_analyzer.update(_gait_joints, standing_h if _legs and 'limbs' in args.wire and args.hardware_sensors else height, _gait_feet)     # nor for the height
        # Periodic analysis (every analysis_interval steps)
        if step % gait_cfg.analysis_interval == 0 and step > 0:
            gait_analyzer.analyze()
            if _no_angles:                            # what the legs do is felt by the inertial sensor alone: rhythm (#208) and posture
                gait_analyzer.feel(_coord_concentration / 0.1, float(upright))
            _gq = gait_analyzer.stats()
            gait_analyzer._cached_gq = _gq.get('gait_quality', 0.5)
            gait_analyzer._cached_per = _gq.get('gait_periodicity', 0.0)
            gait_analyzer._cached_jit = _gq.get('gait_jitter', 0.0)
            gait_analyzer._cached_hr = _gq.get('gait_height_ratio', 0.5)

        # Body Awareness: detect limb failure from proprioceptive feedback
        _ba_cmds = getattr(creature, '_last_controls', None)
        if _ba_cmds is None:
            _ba_cmds = np.zeros(n_act)
        _ba_joints = world._data.qpos[7:7+n_act].copy() if len(world._data.qpos) > 7+n_act else np.zeros(n_act)
        if _legs and 'limbs' in args.wire:
            _ba_cmds, _ba_joints = world._data.ctrl[_legs].copy(), world._data.qpos[_leg_qpos].copy()
        if _ba_enabled:
            body_awareness.update(_ba_cmds, _ba_joints)
        # Check for limb state changes and auto-disconnect dead oscillators
        for evt in (body_awareness.get_events() if _ba_enabled else []):
            if 'limbs' in args.wire:
                print(f'  [BODY] {evt["limb"]} is {evt["new_status"]} at step {step} (follows its commands to {evt["responsiveness"]:.2f})')
            if evt['new_status'] == 'dead' and _is_mogli:
                leg_map = {'FL': 0, 'FR': 1, 'RL': 2, 'RR': 3}
                dead_idx = leg_map.get(evt['limb'])
                if dead_idx is not None:
                    spinal_cpg.coupling_weights[dead_idx, :] = 0.0
                    spinal_cpg.coupling_weights[:, dead_idx] = 0.0
                    print(f'  [BODY] {evt["limb"]} detected DEAD at step {step} '
                          f'(resp={evt["responsiveness"]:.3f}) — CPG coupling disconnected')

        # Developmental schedule: competence-driven perturbation + forward model
        # Biology: motor maturation is driven by competence, not time.
        # Competence = blend of: stability (upright), handoff progress (CPG→actor),
        # and actor speed. A creature that walks well stops wobbling.
        _cpg_w = getattr(gate, 'cpg_weight', 0.9)
        _actor_c = getattr(gate, 'actor_competence', 0.0)
        _up_ratio = current_upright_streak / max(step + 1, 1)
        _handoff = 1.0 - (_cpg_w - gate.cpg_min) / max(gate.cpg_max - gate.cpg_min, 0.01)
        _motor_competence = 0.4 * _handoff + 0.3 * min(1.0, _actor_c * 10) + 0.3 * _up_ratio
        dev_schedule.set_competence(_motor_competence)
        dev_schedule.step(step, world, creature)
        sensor_data['forward_model_gain'] = dev_schedule.get_forward_model_gain(step)
        _tp1 = time.perf_counter(); _profile['sensor'] += _tp1 - _tp0

        # --- Spatial Map: update position + observe landmarks ---
        _qw_sp, _qx_sp, _qy_sp, _qz_sp = world._data.qpos[3:7]
        _yaw_sp = float(np.arctan2(2.0 * (_qw_sp * _qz_sp + _qx_sp * _qy_sp),
                                    1.0 - 2.0 * (_qy_sp * _qy_sp + _qz_sp * _qz_sp)))
        # Task #84 step 1: wall-zone flag, used ONLY by the danger-anchor below (a
        # write-once landmark stamp, which the brain does not read). IMPORTANT: do NOT
        # gate update_position on this. spatial_map.position and get_explored_ratio() ARE
        # read by the brain via extra_sensor_data (spatial_x/y/explored/dist_home) and by
        # curiosity grid_coverage -- so ANY change to the dead-reckoned advance is NOT
        # control-neutral (it shifted the headline 0.292->0.274). The write-once latch
        # already fixes landmark drift, so no freeze is needed -- update_position stays
        # exactly as baseline.
        # Honest mode drops the zone guard entirely: it tests cur_x against the known
        # wall coordinate, which no hardware robot has. The trigger must carry it alone.
        _at_wall_zone = True if _honest_odo else (cur_x >= _WALL_ANCHOR_MIN_X)
        # Known issue (14.08.2026): the map used to be advanced with vel_mps, which is
        # max(0.0, (cur_x - prev_x)/dt) -- the X difference only, half-wave rectified.
        # Two errors compounded: (1) the gait swings the torso back and forth in X, and
        # the clamp discards every backward component while counting every forward one,
        # so the odometer inflates systematically (measured over 100k: map 3.42 m vs
        # 1.341 m actually travelled, factor ~2.5); (2) it is an X velocity but was
        # projected onto cos/sin(yaw), so as soon as the robot turns -- exactly what the
        # curiosity steering is for -- the map advances in a direction the body never
        # went. Fixed by using the REAL planar displacement projected onto the heading,
        # unclamped, so backward motion subtracts and sideways motion does not count as
        # forward. vel_mps itself is deliberately NOT touched: it feeds
        # sensor_data['forward_velocity'], gate.update, the stuck detector and the reward
        # paths, so changing it would not be control-neutral. Still a SCAFFOLD -- qpos is
        # privileged sim information; HW-honest IMU odometry remains the open follow-up.
        _cur_y_sp = float(world._data.qpos[1])
        _prev_y_sp = getattr(creature, '_prev_y_map', _cur_y_sp)
        creature._prev_y_map = _cur_y_sp
        _dx_sp = cur_x - prev_x
        _dy_sp = _cur_y_sp - _prev_y_sp
        # signed component of the actual displacement along the current heading
        _fwd_sp = _dx_sp * np.cos(_yaw_sp) + _dy_sp * np.sin(_yaw_sp)
        _map_vel = float(_fwd_sp / args.timestep)
        # --- honest map (#301 B1) -------------------------------------------------
        # Both inputs above are privileged: the displacement comes from qpos, the
        # heading from the quaternion. A hardware Bittle has neither. Honest mode
        # feeds the leg-odometry estimate and a yaw angle integrated from the gyro,
        # which is what an IMU without magnetometer actually provides. It drifts, and
        # that drift is the quantity brain_pos_error was meant to show all along.
        _gyro_z = float(np.asarray(sensor_data.get('angular_velocity', (0.0, 0.0, 0.0)))[2])
        _yaw_int = float(getattr(creature, '_yaw_integrated', _yaw_sp)) + _gyro_z * args.timestep
        creature._yaw_integrated = _yaw_int
        if getattr(args, 'honest_map', False):
            spatial_map.update_position(vel_est_signed, _yaw_int, dt=args.timestep)
        else:
            spatial_map.update_position(_map_vel, _yaw_sp, dt=args.timestep)
        _ball_id_sp = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'ball')
        if _ball_id_sp >= 0:
            _bp_sp = world._data.xpos[_ball_id_sp][:2].copy()
            _rel_ball_sp = _bp_sp - spatial_map.position
            spatial_map.observe_landmark('ball', _rel_ball_sp, category='goal',
                                        valence=0.8, distance=float(np.linalg.norm(_rel_ball_sp)))
        # v4.2: Observe light source as landmark (same as ball)
        if _lt_body_id >= 0:
            _lp_sp = world._data.xpos[_lt_body_id][:2].copy()
            _rel_light_sp = _lp_sp - spatial_map.position
            _light_dist = float(np.linalg.norm(_rel_light_sp))
            if _light_dist < 5.0:  # Only observe within camera range
                spatial_map.observe_landmark('light', _rel_light_sp, category='goal',
                                            valence=1.0, distance=_light_dist)
        _obs_dist_sp = sensor_data.get('obstacle_distance', -1.0)
        if _obs_dist_sp >= 0 and _obs_dist_sp < 0.5:
            # Rangefinder path (creatures with an ultrasonic sensor; never fires for
            # the Bittle, which is IMU-only -> obstacle_distance stays at no-hit).
            _wall_rel_sp = np.array([_obs_dist_sp * np.cos(_yaw_sp), _obs_dist_sp * np.sin(_yaw_sp)])
            spatial_map.observe_landmark('wall', _wall_rel_sp, category='danger', valence=-1.0,
                                         distance=float(_obs_dist_sp))
        elif (_stuck_honest if _honest_odo else _stuck_truth) and _at_wall_zone and not _wall_anchored:
            # Contact-anchored wall memory (#232 / Task #84 step 1): the blind dog stores
            # the "pain" at the FIRST moment forward translation collapses while the gait
            # is still driving AND the robot has reached the wall zone (cur_x >=
            # _WALL_ANCHOR_MIN_X -- the wall-zone guard rejects the early maturation/arc
            # stall that otherwise anchored near home at ~step 57). Progress-stall over
            # STUCK_WINDOW=30 steps ~1-2 s -- contact-near, vs the ~622-step / ~30 s lag of
            # block_aversion. Stamped ONCE and latched
            # (_wall_anchored): re-averaging it every stuck step let the 0.10-m-ahead point
            # sweep as yaw scrubbed -> the observed rightward drift. Written as a DANGER
            # landmark (negative valence = the stored pain; readable by get_danger_nearby/
            # direction_to) ~0.10 m ahead of the dead-reckoned position in the current heading.
            # WRITE-ONLY: nothing reads it back to steer yet -- that is step 2 (the gated A/B,
            # the biological turn-away). HONESTY NOTE: _stuck_truth uses sim framepos (trainer
            # bookkeeping, the brain never sees it, #59); before step 2 reads this into control,
            # trigger + map position MUST be audited for IMU-only honesty (no privileged qpos
            # in a brain-read path).
            _wall_rel_sp = np.array([0.10 * np.cos(_yaw_sp), 0.10 * np.sin(_yaw_sp)])
            spatial_map.observe_landmark('wall', _wall_rel_sp, category='danger', valence=-1.0,
                                         distance=0.10)
            _wall_anchored = True

        # --- Issue #75: Sensory environment ---
        if visual_env:
            # --- PHOTOTAXIS MODE ---
            creature_pos = np.array([float(world._data.qpos[0]),
                                     float(world._data.qpos[1]),
                                     float(world._data.qpos[2])])
            # Geometric gradient (no camera in sim — uses position math)
            light_str, light_dir = visual_env.get_light_gradient(creature_pos)
            sensor_data['smell_strength'] = light_str
            sensor_data['smell_direction'] = float(np.arctan2(light_dir[1], light_dir[0]))
            sensor_data['sound_intensity'] = 0.0
            sensor_data['sound_direction'] = 0.0

            # Check if creature reached a light source
            _light_reached = visual_env.check_light_reached(creature_pos)
            if _light_reached:
                sensor_data['scent_reward'] = 0.5
                # Meta-Learning Loop Phase A: record successful navigation
                episode_analyzer.record_event('found', {
                    'smell_strength': sensor_data.get('smell_strength', 0.0),
                    'gait_quality': getattr(gait_analyzer, "_cached_gq", 0.5) if gait_analyzer else 0.0,
                    'heading_error': abs(getattr(creature, '_ball_heading', 0.0)),
                    'steering_offset': getattr(creature, '_steering_offset', 0.0),
                    'upright': upright,
                    'velocity': vel_mps,
                    'cpg_weight': gate.cpg_weight if gate else 0.9,
                    'actor_competence': gate.actor_competence if gate else 0.0,
                    'steps_since_last': step - getattr(creature, '_last_found_step', 0),
                    'cumulative_turn': getattr(creature, '_cumulative_turn', 0.0),
                }, step=step)
                creature._last_found_step = step
                creature._cumulative_turn = 0.0

            # Meta-Learning: periodic "missed" event if no light found for too long
            # Biology: foraging timeout — if no reward in N steps, strategy was bad
            _MISSED_THRESHOLD = 15000  # ~5 minutes of walking
            _steps_since = step - getattr(creature, '_last_found_step', 0)
            if (_steps_since > 0 and _steps_since % _MISSED_THRESHOLD == 0
                    and step > 5000):
                episode_analyzer.record_event('missed', {
                    'smell_strength': sensor_data.get('smell_strength', 0.0),
                    'gait_quality': getattr(gait_analyzer, "_cached_gq", 0.5) if gait_analyzer else 0.0,
                    'heading_error': abs(getattr(creature, '_ball_heading', 0.0)),
                    'steering_offset': getattr(creature, '_steering_offset', 0.0),
                    'upright': upright,
                    'velocity': vel_mps,
                    'cpg_weight': gate.cpg_weight if gate else 0.9,
                    'actor_competence': gate.actor_competence if gate else 0.0,
                    'steps_since_last': _steps_since,
                    'cumulative_turn': getattr(creature, '_cumulative_turn', 0.0),
                }, step=step)
            # Sync light body position in MuJoCo every 10 steps (not every step)
            if _lt_qposadr >= 0 and step % 10 == 0 and len(visual_env.get_light_positions()) > 0:
                _lt_pos = visual_env.get_light_positions()[0]
                world._data.qpos[_lt_qposadr:_lt_qposadr + 3] = _lt_pos
                world._data.qpos[_lt_qposadr + 3:_lt_qposadr + 7] = [1, 0, 0, 0]
                world._data.qvel[_lt_dofadr:_lt_dofadr + 6] = 0.0

            # Phototactic steering — v0.5.0 IMU PD closed-loop
            # Same approach as Bridge v4.4: camera provides target_yaw,
            # PD controller on yaw error drives asymmetric stride via CPG.
            # Hardware-validated: Test C (2026-05-03) proved this 3x more
            # effective than VOR/abduction-offset steering.
            _qw_olf, _qx_olf, _qy_olf, _qz_olf = world._data.qpos[3:7]
            heading = float(np.arctan2(2.0 * (_qw_olf * _qz_olf + _qx_olf * _qy_olf),
                                       1.0 - 2.0 * (_qy_olf**2 + _qz_olf**2)))
            _yaw_deg = float(np.degrees(heading))

            # Track cumulative turning for EpisodeAnalyzer
            if hasattr(creature, '_prev_yaw_for_turn'):
                _yaw_change = abs(_yaw_deg - creature._prev_yaw_for_turn)
                if _yaw_change > 180: _yaw_change = 360 - _yaw_change
                creature._cumulative_turn = getattr(creature, '_cumulative_turn', 0.0) + _yaw_change
            creature._prev_yaw_for_turn = _yaw_deg

            _actor_comp = getattr(gate, 'actor_competence', 0.0)
            if _actor_comp > 0.1 or step > 5000:
                olf_steer = visual_env.get_phototactic_steering(
                    creature_pos, heading)
            else:
                olf_steer = 0.0
            sensor_data['olfactory_steering'] = olf_steer
            sensor_data['scents_found'] = visual_env.lights_found

            # Initialize PID controller state (once)
            if not hasattr(creature, '_pd_yaw_target'):
                creature._pd_yaw_target = _yaw_deg
                creature._pd_prev_error = 0.0
                creature._pd_integral = 0.0
                creature._pd_steering = 0.0
                # PID gains — sim needs higher Kp than hardware (0.03) because
                # HardwareDrift.apply() torque is stronger than real mechanical drift
                creature._pd_kp = 0.08
                creature._pd_ki = 0.005   # I-term: eliminates steady-state drift offset
                creature._pd_kd = 0.02
                creature._pd_max = 0.6
                creature._pd_integral_max = 30.0  # anti-windup clamp

            # Camera/phototaxis provides target heading:
            # olf_steer convention from get_phototactic_steering():
            #   positive = light is to the LEFT (angle_diff = light_angle - heading)
            #   negative = light is to the RIGHT
            # MuJoCo yaw convention: positive = counterclockwise (left)
            # So: olf_steer positive → need to turn left → increase yaw
            _HALF_FOV_DEG = 31.0
            _cam_salience = sensor_data.get('smell_strength', 0.0)
            if _cam_salience > 0.02:
                # Always update target when light is visible, even if heading is small
                # Old threshold (0.05) prevented target updates when dog was already
                # pointed roughly at the light, causing it to drift past
                creature._pd_yaw_target = _yaw_deg + olf_steer * _HALF_FOV_DEG
                creature._ball_heading = olf_steer
                creature._ball_salience = _cam_salience
            else:
                creature._ball_heading = 0.0
                creature._ball_salience = 0.0

            # v4.2: LightMemory — when light lost, steer to remembered yaw
            if light_memory:
                _mem_z = light_memory.update(
                    cam_salience=_cam_salience,
                    cam_heading=olf_steer,
                    current_yaw=_yaw_deg,
                    current_time=time.time(),
                )
                if _cam_salience <= 0.05 and light_memory.state == 'returning':
                    creature._pd_yaw_target = light_memory._target_yaw

            # PID controller: yaw error -> steering
            _yaw_error = creature._pd_yaw_target - _yaw_deg
            # Normalize to [-180, 180]
            while _yaw_error > 180: _yaw_error -= 360
            while _yaw_error < -180: _yaw_error += 360

            # I-term: accumulate error over time (eliminates steady-state offset)
            # Biology: cerebellar LTD accumulates over seconds/minutes
            creature._pd_integral += _yaw_error * args.timestep
            creature._pd_integral = max(-creature._pd_integral_max,
                                        min(creature._pd_integral_max, creature._pd_integral))

            _error_rate = (_yaw_error - creature._pd_prev_error) / args.timestep
            creature._pd_prev_error = _yaw_error

            _steering = (creature._pd_kp * _yaw_error +
                         creature._pd_ki * creature._pd_integral +
                         creature._pd_kd * _error_rate)
            # Negate: MuJoCo yaw positive = left, but CPG steering positive = right
            # Positive yaw_error means "need to turn left" → negative CPG steering
            _steering = -_steering
            _steering = max(-creature._pd_max, min(creature._pd_max, _steering))

            # Low-pass filter
            _alpha = 0.3
            creature._pd_steering = creature._pd_steering * (1.0 - _alpha) + _steering * _alpha

            # Apply to creature steering
            creature._steering_offset = creature._pd_steering

        elif sensory_env:
            creature_pos = np.array([float(world._data.qpos[0]),
                                     float(world._data.qpos[1]),
                                     float(world._data.qpos[2])])
            smell_str, smell_dir = sensory_env.get_smell_gradient(creature_pos)
            sensor_data['smell_strength'] = smell_str
            sensor_data['smell_direction'] = float(np.arctan2(smell_dir[1], smell_dir[0]))

            sound = sensory_env.update_sound(step)
            if sound:
                sensor_data['sound_intensity'] = sound.intensity
                sensor_data['sound_direction'] = float(
                    np.arctan2(sound.direction[1], sound.direction[0]))
            else:
                sensor_data['sound_intensity'] = 0.0
                sensor_data['sound_direction'] = 0.0

            # Check if creature reached a scent source
            if sensory_env.check_scent_reached(creature_pos):
                sensor_data['scent_reward'] = 0.5

            # Olfactory steering: modulate abduction to turn toward scent
            # Biology: bilateral olfactory comparison creates turning
            # tendency (chemotaxis). Ref: Catania 2006, Porter et al. 2007
            # GATE: only steer when actor has basic competence (prevents
            # destabilizing the CPG gait during early learning).
            # v0.4.8 fix: extract yaw from quaternion (qpos[3] is qw, NOT heading!)
            _qw_olf, _qx_olf, _qy_olf, _qz_olf = world._data.qpos[3:7]
            heading = float(np.arctan2(2.0 * (_qw_olf * _qz_olf + _qx_olf * _qy_olf),
                                       1.0 - 2.0 * (_qy_olf**2 + _qz_olf**2)))
            _actor_comp = getattr(gate, 'actor_competence', 0.0)
            if _actor_comp > 0.1 or step > 5000:  # Steer once minimally stable, or after 5k
                olf_steer = sensory_env.get_olfactory_steering(creature_pos, heading)
            else:
                olf_steer = 0.0  # Too early — let CPG establish gait first
            sensor_data['olfactory_steering'] = olf_steer
            # Pass navigation data to sensor_data for cerebellar CF (Issue #81)
            sensor_data['ball_heading'] = getattr(creature, '_ball_heading', 0.0)
            sensor_data['steering_offset'] = getattr(creature, '_steering_offset', 0.0)

            # Update ball scent position to follow the ball (if it moved)
            ball_id_rt = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'ball')
            if ball_id_rt >= 0 and len(sensory_env._scents) > 0 and sensory_env._scents[0].name == 'ball_scent':
                sensory_env._scents[0].position = world._data.xpos[ball_id_rt].copy()

            # --- Issue #76d: Ball heading + salience for SNN steering ---
            # Compute relative heading to ball and salience (inverse distance).
            # These are set as creature attributes and read by get_sensor_input()
            # (Teil A: SNN input bias) and apply_motor_output() (Teil B: steering offset).
            if ball_id_rt >= 0:
                _c_pos = np.array([float(world._data.qpos[0]), float(world._data.qpos[1])])
                _b_pos = world._data.xpos[ball_id_rt][:2].copy()
                _to_ball = _b_pos - _c_pos
                _ball_dist_2d = float(np.linalg.norm(_to_ball))
                # Salience: 1.0 when touching, fades over 15m (was 5m — too aggressive)
                # A dog can see/smell a ball from much further than 5m.
                _ball_salience = max(0.0, 1.0 - _ball_dist_2d / 15.0)
                # Heading: angle to ball relative to creature facing direction
                # qpos[3:7] is quaternion — extract yaw from quaternion
                _qw, _qx, _qy, _qz = world._data.qpos[3:7]
                _creature_yaw = float(np.arctan2(2.0 * (_qw * _qz + _qx * _qy),
                                                  1.0 - 2.0 * (_qy * _qy + _qz * _qz)))
                _ball_angle = float(np.arctan2(_to_ball[1], _to_ball[0]))
                _heading_error = _ball_angle - _creature_yaw
                # Normalize to [-pi, pi]
                while _heading_error > np.pi: _heading_error -= 2 * np.pi
                while _heading_error < -np.pi: _heading_error += 2 * np.pi
                # Normalize to [-1, 1] where -1=ball is 180deg left, +1=180deg right
                _ball_heading = np.clip(_heading_error / np.pi, -1.0, 1.0)
                creature._ball_heading = _ball_heading
                creature._ball_salience = _ball_salience
                # Vision system: set visual target for SNN input (Issue #76d)
                # _visual_target_heading: -1 (ball far left) to +1 (ball far right)
                # _visual_target_distance: 0 (far/no target) to 1 (touching)
                creature._visual_target_heading = _ball_heading
                creature._visual_target_distance = _ball_salience
                # VOR: Superior Colliculus reflex — turn body toward visual target
                # This is hardwired (not learned). The SNN learns WHAT to do
                # with the target via the vision channels + DA reward.
                _cur_cpg_w = getattr(gate, 'cpg_weight', 0.9)
                _vor_steer = vor.compute(_ball_heading, _ball_salience, upright, cpg_weight=_cur_cpg_w)
                # Issue #81: Cerebellum calibrates VOR gain in real-time
                # Like the flocculus adapting saccade gain after every eye movement
                if cb:
                    _cb_mod = cb.inferior_olive.get_steering_gain_correction()
                    _vor_steer = _vor_steer * (1.0 + _cb_mod)
                creature._steering_offset = _vor_steer
            else:
                creature._ball_heading = 0.0
                creature._ball_salience = 0.0
                creature._visual_target_heading = 0.0
                creature._visual_target_distance = 0.0
                _cur_cpg_w = getattr(gate, 'cpg_weight', 0.9)
                creature._steering_offset = vor.compute(0.0, 0.0, upright, cpg_weight=_cur_cpg_w)

        # Auto-reset: if creature has been fallen for too long, reset to standing
        # Biology: in real RL, episodes reset. In nature, a parent helps.
        # The SNN/cerebellum weights are preserved — only physics resets.
        if is_fallen:
            consecutive_fallen += 1
        else:
            consecutive_fallen = 0

        # ================================================================
        # BALL EPISODE RESET (Issue #76d: episodic learning)
        # ================================================================
        # Biology: A puppy that misses the ball doesn't walk 20m away.
        # Its owner picks it up and places it near the ball again.
        # Each attempt is short (seconds, not minutes). The puppy gets
        # hundreds of attempts per play session. Each attempt teaches
        # the SNN a little more. Weights accumulate across episodes.
        #
        # Without this, the Go2 gets ONE chance in 50k steps:
        #   - Approach ball (8k steps, reward signal)
        #   - Walk past (42k steps, ZERO reward signal)
        # That's 84% of training with no learning at all.
        #
        # With episodic reset at bd > 8m:
        #   - Attempt 1: approach, miss, reset at step ~10k
        #   - Attempt 2: approach, miss (less), reset at step ~18k
        #   - Attempt 3: approach, reach ball at step ~24k!
        # Each attempt has dense reward signal. SNN learns 5x faster.
        # ================================================================
        _ball_episode_reset = False
        if _scene_has_ball and prev_ball_dist is not None:
            if prev_ball_dist > 8.0 and step > 5000:
                # Go2 has walked too far from ball — reset episode
                _ball_episode_reset = True
                ball_episode_count = getattr(main, '_ball_ep', 0) + 1
                main._ball_ep = ball_episode_count
                # Reset physics to standing pose (keyframe 0)
                if world._model.nkey > 0:
                    mujoco.mj_resetDataKeyframe(world._model, world._data, 0)
                else:
                    world._data.qpos[:] = 0
                    world._data.qvel[:] = 0
                    world._data.qpos[2] = standing_h + 0.02
                mujoco.mj_forward(world._model, world._data)
                consecutive_fallen = 0
                is_fallen = False
                creature._was_fallen = False
                creature._prev_x = float(world._data.qpos[0])
                # Curriculum: advance stage if Go2 got close to ball (Issue #86)
                # Use running minimum (tracked every step), not prev_ball_dist
                # (which is >8m at reset time — that's WHY we reset!)
                if main._ball_best_dist_running < 0.5:  # Ball contact!
                    old_stage = main._ball_stage
                    main._ball_stage = min(main._ball_stage + 1, len(main._ball_positions) - 1)
                    main._ball_best_dist = 99.0  # Reset for new stage
                    main._ball_best_dist_running = 99.0  # Reset running tracker
                    if main._ball_stage > old_stage:
                        _bp_new = main._ball_positions[main._ball_stage]
                        print(f'  [CURRICULUM ADVANCE → Stage {main._ball_stage}: ball at ({_bp_new[0]:.1f}, {_bp_new[1]:.1f})]')
                # Set ball position from curriculum stage
                _bp = main._ball_positions[min(main._ball_stage, len(main._ball_positions) - 1)]
                _ball_id_ep = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'ball')
                if _ball_id_ep >= 0:
                    _ball_jnt_ep = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_JOINT, 'ball_joint')
                    _bqa_ep = world._model.jnt_qposadr[_ball_jnt_ep]
                    world._data.qpos[_bqa_ep:_bqa_ep + 3] = list(_bp)
                    world._data.qpos[_bqa_ep + 3:_bqa_ep + 7] = [1.0, 0.0, 0.0, 0.0]
                    _bda_ep = world._model.jnt_dofadr[_ball_jnt_ep]
                    world._data.qvel[_bda_ep:_bda_ep + 6] = 0.0
                    mujoco.mj_forward(world._model, world._data)
                    # Update scent source to match new ball position
                    if sensory_env and len(sensory_env._scents) > 0:
                        sensory_env._scents[0].position = np.array([_bp[0], _bp[1], 0.0])
                # Reset cerebellum episode state (not weights!)
                if cb:
                    cb.reset_episode()
                # Reset Body Awareness after physics reset
                body_awareness.reset_after_physics_reset()
                # Negative DA burst: "you missed the ball" — weakens recent synapses
                if hasattr(creature, 'brain') and creature.brain:
                    creature.brain.snn.set_neuromodulator('da', 0.0)
                    # Synaptogenesis: consolidate patterns from this episode
                    if hasattr(creature.brain, 'synaptogenesis'):
                        creature.brain.synaptogenesis.consolidate()
                prev_ball_dist = None  # Reset tracking
                print(f'  [BALL EPISODE #{ball_episode_count} at step {step} — bd>{8.0:.0f}m, resetting]')

        # OpenCat path: the physical pose-recovery above is primary; the teleport
        # reset is only a far fallback, so give it 4x longer to right itself (#25).
        _eff_reset_limit = auto_reset_limit * (4 if _use_opencat_gait else 1)
        if auto_reset_limit > 0 and consecutive_fallen >= _eff_reset_limit:
            # Reset physics to standing pose (keyframe 0)
            if world._model.nkey > 0:
                mujoco.mj_resetDataKeyframe(world._model, world._data, 0)
            else:
                world._data.qpos[:] = 0
                world._data.qvel[:] = 0
                world._data.qpos[2] = standing_h + 0.02
            mujoco.mj_forward(world._model, world._data)
            consecutive_fallen = 0
            reset_count += 1
            is_fallen = False
            creature._was_fallen = False
            creature._prev_x = float(world._data.qpos[0])
            _stuck_counter = 0  # Issue #110: reset stuck counter
            _progress_stuck_counter = 0  # Issue #125: reset progress detector
            _progress_last_max_dist = 0.0
            body_awareness.reset_after_physics_reset()  # v0.7.0: prevent false positives
            # Restore ball position after reset (keyframe reset zeros all qpos)
            _ball_id_reset = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'ball')
            if _ball_id_reset >= 0:
                _ball_jnt = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_JOINT, 'ball_joint')
                _bqa = world._model.jnt_qposadr[_ball_jnt]
                world._data.qpos[_bqa:_bqa + 3] = [3.0, 2.0, 0.12]
                world._data.qpos[_bqa + 3:_bqa + 7] = [1.0, 0.0, 0.0, 0.0]
                _bda = world._model.jnt_dofadr[_ball_jnt]
                world._data.qvel[_bda:_bda + 6] = 0.0
                mujoco.mj_forward(world._model, world._data)
            if step < 100 or reset_count <= 3 or reset_count % 10 == 0:
                print(f'  [RESET #{reset_count} at step {step}]')

        # Issue #110: Velocity-based stuck detection
        # Catches Go2 lying on its side (upright ~0.35, not detected as fallen)
        # or any creature that is motionless but not technically "fallen".
        # Biology: A stuck animal thrashes and tries to right itself.
        # Our auto-reset is the "parent picking up the puppy".
        if auto_reset_limit > 0 and not is_fallen:
            if vel_mps < _STUCK_VELOCITY_MAX and upright < _STUCK_UPRIGHT_MAX:
                _stuck_counter += 1
            else:
                _stuck_counter = 0
            if _stuck_counter >= _STUCK_THRESHOLD_STEPS:
                # Stuck: motionless + not upright for too long → reset
                if world._model.nkey > 0:
                    mujoco.mj_resetDataKeyframe(world._model, world._data, 0)
                else:
                    world._data.qpos[:] = 0
                    world._data.qvel[:] = 0
                    world._data.qpos[2] = standing_h + 0.02
                mujoco.mj_forward(world._model, world._data)
                _stuck_counter = 0
                consecutive_fallen = 0
                reset_count += 1
                is_fallen = False
                creature._was_fallen = False
                creature._prev_x = float(world._data.qpos[0])
                _progress_stuck_counter = 0  # Issue #125
                _progress_last_max_dist = 0.0
                body_awareness.reset_after_physics_reset()  # v0.7.0: prevent false positives
                # Restore ball position
                _ball_id_stuck = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'ball')
                if _ball_id_stuck >= 0:
                    _ball_jnt_s = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_JOINT, 'ball_joint')
                    _bqa_s = world._model.jnt_qposadr[_ball_jnt_s]
                    world._data.qpos[_bqa_s:_bqa_s + 3] = [3.0, 2.0, 0.12]
                    world._data.qpos[_bqa_s + 3:_bqa_s + 7] = [1.0, 0.0, 0.0, 0.0]
                    _bda_s = world._model.jnt_dofadr[_ball_jnt_s]
                    world._data.qvel[_bda_s:_bda_s + 6] = 0.0
                    mujoco.mj_forward(world._model, world._data)
                if reset_count <= 10 or reset_count % 10 == 0:
                    print(f'  [STUCK RESET #{reset_count} at step {step} — vel={vel_mps:.4f} up={upright:.2f}]')

        # Track fall *transitions*, not every step while fallen
        was_fallen = getattr(creature, '_was_fallen', False)
        if is_fallen:
            upright_delta = upright - prev_upright
            # Recovery reward: any improvement in upright is strongly rewarded
            # Even going from -1.0 to -0.8 should produce DA for learning
            recovery_reward = max(0, upright_delta) * 30.0
            # Baseline: small reward proportional to how close to upright
            # upright ranges from -1 (inverted) to 1 (standing)
            # Normalize to 0..1 range for reward
            upright_normalized = (upright + 1.0) / 2.0  # -1→0, 0→0.5, 1→1
            stability_reward = upright_normalized * 1.0
            reward = recovery_reward + stability_reward - 0.05
            if not was_fallen:
                fall_count += 1  # Count only the fall transition
            current_upright_streak = 0
        else:
            reward = forward_vel_aligned * 15.0 + max(0, upright) * 2.0
            # v0.7.0: Backward locomotion discomfort
            # Biology: an animal walking backward cannot see where it goes.
            if forward_vel_aligned < -0.001:
                reward += forward_vel_aligned * 5.0  # backward penalty
            # Upright bonus: strong nonlinear reward for being truly upright
            # Biology: proprioceptive reward — standing feels good, tilting hurts
            # This drives the SNN to find motor patterns that maximize upright
            # Critical for leg-loss recovery: the difference between 0.77 (dragging)
            # and 0.98 (upright) must produce a large reward difference
            if upright > 0.9:
                reward += (upright - 0.9) * 30.0  # up to +3.0 for perfect upright
            elif upright < 0.7:
                reward -= (0.7 - upright) * 5.0   # penalty for significant tilt
            # Gait quality reward (v0.7.0 Pillar 3)
            # Only after enough data collected (first ~400 steps)
            _gait_rewards = gait_analyzer.get_reward_components()
            reward += _gait_rewards.get('gait_reward', 0.0)
            current_upright_streak += 1
            if current_upright_streak > best_upright_streak:
                best_upright_streak = current_upright_streak
            if was_fallen and upright > 0.6:
                reward += 15.0  # Strong recovery bonus
                recovery_count += 1
        creature._was_fallen = is_fallen

        # --- Issue #76d: Ball approach reward (Schultz 1997) ---
        # DA signal proportional to distance decrease toward ball.
        # The SNN learns HOW to navigate — no motor hack needed.
        # Only active in ball scenes, only when not fallen.
        ball_approach_reward = 0.0
        _ball_id_reward = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'ball')
        if _ball_id_reward >= 0 and not is_fallen:
            creature_pos_2d = np.array([float(world._data.qpos[0]), float(world._data.qpos[1])])
            ball_pos_2d = world._data.xpos[_ball_id_reward][:2].copy()
            ball_dist = float(np.linalg.norm(creature_pos_2d - ball_pos_2d))
            if prev_ball_dist is not None:
                # Reward for getting closer (positive delta = approaching)
                approach_delta = prev_ball_dist - ball_dist
                ball_approach_reward = max(0.0, approach_delta) * 10.0
                # Heading reward: bonus when facing the ball
                creature_heading = float(world._data.qpos[3])  # quaternion w component
                to_ball = ball_pos_2d - creature_pos_2d
                to_ball_angle = float(np.arctan2(to_ball[1], to_ball[0]))
                heading_error = abs(to_ball_angle - creature_heading)
                if heading_error > np.pi:
                    heading_error = 2 * np.pi - heading_error
                # Max heading bonus when facing ball (error=0), zero at 90deg+
                heading_reward = max(0.0, 1.0 - heading_error / (np.pi * 0.5)) * 0.5
                ball_approach_reward += heading_reward
                # Contact bonus: big reward when very close to ball
                if ball_dist < 0.3:
                    ball_approach_reward += 5.0
            prev_ball_dist = ball_dist
            # Track running minimum for curriculum (Issue #86)
            if ball_dist < main._ball_best_dist_running:
                main._ball_best_dist_running = ball_dist
            reward += ball_approach_reward

        # --- Issue #103: Obstacle avoidance reward ---
        # Strong negative DA when hitting wall, positive when avoiding.
        # This gives the SNN a clear, binary learning signal.
        #
        # Hysteresis: After the rangefinder detects a wall and then loses it
        # (e.g. robot deflects sideways), keep the negative reward active
        # for a cooldown period. This prevents the reward from flickering
        # between "wall" and "safe" on every step.
        obstacle_reward = 0.0
        _obs_dist = sensor_data.get('obstacle_distance', -1.0)
        if getattr(args, 'honest_obstacle', False):
            # No rangefinder on the real robot (#301 A3). -1 is the "nothing
            # measured" value the code below already handles, and it switches off
            # the obstacle reward with it, since that is gated on _obs_dist >= 0.
            _obs_dist = -1.0
            sensor_data['obstacle_distance'] = -1.0
        
        # Hysteresis: if rangefinder recently saw wall, use last known distance
        if _obs_dist >= 0 and _obs_dist < 2.0:
            _wall_last_obs_dist = _obs_dist
            _wall_obs_cooldown = 50  # keep active for 50 steps after last detection
        elif _wall_obs_cooldown > 0:
            _wall_obs_cooldown -= 1
            _obs_dist = _wall_last_obs_dist  # use last known distance
        
        if _scene_has_wall and _obs_dist >= 0 and not is_fallen:
            if _obs_dist < 0.15:
                # COLLISION: strong punishment — "you hit the wall"
                obstacle_reward = -15.0
                sensor_data['obstacle_collision'] = True
            elif _obs_dist < 0.30:
                # DANGER ZONE: moderate punishment — "too close, brake!"
                obstacle_reward = -3.0 * (0.30 - _obs_dist) / 0.15
            elif _obs_dist < 0.80:
                # WARNING: small punishment — "pay attention"
                obstacle_reward = -0.5 * (0.80 - _obs_dist) / 0.50
            else:
                # SAFE: small reward for maintaining distance
                obstacle_reward = 0.2
            reward += obstacle_reward
        # IMU-as-rangefinder (#108 reuse, #213 variance): when there is no real
        # rangefinder (blind IMU Bittle -> _obs_dist < 0), synthesize the distance
        # from OUR block variance. Maps block_aversion 0..1 -> 0.30..0.0 m so the
        # EXISTING brake/turn/reverse branch (above + #108) consumes it unchanged:
        # free walk (aversion 0) -> 0.30 m = no trigger; more blocked = "closer" =
        # slow -> turn -> stop -> reverse. Injected AFTER the external obstacle_reward,
        # so that reward stays -1 (OFF) and only the REFLEX sees it -> intrinsic, no
        # external reward. Uses previous step's _block_aversion (200-step rolling;
        # 1-step lag negligible). Flag-gated, default off -> bit-identical.
        if args.imu_obstacle:
            # Run-and-Tumble obstacle avoidance (#108 RT, Marc). The blind IMU has no
            # distance sense (the Bittle rangefinder reads a constant ~4.0), so instead
            # of the continuous throttle+bias reflex (which trapped the robot in slow-turn
            # limbo), the IMU block signal drives a discrete cycle that SEQUENCES the
            # primitives that already exist:
            #   RUN    — straight, full gait (kwkF). Going straight, block_aversion is a
            #            clean wall reading (residual == raw scrub).
            #   SNIFF  — at the end of a RUN: still blocked? -> commit a turn.
            #   TUMBLE — a committed turn at full gait (kwkL) for a fixed span. The
            #            variance feedback subtracts this commanded yaw, so the next
            #            SNIFF still reads only wall-scrub, not our own turning.
            # Over several cycles the heading accumulates until a RUN stays clear =
            # escape. obstacle_distance is left at its real reading, so the continuous
            # #108 reflex stays dormant and this is the sole obstacle response. Uses the
            # PREVIOUS step's _block_aversion (1-step lag, negligible). _OB_STEER is
            # added to _cpg_steering below. No external reward -> intrinsic.
            _OB_STEER = 0.0
            if _OB_TIMER > 0:
                _OB_TIMER -= 1
            if _OB_STATE == 'RUN':
                if _OB_TIMER <= 0:
                    # SNIFF (instantaneous): evaluate the clean straight-run block reading.
                    #
                    # 06.09.2026: with --ob-source rangefinder the trigger is the real
                    # distance instead of the IMU block variance. The comment above --
                    # "the Bittle rangefinder reads a constant ~4.0" -- stopped being true
                    # when the ultrasonic sensor went on the head (#311). Nothing else in
                    # the cycle changes: BACKUP, the committed turn, the side choice and
                    # the steering magnitude were all measured against the IMU trigger
                    # (#267, #269, #270, backup 28.08.) and are reused as they stand.
                    #
                    # Why this is enough for cornering, which one fixed sensor looked
                    # unable to do: the side information does not come from a second
                    # sensor, it comes from the TURN. The robot turns and keeps reading;
                    # when the distance opens up, the next SNIFF passes and it runs on.
                    # Every cheap vacuum robot works this way.
                    if _OB_SOURCE == 'rangefinder':
                        _ob_blocked = (_obs_dist >= 0.0) and (_obs_dist <= _OB_RANGE_ON)
                    else:
                        _ob_blocked = _block_aversion >= _OB_BLOCK_ON
                    if _ob_blocked:
                        # BACKUP (28.08.2026): break contact BEFORE turning. The
                        # front chassis geom touches the wall 6.3 cm ahead of the
                        # torso origin, so a pinned robot cannot rotate at all --
                        # measured ceiling 35.5 deg over 60k steps, with the steering
                        # command sitting at 0.95. Free-field turning has no such
                        # ceiling (372 deg in 20k), so the obstacle is geometric, not
                        # a lack of turning authority. _OB_BACKUP = 0 keeps the
                        # original SNIFF -> TUMBLE path bit-identical.
                        if _OB_BACKUP > 0:
                            _OB_STATE = 'BACKUP'
                            _OB_TIMER = _OB_BACKUP
                            _ob_backups += 1
                        else:
                            _OB_STATE = 'TUMBLE'
                            _OB_TIMER = _OB_TUMBLE
                            _ob_tumbles += 1
                        # Log #270 (15.08.2026): which WAY to turn. 'fixed' is the original
                        # constant gain, i.e. always the same direction regardless of where
                        # the wall actually is. Measured consequence: danger_steer, which
                        # picks its side from the geometry, ended up OPPOSING it in 90.8% of
                        # tumble frames -- and removing danger_steer made the heading WORSE
                        # (32.1 -> 17.4 deg) even though the summed command tripled. The
                        # constant direction was wrong and danger_steer was correcting it.
                        # 'danger' latches the geometric evasion side at tumble start, so the
                        # state machine and the geometry add up instead of cancelling. Uses
                        # the previous step's _danger_side (1-step lag, same as the
                        # _block_aversion read above); falls back to the last good side, or
                        # to +1 before any side was ever committed.
                        if args.imu_ob_side == 'danger':
                            if _danger_side != 0:
                                _ob_side = float(_danger_side)
                            # else: keep the previously latched _ob_side
                    else:
                        _OB_TIMER = _OB_RUN          # clear -> keep running straight
            if _OB_STATE == 'BACKUP':
                _OB_STEER = 0.0                        # straight back, no turn yet
                if _OB_TIMER <= 0:
                    _OB_STATE = 'TUMBLE'
                    _OB_TIMER = _OB_TUMBLE
                    _ob_tumbles += 1
            if _OB_STATE == 'TUMBLE':
                _OB_STEER = _OB_TURN_GAIN * _ob_side   # committed turn (kwkL), full gait
                if _OB_TIMER <= 0:
                    _OB_STATE = 'RUN'
                    _OB_TIMER = _OB_RUN
        # Pass obstacle distance to sensor_data for cerebellar CF
        sensor_data['obstacle_distance'] = _obs_dist

        # --- Issue #103: Episodic wall reset ---
        # Biology: A puppy that bumps into a wall doesn't teleport away.
        # It stands there perplexed for a moment, then backs up.
        # The pause is visible in video and gives the cerebellum time
        # to process the collision CF signal before the episode resets.
        #
        # Two-phase reset:
        #   Phase 1: Wall contact detected → CPG killed, robot stands still
        #            for _WALL_PAUSE_STEPS (~50 steps / ~1.5s)
        #   Phase 2: After pause → physics reset to start position
        _wall_reset = False

        # Phase 1: Detect wall contact, start pause
        if _scene_has_wall and not getattr(args, 'no_wall_reset', False) and _obs_dist >= 0 and _obs_dist < 0.10 and step > 500 and _wall_pause_counter == 0:
            _wall_pause_counter = _WALL_PAUSE_STEPS
            wall_episode_count += 1
            # Negative DA burst: "you hit the wall"
            creature.snn.set_neuromodulator('da', 0.0)
            if wall_episode_count <= 20 or wall_episode_count % 5 == 0:
                print(f'  [WALL HIT #{wall_episode_count} at step {step}, x={cur_x:.2f}]')

        # During pause: count down, CPG override happens below (before CPG compute)
        if _wall_pause_counter > 0:
            _wall_pause_counter -= 1
            if _wall_pause_counter == 0:
                # Phase 2: Pause over → reset physics
                _wall_reset = True
                if world._model.nkey > 0:
                    mujoco.mj_resetDataKeyframe(world._model, world._data, 0)
                else:
                    world._data.qpos[:] = 0
                    world._data.qvel[:] = 0
                    world._data.qpos[2] = standing_h + 0.02
                mujoco.mj_forward(world._model, world._data)
                consecutive_fallen = 0
                is_fallen = False
                creature._was_fallen = False
                creature._prev_x = float(world._data.qpos[0])
                _wall_last_obs_dist = 4.0
                _wall_obs_cooldown = 0
                # Reset cerebellum episode state (not weights!)
                if cb:
                    cb.reset_episode()
                body_awareness.reset_after_physics_reset()  # v0.7.0: prevent false positives
                # Synaptogenesis: consolidate patterns from this episode
                if hasattr(creature, 'brain') and creature.brain:
                    if hasattr(creature.brain, 'synaptogenesis'):
                        creature.brain.synaptogenesis.consolidate()

        # Debug: show obstacle distance for first few steps
        # (uncomment for debugging: print(f'  [DBG step {step}] obs_dist=...'))

        # ================================================================
        # BABY-KI: Compute learning signal from intrinsic reward blend
        # ================================================================
        # External reward (`reward`) is still computed above for FLOG and
        # metrics. The LEARNING signal sent to the SNN is the blend:
        #   blend=0.0 → pure intrinsic (Baby-KI default)
        #   blend=1.0 → pure external (v0.4.3 RL behavior)
        # get_intrinsic_reward() reads signals populated by creature.step()
        # → process(), so we call it AFTER creature.step() below and
        # apply R-STDP retroactively. For the DA neuromodulator and the
        # reward_signal passed to process(), we use the blend of the
        # PREVIOUS step's intrinsic reward (which is 0.0 on step 0 — safe).
        _prev_intrinsic = creature.brain._intrinsic_reward if creature.brain else 0.0
        _blend = args.reward_blend
        # 29.11.2026: goal-directed heading reward (--heading-reward, #360).
        _hr = 0.0
        if getattr(args, 'heading_reward', 0.0) != 0.0 and step >= int(args.heading_reward_start):
            _hr_eul = sensor_data.get('orientation_euler', None)
            _hr_w = sensor_data.get('angular_velocity', None)
            if _hr_eul is not None and len(_hr_eul) > 2 and _hr_w is not None and len(_hr_w) > 2:
                _hr_yaw = float(_hr_eul[2])
                if getattr(args, '_heading_goal', None) is None:
                    args._heading_goal = _hr_yaw
                    args._hr_rng = np.random.default_rng(int(getattr(args, 'seed', 0) or 0) + 7919)
                _hr_e = (_hr_yaw - args._heading_goal + np.pi) % (2.0 * np.pi) - np.pi
                _hr = -float(args.heading_reward) * float(_hr_e) * float(_hr_w[2])
                if args.heading_reward_sham:
                    _hr *= float(args._hr_rng.choice([-1.0, 1.0]))
        learning_signal = _blend * reward + (1.0 - _blend) * _prev_intrinsic + _hr

        # DA signal: derived from learning_signal, not raw external reward
        da_signal = np.clip(learning_signal / 10.0, 0.05, 1.0)
        if 'neuromod' in args.wire:                    # tonic level from the loop, phasic part from the brain
            da_signal = min(1.0, da_signal + creature.brain.phasic['da'])
        creature.snn.neuromod_levels['da'] = float(da_signal)

        reflex_cmd = reflexes.compute(sensor_data, is_fallen, sim_dt=args.timestep)
        if _disable_reflexes:
            reflex_cmd = np.zeros_like(reflex_cmd)

        # Dynamic reflex scale — proportional to instability
        instability = max(0.0, 1.0 - upright)
        urgency = min(1.0, instability * instability / (0.7 * 0.7))
        creature.reflex_scale = (creature._reflex_scale_standing +
            (creature._reflex_scale_fallen - creature._reflex_scale_standing) * urgency)

        if is_fallen:
            stress = np.clip(1.0 - upright, 0.0, 1.0)
            ne_level = min(0.9, 0.3 + stress * 0.5)
            creature.snn.set_neuromodulator('ne', ne_level)
            creature.snn._hidden_tonic_current = 0.02 + stress * 0.08
        elif not is_fallen:
            # v0.4.5: Trainer ALWAYS computes NE/tonic (no longer skipped
            # when intrinsic_arousal_drive is True). The brain's arousal
            # oscillator is read and ADDED on top. RAS modulates cortex.
            prev_brain = brain_result
            cur_reward_b = prev_brain.get('curiosity_reward', 0.0) if prev_brain else 0.0
            drv = prev_brain.get('drives', {}) if prev_brain else {}
            expl_drive = drv.get('exploration', 0.3)
            boredom = prev_brain.get('boredom', 0.0) if prev_brain else 0.0
            if 'boredom' in args.wire:                 # the key above is never delivered
                boredom = creature.brain.curiosity.get_neuromodulator_signals()['boredom']
            ne_base = 0.25
            ne_curiosity = cur_reward_b * 0.3
            ne_boredom = min(boredom, 1.0) * 0.2
            ne_level = ne_base + ne_curiosity + ne_boredom
            tonic_base = 0.02
            tonic_explore = expl_drive * 0.04
            tonic_curiosity = cur_reward_b * 0.03
            tonic = tonic_base + tonic_explore + tonic_curiosity

            # v0.4.5: Additive arousal oscillator from brain
            arousal_osc = 0.0
            if (hasattr(creature, 'brain') and creature.brain
                    and creature.brain.config.intrinsic_arousal_drive):
                arousal_osc = getattr(creature.brain, '_arousal_oscillator', 0.0)
                ne_level += arousal_osc * 0.15   # gentle NE boost from oscillator
                tonic += arousal_osc * 0.03      # gentle tonic boost from oscillator

            if 'neuromod' in args.wire:
                ne_level += creature.brain.phasic['ne']
            creature.snn.set_neuromodulator('ne', min(0.8, ne_level))
            creature.snn._hidden_tonic_current = tonic

        if cb:
            if args.cb_course:                # what the last step commanded, see below
                sensor_data['course_command'] = _course_command
                sensor_data['course_hold'] = _course_hold
            cb.update(creature, sensor_data)

        if _obstacles:
            if _obstacles.done:
                print(f'  Obstacle course finished at step {step}')
                break
            _range = world._read_rangefinder()
            _lesson, _avoid_reflex = _obstacles.step(_range, _avoid_steer, bool(is_fallen))
            if _avoid_zone:
                if _obstacles.testing and not _avoid_zone.frozen:
                    _avoid_zone.frozen, _avoid_held = True, _avoid_zone.checksum()
                _avoid_steer = _avoid_zone.update(cb._grc_ema.detach().cpu().numpy(), _lesson, bool(is_fallen))
            elif args.avoid == 'fixed':
                _avoid_steer = _obstacles.REFLEX_STEER if _range < _obstacles.NEAR_M else 0.0

        ne_lvl = creature.snn.neuromod_levels.get('ne', 0.2)

        # --- Spatial danger into the behaviour channel (23.08.2026) ---
        # The planner had no obstacle input at all: Situation carried smell and
        # sound (Issue #75) but nothing about walls, so it kept choosing
        # exploration while the spatial map was signalling danger right beside
        # it. Log #279 measured the cost: motor_babbling in front of the wall
        # damps the stride to amp 0.70, and because gait_blend mixes the turn
        # INTO the stride, the turn is damped with it -- 19.9 degrees where the
        # same command gives 42.5 without drives.
        #
        # ONE STEP LATE, deliberately: _danger_steer/_danger_side are computed
        # further down the loop (~Z.3409), after this point. Rather than move
        # the wall logic and risk changing what it does, the previous step's
        # values are used -- 2 ms at 500 Hz, against a behaviour decision that
        # is re-made every few hundred steps.
        sensor_data['danger'] = float(getattr(creature, '_prev_danger', 0.0))
        sensor_data['danger_side'] = float(getattr(creature, '_prev_danger_side', 0.0))

        # --- Issue #57: Drive Loop → CPG modulation ---
        if drive_bridge and step > 500:
            # Wait 500 steps for brain to warm up before drive loop kicks in
            current_freq_scale, current_amp_scale, current_behavior = \
                drive_bridge.update(brain_result, sensor_data, is_fallen)
        else:
            current_freq_scale = 1.0
            current_amp_scale = 1.0
            current_behavior = 'walk'

        if _yard:
            _yard.step(_centres.target if _centres else None, _centre_action if _centres else current_behavior)
        if _centres:
            _things = _yard.senses() if _yard and _centres.due else []
            if _centres.due:
                _moving = [_d for _, _k, _, _d in _things if _k == 'moving']
                _centre_ball = max(0.0, 1.0 - min(_moving) / 1.5) if _moving else 0.0
            creature._ball_salience = _centre_ball
            _dr = brain_result.get('drives', {})
            _busy = bool(is_fallen) or getattr(creature, '_oc_recovery_step', 0) or getattr(creature, '_oc_stand_hold', 0)
            if 'tempo' in args.wire:                       # where to is up to the centres, how fast to the planner
                _centres.pace = float(np.clip(current_freq_scale, 0.6, 1.2))
            if _autonomy and _autonomy.asleep and not is_fallen:      # it wants nothing and nothing hurts (#455)
                _centre_action, _centre_steer = _centres.rest(float(sensor_data['angular_velocity'][2]))
            else:
                _centre_action, _centre_steer = _centres.step(
                    _things, world._read_rangefinder(), float(sensor_data['angular_velocity'][2]),
                    float(_dr.get('exploration', 0.0)), float(_dr.get('play', 0.0)), bool(_busy))
            if _experience and _centres.n % _centres.every == 0:
                _experience.watch(_centres, step, lambda: {
                    'gait_quality': getattr(gait_analyzer, '_cached_gq', 0.5), 'steering_offset': float(_centre_steer),
                    'heading_error': abs(float((_centres.heading - _centres.yaw + np.pi) % (2 * np.pi) - np.pi)),
                    'upright': float(upright), 'velocity': float(vel_mps), 'cpg_weight': float(gate.cpg_weight),
                    'actor_competence': float(gate.actor_competence)})
            if args.centres_memory and (step + 1) % 5000 == 0:
                _centres.memory.save(args.centres_memory, _centres)
            if not _busy and spinal_cpg.gait_name != _CENTRE_GAIT[_centre_action]:
                spinal_cpg.set_gait(_CENTRE_GAIT[_centre_action])      # keeps the phase
            creature._vel_dir = -1.0 if _centre_action == 'back' else 1.0
            if args.whole:                                 # steps on the spot carry nowhere, small ones less far
                creature._vel_dir = {'walk': 1.0, 'back': -1.0}.get(_centre_action, 0.0) * _centre_amp * (1.0 - _rest)
            _centre_amp += ((0.0 if _centre_action == 'stay' else 1.0) - _centre_amp) * 0.01
            current_freq_scale, current_amp_scale = _centres.pace, _centre_amp
            current_behavior = {'back': 'retreat', 'stay': 'investigate'}.get(_centre_action, _centre_action)

        if _autonomy:
            _stuck_n = int(getattr(creature, '_blk_fired', 0))
            _autonomy.step(is_fallen, _stuck_n > getattr(_autonomy, 'stuck_n', _stuck_n), abs(vel_mps) / 0.05, spatial_map.get_explored_ratio)
            _autonomy.stuck_n = _stuck_n
            _rest += (float(_autonomy.asleep) - _rest) * 0.01          # the body lies still while it sleeps
            current_amp_scale *= 1.0 - _rest
            if _autonomy.asleep:
                current_behavior = 'rest'
        if 'planner' in args.wire:
            creature.brain.loop_behavior = current_behavior
        creature.brain.phasic = {'da': 0.0, 'ne': 0.0}

        # Motor babbling: set per-leg noise when neonatal behavior active
        # Biology: fidgety movements (Prechtl 1997) create asymmetric
        # limb activity that shifts CoM → vestibular calibration signal.
        if current_behavior == 'motor_babbling' and hasattr(spinal_cpg, '_babbling_noise'):
            spinal_cpg._babbling_noise = 0.25  # 25% per-leg variation — gentle weight shifts
        elif hasattr(spinal_cpg, '_babbling_noise'):
            spinal_cpg._babbling_noise = 0.0

        # Terrain reflex: compute corrections + CPG modulation (Phase B)
        terrain_corr = terrain_reflex.compute(sensor_data)
        tr_freq = terrain_reflex.freq_scale
        tr_amp = terrain_reflex.amp_scale
        if _disable_reflexes and 'slopes' in args.wire:
            terrain_corr = _bittle.from_leg_order(terrain_corr)
        elif _disable_reflexes:
            terrain_corr = np.zeros_like(terrain_corr)
            tr_freq = 1.0
            tr_amp = 1.0

        # VOR steering signal for CPG asymmetric amplitude (Issue #76d)
        # Biology: Reticulospinal projection modulates left/right CPG amplitude.
        # This is the CORRECT way to steer — inside the CPG rhythm, not as
        # an external offset that fights the CPG pattern.
        _cpg_steering = getattr(creature, '_steering_offset', 0.0)

        # Issue #79c: CPG amplitude reduction near ball ("proximity brake")
        # Biology: animals decelerate when approaching a target (optic flow).
        # When ball_dist < 1.0m, scale CPG amplitude down linearly.
        # At 0.3m, amplitude is 30% of normal → dog slows to a stop near ball.
        _proximity_amp_scale = 1.0
        if _scene_has_ball and not is_fallen:
            _bid_prox = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'ball')
            if _bid_prox >= 0:
                _cpos_prox = np.array([float(world._data.qpos[0]), float(world._data.qpos[1])])
                _bpos_prox = world._data.xpos[_bid_prox][:2].copy()
                _bdist_prox = float(np.linalg.norm(_cpos_prox - _bpos_prox))
                if _bdist_prox < 1.0:
                    # Linear: 1.0m → 1.0, 0.3m → 0.3, 0.0m → 0.1
                    _proximity_amp_scale = max(0.1, 0.3 + 0.7 * (_bdist_prox / 1.0))

        # Issue #107: Reticulospinal CPG Inhibition (DCN → CPG pathway)
        # =============================================================
        # Biology: The reticulospinal tract (RST) carries DCN output from
        # the cerebellum to the spinal CPG. When the cerebellum detects
        # an obstacle (via climbing fiber from inferior olive), DCN
        # rebound bursts produce STRONG output that INHIBITS the CPG.
        #
        # This replaces the old trainer-side _proximity_amp_scale hack.
        # The old hack externally reduced CPG amplitude based on distance
        # — the brain never learned to brake. Now the DCN output directly
        # modulates CPG amplitude through a biologically real pathway.
        #
        # The DCN correction magnitude naturally increases near obstacles:
        #   - obstacle_cf fires → PkC calcium → PkC inhibits DCN
        #   - calcium decays → PkC releases → DCN REBOUND BURST
        #   - burst magnitude scales with obstacle proximity
        #   - burst → CPG inhibition (this code)
        #
        # Two components:
        #   1. LEARNED: DCN rebound strength → CPG inhibition (trains over time)
        #   2. REFLEX: Brainstem proximity brake (hardwired, immediate safety)
        #
        # The reflex provides a safety floor; the cerebellum learns to
        # anticipate and brake earlier/smoother than the reflex alone.
        #
        # Ref: Drew et al. 2004 — Reticulospinal control of locomotion
        # Ref: Takakusaki 2013 — Brainstem-spinal cord locomotor circuits
        _dcn_cpg_inhibition = 1.0  # 1.0 = no inhibition
        if _scene_has_wall and not is_fallen and hasattr(creature, 'actor_critic') and creature.actor_critic is not None:
            cb = creature.actor_critic
            # Learned pathway: DCN rebound → CPG inhibition
            # DCN rebound_strength is high when CF fired recently and
            # calcium is decaying → the cerebellum "knows" it needs to brake
            _dcn_reb = cb.stats.get('dcn_rebound_strength', 0.0)
            # obstacle_cf tells us IF the obstacle triggered the cerebellum
            _obs_cf = cb.inferior_olive._obstacle_cf
            if _obs_cf > 0.05 and _dcn_reb > 0.01:
                # CPG inhibition proportional to rebound × obstacle_cf
                # Max inhibition: 70% (always keep some movement for recovery)
                _dcn_inhibit = min(0.70, _dcn_reb * _obs_cf * 3.0)
                _dcn_cpg_inhibition = 1.0 - _dcn_inhibit

        # Brainstem obstacle reflexes: HARDWARE-MATCHED
        # ================================================
        # These must be IDENTICAL to freenove_bridge.py so that the brain
        # trains in the same environment it will run on hardware.
        # A dog has the same reflexes in training as in the real world.
        #
        # Three zones (same distances as freenove_bridge.py):
        #   <0.05m (5cm):  REVERSE — CPG runs backward (back up)
        #   <0.10m (10cm): STOP    — CPG killed (full stop)
        #   <0.30m (30cm): SLOW    — graded CPG inhibition
        #   >=0.30m:       CLEAR   — full CPG output
        #
        # v0.5.0: Tightened from 8/15/50cm to 5/10/30cm.
        # The old distances were too conservative — the robot barely
        # reached the wall (1 hit per 10k steps). A puppy needs to
        # BUMP its nose to learn. The reflex prevents DAMAGE, not CONTACT.
        # HC-SR04 is only reliable below ~30cm anyway.
        _REFLEX_REVERSE_M = 0.05
        _REFLEX_STOP_M = 0.10
        _REFLEX_SLOW_M = 0.30
        _reflex_cpg_inhibition = 1.0
        _reflex_reverse = False
        if _scene_has_wall and not is_fallen:
            _obs_dist_brake = sensor_data.get('obstacle_distance', -1.0)
            if _obs_dist_brake >= 0:
                if _obs_dist_brake < _REFLEX_REVERSE_M:
                    # CONTACT: Reverse CPG — back up
                    _reflex_cpg_inhibition = 0.6  # reduced amplitude
                    _reflex_reverse = True
                elif _obs_dist_brake < _REFLEX_STOP_M:
                    # COLLISION IMMINENT: CPG kill — full stop
                    _reflex_cpg_inhibition = 0.0
                elif _obs_dist_brake < _REFLEX_SLOW_M:
                    # DANGER: Graded inhibition — slow proportionally
                    _slow = (_obs_dist_brake - _REFLEX_STOP_M) / (_REFLEX_SLOW_M - _REFLEX_STOP_M)
                    _reflex_cpg_inhibition = max(0.2, _slow)

        # Combined: use whichever is MORE inhibitory (min = more brake)
        # Early training: reflex dominates (DCN hasn't learned yet)
        # Late training: DCN anticipates and brakes before reflex fires
        _combined_inhibition = min(_dcn_cpg_inhibition, _reflex_cpg_inhibition)
        _proximity_amp_scale *= _combined_inhibition

        # Reverse: negate CPG frequency to walk backward
        # (same as freenove_bridge.py set_reverse())
        _cpg_freq_direction = -1.0 if _reflex_reverse else 1.0

        # Issue #108: Obstacle Avoidance Turn Reflex (hardwired)
        # ======================================================
        # Biology: Trigeminal avoidance — when whiskers/nose detect
        # an obstacle, the brainstem produces ASYMMETRIC motor commands:
        # ipsilateral retraction + contralateral extension → animal
        # TURNS AWAY. This is a reflex, not learned behavior.
        # The cerebellum calibrates timing and gain over experience.
        #
        # Implementation: Add steering signal to CPG proportional to
        # obstacle proximity. Direction is fixed (always turn left)
        # because HC-SR04 is a single forward sensor — can't tell
        # left from right. Many insects have fixed turning chirality.
        #
        # Ref: Nguyen & Bhatt 2018 — Trigeminal avoidance circuitry
        # Ref: Dean et al. 1986 — Brainstem avoidance reflexes in rats
        _REFLEX_TURN_GAIN = 0.4  # max steering magnitude
        _reflex_turn_steering = 0.0
        if _scene_has_wall and not is_fallen and not _reflex_reverse:
            _obs_dist_turn = sensor_data.get('obstacle_distance', -1.0)
            if _obs_dist_turn >= 0 and _obs_dist_turn < _REFLEX_SLOW_M:
                # Strength: 0 at 30cm, full at 5cm
                _turn_strength = 1.0 - (_obs_dist_turn / _REFLEX_SLOW_M)
                _reflex_turn_steering = _turn_strength * _REFLEX_TURN_GAIN
        # Add to existing steering (VOR etc.)
        _cpg_steering += _reflex_turn_steering

        # Run-and-Tumble committed turn (#108 RT): during a TUMBLE phase, BACK AWAY
        # WHILE TURNING (kbk + veer). A robot rammed nose-first into the wall cannot
        # pivot in place — the feet scrub but the body does not rotate (66 tumbles,
        # 27% turning, heading still 14deg, pos_x pinned). Reversing first unjams it,
        # and the steering veer rotates the heading as it backs off. This is the dog's
        # actual escape: back up, turn away, then run. RUN stays forward (kwkF), steer 0.
        # The continuous #108 reflex above is dormant under --imu-obstacle (obs ~4.0).
        # The variance feedback removes this commanded yaw from the block read.
        if args.imu_obstacle:
            # Log #267 (15.08.2026): the committed TUMBLE turn was cancelling itself.
            # _cpg_freq_direction = -1.0 makes freq_scale negative; the OpenCatController
            # advances its phase as dt/cycle_time * freq_scale (Z.426), so a negative value
            # runs the phase BACKWARDS -- and under 'gait_blend' the turn table is sampled
            # at that same phase (Z.464-478). A left-turn stride played backwards rotates
            # the body to the RIGHT, so the impulse undid itself over the cycle. Measured:
            # 2993 TUMBLE frames at full turn gain produced +2.9 deg in total, ~0.04 deg per
            # tumble, with TUMBLE and RUN turning against each other.
            _ob_steer_eff = _OB_STEER
            # Log #269: 'inplace'/'backgait' do not fiddle with freq_scale at all -- they
            # switch to the gait whose OWN turn table is the manoeuvre we want. gait_blend
            # then reaches it automatically, because _get_turn_frames() maps 'xxF' -> 'xxL':
            #   vtF -> vtL  turn on the spot, no forward thrust, so the wall cannot push
            #               the heading straight again (the 32-deg ceiling hypothesis)
            #   bkF -> bkL  back up WHILE turning -- OpenCat's own table for it, which is
            #               what 'on' was trying to approximate by playing wkL backwards
            _ob_gait_want = None
            if _OB_STATE == 'BACKUP':
                # Straight reverse on OpenCat's own table, independent of the
                # imu_ob_reverse mode, which only governs the TUMBLE.
                _ob_gait_want = 'bkF'
            elif _OB_STATE == 'TUMBLE':
                if args.imu_ob_reverse == 'on':
                    _cpg_freq_direction = -1.0      # reverse to unjam from the wall (kbk)
                elif args.imu_ob_reverse == 'signed':
                    _cpg_freq_direction = -1.0      # still back off ...
                    _ob_steer_eff = -_OB_STEER      # ... but command the mirrored turn
                elif args.imu_ob_reverse == 'inplace':
                    _ob_gait_want = 'vtF'
                elif args.imu_ob_reverse == 'backgait':
                    _ob_gait_want = 'bkF'
                # 'off': gait stays forward and untouched.
            elif args.imu_ob_reverse in ('inplace', 'backgait') or _OB_BACKUP > 0:
                _ob_gait_want = 'trot'              # RUN: back to the normal stride
            if _ob_gait_want is not None and _use_opencat_gait and not is_fallen:
                if getattr(creature, '_ob_gait_active', None) != _ob_gait_want:
                    # set_gait keeps the current phase, so the switch is continuous
                    spinal_cpg.set_gait(_ob_gait_want)
                    creature._ob_gait_active = _ob_gait_want
            # Direction of travel for the odometry estimate (#301 B1). Both sources are
            # commands, not measurements: which gait table is loaded, and whether the
            # phase is being driven backwards. Read one step later by vel_est_signed.
            _active_gait = str(getattr(creature, '_ob_gait_active', '') or '')
            creature._vel_dir = -1.0 if (_active_gait.startswith('bk')
                                         or _cpg_freq_direction < 0) else 1.0
            _cpg_steering += _ob_steer_eff

        # v0.4.8: Run-and-Tumble chemotaxis (replaces v0.4.7 continuous steering)
        # Biology: chemotaxis in animals is NOT continuous proportional steering.
        # It is a discrete cycle: SNIFF → TUMBLE → RUN → SNIFF again.
        # Continuous steering caused circling (v0.4.7 failure: dr consistently
        # negative, CPG at 88-90%, actor never got control, sf:0).
        #
        # Run-and-Tumble (Berg & Brown 1972 for bacteria, analogous pattern
        # in C. elegans, star-nosed moles — Catania 2013):
        #   SNIFF: measure smell gradient, compute angle to source
        #   TUMBLE: brief steering impulse to orient toward source (~12 steps)
        #   RUN: straight-line locomotion, no steering (~80 steps)
        #   Then repeat. If smell improved during RUN → extend next RUN.
        #
        # This prevents circling because steering is IMPULSE not CONTINUOUS.
        # The dog sniffs, turns, runs straight, sniffs again.
        _olf_steer_raw = sensor_data.get('olfactory_steering', 0.0)
        _sm_now = sensor_data.get('smell_strength', 0.0)

        # State machine tick
        if _RT_TIMER > 0:
            _RT_TIMER -= 1

        if _RT_STATE == 'RUN':
            # Running straight — no olfactory steering on CPG
            if _RT_TIMER <= 0:
                # RUN phase over → transition to SNIFF
                _RT_STATE = 'SNIFF'
                # (SNIFF is instantaneous — processed in same step)

        if _RT_STATE == 'SNIFF':
            # Measure gradient and decide whether to tumble
            _sm_after_run = _sm_now
            _angle_diff = abs(_olf_steer_raw)  # Already normalized [-1,1] by SensoryEnv

            # Improvement check: did smell get stronger during last RUN?
            if _sm_after_run > _RT_SM_BEFORE + 0.02:
                # Getting closer — extend next RUN (reward straight walking)
                _RT_RUN_DURATION = min(_RT_RUN_DURATION_MAX,
                                       int(_RT_RUN_DURATION * 1.5))
            else:
                # Not improving — reset to base duration
                _RT_RUN_DURATION = _RT_RUN_DURATION_BASE

            # Decision: tumble or skip?
            if _sm_now >= _RT_MIN_SM and _angle_diff > _RT_DEAD_ZONE:
                # Need to turn: compute impulse and enter TUMBLE
                # _olf_steer_raw is in [-1, 1], maps angle_diff/pi * sm
                # Impulse gain 0.5 = half a radian for full error at full sm
                _RT_TUMBLE_IMPULSE = _olf_steer_raw * 0.5
                _RT_STATE = 'TUMBLE'
                _RT_TIMER = _RT_TUMBLE_DURATION
            else:
                # Already aimed correctly or too weak signal → skip tumble, go to RUN
                _RT_TUMBLE_IMPULSE = 0.0
                _RT_STATE = 'RUN'
                _RT_TIMER = _RT_RUN_DURATION
                _RT_SM_BEFORE = _sm_now  # Record for next improvement check

        if _RT_STATE == 'TUMBLE':
            # Apply steering impulse to CPG (constant during tumble phase)
            _cpg_steering += _RT_TUMBLE_IMPULSE
            if _RT_TIMER <= 0:
                # Tumble done → start RUN
                _RT_STATE = 'RUN'
                _RT_TIMER = _RT_RUN_DURATION
                _RT_SM_BEFORE = _sm_now  # Record for improvement check

        # Wall pause: kill CPG completely during "perplex" phase
        # This must be AFTER all other _proximity_amp_scale calculations
        # so it can't be overridden by ball proximity or reflex logic.
        if _wall_pause_counter > 0:
            _proximity_amp_scale = 0.0

        # --- Task #84 step 4: away-from-danger DRIVE (the missing actor) ---------
        # Steps 1-3 established that the robot can FEEL the wall (block_aversion),
        # REMEMBER it (danger landmark + wall_mem) and stop being fascinated by it
        # (learning-progress curiosity) -- and still it stands there. Log #184: the
        # three are not additive. The reason is structural, not a tuning issue:
        # every one of them produces a SIGNAL, and the only thing in the loop that
        # ever turns the body is the Run-and-Tumble SNIFF -- a discrete decision taken
        # once per RUN (~40 steps). Between two SNIFFs the remembered wall has no path
        # to the motor at all. Feeling without an actor is paralysis; that is exactly
        # what the runs show.
        #
        # So: a drive, not a reward. A quiet constant push away from a remembered
        # danger, applied EVERY step, straight into the steering the CPG already takes.
        # Biology: this is not deliberation, it is the same reflexive negative taxis a
        # woodlouse has -- gradient in, turn out, no representation in between.
        #
        # Geometry (spatial_map.direction_to): bearing 0 = straight ahead, +pi/2 = LEFT,
        # -pi/2 = RIGHT. CPG steering convention is the opposite sign (train_baby negates
        # the yaw PID at #2089: positive steering = turn RIGHT). Danger on the LEFT
        # (sin > 0) must therefore produce POSITIVE steering, and vice versa.
        #
        # Head-on (bearing ~ 0, sin -> 0) is an unstable equilibrium: the pure gradient
        # gives no turn precisely when the robot is nose-to-the-wall -- the situation this
        # whole task is about. Break the symmetry the way an animal does: COMMIT to a side
        # and keep it while the danger stays ahead (no per-step re-decision, no dithering).
        # The commitment is released as soon as the danger is behind or out of range.
        #
        # Placement is load-bearing: this must land BEFORE _steer_buf.append() below, so
        # the efference copy subtracts the yaw WE commanded. Applied after that point, the
        # robot's own escape turn would read as unexplained yaw = wall scrub, block_aversion
        # would rise from its own evasion, and it would trap itself in the slow-turn limbo
        # the efference-copy fix removed. Signal stays clean, actor stays free.
        #
        # Flag-gated: weight 0.0 => whole block skipped => bit-identical.
        # SCAFFOLD (same caveat as step 2): the landmark geometry is read from the
        # dead-reckoned map (privileged vel_mps/cur_x). HW-honest IMU odometry is the
        # named follow-up -- the drive itself is HW-portable, only its input is not yet.
        _danger_steer = 0.0
        if _danger_w > 0.0:
            _dgr_s = spatial_map.get_danger_nearby(radius=_danger_r)
            _dir_s = spatial_map.direction_to(_dgr_s.name) if _dgr_s is not None else None
            if _dir_s is not None:
                _rel_s, _dist_s = _dir_s
                _prox_s = max(0.0, 1.0 - _dist_s / max(_danger_r, 1e-6))   # 1 at the landmark -> 0 at radius edge
                _ahead_s = max(0.0, float(np.cos(_rel_s)))                 # 1 straight ahead -> 0 abeam/behind
                if _prox_s > 0.0 and _ahead_s > 0.0:
                    _lat_s = float(np.sin(_rel_s))                          # >0 danger left, <0 danger right
                    if abs(_lat_s) >= _DANGER_HEADON_EPS:
                        # Clear bearing: turn away from the side the danger is on.
                        _danger_side = 1 if _lat_s > 0.0 else -1
                    elif _danger_side == 0:
                        # Head-on and not yet committed: pick a side and stay with it.
                        _danger_side = 1
                    _danger_steer = _danger_w * float(_danger_side) * _prox_s * _ahead_s
                    # Carry to the next step for the behaviour planner, which
                    # runs earlier in the loop and would otherwise never see it.
                    creature._prev_danger = abs(_danger_steer)
                    creature._prev_danger_side = float(_danger_side)
                    _danger_steps += 1
                else:
                    _danger_side = 0        # danger abeam/behind/out of range -> release the commitment
                    creature._prev_danger = 0.0
                    creature._prev_danger_side = 0.0
            else:
                _danger_side = 0            # nothing remembered nearby
                creature._prev_danger = 0.0
                creature._prev_danger_side = 0.0
            _cpg_steering += _danger_steer

        # Task #96 Weg 2: intrinsic curiosity steering. Turn toward the least-visited
        # nearby space the SpatialMap knows about, scaled by the CuriosityExplorer
        # drive (bored/high-PE -> turn more) and by how one-sided the novelty is.
        # The robot heads where the world is still unknown; a wall is self-avoiding
        # because nothing behind it ever gets visited. NOT external reward, NOT a
        # hardcoded turn. Uses the previous step's curiosity drive (1-step lag,
        # negligible, same as the other terms). Added before the efference-copy buffer
        # so it reads as commanded steering, not wall scrub. 0.0 -> bit-identical.
        _curiosity_steer = 0.0
        if getattr(args, 'curiosity_steer_weight', 0.0) != 0.0:
            _unexp = spatial_map.direction_to_unexplored(
                radius=float(getattr(args, 'curiosity_steer_radius', 2.0)))
            if _unexp is not None:
                _cur_rel, _cur_nov = _unexp
                _cur_drive = curiosity_explorer.get_exploration_drive()
                # rel_angle -> steering sign: +left/+, -right/-. sin() saturates the
                # command for large angles (no runaway) and gives 0 straight ahead.
                _curiosity_steer = (float(args.curiosity_steer_weight)
                                    * _cur_drive * _cur_nov * float(np.sin(_cur_rel)))
                _curiosity_steer = float(np.clip(_curiosity_steer, -1.0, 1.0))
                _cpg_steering += _curiosity_steer

        # Task #92/#94 DIAGNOSTIC: constant steering injection (measurement scaffold).
        # Added AFTER every reflex/danger term and BEFORE the efference-copy buffer, so
        # the yaw it generates is correctly treated as commanded steering (not wall
        # scrub). Default 0.0 -> bit-identical. Lets analyze_turn_test.py see the real
        # deg/s that gait_blend produces with a known, steady command and no wall.
        if getattr(args, 'steering_constant', 0.0) != 0.0:
            _cpg_steering += float(args.steering_constant)

        # 29.11.2026 (logbook #363): learned steering from the cerebellar
        # course zone. cb.update() ran earlier in this step. Default off.
        _cb_course_steer = 0.0
        if cb is not None and getattr(args, 'cb_course', False):
            if args.steering_mode == 'stride':
                # Only forward gaits are steered by stride length, and only there the zone has
                # learned anything. Its own part is not deliberate, so it is not in the command.
                _course_hold = bool(is_fallen) or str(spinal_cpg.gait_name or '').startswith(('bk', 'vt'))
            if not _course_hold:
                _cb_course_steer = float(cb.get_course_steer())
            _lim = lambda v: max(-0.6, min(0.6, v))
            _course_command = _lim(_cpg_steering + _cb_course_steer) - _lim(_cb_course_steer)
            _cpg_steering += _cb_course_steer
        if _obstacles:
            _cpg_steering += _avoid_reflex or _avoid_steer
        if _centres:                          # one decides: smell reflex and curiosity push are in the map
            _cpg_steering = _centre_steer + _cb_course_steer
        if _autonomy:
            _cpg_steering *= 1.0 - _rest
        if _course_integral:
            _cpg_steering += _course_integral.update(
                float(sensor_data['angular_velocity'][2]), float(args.timestep))

        # Vestibulospinal reflex (Issue #122): extract yaw rate from IMU
        # sensor_data['angular_velocity'] = [wx, wy, wz] in rad/s
        # wz > 0 = turning left (counterclockwise from above)
        # On hardware: MPU6050 gyro_z provides the same signal.
        _yaw_rate = float(sensor_data.get('angular_velocity', [0, 0, 0])[2])
        # 17.10.2026: sustained rotation for vestibular discomfort. With
        # --vestibular-yaw-tau N (control steps) the discomfort uses an EMA of
        # the yaw rate, so the trot's yaw wobble (~0.1 rad/s RMS) averages out
        # and a steady drift remains. 0 = momentary rate (unchanged).
        _vy_tau = float(getattr(args, 'vestibular_yaw_tau', 0.0))
        if _vy_tau > 0.0:
            _ye = getattr(args, '_yaw_ema', 0.0) + (_yaw_rate - getattr(args, '_yaw_ema', 0.0)) / _vy_tau
            args._yaw_ema = _ye
            _yaw_for_vest = _ye
        else:
            _yaw_for_vest = _yaw_rate

        # Block aversion (intrinsic, #213/#206): the body's own sense of being
        # stuck, with the robot's OWN behaviour fed back into the variance (Marc).
        # Raw yaw-scrub is the wall signature, BUT commanded turning ALSO makes yaw,
        # so a closed-loop escape (turning away) keeps raw scrub high and traps the
        # robot in slow-turn limbo. Fix (efference copy): over the window, remove the
        # yaw EXPLAINED by the commanded steering; only the UNEXPLAINED yaw (the wall
        # scrubbing the body) counts as block. Self-generated turning becomes
        # invisible to the signal, so the escape can resolve it. Going straight
        # (steering ~const) -> residual == raw scrub, so the block is still detected.
        # Computed every step (cheap, logged); used only via _block_w / --imu-obstacle.
        _block_buf.append(float(_yaw_rate))
        _steer_buf.append(float(_cpg_steering))
        if len(_block_buf) >= 20:
            _y_arr = np.asarray(_block_buf, dtype=float)
            _s_arr = np.asarray(_steer_buf, dtype=float)
            _s_var = float(np.var(_s_arr))
            if _s_var > 1e-6:
                _a_sy = float(np.mean((_s_arr - _s_arr.mean()) * (_y_arr - _y_arr.mean())) / _s_var)
                _resid = _y_arr - _a_sy * _s_arr      # yaw minus the commanded (expected) yaw
            else:
                _resid = _y_arr                       # going straight: nothing commanded to remove
            _yaw_scrub_val = float(np.std(_resid))
            _block_aversion = min(1.0, max(0.0, (_yaw_scrub_val - 0.12) / 0.23))
        else:
            _yaw_scrub_val = 0.0
            _block_aversion = 0.0

        # Task #84 step 2: anticipatory boundary aversion (the dog's boundary-cell memory).
        # When a remembered DANGER landmark (the wall, written ONCE at first contact in step 1)
        # is nearby AND roughly ahead, raise block_aversion BEFORE contact -> (1) the existing
        # Run-and-Tumble SNIFF (--imu-obstacle) crosses _OB_BLOCK_ON earlier and turns away,
        # and (2) vestibular_discomfort rises IF --block-aversion-weight>0 (the intrinsic learn
        # signal). One insertion, both flavours, through the existing aversion+turn machinery --
        # no new hardwired steer. Flag-gated: weight 0.0 => whole block skipped => bit-identical.
        # SCAFFOLD: direction_to uses the dead-reckoned map (privileged vel_mps/cur_x); HW-honest
        # IMU odometry is the named follow-up. The memory only exists AFTER first contact, so the
        # first approach still hits and teaches; later approaches are anticipated.
        _wall_mem_av = 0.0
        if _wall_mem_w > 0.0:
            _dgr = spatial_map.get_danger_nearby(radius=_wall_mem_r)
            if _dgr is not None:
                _dir_dg = spatial_map.direction_to(_dgr.name)
                if _dir_dg is not None:
                    _rel_dg, _dist_dg = _dir_dg
                    _prox = max(0.0, 1.0 - _dist_dg / max(_wall_mem_r, 1e-6))   # 0 at radius edge -> 1 at the landmark
                    _ahead = max(0.0, float(np.cos(_rel_dg)))                   # 1 straight ahead -> 0 to the side/behind
                    _wall_mem_av = _wall_mem_w * _prox * _ahead
                    _block_aversion = min(1.0, _block_aversion + _wall_mem_av)

        # Build CPG kwargs — yaw_rate only for Mogli (SpinalCPG doesn't use it)
        _cpg_kwargs = dict(
            dt=args.timestep, arousal=ne_lvl,
            freq_scale=current_freq_scale * tr_freq * _cpg_freq_direction * directed_learning.freq_scale_modifier,
            amp_scale=current_amp_scale * tr_amp * _proximity_amp_scale * directed_learning.amp_scale_modifier,
        )
        _is_mogli = hasattr(spinal_cpg, '_drift_estimate')
        if _is_mogli:
            _cpg_kwargs['steering'] = _cpg_steering
            _cpg_kwargs['yaw_rate'] = _yaw_rate

        if _is_mogli:
            # Mogli: always use compute() (handles both Freenove and Go2)
            cpg_cmd = spinal_cpg.compute(**_cpg_kwargs)
        elif is_external_mjcf:
            # Go2 with SpinalCPG: direct joint control
            _cpg_kwargs['steering'] = _cpg_steering
            cpg_cmd = spinal_cpg.compute(**_cpg_kwargs)
        else:
            # Freenove/Bommel with SpinalCPG: use compute() with steering
            # v0.5.0: steering via asymmetric stride must work for ALL creatures
            _cpg_kwargs['steering'] = _cpg_steering
            cpg_cmd = spinal_cpg.compute(**_cpg_kwargs)

        # Apply leg damage: zero actuators for disabled leg
        for _dj in _damaged_actuators:           # --wire limbs: the servo is dead, but the brain goes on asking
            if _dj < len(cpg_cmd) and 'limbs' not in args.wire:
                cpg_cmd[_dj] = 0.0

        # Creature-specific CPG output remapping (e.g. Bittle 12->8 with axis inversion)
        # Skip if cpg_cmd is already 8-element (OpenCatGait outputs 8-element deltas directly)
        if (profile and 'cpg_config' in profile and profile.get('n_joints', 12) < 12
                and len(cpg_cmd) > 8):
            from src.body.bittle import cpg_output_to_ctrl, STAND_CTRL
            # cpg_output_to_ctrl extracts HIP+KNEE from 12-element output,
            # remaps leg order, inverts rear shoulders, adds STAND_CTRL.
            # But creature.apply_motor_output adds stand_angles itself,
            # so we return the delta only (without STAND_CTRL).
            _ctrl_8 = cpg_output_to_ctrl(cpg_cmd)  # STAND + delta
            cpg_cmd = _ctrl_8 - STAND_CTRL          # delta only

        gate.update(step, vel_mps, is_fallen, upright=upright)
        cpg_weight = gate.get_cpg_weight()
        # Full CPG authority while a get-up runs (23.08.2026).
        # apply_motor_output blends controls = cpg_cmd * cpg_weight +
        # snn_correction. At the gate's cpg_min of 0.40 only 40 percent of the
        # recovery sequence reaches the joints, with an SNN correction that knows
        # nothing about it added on top. Measured: with the gate the robot needed
        # 3669 steps to get off its back and mostly failed; with
        # --no-competence-gate every attempt succeeded in ~210 steps.
        # This has to sit AFTER gate.update(), which recomputes the weight every
        # step -- setting it earlier in the loop is silently overwritten here.
        # Biology: a righting reflex does not negotiate with the cortex.
        # Full CPG authority while a get-up runs (23.08.2026), and silence the
        # postural reflexes for its duration -- see apply_motor_output, where the
        # flag suppresses reflex, terrain and balance corrections that would
        # otherwise write onto the same joints as the sequence.
        if getattr(creature, '_oc_recovery_step', 0) != 0:
            cpg_weight = 1.0
            creature._recovery_active = True
        else:
            creature._recovery_active = False
        creature._cpg_cmd = cpg_cmd
        creature._cpg_weight = cpg_weight
        # Task #92/#94: hand the controller's pure turn-only delta + its weight to
        # apply_motor_output, so the steer can be re-applied undamped. Default weight
        # 0.0 => bit-identical. Only OpenCatController exposes _last_steer_delta.
        creature._steer_delta = getattr(spinal_cpg, '_last_steer_delta', None)
        creature._steer_undamped_weight = float(getattr(args, 'steer_undamped', 0.0))
        creature._reflex_cmd = reflex_cmd
        creature._terrain_corr = terrain_corr  # Phase B terrain reflex corrections
        creature._olfactory_steering = sensor_data.get('olfactory_steering', 0.0)

        # Store CPG phase for hardware sensor encoding (Bridge v2.5 compatibility)
        if args.hardware_sensors:
            if hasattr(spinal_cpg, '_phases'):
                import math
                _phase_rad = float(spinal_cpg._phases[0])
                creature._cpg_phase_input = np.array(
                    [math.sin(_phase_rad), math.cos(_phase_rad)], dtype=np.float32)
            elif hasattr(spinal_cpg, 'get_phase_input'):
                creature._cpg_phase_input = spinal_cpg.get_phase_input()

        _tp2 = time.perf_counter(); _profile['sensory_env'] += _tp2 - _tp1

        # v4.2: Apply hardware drift before physics step
        hardware_drift.apply(creature)

        step_result = creature.step(
            reward_signal=learning_signal,
            extra_sensor_data={
                'smell_strength': sensor_data.get('smell_strength', 0.0),
                'scent_reward': sensor_data.get('scent_reward', 0.0),
                # Navigation context for Synaptogenesis (Module Audit Fix)
                'ball_heading': getattr(creature, '_ball_heading', 0.0),
                'ball_distance': prev_ball_dist if prev_ball_dist is not None else 0.0,
                'steering_offset': getattr(creature, '_steering_offset', 0.0),
                # v0.7.0 Pillar 1-3: Body Awareness + Gait Quality + Spatial Map
                # Cache stats — only recompute every 100 steps
                'gait_quality': getattr(gait_analyzer, '_cached_gq', 0.5),
                # Increment b (#209 fix): buffered IMU coordination -> dampens the exploration
                # drive (coordinated gait = not bored = no need to babble). 0 when weight=0.
                'coordination': (_coord_w * min(1.0, _coord_concentration / 0.1)) if _coord_w > 0.0 else 0.0,
                'gait_periodicity': getattr(gait_analyzer, '_cached_per', 0.0),
                'gait_jitter': getattr(gait_analyzer, '_cached_jit', 0.0),
                'gait_height_ratio': getattr(gait_analyzer, '_cached_hr', 0.5),
                'limb_dead': body_awareness.get_dead_limbs(),
                'limb_degraded': body_awareness.get_degraded_limbs(),
                'ball_salience': getattr(creature, '_ball_salience', 0.0),
                **({'others': getattr(world, 'others', [])} if 'others' in args.wire else {}),
                **({'obstacle_distance': sensor_data.get('obstacle_distance', -1.0)} if set(args.wire) & {'distance', 'sleep'} else {}),
                **({'own_speed': vel_mps} if 'body' in args.wire else {}),
                'spatial_x': spatial_map.position[0],
                'spatial_y': spatial_map.position[1],
                'spatial_explored': spatial_map.get_explored_ratio(),
                'spatial_dist_home': spatial_map.direction_to_home()[1],
                # v0.7.0: Vestibular discomfort from sustained rotation
                # Biology: semicircular canals signal sustained rotation.
                # A puppy spinning in circles gets dizzy. This feeds into
                # the emotion system as negative valence, not as a motor
                # correction (that's the vestibulospinal reflex).
                # 17.10.2026: threshold/gain configurable (--vestibular-yaw-threshold,
                # --vestibular-yaw-gain; defaults 0.3 rad/s and 2.0 = unchanged). The
                # 0.3 rad/s (17 deg/s) dead zone hides a mechanical drift of ~2.5 deg/s;
                # human canal threshold is ~1-2 deg/s.
                'vestibular_discomfort': min(1.0, (min(1.0, max(0.0, (abs(_yaw_for_vest) - float(args.vestibular_yaw_threshold)) * float(args.vestibular_yaw_gain))) if abs(_yaw_for_vest) > float(args.vestibular_yaw_threshold) else 0.0) + _block_w * _block_aversion),
            },
        )

        # === SNN DIAGNOSTICS (temporary) ===
        if step % 500 == 0 and step <= 5000:
            diagnose_snn(creature, step)

        # === RECOVERY CHAIN DIAGNOSTIC (temporary, read-only) ===
        # Log #280, step 1: measure whether _recovery_active and _cpg_weight
        # really carry the expected values while a get-up sequence runs, and how
        # much of the commanded sequence survives the motor chain. Reads
        # attributes that apply_motor_output already stores; writes no state that
        # any other code reads, so the run stays bit-identical. Remove after the
        # measurement.
        #   cmd      = |_cpg_cmd|max            commanded delta (behaviour frame)
        #   snn      = |_dbg_snn_controls|max   SNN part after motor_scale
        #   mix      = |_dbg_mixed_controls|max cpg*cpg_weight + snn
        #   last     = |_last_controls|max      after spinal segments / clip
        #   applied  = |ctrl - standing|max     what the joints actually got
        #   ratio    = applied / cmd            total damping of the sequence
        _rc_now = int(getattr(creature, '_oc_recovery_step', 0))
        _rc_prev = int(getattr(creature, '_rc_diag_prev', 0))
        _rc_hold = int(getattr(creature, '_oc_stand_hold', 0))
        _rc_lines = int(getattr(creature, '_rc_diag_lines', 0))
        if (_rc_now != 0 or _rc_prev != 0 or _rc_hold > 0) and _rc_lines < 800:
            if _rc_now <= 40 or _rc_now % 25 == 0 or _rc_now == 0:
                _rc_n = world.n_actuators
                _rc_pd = getattr(creature, '_pd_controller', None)
                _rc_ctrl = np.asarray(world._data.ctrl[:_rc_n], dtype=float)
                if _rc_pd is not None:
                    _rc_applied = _rc_ctrl - np.asarray(_rc_pd['standing'][:_rc_n], dtype=float)
                else:
                    _rc_applied = _rc_ctrl
                def _rc_max(v):
                    if v is None:
                        return float('nan')
                    return float(np.max(np.abs(np.asarray(v, dtype=float))))
                _rc_cmd_m = _rc_max(getattr(creature, '_cpg_cmd', None))
                _rc_app_m = _rc_max(_rc_applied)
                _rc_ratio = (_rc_app_m / _rc_cmd_m) if _rc_cmd_m > 1e-9 else float('nan')
                _rc_mode = getattr(spinal_cpg, 'mode', None)
                print(f'  [RCDIAG {step}] rc={_rc_now} hold={_rc_hold} '
                      f'F={int(is_fallen)} up={upright:+.2f} '
                      f'mode={getattr(_rc_mode, "name", _rc_mode)} '
                      f'beh={getattr(spinal_cpg, "_behaviour_name", None)} '
                      f'mir={getattr(creature, "_oc_mirror", None)} '
                      f'done={getattr(spinal_cpg, "behaviour_done", None)} | '
                      f'rec_act={getattr(creature, "_recovery_active", None)} '
                      f'cpg_w={getattr(creature, "_cpg_weight", float("nan")):.3f} '
                      f'gate_w={getattr(gate, "cpg_weight", float("nan")):.3f} '
                      f'ms={getattr(creature, "motor_scale", 1.0):.2f} '
                      f'sseg={getattr(creature, "_spinal_segments", None) is not None} '
                      f'bal={getattr(creature, "_opencat_balance", None) is not None} '
                      f'rfx={getattr(creature, "_reflex_cmd", None) is not None} | '
                      f'cmd={_rc_cmd_m:.3f} '
                      f'snn={_rc_max(getattr(creature, "_dbg_snn_controls", None)):.3f} '
                      f'mix={_rc_max(getattr(creature, "_dbg_mixed_controls", None)):.3f} '
                      f'last={_rc_max(getattr(creature, "_last_controls", None)):.3f} '
                      f'applied={_rc_app_m:.3f} ratio={_rc_ratio:.3f}')
                creature._rc_diag_lines = _rc_lines + 1
        creature._rc_diag_prev = _rc_now

        # ================================================================
        # BABY-KI: Compute intrinsic reward for NEXT step's learning signal.
        _tp3 = time.perf_counter(); _profile['creature_step'] += _tp3 - _tp2
        # process() has just populated vestibular_discomfort, curiosity,
        # empowerment, and proprioceptive_delta. Now compute the composite.
        # ================================================================
        if creature.brain:
            creature.brain.get_intrinsic_reward()

        # --- Issue #78: Closed-Loop — record experience + adapt ---
        if _scene_has_ball and sensory_env:
            closed_loop.record(EmbodiedExperience(
                step=step,
                ball_dist=prev_ball_dist if prev_ball_dist is not None else -1.0,
                ball_heading=getattr(creature, '_ball_heading', 0.0),
                upright=upright,
                velocity=vel_mps,
                da_reward=ball_approach_reward,
                steering_offset=getattr(creature, '_steering_offset', 0.0),
                cpg_weight=getattr(gate, 'cpg_weight', 0.9),
                behavior=current_behavior,
                is_fallen=is_fallen,
                prediction_error=getattr(creature.brain, '_prediction_error', 0.0),
            ))
            if step % closed_loop.eval_interval == 0 and step > 0:
                closed_loop.adapt()

        # --- Directed Learning: evaluate hypotheses + generate new ones ---
        if directed_learning.should_evaluate(step):
            _dl_emo = brain_result.get('emotion', {}).get('dominant_emotion', '')
            _dl_gq = gait_analyzer.stats().get('gait_quality', 0.5)
            _dl_result = directed_learning.evaluate_and_adapt(
                step=step,
                gait_quality=_dl_gq,
                upright=upright,
                dead_limbs=body_awareness.get_dead_limbs(),
                degraded_limbs=body_awareness.get_degraded_limbs(),
                emotion=_dl_emo,
                obstacle_hits=wall_episode_count,
                obstacle_distance=sensor_data.get('obstacle_distance', -1.0),
                cpg=spinal_cpg,
            )
            if 'hypotheses' in args.wire and _dl_result['adaptation'] is not None:
                _done = _dl_result['adaptation']
                for _hyp in hypothesis_generator.hypotheses:
                    if not _hyp.tested and _hyp.description == _done.hypothesis:
                        hypothesis_generator.record_result(_hyp, _done.improvement, _done.successful)

        if 'skills' in args.wire and not creature.brain.skills.held:
            # mastered: goes well (mean of about 5 s) and has not become better within the last 20 s
            _walk_now += args.timestep / 5.0 * (getattr(gait_analyzer, '_cached_gq', 0.0) - _walk_now)
        if 'skills' in args.wire and not creature.brain.skills.held and step % int(20.0 / args.timestep) == 0 and step:
            _mastered = gate.actor_competence >= 0.95 and _walk_now >= 0.5 and _walk_now - _walk_before < 0.02
            _walk_before = _walk_now
        else:
            _mastered = False
        if _mastered:
            print(f'  *** WIRE skills: walking is mastered at step {step}, it is kept from now on (#447) ***')
            creature.brain.skills.freeze_skill('walk', float(gait_analyzer._cached_gq), 'gait_quality')
            creature.brain.skills.hold('walk')

        # Memory management: periodic GC to clean up Python object cycles.
        if step % 5000 == 0 and step > 0:
            _gc.collect()
        brain_result = step_result.get('brain', {})
        pci_val = brain_result.get('pci', None)
        if pci_val is not None and pci_val > 0:
            last_pci = pci_val

        # Phase C: CuriosityExplorer — update exploration drive from PE
        _pe_val = getattr(creature.brain, '_prediction_error', 0.0) if hasattr(creature, 'brain') else 0.0
        _grid_cov = 0.0
        if spatial_map:
            _sp_stats = spatial_map.stats()
            _grid_cov = _sp_stats.get('cells_visited', 0) / max(1, _sp_stats.get('grid_size', 400))
        curiosity_explorer.update(_pe_val, grid_coverage=_grid_cov)
        # R-STDP is now handled by CognitiveBrain.process() (step 11)
        # with protected_populations filtering cerebellar synapses.
        # No duplicate apply_rstdp needed here.

        d = creature.get_distance_traveled()
        if d > max_dist:
            max_dist = d

        # Issue #125: Progress-based stuck detection
        # Catches robots that are technically upright but making no forward
        # progress (rolling in place, oscillating, stuck against nothing).
        # The upright-based detector (#110) misses cases where upright > 0.7
        # but the robot walks in place. This detector only checks whether
        # max_dist is growing.
        if auto_reset_limit > 0 and not is_fallen and step > 1000:
            if d <= _progress_last_max_dist:
                _progress_stuck_counter += 1
            else:
                _progress_stuck_counter = 0
                _progress_last_max_dist = d
            if _progress_stuck_counter >= _PROGRESS_STUCK_STEPS:
                if world._model.nkey > 0:
                    mujoco.mj_resetDataKeyframe(world._model, world._data, 0)
                else:
                    world._data.qpos[:] = 0
                    world._data.qvel[:] = 0
                    world._data.qpos[2] = standing_h + 0.02
                mujoco.mj_forward(world._model, world._data)
                _progress_stuck_counter = 0
                _progress_last_max_dist = 0.0  # Reset distance threshold
                consecutive_fallen = 0
                _stuck_counter = 0
                reset_count += 1
                is_fallen = False
                creature._was_fallen = False
                creature._prev_x = float(world._data.qpos[0])
                if reset_count <= 10 or reset_count % 10 == 0:
                    print(f'  [PROGRESS RESET #{reset_count} at step {step} — no dist gain for {_PROGRESS_STUCK_STEPS} steps, up={upright:.2f}]')
                body_awareness.reset_after_physics_reset()  # v0.7.0: prevent false positives
                # Meta-Learning Loop Phase A: record timeout
                episode_analyzer.record_event('timeout', {
                    'smell_strength': sensor_data.get('smell_strength', 0.0),
                    'gait_quality': getattr(gait_analyzer, "_cached_gq", 0.5) if gait_analyzer else 0.0,
                    'heading_error': abs(getattr(creature, '_ball_heading', 0.0)),
                    'steering_offset': getattr(creature, '_steering_offset', 0.0),
                    'upright': upright,
                    'velocity': vel_mps,
                    'cpg_weight': gate.cpg_weight if gate else 0.9,
                    'actor_competence': gate.actor_competence if gate else 0.0,
                    'steps_since_last': step - getattr(creature, '_last_found_step', 0),
                    'cumulative_turn': getattr(creature, '_cumulative_turn', 0.0),
                }, step=step)
        _tp4 = time.perf_counter(); _profile['brain'] += _tp4 - _tp3
        step_dt = time.perf_counter() - t_step
        step_times.append(step_dt)

        # Profiling report every 5000 steps
        if step > 0 and step % 5000 == 0:
            total_prof = sum(_profile.values())
            if total_prof > 0:
                print(f'  [PROFILE step {step}] sensor:{_profile["sensor"]*1000/5000:.1f}ms  '
                      f'sensory:{_profile["sensory_env"]*1000/5000:.1f}ms  '
                      f'creature:{_profile["creature_step"]*1000/5000:.1f}ms  '
                      f'brain:{_profile["brain"]*1000/5000:.1f}ms  '
                      f'total:{total_prof*1000/5000:.1f}ms/step')
            _profile = {k: 0.0 for k in _profile}

        # EpisodeAnalyzer + StrategyAdapter + CuriosityExplorer + HypothesisGenerator
        if step > 0 and step % 10000 == 0:
            # Phase A → Phase B: insights → parameter adjustments
            _new_insights = episode_analyzer.get_new_insights()
            if _new_insights:
                strategy_adapter.process_insights(_new_insights, step=step)
                # Phase D: insights → hypotheses
                _new_hyps = hypothesis_generator.generate_from_insights(_new_insights, step=step)
                for _ins in _new_insights:
                    print(f'  [INSIGHT] {_ins.description} (conf={_ins.confidence:.2f})')
                for _adj in strategy_adapter.get_pending_adjustments():
                    print(f'  [STRATEGY] {_adj.parameter}: {_adj.old_value:.1f} → {_adj.new_value:.1f} ({_adj.reason})')
                for _hyp in hypothesis_generator.get_pending():
                    print(f'  [HYPOTHESIS] {_hyp.description} (param={_hyp.parameter} val={_hyp.value:.2f})')
                    if 'hypotheses' in args.wire:
                        directed_learning.suggest(_hyp.description, {'frequency': 'freq_scale', 'amplitude': 'amp_scale'}[_hyp.parameter],
                                                  _hyp.value, _hyp.confidence)

            # Apply adapted parameters back to RT state machine
            _RT_RUN_DURATION_BASE = strategy_adapter.get_rt_run_duration()
            _RT_TUMBLE_DURATION = strategy_adapter.get_rt_tumble_duration()

            # Phase C: curiosity modulates RT on top of strategy
            if _experience and _centres:
                _experience.adapt(_centres)
            _curiosity_mods = curiosity_explorer.get_rt_modulation()
            _RT_RUN_DURATION_BASE = int(_RT_RUN_DURATION_BASE * _curiosity_mods['rt_run_scale'])
            _RT_TUMBLE_DURATION = max(6, int(_RT_TUMBLE_DURATION * _curiosity_mods['rt_tumble_scale']))

            # PID Kp scaling
            if hasattr(creature, '_pd_kp'):
                creature._pd_kp = 0.08 * strategy_adapter.get_pid_kp_scale()

            _ea_sr = episode_analyzer.get_success_rate()
            _ea_n = len(episode_analyzer.events)
            _hg_s = hypothesis_generator.stats()
            _ce_d = curiosity_explorer.get_exploration_drive()
            if _ea_n > 0:
                print(f'  [META-LOOP] events={_ea_n} sr={_ea_sr:.0%} insights={len(episode_analyzer.insights)} adj={len(strategy_adapter.adjustments)} hyp={_hg_s["hypothesis_total"]} confirmed={_hg_s["hypothesis_confirmed"]} explore={_ce_d:.2f}')

        # GC every 2000 steps to prevent PyTorch memory fragmentation
        if step > 0 and step % 2000 == 0:
            _gc.collect()

        if recorder and step % args.record_interval == 0:
            # Ground truth in the LIGHT frame (06.09.2026, KNOWN_ISSUES #306).
            # The rich 0x02 frame carries pos_x, yaw, obstacle_distance and
            # wall_touch, but it is written only every 1000 steps -- nine frames in
            # a 10k run. Every wall analysis therefore had nine samples, which
            # produced a string of wrong conclusions: a nose "26.9 mm inside the
            # wall" that was not, a maximum approach two scripts disagreed about,
            # and a heading analysis that saw nothing at all.
            # x and y were already going into every light frame via extra_creature;
            # what was missing is heading and distance, which is what any wall
            # question actually needs. Four extra floats over a run. The rich frame
            # stays rare because it also carries the brain map and base64 grids.
            # Additive only: no existing key changes meaning.
            try:
                qpos = world._data.qpos
                extra_creature = dict(step=step, x=float(qpos[0]), y=float(qpos[1]))
                _o_eul = sensor_data.get('orientation_euler', None)
                extra_creature['yaw'] = float(_o_eul[2]) if _o_eul is not None and len(_o_eul) > 2 else 0.0
                if getattr(args, 'heading_reward', 0.0) != 0.0:
                    extra_creature['heading_reward'] = float(_hr)
                if cb is not None and getattr(args, 'cb_course', False):
                    extra_creature['cb_course_steer'] = float(_cb_course_steer)
                    extra_creature['cb_course_err'] = float(cb.stats.get('course_err', 0.0))
                    extra_creature['course_command'] = float(_course_command)
                    extra_creature['course_hold'] = int(_course_hold)
                if _obstacles:
                    extra_creature['avoid_steer'] = float(_avoid_steer)
                    extra_creature['avoid_reflex'] = float(_avoid_reflex)
                    extra_creature['avoid_trial'] = int(_obstacles.trial)
                if _centres:
                    extra_creature['centre_action'] = str(_centre_action)
                    extra_creature['centre_target'] = str(_centres.target or '')
                    extra_creature['centre_fear'] = float(_centres.fear)
                    extra_creature['centre_pains'] = int(_centres.pains)
                    extra_creature['centre_map'] = [round(float(v), 3) for v in _centres.map]
                    if _centres.memory:
                        extra_creature.update(_centres.memory.report(_centres))
                if _autonomy:
                    _au = _autonomy.state()
                    extra_creature.update(auto_phase=_au['phase'], auto_goal=_au['goal'], auto_sleeps=_au['sleeps'],
                                          **{'need_' + k: v for k, v in _au['needs'].items()})
                if _course_integral:
                    extra_creature['course_integral'] = float(_course_integral.steer)
                extra_creature['obstacle_distance'] = float(
                    sensor_data.get('obstacle_distance', -1.0))
                # The learning signal, and what it is made of, in EVERY light frame.
                # This is the only thing R-STDP ever sees (reward_blend is 0 by
                # default, so the external reward and the wall penalty inside it are
                # multiplied by zero). Sixty samples from the rich frame were not
                # enough to say whether any of these five reacts to a wall, which is
                # the open question of 06.09.2026. Five floats per light frame.
                _irc_l = getattr(creature.brain, '_intrinsic_components', None) if creature.brain else None
                if _irc_l:
                    extra_creature['intrinsic_reward'] = float(
                        getattr(creature.brain, '_intrinsic_reward', 0.0))
                    extra_creature['ir_vestibular'] = float(_irc_l.get('vestibular', 0.0))
                    extra_creature['ir_curiosity'] = float(_irc_l.get('curiosity', 0.0))
                    extra_creature['ir_empowerment'] = float(_irc_l.get('empowerment', 0.0))
                    extra_creature['ir_proprio'] = float(_irc_l.get('proprio', 0.0))
                    extra_creature['ir_scent'] = float(_irc_l.get('scent', 0.0))
                # Prediction error in the light frame too (06.09.2026). This is the
                # candidate for an intrinsic wall signal: walking into a wall means the
                # predicted forward motion did not happen. Before building anything on
                # it, it has to be shown that it actually rises on contact -- and how
                # far. To matter it has to vary on the scale of ir_curiosity, whose std
                # over a 60k wall run is 0.436; a term with 0.01 of swing would be built,
                # logged and inert.
                extra_creature['prediction_error'] = float(
                    getattr(creature.brain, '_prediction_error', 0.0)) if creature.brain else 0.0
                if cb is not None and getattr(cb, 'inferior_olive', None) is not None:
                    try:
                        _fm_l = cb.inferior_olive.get_forward_model_stats()
                        extra_creature['pred_error'] = float(_fm_l.get('prediction_error', 0.0))
                    except Exception:
                        pass
                # The blocked detector (#304): distance actually covered while movement
                # was commanded. Candidate for the intrinsic wall signal after the
                # forward model failed -- pred_error is LOW at a wall, because a model
                # predicting "little happens" is right when little happens, so using it
                # as reward would REWARD standing at a wall. "I wanted to and could not"
                # is a different quantity, and this is it. It has read "logged only, not
                # wired" since 30.08.
                try:
                    extra_creature['blk_ratio'] = float(_blk_ratio)
                    extra_creature['blk_flag'] = 1 if _blk_flag else 0
                except NameError:
                    pass
                # Store ball position in FLOG for video rendering
                _ball_id_flog = mujoco.mj_name2id(world._model, mujoco.mjtObj.mjOBJ_BODY, 'ball')
                if _ball_id_flog >= 0:
                    bp = world._data.xpos[_ball_id_flog]
                    extra_creature['ball_pos'] = [float(bp[0]), float(bp[1]), float(bp[2])]
                # Per-frame phototaxis fields for renderer minimap.
                # dist_to_light = ground-truth distance from creature to light body
                # intent_yaw_rate = current motor steering command (what the dog *wants*)
                if _lt_body_id >= 0:
                    _lp_flog = world._data.xpos[_lt_body_id][:2]
                    _to_light_flog = _lp_flog - np.array([float(qpos[0]), float(qpos[1])])
                    extra_creature['dist_to_light'] = float(np.linalg.norm(_to_light_flog))
                else:
                    extra_creature['dist_to_light'] = -1.0
                extra_creature['intent_yaw_rate'] = float(getattr(creature, '_steering_offset', 0.0))
                # Instrumentation (#324): cerebellar and R-STDP correction per joint,
                # after motor_scale, every dense frame (every 10 steps), so pulses
                # and bursts become visible. Absent part -> field omitted.
                _cbc = getattr(creature, '_dbg_cb_controls', None)
                if _cbc is not None:
                    extra_creature['cb_corr'] = [round(float(x), 5) for x in _cbc[:8]]
                _rsc = getattr(creature, '_dbg_rstdp_controls', None)
                if _rsc is not None:
                    extra_creature['rstdp_corr'] = [round(float(x), 5) for x in _rsc[:8]]
                _cps = getattr(creature, '_cpg_phase_input', None)
                if _cps is not None and len(_cps) >= 2:
                    extra_creature['cpg_sc'] = [round(float(_cps[0]), 5), round(float(_cps[1]), 5)]
                recorder.record_creature(joint_positions=qpos.copy(), joint_velocities=world._data.qvel.copy(),
                    center_of_mass=qpos[:3].copy(), heading=float(qpos[3]), speed=vel_mps, **extra_creature)
            except Exception as e:
                # visible for the whole run, not only at its start (#394, #405)
                main._flog_creature_errors = getattr(main, '_flog_creature_errors', 0) + 1
                if main._flog_creature_errors == 1:
                    import traceback
                    print(f'  FLOG creature frame failed at step {step}: {type(e).__name__}: {e} (counted from now on)')
                    traceback.print_exc()

        if creature.snn._weights_frozen and step % log_every == 0:
            creature.snn.verify_frozen_weights()
            if cb:
                cb.verify_frozen_weights()

        if recorder and step % log_every == 0 and step > 0:
            try:
                # Helper: safe attribute read with default, so missing attrs
                # don't crash the whole stats write. Without this, one stale
                # attribute reference tanks the entire FLOG output.
                def _safe(obj, attr, default=0.0):
                    try:
                        return getattr(obj, attr, default)
                    except Exception:
                        return default
                flog_data = {'phase': 'level15', 'step': step, 'best_upright_streak': best_upright_streak, 'distance': d, 'max_distance': max_dist,
                    'falls': fall_count, 'reward': reward, 'upright': upright,
                    'is_fallen': 1 if is_fallen else 0, 'recoveries': recovery_count,
                    'da_reward': da_signal, 'vel_mps': vel_mps,
                    'vel_est': vel_est,          # leg-odometry estimate, always logged (#301 A1)
                    'vel_est_signed': vel_est_signed,   # same, with the gait direction sign
                    'blk_ratio': float(_blk_ratio),     # believed / commanded distance (#304)
                    'blk_flag': 1 if _blk_flag else 0,  # blocked verdict, not yet wired anywhere
                    'yaw_true': float(_yaw_sp),  # from the quaternion, privileged
                    'yaw_est': float(getattr(creature, '_yaw_integrated', 0.0)),  # gyro integral
                    'actor_competence': gate.actor_competence, 'cpg_weight': cpg_weight,
                    'terrain_type': terrain_cfg.terrain_type, 'terrain_difficulty': terrain_cfg.difficulty,
                    'pci': last_pci, 'consciousness_level': brain_result.get('consciousness_level', 0),
                    **({} if creature.brain.last_dream_error is None else {'dream_error': creature.brain.last_dream_error}),
                    # Issue #57: drive loop stats
                    'behavior': current_behavior,
                    'freq_scale': current_freq_scale,
                    'amp_scale': current_amp_scale,
                    'posture_state': reflexes.get_stats().get('posture_state', ''),
                    'reflex_active': reflexes.get_stats().get('active_reflexes', ''),
                    'reflex_magnitude': reflexes.get_stats().get('reflex_magnitude', 0.0),
                    'tone_magnitude': spinal_segments.get_stats().get('tone_magnitude', 0.0),
                    'stretch_magnitude': spinal_segments.get_stats().get('stretch_magnitude', 0.0),
                    'golgi_clipped': spinal_segments.get_stats().get('golgi_clipped', 0),
                    # Terrain reflex (Phase B ATR)
                    'terrain_reflex_mag': terrain_reflex.stats.get('terrain_reflex_mag', 0.0),
                    'terrain_pitch_ema': terrain_reflex.stats.get('terrain_pitch_ema', 0.0),
                    'terrain_roll_ema': terrain_reflex.stats.get('terrain_roll_ema', 0.0),
                    'terrain_freq_scale': terrain_reflex.stats.get('terrain_freq_scale', 1.0),
                    'terrain_amp_scale': terrain_reflex.stats.get('terrain_amp_scale', 1.0),
                    # Foot contacts (Phase A ATR)
                    'foot_contact_count': int(foot_sensor.contacts.sum()),
                    'foot_FL': bool(foot_sensor.contacts[0]),
                    'foot_FR': bool(foot_sensor.contacts[1]),
                    'foot_RL': bool(foot_sensor.contacts[2]),
                    'foot_RR': bool(foot_sensor.contacts[3]),
                }
                if cb:
                    s = cb.get_stats()
                    flog_data.update({'grc_sparseness': s.get('grc_sparseness', 0.0),
                        'cf_magnitude': s.get('cf_magnitude', 0.0),
                        'pf_pkc_weight': s.get('pf_pkc_mean_weight', 0.0),
                        'correction_mag': s.get('correction_magnitude', 0.0),
                        'dcn_activity': s.get('dcn_activity', 0.0),
                        'snn_mix': cb.get_snn_mix(), 'pkc_calcium': s.get('pkc_calcium', 0.0)})
                    # Real per-cell cerebellar state (Purkinje layer, DCN, corrections).
                    flog_data.update(cb.export_cell_state())
                    # Forward model stats
                    fm = cb.inferior_olive.get_forward_model_stats()
                    flog_data.update({
                        'pred_error': fm['prediction_error'],
                        'terrain_error': fm['terrain_error'],
                        'vestibular_error': fm.get('vestibular_error', 0.0),
                        'forward_gain_mean': fm['forward_gain_mean'],
                    })
                # Developmental schedule stats
                dev_stats = dev_schedule.get_stats()
                flog_data['dev_phase'] = dev_stats['developmental_phase']
                flog_data['dev_perturb'] = dev_stats['perturb_magnitude']
                flog_data['dev_fm_gain'] = dev_stats['forward_model_gain']
                flog_data['dev_competence'] = dev_schedule._competence_ema
                # Issue #122: Vestibulospinal reflex stats
                # v0.3.1 cycle-integrator writes drift_estimate + vestibular_cycles.
                # Any missing attribute simply defaults to 0.0 (no crash).
                flog_data['yaw_rate'] = _yaw_rate
                flog_data['drift_estimate'] = _safe(spinal_cpg, '_drift_estimate', 0.0)
                flog_data['vestibular_correction'] = _safe(spinal_cpg, '_vestibular_correction', 0.0)
                flog_data['vestibular_cycles'] = _safe(spinal_cpg, '_cycles_completed', 0)
                # Stuck detection (Increment A2): real sim label + hardware-able proxy.
                flog_data['stuck'] = 1 if _stuck_truth else 0      # gait commanded but no NET progress over window
                flog_data['stuck_honest'] = 1 if _stuck_honest else 0   # same label from IMU only (#298)
                flog_data['accel_dyn_base'] = float(_acc_dyn_base)      # its running baseline
                flog_data['progress'] = (0.0 if _progress != _progress else _progress)  # net displacement over window (NaN→0 until full)
                flog_data['stuck_speed'] = _horiz_speed            # instantaneous |xy-vel| (logged for comparison)
                flog_data['accel_dyn'] = _acc_dyn_ema              # accel-only proxy (also on hardware)
                _al = sensor_data.get('linear_acceleration', np.zeros(3))
                flog_data['acc_x'] = float(_al[0]); flog_data['acc_y'] = float(_al[1]); flog_data['acc_z'] = float(_al[2])
                # Efference copy (motor command) + CPG phase driver. The forward
                # model predicts the IMU consequence of the command; without the
                # command logged it cannot be built. Observation-only, bit-identical.
                _mc = sensor_data.get('motor_commands', getattr(creature, '_last_controls', None))
                if _mc is not None:
                    flog_data['motor_cmd'] = [float(v) for v in np.asarray(_mc).ravel()]
                _cp = getattr(creature, '_cpg_phase_input', None)
                if _cp is not None:
                    flog_data['cpg_phase'] = [float(v) for v in np.asarray(_cp).ravel()]
                emo = brain_result.get('emotion', {})
                drv_r = brain_result.get('drives', {})
                flog_data['emotion_dominant'] = emo.get('dominant_emotion', '')
                flog_data['valence'] = emo.get('valence', 0.0)
                flog_data['arousal'] = emo.get('arousal', 0.0)
                # Real neuromodulator levels — no derived/placeholder values.
                # cognitive_brain sets da/5ht/ne/ach in snn.neuromod_levels from
                # somatic markers; process() exposes them as brain_result['neuromod'].
                # DA is already logged as 'da_reward'. Write the real 5HT/NE/ACh when
                # present; if the cognitive path is inactive the key is omitted and the
                # overlay shows its fallback rather than a placeholder.
                _neuromod = brain_result.get('neuromod', {})
                if '5ht' in _neuromod:
                    flog_data['serotonin'] = float(_neuromod['5ht'])
                if 'ne' in _neuromod:
                    flog_data['noradrenaline'] = float(_neuromod['ne'])
                if 'ach' in _neuromod:
                    flog_data['acetylcholine'] = float(_neuromod['ach'])
                flog_data['drive_dominant'] = drv_r.get('dominant', '')
                flog_data['curiosity_reward'] = brain_result.get('curiosity_reward', 0.0)
                # Baby-KI intrinsic reward components
                # intrinsic_reward must come from the SAME compute as ir_* below:
                # get_intrinsic_reward() (line ~2961) sets creature.brain._intrinsic_reward
                # AND _intrinsic_components in one pass. brain_result['intrinsic_reward']
                # is process()'s return = the PREVIOUS step's value (verified: R[t]==Σir[t-1],
                # 100% of frames), so logging it here lagged R by one step vs its own
                # decomposition. Log the post-get_intrinsic_reward value so R == Σ ir_* (#227).
                flog_data['intrinsic_reward'] = float(getattr(creature.brain, '_intrinsic_reward', 0.0)) \
                    if creature.brain else brain_result.get('intrinsic_reward', 0.0)
                # Real intrinsic-reward decomposition: signed, WEIGHTED contributions
                # from cognitive_brain.get_intrinsic_reward() that SUM to intrinsic_reward
                # (#227). The raw cur/vest/prop signals above never summed to R; these do.
                _irc = getattr(creature.brain, '_intrinsic_components', None) if creature.brain else None
                if _irc:
                    flog_data['ir_vestibular']  = float(_irc.get('vestibular', 0.0))
                    flog_data['ir_curiosity']   = float(_irc.get('curiosity', 0.0))
                    flog_data['ir_empowerment'] = float(_irc.get('empowerment', 0.0))
                    flog_data['ir_proprio']     = float(_irc.get('proprio', 0.0))
                    flog_data['ir_scent']       = float(_irc.get('scent', 0.0))
                flog_data['vestibular_discomfort'] = brain_result.get('vestibular_discomfort', 0.0)
                flog_data['block_aversion'] = _block_aversion      # intrinsic stuck-aversion (#213/#206)
                flog_data['yaw_scrub'] = _yaw_scrub_val            # rolling yaw std (the wall signature)
                flog_data['wall_mem_aversion'] = _wall_mem_av      # Task #84 step 2: anticipatory boundary-aversion contribution (0.0 when flag off)
                flog_data['ob_steer'] = float(_OB_STEER)           # committed RT turn applied (0 in RUN, gain in TUMBLE)
                flog_data['ob_reverse_mode'] = str(args.imu_ob_reverse)   # Log #267: 'on' | 'off' | 'signed'
                flog_data['ob_side_mode'] = str(args.imu_ob_side)          # Log #270: 'fixed' | 'danger'
                # 23.08.2026: what the BEHAVIOUR planner actually received as
                # danger. Without this there is no way to tell a planner that
                # ignores the signal from a signal that never arrives.
                flog_data['beh_danger'] = float(sensor_data.get('danger', 0.0))
                flog_data['beh_danger_side'] = float(sensor_data.get('danger_side', 0.0))
                flog_data['ob_side'] = float(_ob_side)                     # latched turn direction (+1 / -1)
                flog_data['steering_mode'] = str(args.steering_mode)      # known_issue #282: under 'offset' every steering term is inert
                flog_data['danger_steer'] = float(_danger_steer)   # Task #84 step 4: continuous away-from-danger drive applied to steering (0.0 when flag off)
                flog_data['danger_side'] = int(_danger_side)       # Task #84 step 4: committed evasion side (+1 right, -1 left, 0 not committed)
                # Task #84 step 4 diagnosis: steering in a trot works ONLY through asymmetric
                # stride length -- no step, no turn. If the brake reflex has zeroed the gait
                # amplitude, every steering command (drive AND tumble) is applied to a gait that
                # is not running. These two fields make that visible instead of inferred.
                flog_data['amp_scale'] = float(current_amp_scale * tr_amp * _proximity_amp_scale * directed_learning.amp_scale_modifier)
                flog_data['prox_amp_scale'] = float(_proximity_amp_scale)   # 0.0 = brake reflex killed the CPG
                # Task #92: the FINAL steering value handed to the controller, after every
                # contribution has been summed.  Without this the individual terms
                # (danger_steer, ob_steer, reflex_turn, the VOR's steering_offset) can each
                # look correct while cancelling each other out -- which is exactly what a
                # 15x gap between the isolated bench (6.65 deg/s) and the training loop
                # (0.45 deg/s) looks like.  Log the sum, not just the parts.
                flog_data['cpg_steering'] = float(_cpg_steering)
                flog_data['reflex_turn_steering'] = float(_reflex_turn_steering)
                flog_data['curiosity_steer'] = float(_curiosity_steer)   # Task #96 Weg 2 intrinsic curiosity turn
                # Task #94: a turn IS a left/right asymmetry in the joint commands.
                # Layout is [RF_sh, RF_kn, LF_sh, LF_kn, RR_sh, RR_kn, LR_sh, LR_kn],
                # so right = indices 0,1,4,5 and left = 2,3,6,7.  Log the asymmetry at
                # three points in the chain: what the CPG asks for, what the SNN adds,
                # and what survives the mix.  If the SNN's asymmetry is the NEGATIVE of
                # the CPG's, the brain is steering back against its own body -- which is
                # the only remaining explanation for a gait that matches the damped chain
                # while the turn does not.
                def _asym(v):
                    if v is None or len(v) < 8:
                        return 0.0
                    right = (float(v[0]) + float(v[1]) + float(v[4]) + float(v[5])) / 4.0
                    left = (float(v[2]) + float(v[3]) + float(v[6]) + float(v[7])) / 4.0
                    return right - left
                flog_data['asym_cpg'] = _asym(getattr(creature, '_cpg_cmd', None))
                flog_data['asym_snn'] = _asym(getattr(creature, '_dbg_snn_controls', None))
                # asym_snn is the CEREBELLAR + (if --snn-motor-path add) R-STDP part,
                # after motor_scale (#318). asym_rstdp is the R-STDP part alone.
                flog_data['asym_rstdp'] = _asym(getattr(creature, '_dbg_rstdp_controls', None))
                flog_data['asym_mixed'] = _asym(getattr(creature, '_dbg_mixed_controls', None))
                flog_data['ob_tumbles'] = int(_ob_tumbles)         # cumulative tumble count (#108 RT)
                flog_data['ob_backups'] = int(_ob_backups)         # cumulative BACKUP count (28.08.2026)
                flog_data['ob_state'] = str(_OB_STATE)             # RUN | BACKUP | TUMBLE
                flog_data['proprio_delta'] = brain_result.get('proprioceptive_delta', 0.0)
                flog_data['body_anomaly_ema'] = brain_result.get('body_anomaly_ema', 0.0)
                flog_data['learning_signal'] = learning_signal
                # Health of the substrate (Logbook #214, 25.07.2026). Firing rates had
                # not been logged anywhere -- a network with 30-74 % silent neurons
                # stayed invisible over all runs while work went into the learning
                # signal. R-STDP needs coincidence, coincidence needs
                # spikes. snn_rate_window is logged, too: the counting window is reset after
                # every homeostasis interval, and with a short window the rates are
                # noise and must not be evaluated.
                flog_data.update(creature.snn.get_health())
                flog_data['reward_blend'] = _blend
                flog_data['coord_conc'] = _coord_concentration
                flog_data['plock_amp'] = float(_plock_amp)          # phase-locked thrust (#299)
                flog_data['wall_touch'] = int(_wall_touch)          # GROUND TRUTH, logged only (#299)
                flog_data['track_err'] = float(_track_err)          # mean |commanded - actual| joint angle
                flog_data['track_err_max'] = float(_track_err_max)  # worst joint, where contact should show
                flog_data['gait_phase'] = float(getattr(spinal_cpg, 'phase', 0.0) or 0.0)
                # Issue #75: Sensory environment
                if sensory_env or visual_env:
                    flog_data['smell_strength'] = sensor_data.get('smell_strength', 0.0)
                    flog_data['smell_direction'] = sensor_data.get('smell_direction', 0.0)
                    flog_data['sound_intensity'] = sensor_data.get('sound_intensity', 0.0)
                    flog_data['sound_direction'] = sensor_data.get('sound_direction', 0.0)
                    flog_data['scents_found'] = visual_env.lights_found if visual_env else sensory_env.scents_found
                    flog_data['olfactory_steering'] = sensor_data.get('olfactory_steering', 0.0)
                    # Episode Analyzer stats (Meta-Learning Loop Phase A)
                    flog_data.update(episode_analyzer.stats())
                    # Strategy Adapter stats (Meta-Learning Loop Phase B)
                    flog_data.update(strategy_adapter.stats())
                    # Curiosity Explorer stats (Meta-Learning Loop Phase C)
                    flog_data.update(curiosity_explorer.stats())
                    # Hypothesis Generator stats (Meta-Learning Loop Phase D)
                    flog_data.update(hypothesis_generator.stats())
                    # Run-and-Tumble state machine (v0.4.8)
                    flog_data['rt_state'] = _RT_STATE
                    flog_data['rt_timer'] = _RT_TIMER
                    flog_data['rt_run_duration'] = _RT_RUN_DURATION
                    flog_data['rt_tumble_impulse'] = _RT_TUMBLE_IMPULSE
                    flog_data['rt_sm_before'] = _RT_SM_BEFORE
                    flog_data['ball_approach_reward'] = ball_approach_reward
                    flog_data['ball_dist'] = prev_ball_dist if prev_ball_dist is not None else -1.0
                    flog_data['ball_heading'] = getattr(creature, '_ball_heading', 0.0)
                    flog_data['ball_salience'] = getattr(creature, '_ball_salience', 0.0)
                    flog_data['steering_offset'] = getattr(creature, '_steering_offset', 0.0)
                    vor_stats = vor.get_stats()
                    flog_data['vor_raw'] = vor_stats.get('vor_raw', 0.0)
                    flog_data['vor_smoothed'] = vor_stats.get('vor_smoothed', 0.0)
                    # Closed-Loop stats (Issue #78)
                    cl_stats = closed_loop.get_stats()
                    flog_data['ball_episode'] = getattr(main, '_ball_ep', 0)
                    flog_data['task_pe'] = getattr(creature.brain, '_task_prediction_error', 0.0)
                    flog_data['cl_adaptations'] = cl_stats.get('cl_adaptations', 0)
                    flog_data['cl_best_ball_dist'] = cl_stats.get('cl_best_ball_dist', -1.0)
                    flog_data['cl_consec_improve'] = cl_stats.get('cl_consec_improve', 0)
                    flog_data['cl_consec_fail'] = cl_stats.get('cl_consec_fail', 0)
                    flog_data['cl_vor_hip_gain'] = cl_stats.get('cl_vor_hip_gain', 0.0)
                    # Cerebellar navigation stats (Issue #81)
                    if cb:
                        fm_stats = cb.inferior_olive.get_forward_model_stats()
                        flog_data['nav_cf'] = fm_stats.get('navigation_cf', 0.0)
                        flog_data['cb_steer_correction'] = fm_stats.get('steering_gain_correction', 0.0)
                        flog_data['cb_heading_gain'] = fm_stats.get('heading_gain', 0.0)
                    # Scent/light source positions for video rendering
                    if sensory_env:
                        for si, sc in enumerate(sensory_env._scents):
                            flog_data[f'scent_{si}_x'] = float(sc.position[0])
                            flog_data[f'scent_{si}_y'] = float(sc.position[1])
                    elif visual_env:
                        for si, lp in enumerate(visual_env.get_light_positions()):
                            flog_data[f'scent_{si}_x'] = float(lp[0])
                            flog_data[f'scent_{si}_y'] = float(lp[1])
                # Issue #121: Extended sensor data for analysis
                # Obstacle distance (HC-SR04 / MuJoCo rangefinder)
                flog_data['obstacle_distance'] = float(sensor_data.get('obstacle_distance', -1.0))
                # IMU: yaw as separate float (angular_velocity Z-axis)
                _ang_vel = sensor_data.get('angular_velocity', np.zeros(3))
                flog_data['pitch_rate'] = float(_ang_vel[1])
                flog_data['roll_rate'] = float(_ang_vel[0])
                # Orientation (for heading analysis)
                _orient = sensor_data.get('orientation_euler', np.zeros(3))
                flog_data['yaw'] = float(_orient[2]) if len(_orient) > 2 else 0.0
                flog_data['pitch'] = float(_orient[1]) if len(_orient) > 1 else 0.0
                flog_data['roll'] = float(_orient[0]) if len(_orient) > 0 else 0.0
                # Y position (for drift/circle detection)
                flog_data['y'] = float(world._data.qpos[1])
                # ============================================================
                # Phototaxis navigation logging
                # ============================================================
                # Ground truth (from MuJoCo physics — what really happened):
                #   pos_x, pos_y         — creature world position (canonical)
                #   dist_to_light        — true distance to light body
                #   heading_to_light     — angle from creature to light (world rad)
                #   intent_yaw_rate      — current motor steering command
                #
                # Brain map (from SpatialMap — what the dog *believes*):
                #   brain_pos_x/y        — dead-reckoned position
                #   brain_pos_error      — drift between belief and truth
                #   brain_landmarks_json — known landmarks with confidence/valence
                #   brain_visit_grid_b64 — uint8-quantized 20x20 visit heatmap
                #
                # On hardware no ground truth exists — only the brain map.
                # Renderer uses ground truth for the outer minimap, brain
                # map for the inner "what the dog knows" view.
                flog_data['pos_x'] = float(world._data.qpos[0])
                flog_data['pos_y'] = float(world._data.qpos[1])
                if _lt_body_id >= 0:
                    _lp_train = world._data.xpos[_lt_body_id][:2]
                    _to_light_train = _lp_train - np.array([flog_data['pos_x'], flog_data['pos_y']])
                    flog_data['dist_to_light'] = float(np.linalg.norm(_to_light_train))
                    flog_data['heading_to_light'] = float(np.arctan2(_to_light_train[1], _to_light_train[0]))
                else:
                    flog_data['dist_to_light'] = -1.0
                    flog_data['heading_to_light'] = -999.0
                flog_data['intent_yaw_rate'] = float(getattr(creature, '_steering_offset', 0.0))
                # Brain-map snapshot — what the dog believes about the world.
                # Cheap to write at log_every interval; landmarks ~1KB,
                # visit grid ~540 bytes (uint8 + base64). Total ~1.5KB/snapshot.
                try:
                    _bx, _by = float(spatial_map.position[0]), float(spatial_map.position[1])
                    flog_data['brain_pos_x'] = _bx
                    flog_data['brain_pos_y'] = _by
                    flog_data['brain_pos_error'] = float(np.sqrt(
                        (_bx - flog_data['pos_x'])**2 + (_by - flog_data['pos_y'])**2))
                    _lm_payload = []
                    for _lm_name, _lm in spatial_map.landmarks.items():
                        if _lm.confidence < 0.05:
                            continue
                        _lm_payload.append({
                            'name': _lm_name,
                            'x': float(_lm.position[0]),
                            'y': float(_lm.position[1]),
                            'cat': _lm.category,
                            'conf': round(float(_lm.confidence), 3),
                            'val': round(float(_lm.valence), 3),
                            'visits': int(_lm.visit_count),
                            'last_seen': int(_lm.last_seen_step),
                        })
                    flog_data['brain_landmarks_json'] = json.dumps(_lm_payload, separators=(',', ':'))
                    # Quantize visit grid to uint8 (clamp >=255 visits to 255).
                    # Most cells visited <50 times so quantization loss is minor.
                    _vg = spatial_map.visit_grid
                    _vg_u8 = np.clip(_vg, 0, 255).astype(np.uint8)
                    flog_data['brain_visit_grid_b64'] = base64.b64encode(_vg_u8.tobytes()).decode('ascii')
                    flog_data['brain_grid_shape'] = list(_vg_u8.shape)
                except Exception as _bm_e:
                    # Never crash the FLOG write because of brain-map serialization.
                    if not hasattr(main, '_brain_map_warn_shown'):
                        print(f'  \u26a0 Brain-map serialize failed at step {step}: {_bm_e}')
                        main._brain_map_warn_shown = True
                # Gait quality metrics (v0.7.0 Pillar 3)
                gq = gait_analyzer.stats()
                for gk, gv in gq.items():
                    flog_data[gk] = gv
                # Body awareness (v0.7.0 Pillar 1)
                ba = body_awareness.stats()
                for bk, bv in ba.items():
                    flog_data[bk] = bv
                # Spatial map (v0.7.0 Pillar 2)
                sp = spatial_map.stats()
                for sk, sv in sp.items():
                    flog_data[sk] = sv
                # Directed Learning (v0.7.0 Pillar 5)
                dl = directed_learning.stats()
                for dk, dv in dl.items():
                    flog_data[dk] = dv
                # Motor Hidden spikes (v0.7.0 motorcortex activity)
                _mh_pop = creature.snn.populations.get('motor_hidden', [])
                if len(_mh_pop) > 0 and hasattr(creature, '_accumulated_spikes'):
                    _mh_spikes = creature._accumulated_spikes[_mh_pop].sum().item()
                    flog_data['mh_spike_count'] = _mh_spikes
                    flog_data['mh_spike_rate'] = _mh_spikes / max(len(_mh_pop), 1)
                    flog_data['mh_n_neurons'] = len(_mh_pop)
                else:
                    flog_data['mh_spike_count'] = 0
                    flog_data['mh_spike_rate'] = 0.0
                    flog_data['mh_n_neurons'] = 0
                # Log the real per-neuron spike raster so the Brain3D shows genuine
                # activity, never a fabricated one. Ordered by population to match the
                # brain_3d layout (input → granule → golgi → purkinje → dcn →
                # motor_hidden → output). If unavailable the key is omitted → Brain3D
                # shows no activity (empty), never random.
                try:
                    if hasattr(creature, '_accumulated_spikes'):
                        _acc = creature._accumulated_spikes
                        if hasattr(_acc, 'detach'):
                            _acc = _acc.detach().cpu().numpy()
                        _acc = np.asarray(_acc).reshape(-1)
                        _pops = creature.snn.populations
                        _order = ['input', 'granule_cells', 'golgi_cells',
                                  'purkinje_cells', 'dcn', 'motor_hidden', 'output']
                        _parts = []
                        for _pn in _order:
                            _pop = _pops.get(_pn, [])
                            _idx = np.asarray(list(_pop), dtype=int) if len(_pop) else None
                            if _idx is not None and _idx.size:
                                _parts.append((_acc[_idx] > 0).astype(int))
                        if _parts:
                            # Key 'spike_raster' (NOT 'spikes') on purpose: 'spikes'
                            # collides with record_training's spikes= param, which
                            # down-samples to 200 and breaks the population layout.
                            flog_data['spike_raster'] = np.concatenate(_parts).tolist()
                            # Incoming SNN synapses per raster population, so a viewer can
                            # mark rows of neurons that receive no input at all.
                            _wi = getattr(creature.snn, '_weight_indices', None)
                            if _wi is not None:
                                _key = int(_wi.shape[1])
                                if getattr(creature, '_pop_syn_key', None) != _key:
                                    import torch as _t
                                    _post = _wi[1].long()
                                    creature._pop_syn_cache = {
                                        _pn: int(_t.isin(_post, _t.as_tensor(list(_pops.get(_pn, [])),
                                             dtype=_t.long, device=_post.device)).sum())
                                        for _pn in _order if len(_pops.get(_pn, []))}
                                    creature._pop_syn_key = _key
                                flog_data['pop_synapses_in'] = creature._pop_syn_cache
                except Exception as _e:
                    # visible, not swallowed (rule "real or not at all", #394)
                    main._flog_raster_errors = getattr(main, '_flog_raster_errors', 0) + 1
                    if main._flog_raster_errors == 1:
                        import traceback as _tb
                        print(f'  FLOG spike_raster/pop_synapses_in failed: {type(_e).__name__}: {_e} (counted from now on)')
                        _tb.print_exc()
                    flog_data['flog_raster_errors'] = main._flog_raster_errors
                # Mogli Oscillator stats (per-leg phase, firing rates, coupling)
                if hasattr(spinal_cpg, 'oscillators'):
                    mogli_stats = spinal_cpg.get_stats()
                    for mk, mv in mogli_stats.items():
                        flog_data[f'mogli_{mk}'] = float(mv)
                flog_data['snn_weights_frozen'] = int(creature.snn._weights_frozen)
                if cb:
                    flog_data['cb_weights_frozen'] = int(cb._weights_frozen)
                # 1 only if nothing learns any more. Up to v0.8.4.3 this was the SNN alone.
                flog_data['weights_frozen'] = int(creature.snn._weights_frozen and (not cb or cb._weights_frozen))
                flog_data['snn_weights_crc'] = creature.snn.weights_checksum()
                flog_data['cb_weights_crc'] = cb.weights_checksum() if cb else 0
                if getattr(main, '_flog_creature_errors', 0):
                    flog_data['flog_creature_errors'] = main._flog_creature_errors
                recorder.record_training_stats(flog_data)
                if _dash_push is not None:
                    try:
                        _dash_push(flog_data)
                    except Exception:
                        pass  # never let the live push affect the run
            except Exception as e:
                # Show traceback ONCE so we can diagnose persistent failures;
                # subsequent failures show only the message to avoid log spam.
                if not hasattr(main, '_flog_stats_tb_shown'):
                    import traceback
                    print(f'  ⚠ FLOG stats write failed at step {step}: {e}')
                    print('  Full traceback (shown once):')
                    traceback.print_exc()
                    main._flog_stats_tb_shown = True
                else:
                    print(f'  ⚠ FLOG stats write failed at step {step}: {e}')

        if step > 0 and step % log_every == 0:
            avg_ms = np.mean(list(step_times)[-log_every:]) * 1000
            eta_min = (total_steps - step) * (avg_ms / 1000) / 60
            line1 = (f'  {step:>7,}/{total_steps:,}  dist:{max_dist:>5.2f}m  x:{cur_x:.2f}'
                     f'  vel:{vel_mps:.3f}m/s'
                     f'  up:{upright:.2f}  F:{"Y" if is_fallen else "N"}  falls:{fall_count}  rec:{recovery_count}')
            if cb:
                s = cb.get_stats()
                line1 += f'  w:{s["pf_pkc_mean_weight"]:.4f}  mix:{cb.get_snn_mix():.0%}'
            pci_marker = 'Y' if last_pci > 0.31 else '.'
            line1 += f'  PCI:{last_pci:.3f}{pci_marker}  {avg_ms:.1f}ms  ETA:{eta_min:.1f}m'
            print(line1)

            emo = brain_result.get('emotion', {})
            drv_r = brain_result.get('drives', {})
            line2 = (f'           emo:{emo.get("dominant_emotion", "?")[:4]}  V:{emo.get("valence", 0):.2f}'
                     f'  drv:{drv_r.get("dominant", "?")[:4]}  cur:{brain_result.get("curiosity_reward", 0):.3f}'
                     f'  emp:{brain_result.get("empowerment", 0):.3f}  CL:{brain_result.get("consciousness_level", 0)}')
            print(line2)

            cb_stats = cb.stats if cb else {}
            gs = gate.get_stats()
            rs = reflexes.get_stats()
            # Issue #57: show behavior + freq/amp scale in log
            beh_tag = current_behavior[:6] if current_behavior else '?'
            posture = rs.get('posture_state', '?')[:5]
            ss = spinal_segments.get_stats()
            line3 = (f'           beh:{beh_tag:<6s}  fq:{current_freq_scale:.2f}  am:{current_amp_scale:.2f}'
                     f'  rfx:{rs["active_reflexes"][:10]:<10s}  pos:{posture:<5s}  cpg:{cpg_weight:.0%}'
                     f'  act:{gs["actor_competence"]:.3f}  DA:{da_signal:.2f}'
                     f'  uEMA:{gs.get("upright_ema", 0):.2f}  fR:{gs.get("fall_rate", 0):.1f}  vE:{gs.get("vel_ema", 0):.4f}  stb:{"Y" if gs.get("is_stable", False) else "N"}'
                     f'  CF:{cb_stats.get("cf_magnitude", 0.0):.3f}'
                     f'  corr:{cb_stats.get("correction_magnitude", 0.0):.4f}'
                     f'  reb:{cb_stats.get("dcn_rebound_strength", 0.0):.3f}'
                     f'  terr:{terrain_cfg.difficulty:.2f}'
                     f'  TR:{terrain_reflex.stats["terrain_reflex_mag"]:.3f}'
                     f'  ft:{int(foot_sensor.contacts.sum())}')
            if _scene_has_wall:
                line3 += f'  od:{_obs_dist:.2f}'
                _rfx_state = ('REV' if _reflex_reverse else
                              'STOP' if _reflex_cpg_inhibition < 0.01 else
                              f'SLO{_reflex_cpg_inhibition:.0%}' if _reflex_cpg_inhibition < 1.0 else '')
                line3 += f'  inh:{_combined_inhibition:.2f} {_rfx_state}'
                if _reflex_turn_steering > 0.01:
                    line3 += f' T:{_reflex_turn_steering:.2f}'
            # Issue #122: Vestibulospinal reflex
            if hasattr(spinal_cpg, '_drift_estimate'):
                line3 += f'  yr:{_yaw_rate:+.3f}  dr:{spinal_cpg._drift_estimate:+.3f}  vc:{spinal_cpg._vestibular_correction:+.2f}'
            elif hasattr(spinal_cpg, '_yaw_rate_ema'):
                line3 += f'  yr:{spinal_cpg._yaw_rate_ema:+.3f}  vc:{spinal_cpg._vestibular_correction:+.2f}'
            # Gait quality (v0.7.0)
            gq = gait_analyzer.stats()
            line3 += f'  GQ:{gq.get("gait_quality", 0):.2f}  per:{gq.get("gait_periodicity", 0):.2f}  jit:{gq.get("gait_jitter", 0):.3f}  hR:{gq.get("gait_height_ratio", 0):.2f}'
            # Body awareness
            _dead = body_awareness.get_dead_limbs()
            if _dead:
                line3 += f'  DEAD:{",".join(_dead)}'
            # Issue #75: sensory info
            if sensory_env or visual_env:
                sm = sensor_data.get('smell_strength', 0.0)
                sf = visual_env.lights_found if visual_env else sensory_env.scents_found
                line3 += f'  sm:{sm:.2f}  sf:{sf}  RT:{_RT_STATE[0]}({_RT_TIMER})'
                bh = getattr(creature, '_ball_heading', 0.0)
                bs = getattr(creature, '_ball_salience', 0.0)
                so = getattr(creature, '_steering_offset', 0.0)
                bd = prev_ball_dist if prev_ball_dist is not None else -1.0
                vr = vor.stats.get('vor_raw', 0.0) if 'vor' in dir() else 0.0
                vs = so  # v0.5.0: show actual steering offset (PD or VOR)
                _cb_sc = cb.inferior_olive._steering_gain_correction if cb else 0.0
                _tpe = getattr(creature.brain, '_task_prediction_error', 0.0) if hasattr(creature, 'brain') else 0.0
                line3 += f'  bh:{bh:+.2f}  bd:{bd:.1f}  VOR:{vs:+.2f}  CB:{_cb_sc:+.2f}  TPE:{_tpe:+.2f}'
            print(line3)

    total_time = time.perf_counter() - t_start
    avg_ms = total_time / max(1, total_steps - start_step) * 1000
    print(f'\n{"="*65}')
    print(f'  Level 15 Training Complete')
    print(f'{"="*65}')
    print(f'  Scene: "{args.scene}"')
    print(f'  Knowledge: {knowledge["source"]} ({len(knowledge["behaviors"])} behaviors)')
    print(f'  Terrain: {terrain_cfg.terrain_type} (diff={terrain_cfg.difficulty:.2f})')
    print(f'  Steps: {total_steps:,}  Time: {total_time/60:.1f}m')
    print(f'  Speed: {avg_ms:.2f}ms/step ({1000/avg_ms:.0f} sps)')
    print(f'  Max distance: {max_dist:.3f}m')
    print(f'  Falls: {fall_count:,}  Recoveries: {recovery_count}  Resets: {reset_count}')
    # Test hooks that CHANGE THE MECHANISM belong in the summary, not only in the
    # startup log a screen and a half above: a run's headline numbers are
    # meaningless without knowing whether the joints were the model's or a
    # widened diagnostic set. Printed only when active, so normal runs are
    # unchanged.
    if float(getattr(args, 'joint_range', 0.0)) > 0.0:
        print(f'  *** JOINT RANGE PATCHED: +/-{float(args.joint_range):.2f} rad '
              f'(model default ~+/-1.57) -- NOT comparable to normal runs ***')
    if float(getattr(args, 'foot_torsion', 0.0)) > 0.0:
        print(f'  *** FOOT TORSION PATCHED: condim 4, friction '
              f'{float(args.foot_torsion):.3f} -- NOT comparable to normal runs ***')
    if getattr(args, 'imu_obstacle', False):
        _src = str(getattr(args, 'ob_source', 'imu'))
        _trig = (f'rangefinder <= {float(getattr(args, "ob_range_on", 0.20)):.2f} m'
                 if _src == 'rangefinder'
                 else f'IMU block variance >= {float(args.imu_ob_block_on):.2f}')
        print(f'  Run-and-Tumble: {_ob_tumbles} tumbles, {_ob_backups} backups'
              f'  (trigger: {_trig})')
        if _ob_tumbles == 0:
            print('    NOTE: never triggered. Either the robot did not get close enough, '
                  'or the threshold is wrong -- not evidence that avoidance works.')
    if getattr(args, 'head_sensor', None) is not None:
        _p = args.head_sensor_pos
        print(f'  *** HEAD SENSOR MOUNTED: rangefinder "ultrasonic", '
              f'{float(args.head_sensor) * 1000:.1f} g at head-local '
              f'({_p[0] * 1000:.1f}, {_p[1] * 1000:.1f}, {_p[2] * 1000:.1f}) mm -- '
              f'NOT comparable to normal runs ***')
        print(f'      Single ray, not a cone: the real RUS-04 sees within ~15 deg and '
              f'catches thin obstacles this misses, and it loses the echo on surfaces '
              f'angled past ~30 deg where a ray still hits.')
    if getattr(args, 'lock_neck', None) is not None:
        print(f'  *** NECK LOCKED at {float(args.lock_neck):+.3f} rad '
              f'(model ships a free joint +/-0.5 rad, stand keyframe -0.480) -- '
              f'NOT comparable to normal runs ***')
        print(f'      Matches the real robot: head servo unplugged, head fixed. '
              f'Head reach 96.0 mm at 0.0 rad vs 102.0 mm at the shipped -0.48.')
    if _scene_has_wall:
        print(f'  Wall hits: {wall_episode_count}  (episodic resets)')
    print(f'  Best upright streak: {best_upright_streak}')
    gs = gate.get_stats()
    print(f'  Actor competence: {gs["actor_competence"]:.3f}   (time upright, no evidence of learning)')
    print(f'  Final CPG weight: {gs["cpg_weight"]:.0%}')
    pci_status = 'ABOVE' if last_pci > 0.31 else 'BELOW'
    print(f'  Final PCI: {last_pci:.4f} ({pci_status})')
    if cb:
        s = cb.get_stats()
        print(f'  Final PF->PkC weight: {s["pf_pkc_mean_weight"]:.4f}')
        print(f'  Final correction: {s["correction_magnitude"]:.4f}')
    if drive_bridge:
        ds = drive_bridge.get_state()
        print(f'  Final behavior: {ds["behavior"]} (freq={ds["freq_scale"]:.2f} amp={ds["amp_scale"]:.2f})')
        # known_issue #282 / Log #267: both of these silently decide whether any steering
        # term had an effect at all, so they belong in the summary a run is judged from.
        _rev_note = '' if not args.imu_obstacle else f'  ob-reverse: {args.imu_ob_reverse}  ob-side: {args.imu_ob_side}'
        print(f'  Steering mode: {args.steering_mode}{_rev_note}')
        print(f'  Behavior history: {" → ".join(ds["behavior_history"][-8:])}')
    # --- Setup facts repeated at the END of the run ---------------------------
    # These are decided at startup and scroll away long before the run finishes.
    # Every one of them has already cost a wrong conclusion: a missing wall_geom
    # silently drops the contact ground truth, a mismatched timestep made correct
    # odometry look like 60 % slip, and an honesty flag left off makes an
    # 'honest' run privileged without saying so.
    print(f'  Honest inputs: velocity={"ON" if getattr(args, "honest_velocity", False) else "off"}'
          f'  map={"ON" if getattr(args, "honest_map", False) else "off"}'
          f'  obstacle={"ON" if getattr(args, "honest_obstacle", False) else "off"}'
          f'  odometry={"ON" if getattr(args, "honest_odometry", False) else "off"}')
    _enc_req = getattr(args, 'input_encoding', 'gauss')
    _enc_used = getattr(creature, '_input_encoding', 'gauss')
    _hw_io_on = getattr(creature, '_snn_io', 'sim') == 'hardware'
    print(f'  Input encoding: {_enc_used}'
          + ('  (overridden by --snn-io hardware)' if _hw_io_on else
             ('' if _enc_req == _enc_used else f'  (requested {_enc_req}, NOT applied)')
             + ('' if getattr(creature, '_hardware_sensors', False)
                else '  (standard sensor path: setting has no effect)')))
    if cb is not None:
        print(f'  Cerebellum CF mapping: {getattr(cb.config, "leg_map", "legacy")}'
              + (f'  sign {getattr(cb.config, "cf_sign", 1.0):+g}'
                 if getattr(cb.config, 'leg_map', 'legacy') != 'legacy' else '')
              + f'  output {getattr(cb.config, "output_mode", "legacy")}'
              + (f'  gain {getattr(cb.config, "output_gain", 1.0):g}'
                 if float(getattr(cb.config, 'output_gain', 1.0)) != 1.0 else '')
              + (f'  highpass {getattr(cb.config, "output_highpass_steps", 0.0):g}'
                 if float(getattr(cb.config, 'output_highpass_steps', 0.0)) > 0.0 else '')
              + ('  attitude-only' if getattr(cb.config, 'attitude_only', False) else '')
              + (f'  course-zone gain {getattr(cb.config, "course_gain", 1.0):g}'
                 if getattr(cb.config, 'course_zone', False) else ''))
    else:
        print('  Cerebellum CF mapping: (no cerebellum)')
    _io_used = getattr(creature, '_snn_io', 'sim')
    _io_enc = getattr(creature, '_snn_io_encoding', 'raw')
    print(f'  SNN IO: {_io_used}'
          + (f'  (encoding {_io_enc}'
             + (f' gain {getattr(creature, "_snn_io_gain", 1.0):g}' if _io_enc != 'raw' else ' = bridge')
             + f', bridge decoding, ramp {getattr(creature, "_snn_io_ramp_s", 40.0):g} s,'
             f' substeps {getattr(creature, "SNN_SUBSTEPS", "?")})' if _io_used != 'sim' else ''))
    _sym_rep = getattr(creature, '_symmetric_output_report', None)
    if _sym_rep:
        print('  Symmetric output init: ' + ', '.join(
            f'{k} |R-L| {b:.2f} -> {a:.2f}' for k, (b, a) in _sym_rep.items()))
    else:
        print('  Symmetric output init: off')
    _sc_on = bool(getattr(getattr(creature, 'snn', None), '_synaptic_scaling', False))
    if _sc_on:
        _sc_t = getattr(creature.snn, '_scaling_targets', None) or {}
        print(f'  Synaptic scaling: ON  calls={getattr(creature.snn, "_scaling_calls", 0)}'
              + ''.join(f'  target_{k}={v:.3f}' for k, v in _sc_t.items()))
    else:
        print('  Synaptic scaling: off')
    if creature.snn._weights_frozen:
        creature.snn.verify_frozen_weights()
    if cb and cb._weights_frozen:
        cb.verify_frozen_weights()
    if _obstacles:
        print(f'  Obstacle course: {_obstacles.trial} of {_obstacles.total} approaches done'
              + (f', avoidance zone {_avoid_crc} -> {_avoid_zone.checksum()}, held in the test: '
                 f'{_avoid_zone.frozen and _avoid_held == _avoid_zone.checksum()}' if _avoid_zone else ''))
    if _autonomy:
        _au = _autonomy.state()
        print(f'  Autonomy: {_au["sleeps"]} sleeps ({_au["woken"]} cut short), {_autonomy._actions_taken} goals, '
              f'{_au["reflections"]} looks at itself, needs {_au["needs"]}')
    if _centres:
        print(f'  Action centres: {_centres.pains} painful meetings, fear of a close echo {_centres.fear:.2f}, '
              f'{len(_centres.novelty)} things known')
        if _centres.memory:
            if args.centres_memory:
                _centres.memory.save(args.centres_memory, _centres)
            print('  Place memory: ' + _centres.memory.summary())
    _crc_line = f'SNN {_snn_crc_start:08x} -> {creature.snn.weights_checksum():08x}'
    if cb:
        _crc_line += f'  cerebellum {_cb_crc_start:08x} -> {cb.weights_checksum():08x}'
    _w_state = ('FROZEN, verified' if args.freeze_weights == 'all' else
                f'{args.freeze_weights} FROZEN, verified, the rest learning' if args.freeze_weights else
                f'FROZEN from step {args.freeze_weights_at}, verified' if args.freeze_weights_at else 'learning')
    print(f'  Weights: {_w_state}  checksum {_crc_line}')
    _mp_used = getattr(creature, '_snn_motor_path', 'off')
    if _hw_io_on:
        print('  SNN motor path: add  weight=1  (forced by --snn-io hardware, as on the bridge)')
    else:
        print(f'  SNN motor path: {_mp_used}'
              + (f'  weight={getattr(creature, "_snn_motor_weight", 1.0):g}' if _mp_used != 'off' else
                 '  (R-STDP output layer does not reach the joints, #318)'))
    if _hw_io_on:
        print('  SNN decoder: push-pull per step  (bridge, via --snn-io hardware)')
    else:
        _dec_used = getattr(creature, '_snn_decoder', 'step')
        print(f'  SNN decoder: {_dec_used}'
              + (f'  tau={getattr(creature, "_snn_decoder_tau", 30.0):g}'
                 f'  r_ref={getattr(creature, "_snn_decoder_rref", 0.05):g}' if _dec_used != 'step' else '')
              + ('' if getattr(args, 'snn_decoder', 'step') == _dec_used
                 else f'  (requested {args.snn_decoder}, NOT applied)'))
    print(f'  Ground truth in FLOG: wall_geom '
          + (f'id={_wall_geom_id} (wall_touch logged)' if _wall_geom_id >= 0
             else 'NOT FOUND -> wall_touch is ABSENT, contact calibration impossible'))
    print(f'  timestep={args.timestep}  snn_substeps={args.snn_substeps}'
          f'  stride={args.stride_mm:.1f}+{args.stride_mm_per_weight:.1f}xweight mm')
    print(f'  Blocked detector: radius={args.honest_block_radius} m in'
          f' {args.honest_block_seconds} s, angle={args.honest_block_angle} rad'
          f'  -> stuck in {int(getattr(creature, "_blk_fired", 0))} of '
          f'{int(getattr(creature, "_blk_windows", 0))} steps (logged only, not wired)')
    print(f'{"="*65}')

    # Close FLOG recorder (flush all buffered data to disk)
    if recorder:
        recorder.close()
        flog_size = os.path.getsize(flog_path) / 1024 if os.path.exists(flog_path) else 0
        print(f'  FLOG closed: {flog_path} ({recorder.frame_count} frames, {flog_size:.0f} KB)')

    # Save checkpoints into the run directory (creatures/{name}/{run_id}/)
    ckpt_dir = creature_dir if creature_dir else f'creatures/{args.creature_name.lower()}'
    os.makedirs(ckpt_dir, exist_ok=True)

    # Run configuration for later identification (17.10.2026): full command
    # line, every parameter, and interventions as applied to the model.
    try:
        import json as _json_rc
        _rc = {
            'argv': sys.argv,
            'args': {k: v for k, v in vars(args).items() if not k.startswith('_')},
            'interventions': getattr(args, '_interventions', []),
            'flog': flog_path if recorder else None,
            'steps_done': int(step) + 1 if 'step' in dir() else None,
        }
        with open(os.path.join(ckpt_dir, 'run_config.json'), 'w', encoding='utf-8') as _f_rc:
            _json_rc.dump(_rc, _f_rc, indent=2, default=str)
        print(f'  Run config: {os.path.join(ckpt_dir, "run_config.json")}')
    except Exception as _e_rc:
        print(f'  Run config not written: {_e_rc}')
    snn_file = os.path.join(ckpt_dir, 'snn_state.pt')
    creature.snn.save(snn_file)
    print(f'  SNN saved: {snn_file}')

    ckpt_path = os.path.join(ckpt_dir, 'checkpoint.pt')
    ckpt_data = {
        'snn_file': os.path.basename(snn_file), 'step': total_steps, 'max_dist': max_dist,
        'falls': fall_count, 'recoveries': recovery_count,
        'best_upright_streak': best_upright_streak, 'pci': last_pci,
        'actor_competence': gate.actor_competence, 'cpg_weight': gate.cpg_weight,
        'vel_ema': gate.vel_ema,
        'cpg_phases': spinal_cpg._phases.tolist() if hasattr(spinal_cpg, '_phases') else [],
        'cpg_step': spinal_cpg._step,
        'cpg_type': 'opencat' if _use_opencat_gait else ('mogli' if getattr(args, 'neural_cpg', False) else 'spinal'),
        'version': f'v{_PACKAGE_VERSION}', 'scene': args.scene, 'seed': args.seed,
        'terrain_type': terrain_cfg.terrain_type, 'terrain_difficulty': terrain_cfg.difficulty,
        'flog_path': flog_path,
        'flog_frames': recorder.frame_count if recorder else 0,
    }
    if cb:
        ckpt_data['cerebellum_state'] = cb.state_dict()
    # v4.2: Spatial Map persistence
    ckpt_data['spatial_map'] = spatial_map.state_dict()
    torch.save(ckpt_data, ckpt_path)
    print(f'  Checkpoint: {ckpt_path}')
    print(f'  Resume: python scripts/train_v032.py --resume {ckpt_path} --steps 100000')

    # === BRAIN PERSISTENCE: Save COMPLETE cognitive state ===
    # This includes everything the creature has learned:
    #   SNN weights, World Model, Episodic Memory, Concept Graph,
    #   Emotional Markers, Body Schema, Skills, Dream Replay Buffer.
    # Without this, the creature starts fresh every run — no transfer
    # between tasks, no long-term memory, no accumulated knowledge.
    # With this, a dog that learned "ball right → steer right" keeps
    # that knowledge when it later learns to climb stairs.
    if hasattr(creature, 'brain') and creature.brain:
        from src.brain.brain_persistence import save_brain
        import shutil
        # Brain lives in a persistent directory per creature (git-tracked)
        # NOT in the run directory (ephemeral, not in git)
        creature_base = os.path.join('creatures', args.creature_name.lower())
        brain_dir = os.path.join(creature_base, 'brain')
        os.makedirs(brain_dir, exist_ok=True)
        brain_file = os.path.join(brain_dir, 'brain.pt')
        brain_meta = {
            'creature': args.creature_name,
            'scene': args.scene,
            'steps': total_steps,
            'falls': fall_count,
            'max_distance': max_dist,
            'seed': args.seed,
            'ball_episodes': getattr(main, '_ball_ep', 0),
            'run_id': os.path.basename(ckpt_dir),
        }
        # Issue #159: persist the cerebellum INTO brain.pt (the transfer
        # artifact), not only into checkpoint.pt (which is --resume-only).
        # cb is None if --no-cerebellum; save_brain handles None safely.
        save_brain(creature.brain, creature.snn, brain_file, metadata=brain_meta,
                   cerebellum=cb)
        print(f'  Brain saved: {brain_file}'
              f'{" (incl. cerebellum)" if cb else " (no cerebellum)"}')
        # History snapshot (timestamped copy for comparison)
        history_dir = os.path.join(brain_dir, 'history')
        os.makedirs(history_dir, exist_ok=True)
        import datetime
        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M')
        scene_tag = args.scene.replace(' ', '_')[:20] if args.scene else 'unknown'
        history_file = os.path.join(history_dir, f'brain_{ts}_{total_steps//1000}k_{scene_tag}.pt')
        shutil.copy2(brain_file, history_file)
        print(f'  Brain history: {history_file}')
        # Append to brain_log.jsonl (provenance tracking for Brain Editor)
        brain_log_path = os.path.join(brain_dir, 'brain_log.jsonl')
        log_entry = {
            'timestamp': datetime.datetime.now().isoformat(),
            'run_id': os.path.basename(ckpt_dir),
            'scene': args.scene,
            'steps': total_steps,
            'falls': fall_count,
            'max_distance': max_dist,
            'seed': args.seed,
            'ball_episodes': getattr(main, '_ball_ep', 0),
            'n_episodes': len(creature.brain.memory.episodes) if hasattr(creature.brain, 'memory') else 0,
            'n_concepts': creature.brain.synaptogenesis.graph.size() if hasattr(creature.brain, 'synaptogenesis') else 0,
            'snapshot': os.path.basename(history_file),
        }
        with open(brain_log_path, 'a') as blf:
            blf.write(json.dumps(log_entry) + '\n')


if __name__ == '__main__':
    main()
