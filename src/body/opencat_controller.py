"""
OpenCat MuJoCo Controller for Petoi Bittle
============================================
High-level controller that translates OpenCat poses and gaits into MuJoCo
actuator commands. Provides the same interface as the real OpenCat firmware:
pose("sit"), gait("walk"), etc.

Usage:
    from src.body.opencat_controller import OpenCatController

    ctrl = OpenCatController()
    ctrl.set_gait('walk')

    # In simulation loop:
    mujoco_ctrl = ctrl.step(dt=0.005)  # returns 8-element np.array
    data.ctrl[:] = mujoco_ctrl

This module is simulator-agnostic: it returns numpy arrays, no MuJoCo imports.
Can be used with any physics engine that accepts joint angle targets in radians.

Architecture:
    opencat_data.py  — raw pose/gait tables from InstinctBittleESP.h
    opencat_controller.py  — this file: conversion, interpolation, state machine

Conversion chain:
    OpenCat degrees → MJCF radians
    Formula: mjcf_rad = (oc_deg - rest_deg) * axis_sign * pi / 180
    rest_deg: upper leg = 75, lower leg = -80 (see REST_LOWER below)
    axis_sign: per-actuator, from MJCF joint axis definitions

Reference: OpenCatEsp32/src/OpenCat.h, InstinctBittleESP.h, skill.h, motion.h
Source: https://github.com/PetoiCamp/OpenCatEsp32
License of the tables and the playback timing: MIT License, Copyright (c) 2021 Rongzhong Li
(creatures/bittle/LICENSE_OPENCAT.txt)
"""

__version__ = "2.4"      # module version (MAJOR.MINOR; MAJOR = contract change)
#   2.4 (27.12.2026): stride length per leg, set by directed learning (Logbook #451); None = unchanged
#   2.3 (24.12.2026): 'stride' uses the turning tables for gaits that do not walk
#   forward: backwards (bk) and on the spot (vt) (Logbook #428).
#   2.2 (23.12.2026): steering_mode 'stride' -- unequal stride length left and right
#   (Logbook #421). The other modes are unchanged.
#   2.1 (10.10.2026): knee rest angle -55 -> -80, stand knee 85 -> 110 deg.
#   Matches the measured stand height of a real Bittle X in kbalance.
__logbook__ = 65         # mh-logbuch module entry
__status__  = "active"    # active | veraltet | neu

import math
from enum import Enum, auto
from typing import Optional

import numpy as np

from src.body.opencat_data import GAITS, POSES, BEHAVIOURS


# ============================================================
# Hardware Constants (from OpenCat.h, Bittle LL_LEG config)
# ============================================================

# OpenCat DOF layout (16 total):
#   0-3:  head pan, head tilt, extra, extra
#   4-7:  shoulders (LF, RF, RR, LR)
#   8-11: upper legs (LF, RF, RR, LR)  ← "shoulders" in gait context
#  12-15: lower legs (LF, RF, RR, LR)  ← "knees" in gait context
#
# Gait frames contain only indices 8-15 (8 walking DOF).

# Rest angles from OpenCat currentAng[] (LL_LEG boot position)
REST_UPPER = 75    # degrees, indices 8-11
# REST_LOWER was -55 (OpenCat currentAng[] boot value) until 10.10.2026. With -55
# the simulated stand pose sat 11 mm too low: shoulder 79 mm and knee 39 mm above
# the floor, against 90 mm and 50 mm measured on a real Bittle X in kbalance. The
# whole difference was below the knee, and a constant +25 deg on every knee
# command reproduced both heights exactly (bittle-mujoco docs/CONTACT_DIAGNOSTIC.md).
# -80 applies that offset in the conversion itself. The round trip MJCF -> OpenCat
# (mjcf_ctrl_to_oc_i_cmd, used by the hardware bridge) uses the same constant, so
# the angles sent to the real robot are unchanged.
REST_LOWER = -80   # degrees, indices 12-15

# OpenCat servo rotation directions (indices 8-15)
# Used at servo PWM level, NOT needed for gait conversion
# (already encoded in MJCF joint axes)
ROTATION_DIR = [1, -1, -1, 1, -1, 1, 1, -1]

# OpenCat angle limits (indices 8-15), degrees
ANGLE_LIMITS = [
    (-200, 80), (-200, 80), (-80, 200), (-80, 200),  # upper legs
    (-80, 200), (-80, 200), (-80, 200), (-80, 200),   # lower legs
]

# MJCF actuator order (8 position actuators):
#   0: RF_shoulder  1: RF_knee  2: LF_shoulder  3: LF_knee
#   4: RR_shoulder  5: RR_knee  6: LR_shoulder  7: LR_knee

# Mapping from OpenCat gait column → MJCF actuator
# (col_index, actuator_index, axis_sign, rest_angle_deg)
GAIT_COL_MAP = [
    (0, 2, +1, REST_UPPER),  # col 0: LF upper → act 2 LF_shoulder
    (1, 0, +1, REST_UPPER),  # col 1: RF upper → act 0 RF_shoulder
    (2, 4, -1, REST_UPPER),  # col 2: RR upper → act 4 RR_shoulder
    (3, 6, -1, REST_UPPER),  # col 3: LR upper → act 6 LR_shoulder
    (4, 3, +1, REST_LOWER),  # col 4: LF lower → act 3 LF_knee
    (5, 1, +1, REST_LOWER),  # col 5: RF lower → act 1 RF_knee
    (6, 5, +1, REST_LOWER),  # col 6: RR lower → act 5 RR_knee
    (7, 7, +1, REST_LOWER),  # col 7: LR lower → act 7 LR_knee
]

# Mapping from OpenCat pose column (indices 8-15) → MJCF actuator
# Same as GAIT_COL_MAP (poses store all 16 DOF, we extract 8-15)
POSE_DOF_OFFSET = 8  # pose[8:16] = walking DOF

# MJCF stand position (all actuators at rest)
# = convert_pose('balance'): shoulder 30-75 = -45 deg, knee 30-(-80) = 110 deg.
STAND_CTRL = np.array([
    -0.7854, +1.9199,  # RF: shoulder, knee
    -0.7854, +1.9199,  # LF: shoulder, knee
    +0.7854, +1.9199,  # RR: shoulder, knee
    +0.7854, +1.9199,  # LR: shoulder, knee
])

# OpenCat frame rate: 50 Hz (20 ms per frame)
FRAME_DT = 0.020

# Behaviour playback timing, taken verbatim from the firmware.
#
# skill.h perform() plays a behaviour frame with
#     transform(frame, angleDataRatio, dutyAngles[DOF + c*frameSize] / 8.0)
# so the stored speed byte is DIVIDED BY 8 to get transform()'s speedRatio.
# motion.h transform() then interpolates in
#     steps = round(maxDiff / speedRatio)
# and spends delay((DOF - offset) / 2) on each step; behaviours run with
# offset = firstMotionJoint = 0, so that is delay(8) = 8 ms.
# After the frame, perform() waits
#     delay(abs(dutyAngles[DOF + 1 + c*frameSize] * 50))
# i.e. the stored delay byte times 50 ms.
#
# Worked example, 'rc' frame 1: speed byte 32 -> speedRatio 4, travel ~206 deg
# -> ~51 steps -> ~410 ms. Not a snap: the get-up is slow and deliberate.
_BEHAVIOUR_STEP_DT = 0.008      # delay((DOF-offset)/2) with DOF=16, offset=0
_BEHAVIOUR_SPEED_DIV = 8.0      # perform(): speed byte / 8.0
_BEHAVIOUR_DELAY_UNIT = 0.050   # perform(): delay byte * 50 ms

# Inverse mapping: MJCF actuator index → (oc_index, axis_sign, rest_deg)
# Derived from GAIT_COL_MAP so sign/rest stay in sync automatically.
# OC walking DOF live at indices 8-15 (8 = LF_upper, ..., 15 = LR_lower).
_MJCF_TO_OC: list = [None] * 8
for _col, _act, _sign, _rest in GAIT_COL_MAP:
    _MJCF_TO_OC[_act] = (8 + _col, _sign, _rest)
del _col, _act, _sign, _rest  # keep module namespace clean


def _mjcf_rad_to_oc_deg(mjcf_rad: float, rest_deg: float,
                         axis_sign: int) -> int:
    """Inverse of _oc_deg_to_mjcf_rad. Returns rounded integer degrees."""
    return round(mjcf_rad * 180.0 / (axis_sign * math.pi) + rest_deg)


def mjcf_ctrl_to_oc_i_cmd(ctrl) -> str:
    """Convert 8-element MJCF ctrl array to an OpenCat 'i' command string.

    The 'i' token sends indexed joint targets simultaneously:
        i <oc_idx> <deg> <oc_idx> <deg> ...

    Angles are clamped to ANGLE_LIMITS before serialising.

    Args:
        ctrl: array-like of 8 floats, MJCF actuator positions in radians.
              Order: RF_sh, RF_kn, LF_sh, LF_kn, RR_sh, RR_kn, LR_sh, LR_kn.

    Returns:
        Command string ready to pass to BittleWS.send_commands(), e.g.
        "i 8 30 9 30 10 30 11 30 12 30 13 30 14 30 15 30".
    """
    parts = ["i"]
    for act_idx, mjcf_rad in enumerate(ctrl):
        oc_idx, axis_sign, rest_deg = _MJCF_TO_OC[act_idx]
        deg = _mjcf_rad_to_oc_deg(float(mjcf_rad), rest_deg, axis_sign)
        lo, hi = ANGLE_LIMITS[oc_idx - 8]
        deg = max(lo, min(hi, deg))
        parts.append(str(oc_idx))
        parts.append(str(deg))
    return " ".join(parts)


def _mirror_angles16(a: list) -> list:
    """Swap left and right in a 16-value OpenCat frame.

    Layout (OpenCat DOF order, see opencat_data): 0-3 head/neck/reserved,
    4-7 shoulders, 8-11 thighs, 12-15 shanks. Within each group of four the
    order is right-front, left-front, right-rear, left-rear, so mirroring swaps
    the pairs (0,1) and (2,3) of every group -- and negates the head yaw, which
    points the other way once the body does.
    """
    m = list(a)
    for base in (4, 8, 12):
        m[base], m[base + 1] = a[base + 1], a[base]
        m[base + 2], m[base + 3] = a[base + 3], a[base + 2]
    m[0] = -a[0]          # head pan follows the mirrored body
    return m


# steering_mode 'stride': which side each actuator belongs to (+1 right, -1 left), and the
# largest command. At 0.8 the robot fell in the measurement (#421), up to 0.6 it did not.
STRIDE_SIDE = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
STRIDE_LIMIT = 0.6
NOT_FORWARD = ('bk', 'vt')             # gaits that back up or step on the spot


class Mode(Enum):
    """Controller operating mode."""
    IDLE = auto()      # holding current position
    POSE = auto()      # transitioning to a static pose
    GAIT = auto()      # cycling through gait frames
    BEHAVIOUR = auto() # playing a one-shot frame sequence (get-up, roll)


def _oc_deg_to_mjcf_rad(oc_degrees: float, rest_deg: float,
                         axis_sign: int) -> float:
    """Convert one OpenCat angle (degrees) to MJCF radians."""
    return (oc_degrees - rest_deg) * axis_sign * math.pi / 180.0


def _convert_gait_frame(frame: list) -> np.ndarray:
    """Convert one 8-element OpenCat gait frame to 8 MJCF ctrl values."""
    ctrl = np.zeros(8)
    for col_idx, act_idx, axis_sign, rest in GAIT_COL_MAP:
        ctrl[act_idx] = _oc_deg_to_mjcf_rad(frame[col_idx], rest, axis_sign)
    return ctrl


def _convert_pose(pose_16: list) -> np.ndarray:
    """Convert a 16-element OpenCat pose to 8 MJCF ctrl values.

    Extracts indices 8-15 (walking DOF) and converts using GAIT_COL_MAP.
    """
    walking_dof = pose_16[POSE_DOF_OFFSET:POSE_DOF_OFFSET + 8]
    return _convert_gait_frame(walking_dof)


def _precompute_gait(name: str) -> np.ndarray:
    """Precompute all frames of a gait as MJCF ctrl arrays (N x 8)."""
    raw = GAITS[name]
    return np.array([_convert_gait_frame(f) for f in raw])


class OpenCatController:
    """High-level OpenCat controller for MuJoCo simulation.

    Provides pose/gait commands with automatic frame interpolation
    and smooth transitions between states.

    Example:
        ctrl = OpenCatController()
        ctrl.set_gait('walk')

        for _ in range(10000):
            mujoco_ctrl = ctrl.step(dt=0.005)
            data.ctrl[:8] = mujoco_ctrl
            mujoco.mj_step(model, data)
    """

    def __init__(self, steering_mode: str = 'offset'):
        """OpenCat gait controller.

        Args:
            steering_mode: How a steering command turns the body.
                'offset'     -- legacy: static shoulder bias.  Measured at ~2 deg/s
                                at full lock, which is below the gait's own 2.84 deg/s
                                drift (knowledge #271).  Effectively inert, but it is
                                what every recorded run used, so it stays the default.
                'gait_blend' -- blend the stride toward OpenCat's own turning table
                                (trF -> trL, mirrored for right).  Measured at
                                7.41 deg/s.  Opt in explicitly.
                'stride'     -- longer strides on the outside of the curve: shoulder and
                                knee swing around their cycle mean, scaled by 1 + s on the
                                right and 1 - s on the left, |s| <= 0.6.  Measured (#421):
                                27 deg/s per unit, linear, both directions alike.  Forward
                                gaits only: walking backwards would turn the other way.
                                Not tried on the real Bittle.
        """
        if steering_mode not in ('offset', 'gait_blend', 'stride'):
            raise ValueError("steering_mode must be 'offset', 'gait_blend' or 'stride', "
                             f"got {steering_mode!r}")
        self._steering_mode = steering_mode
        self._leg_amplitude_scale = None        # --wire limbs: list FL, FR, RL, RR
        self._mode = Mode.IDLE
        self._current_ctrl = STAND_CTRL.copy()

        # Pose lock: while True, compute() does not pull the controller back
        # into GAIT. Set by set_pose(lock=True), cleared by set_gait() and
        # reset(). See the note in compute() for why this exists.
        self._pose_lock = False

        # Gait state
        self._gait_name: Optional[str] = None
        self._gait_frames: Optional[np.ndarray] = None
        self._phase = 0.0           # 0..1 through gait cycle
        self._freq_scale = 1.0      # speed multiplier
        self._amp_scale = 1.0       # amplitude multiplier
        self._steering = 0.0        # left/right bias

        # Task #92/#94: the PURE turning component of this frame's output, captured
        # BEFORE amplitude scaling.  In gait_blend the stride is a mix of the straight
        # gait and the turning table; (turn - straight) * mag is the part that carries
        # the yaw.  The training loop damps the whole CPG command (cpg_weight * pd_scale
        # ~= 0.16), which shrinks a 7.41 deg/s turn to ~1.  apply_motor_output can add
        # THIS delta back at (near) full weight so the turn survives while the forward
        # gait stays damped for stability.  0 in offset mode and at zero steering, so
        # nothing changes unless a consumer reads it.  Joint deltas only -> HW-portable.
        self._last_steer_delta = np.zeros_like(STAND_CTRL)

        # Pose state
        self._target_pose: Optional[np.ndarray] = None
        self._pose_blend = 0.0      # 0..1 transition progress
        self._pose_speed = 2.0      # blend per second

        # Behaviour state (one-shot asymmetric sequences: 'rc', 'rl', ...)
        self._behaviour_name: Optional[str] = None
        self._behaviour_frames: Optional[np.ndarray] = None
        self._behaviour_durations: Optional[list] = None
        self._behaviour_delays: Optional[list] = None
        self._behaviour_start: Optional[np.ndarray] = None
        self._behaviour_idx = 0
        self._behaviour_t = 0.0
        self._behaviour_done = True

        # Maturation (gradual amplitude ramp-up)
        self._maturation = 0.0
        self._maturation_rate = 1.0 / 500  # full amp after 500 steps
        self._step_count = 0

        # Precomputed gait cache
        self._gait_cache: dict[str, np.ndarray] = {}

        # Available gaits and poses (for introspection)
        self.available_gaits = sorted(GAITS.keys())
        self.available_poses = sorted(POSES.keys())

    # ---- Public API ----

    def set_gait(self, name: str, freq_scale: float = 1.0,
                 amp_scale: float = 1.0):
        """Start a gait cycle.

        Args:
            name: Gait name from OpenCat (e.g. 'wkF', 'trF', 'bkF').
                  Shortcuts: 'walk'='wkF', 'trot'='trF', 'back'='bkF',
                  'crawl'='crF', 'gallop'='gpF', 'bound'='bdF'.
            freq_scale: Speed multiplier (1.0 = normal).
            amp_scale: Amplitude multiplier (1.0 = normal).
        """
        name = self._resolve_gait_name(name)
        if name not in GAITS:
            raise ValueError(
                f"Unknown gait '{name}'. Available: {self.available_gaits}")

        if name not in self._gait_cache:
            self._gait_cache[name] = _precompute_gait(name)

        self._gait_name = name
        self._gait_frames = self._gait_cache[name]
        self._freq_scale = freq_scale
        self._amp_scale = amp_scale
        self._pose_lock = False      # asking for a gait releases a held pose
        self._behaviour_done = True  # and interrupts a running behaviour
        self._mode = Mode.GAIT
        # Keep current phase for smooth transitions between gaits

    def set_pose(self, name: str, speed: float = 2.0, lock: bool = False):
        """Transition to a static pose.

        Args:
            name: Pose name from OpenCat (e.g. 'sit', 'rest', 'balance').
            speed: Transition speed (blend units per second, 2.0 = 0.5s).
            lock: Hold the pose until set_gait() releases it. Without this the
                gait resumes the moment the blend completes, because _step_pose
                ends in IDLE and compute() then restores GAIT. A recovery
                sequence needs the body to STAY folded between its stages, so
                the caller driving such a sequence passes lock=True. Default
                False keeps every existing set_pose call behaving as before.
        """
        if name == 'stand':
            self._target_pose = STAND_CTRL.copy()
        elif name in POSES:
            self._target_pose = _convert_pose(POSES[name])
        else:
            raise ValueError(
                f"Unknown pose '{name}'. Available: {self.available_poses}")

        self._pose_blend = 0.0
        self._pose_speed = speed
        self._pose_lock = bool(lock)
        self._mode = Mode.POSE

    def set_behaviour(self, name: str, speed: float = 1.0, start_frame: int = 0,
                      mirror: bool = False):
        """Play a one-shot behaviour sequence (e.g. 'rc' = get up after a fall).

        Behaviours are the only OpenCat skills that are left-right ASYMMETRIC,
        and therefore the only ones that can roll the body over. Every entry in
        POSES is symmetric, so 'dropped' -> 'up' can fold and push but never
        flip: a supine robot just waves its legs. 'rc' is what the firmware
        itself runs when the IMU reports a flip (reaction.h,
        IMU_EXCEPTION_FLIPPED).

        The stored angles are divided by `angle_ratio` to fit in int8, so they
        are multiplied back here. Skipping that gives half the motion, which
        never tips the body.

        Args:
            name: behaviour name from BEHAVIOURS ('rc', 'rl', 'dropRec').
            speed: playback rate multiplier; >1 plays faster.
            start_frame: skip to this frame. 'rc' has two distinct phases: frames
                0-1 are ASYMMETRIC (the roll from the back onto the side) and
                frames 2-4 are SYMMETRIC (all four legs under the body, then the
                push up). Observed on hardware: the robot rolls onto its side
                first and is then shot upright. Starting at frame 2 tests the
                second phase alone, from a body already lying on its side.

        The sequence runs to its end and then holds the last frame; `behaviour_done`
        reports when it has finished. set_gait() interrupts it.
        """
        if name not in BEHAVIOURS:
            raise ValueError(
                f"Unknown behaviour '{name}'. Available: {sorted(BEHAVIOURS)}")
        spec = BEHAVIOURS[name]
        ratio = float(spec.get('angle_ratio', 1))
        speeds_raw = []

        frames, durations, delays = [], [], []
        for row in spec['frames']:
            angles16 = [v * ratio for v in row[:16]]
            if mirror:
                # Swap left and right so the sequence rolls the OTHER way. From
                # a body on its side there are two ways home and only one works;
                # the firmware mirrors behaviours at random for exactly this
                # reason (skill.h loadBySkillName, comment: "such as failed
                # fall-recovering against a wall"). Measured 23.08.2026 without
                # it: from upright=0.31 the unmirrored 'rc' rolled the robot ONTO
                # ITS BACK (-0.98) instead of onto its feet, and it stayed there.
                angles16 = _mirror_angles16(angles16)
            frames.append(_convert_pose(angles16))
            # The last two values in a behaviour row are TRANSITION SPEED and
            # DELAY -- stated in skill.h perform(): "the last two in the row are
            # transition speed and delay". The two after that are triggerAxis
            # and triggerAngle: the firmware WAITS at such a frame until the IMU
            # crosses the given angle (max 2 s). 'rc' carries zeros there, so no
            # trigger is needed here; other behaviours do use it.
            speeds_raw.append(max(1.0, float(row[16])) / _BEHAVIOUR_SPEED_DIV)
            delays.append(abs(float(row[17])) * _BEHAVIOUR_DELAY_UNIT)

        # Durations need the travel distance, so they are computed against the
        # preceding frame (the first against the current control position).
        durations = []
        prev = self._current_ctrl
        for i, f in enumerate(frames):
            max_diff_deg = float(np.max(np.abs(np.degrees(f - prev))))
            steps = max(1.0, max_diff_deg / speeds_raw[i])
            durations.append(steps * _BEHAVIOUR_STEP_DT / max(speed, 1e-3))
            prev = f

        self._behaviour_name = name
        self._behaviour_frames = np.array(frames)
        self._behaviour_durations = durations
        self._behaviour_delays = delays
        self._behaviour_start = self._current_ctrl.copy()
        self._behaviour_idx = max(0, min(int(start_frame), len(frames) - 1))
        self._behaviour_t = 0.0
        self._behaviour_done = False
        self._pose_lock = False          # behaviour owns the body now
        self._mode = Mode.BEHAVIOUR

    def abort_behaviour(self):
        """Stop a running behaviour immediately and hold the current position.

        The firmware does this: skill.h perform() breaks out of the frame loop as
        soon as the FLIPPED exception clears during 'rc' -- the get-up ends the
        moment the robot is up, not when the frames run out. Without it the
        remaining frames keep playing against a body that is already standing and
        push it back over, which is exactly what the 22.08.2026 test runs showed:
        four cycles of getting up and being knocked down again by the tail of the
        very sequence that had just worked.
        """
        self._behaviour_done = True
        self._behaviour_frames = None
        self._mode = Mode.IDLE

    @property
    def behaviour_done(self) -> bool:
        """True when no behaviour is running or the sequence has finished."""
        return self._behaviour_done

    def set_steering(self, value: float):
        """Set left/right steering bias (-1.0 to 1.0)."""
        self._steering = max(-1.0, min(1.0, value))

    def stop(self):
        """Stop movement, hold current position."""
        self._mode = Mode.IDLE

    def step(self, dt: float) -> np.ndarray:
        """Advance one timestep and return 8-element MJCF ctrl array.

        Args:
            dt: Simulation timestep in seconds.

        Returns:
            np.ndarray of shape (8,) with absolute joint positions in radians.
        """
        self._step_count += 1

        if self._mode == Mode.GAIT:
            self._current_ctrl = self._step_gait(dt)
        elif self._mode == Mode.POSE:
            self._current_ctrl = self._step_pose(dt)
        elif self._mode == Mode.BEHAVIOUR:
            self._current_ctrl = self._step_behaviour(dt)
        # Mode.IDLE: keep self._current_ctrl unchanged

        return self._current_ctrl.copy()

    def step_delta(self, dt: float) -> np.ndarray:
        """Advance one timestep and return delta from STAND_CTRL.

        Useful for integration with CPG-based systems that add deltas
        to a standing pose.

        Returns:
            np.ndarray of shape (8,) with joint deltas in radians.
        """
        return self.step(dt) - STAND_CTRL

    def reset(self):
        """Reset to initial state (standing, no gait)."""
        self._mode = Mode.IDLE
        self._current_ctrl = STAND_CTRL.copy()
        self._phase = 0.0
        self._maturation = 0.0
        self._step_count = 0
        self._steering = 0.0
        self._pose_lock = False

    # ---- Properties ----

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def gait_name(self) -> Optional[str]:
        return self._gait_name

    @property
    def phase(self) -> float:
        """Current gait phase (0.0 to 1.0)."""
        return self._phase

    @property
    def cycle_time(self) -> float:
        """Duration of one gait cycle in seconds."""
        if self._gait_frames is not None:
            return len(self._gait_frames) * FRAME_DT / self._freq_scale
        return 0.0

    @property
    def step_count(self) -> int:
        return self._step_count

    # ---- Checkpoint compatibility (for train_baby.py) ----

    @property
    def _step(self) -> int:
        return self._step_count

    @_step.setter
    def _step(self, value: int):
        self._step_count = value

    @property
    def _phases(self) -> np.ndarray:
        return np.array([self._phase * 2 * np.pi])

    @_phases.setter
    def _phases(self, value):
        if hasattr(value, '__len__') and len(value) > 0:
            self._phase = (float(value[0]) / (2 * np.pi)) % 1.0

    # ---- Stats interface (MogliCPG compatibility) ----

    def get_stats(self) -> dict:
        """Return stats dict compatible with MogliCPG interface."""
        return {
            'gait': self._gait_name or 'none',
            'phase': self._phase,
            'freq_scale': self._freq_scale,
            'amp_scale': self._amp_scale,
            'steering': self._steering,
            'maturation': self._maturation,
            'mode': self._mode.name,
            'drift_estimate': 0.0,
            'vestibular_cycles': (self._step_count * 0.005
                                  / max(self.cycle_time, 0.01)),
        }

    def reset_episode(self):
        """Reset for new episode (keeps gait selection)."""
        self._phase = 0.0
        self._step_count = 0
        self._maturation = 0.0

    # ---- Internal ----

    def _step_gait(self, dt: float) -> np.ndarray:
        """Advance gait phase and interpolate between frames."""
        self._maturation = min(1.0, self._maturation + self._maturation_rate)

        n_frames = len(self._gait_frames)
        cycle_time = n_frames * FRAME_DT

        # Advance phase
        phase_advance = dt / cycle_time * self._freq_scale
        self._phase = (self._phase + phase_advance) % 1.0

        # Frame index and interpolation
        frame_pos = self._phase * n_frames
        i0 = int(frame_pos) % n_frames
        i1 = (i0 + 1) % n_frames
        alpha = frame_pos - int(frame_pos)

        # Interpolate between frames (absolute ctrl values)
        ctrl = (self._gait_frames[i0] * (1.0 - alpha)
                + self._gait_frames[i1] * alpha)

        # --- Steering ----------------------------------------------------------
        # Two mechanisms, selected by _steering_mode.
        #
        # 'offset' (legacy, default): a static bias added to the shoulder joints.
        #   Measured (knowledge #271, isolated MuJoCo trial, no SNN/reflexes):
        #   full lock produces ~2 deg/s of yaw -- LESS than the 2.84 deg/s the trot
        #   drifts on its own with no command at all.  The reason is structural: a
        #   trot turns by taking LONGER STRIDES on the outside of the curve, and an
        #   offset to the rest pose leaves stride length symmetric.  The robot walks
        #   straight no matter how large the offset gets.  Kept as the default so
        #   every existing run stays bit-identical.
        #
        # 'gait_blend': blend the whole stride toward OpenCat's own turning table.
        #   OpenCat ships a turning variant of every gait (trF->trL, wkF->wkL, ...)
        #   in which the entire step pattern differs, not just a joint offset.
        #   Measured: trL turns at 7.41 deg/s -- 3-4x the offset's full lock, same
        #   body, same physics, same ground.  The body was never the problem; the
        #   controller was asking for the turn the wrong way.
        #
        #   Sign convention follows the legacy offset (verified in the same trial):
        #   positive steering = positive yaw = LEFT.  trL is the left turn, so it is
        #   used directly; a right turn mirrors it across the body axis.
        #
        #   HW note: these tables come from the OpenCat firmware and run on the real
        #   Bittle.  A hand-rolled amplitude modulation would not.
        stride = self._steering_mode == 'stride' and not self._gait_name.startswith(NOT_FORWARD)
        if self._steering_mode == 'gait_blend' or (self._steering_mode == 'stride' and not stride):
            self._last_steer_delta = np.zeros_like(STAND_CTRL)
            mag = min(1.0, abs(self._steering))
            if mag > 0.01:
                turn_frames = self._get_turn_frames()
                if turn_frames is not None:
                    t_ctrl = self._sample(turn_frames, self._phase)
                    if self._steering < 0.0:                  # right turn: mirror the left one
                        t_ctrl = self._mirror(t_ctrl)
                    # Capture the pure turning component BEFORE the mix + before the
                    # amplitude scaling below, so a consumer (apply_motor_output) can
                    # re-apply it undamped.  This IS the delta the blend adds to the
                    # straight stride: (turn - straight) * mag.
                    self._last_steer_delta = (t_ctrl - ctrl) * mag
                    ctrl = ctrl * (1.0 - mag) + t_ctrl * mag

        # 'stride': the whole swing of a leg, shoulder and knee, gets longer or shorter
        # around its cycle mean.  The mean stays, so the posture does not change.
        if stride:
            s = max(-STRIDE_LIMIT, min(STRIDE_LIMIT, self._steering))
            swing = ctrl - self._gait_frames.mean(axis=0)
            self._last_steer_delta = swing * STRIDE_SIDE * s
            ctrl = ctrl + self._last_steer_delta

        if self._leg_amplitude_scale is not None:            # FL, FR, RL, RR: longer or shorter strides of one leg
            by_leg = np.repeat([self._leg_amplitude_scale[i] for i in (1, 0, 3, 2)], 2)
            middle = self._gait_frames.mean(axis=0)
            ctrl = middle + (ctrl - middle) * by_leg

        # Apply amplitude scaling around STAND_CTRL
        if self._amp_scale != 1.0 or self._maturation < 1.0:
            delta = ctrl - STAND_CTRL
            scale = self._amp_scale * self._maturation
            ctrl = STAND_CTRL + delta * scale

        # Legacy steering: differential shoulder bias.  Inert (see above), but it is
        # what every recorded run was produced with, so it stays the default.
        if self._steering_mode == 'offset' and abs(self._steering) > 0.01:
            s = self._steering * 0.1
            ctrl[0] += s   # RF shoulder
            ctrl[2] -= s   # LF shoulder
            ctrl[4] += s   # RR shoulder
            ctrl[6] -= s   # LR shoulder

        return ctrl

    # ---- Steering via turning gaits (mode 'gait_blend') ----

    @staticmethod
    def _sample(frames: np.ndarray, phase: float) -> np.ndarray:
        """Interpolate a gait table at a normalised phase (0..1).

        Phase rather than frame index, because the straight and turning tables do
        not necessarily hold the same number of frames.  Sampling both at the same
        phase keeps them in step whatever their lengths.
        """
        n = len(frames)
        pos = (phase % 1.0) * n
        i0 = int(pos) % n
        i1 = (i0 + 1) % n
        a = pos - int(pos)
        return frames[i0] * (1.0 - a) + frames[i1] * a

    @staticmethod
    def _mirror(ctrl: np.ndarray) -> np.ndarray:
        """Mirror a control vector across the body's long axis.

        Layout is [RF_sh, RF_kn, LF_sh, LF_kn, RR_sh, RR_kn, LR_sh, LR_kn], so a
        left/right mirror swaps the front pair and the rear pair.  The shoulder
        angles of a left and right leg carry the same sign in STAND_CTRL, so the
        swap alone is the mirror -- no negation.

        OpenCat only ships the LEFT turn of each gait; the right turn is its mirror.
        """
        m = ctrl.copy()
        m[0:2], m[2:4] = ctrl[2:4].copy(), ctrl[0:2].copy()   # front: RF <-> LF
        m[4:6], m[6:8] = ctrl[6:8].copy(), ctrl[4:6].copy()   # rear:  RR <-> LR
        return m

    def _get_turn_frames(self) -> Optional[np.ndarray]:
        """The turning table matching the current gait ('trF' -> 'trL'), cached.

        Returns None when the current gait has no turning variant, in which case
        steering silently does nothing -- better than turning with the wrong gait.
        """
        if self._gait_name is None:
            return None
        turn_name = self._gait_name[:-1] + 'L' if self._gait_name.endswith('F') else None
        if turn_name is None or turn_name not in GAITS:
            return None
        if turn_name not in self._gait_cache:
            self._gait_cache[turn_name] = _precompute_gait(turn_name)
        return self._gait_cache[turn_name]

    def _step_behaviour(self, dt: float) -> np.ndarray:
        """Advance a one-shot behaviour sequence, frame by frame.

        Frames are held for their own duration and interpolated into, rather
        than snapped to: a get-up depends on momentum, and jumping the joints
        discontinuously makes the physics solver do something other than what
        the firmware does. On the last frame the sequence stops and holds.
        """
        if self._behaviour_frames is None:
            self._behaviour_done = True
            return self._current_ctrl

        n = len(self._behaviour_frames)
        self._behaviour_t += dt
        hold = self._behaviour_durations[self._behaviour_idx]
        pause = self._behaviour_delays[self._behaviour_idx]

        if self._behaviour_t >= hold + pause:
            self._behaviour_t -= (hold + pause)
            if self._behaviour_idx + 1 >= n:
                self._behaviour_done = True
                return self._behaviour_frames[-1].copy()
            self._behaviour_idx += 1
            hold = self._behaviour_durations[self._behaviour_idx]

        target = self._behaviour_frames[self._behaviour_idx]
        prev = (self._behaviour_frames[self._behaviour_idx - 1]
                if self._behaviour_idx > 0 else self._behaviour_start)
        # Cosine ease, matching motion.h: dutyAng = target + (1+cos(pi*s/steps))/2 * diff
        a = min(1.0, self._behaviour_t / max(hold, 1e-6))
        w = (1.0 - math.cos(math.pi * a)) / 2.0
        return prev * (1.0 - w) + target * w

    def _step_pose(self, dt: float) -> np.ndarray:
        """Blend toward target pose."""
        self._pose_blend = min(1.0, self._pose_blend + self._pose_speed * dt)

        ctrl = (self._current_ctrl * (1.0 - self._pose_blend)
                + self._target_pose * self._pose_blend)

        if self._pose_blend >= 1.0:
            self._mode = Mode.IDLE  # transition complete

        return ctrl

    @staticmethod
    def _resolve_gait_name(name: str) -> str:
        """Map friendly names to OpenCat gait codes."""
        aliases = {
            'walk': 'wkF', 'walk_forward': 'wkF', 'walk_left': 'wkL',
            'trot': 'trF', 'trot_forward': 'trF', 'trot_left': 'trL',
            'back': 'bkF', 'backward': 'bkF', 'back_left': 'bkL',
            'crawl': 'crF', 'crawl_forward': 'crF', 'crawl_left': 'crL',
            'gallop': 'gpF', 'gallop_forward': 'gpF', 'gallop_left': 'gpL',
            'bound': 'bdF',
            'halloween': 'hlw',
            'jump': 'jpF',
            'step': 'vtF', 'step_forward': 'vtF', 'step_left': 'vtL',
        }
        return aliases.get(name, name)

    # ---- MogliCPG-compatible compute() interface ----

    def compute(self, dt: float, arousal: float = 0.5,
                freq_scale: float = 1.0, amp_scale: float = 1.0,
                steering: float = 0.0, yaw_rate: float = 0.0,
                **kwargs) -> np.ndarray:
        """MogliCPG-compatible interface: returns delta from STAND_CTRL.

        This allows drop-in replacement in train_baby.py's CPG dispatch.
        """
        self._freq_scale = freq_scale
        self._amp_scale = amp_scale
        self._steering = steering

        # A gait is the default mode: any caller asking for a control value gets
        # walking unless something explicitly holds a pose. Until v2.0 this reset
        # was unconditional, which made set_pose() unusable through this entry
        # point -- POSE was restored to GAIT on the very next tick, one control
        # step later. The fall-recovery sequence in train_baby drives the
        # controller through compute(), so its set_pose('dropped') / set_pose('up')
        # calls never reached the joints: the robot kept trotting while down.
        # Measured consequence in run v043_1787318871_24932 (60k steps, 21.08.2026):
        # one fall at frame 31236, no recovery for the remaining 28.7k steps,
        # upright 52% of the run.
        # _pose_lock is what a multi-stage sequence sets; without it the gait
        # would resume the moment a blend finishes (_step_pose ends in IDLE),
        # i.e. between 'dropped' and 'up'. A BEHAVIOUR holds the body outright:
        # not only while it plays, but after it ends, because a get-up that did
        # not work leaves a robot lying down -- and trotting on the ground is
        # never the right next move. Only set_gait() leaves this mode.
        if self._mode == Mode.BEHAVIOUR:
            return self.step_delta(dt)
        if (self._mode != Mode.GAIT and self._gait_frames is not None
                and not self._pose_lock):
            self._mode = Mode.GAIT

        return self.step_delta(dt)
