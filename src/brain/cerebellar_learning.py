"""
MH-FLOCKE — Cerebellar Learning v0.5.0
========================================
Marr-Albus-Ito cerebellar forward model for motor correction.

v0.5.0: DCN Rebound Burst Detection (Issue #104).
         After PkC inhibition release, DCN fires a burst that produces
         5-10x stronger corrections than the v0.4.x tonic model.
         Ref: Gauck & Jaeger 2000, Aizenman & Bhatt 2003.
"""

__version__ = "0.5.9"     # module version (MAJOR.MINOR; MAJOR = contract change)
#   0.5.8 (24.12.2026): course zone, rule 'balanced': config.course_efference takes the
#   turn expected from the own steering off the error; sensor_data['course_hold'] pauses
#   the zone (Logbook #428). Default off = unchanged.
#   0.5.7 (23.12.2026): config.course_rule = 'balanced' (default 'legacy' = unchanged).
#   Logbook #416: the legacy rule of the course zone balances LTP and LTD only at
#   about 14 climbing-fibre pulses per second, so both zones run into the bound
#   whatever the error is.
#   0.5.6 (23.12.2026): freeze_weights() / weights_checksum() / verify_frozen_weights()
#   for control runs without learning (Logbook #376). Not frozen = unchanged.
#   0.5.5 (23.12.2026): load_state_dict() checks all shapes first and raises ValueError
#   without changing anything. Before, PF-PkC weights of any shape were assigned and a
#   later error left a half loaded cerebellum (Logbook #394, #395).
#   0.5.4 (13.12.2026): export_cell_state() for the training log: per-cell Purkinje
#   compartments, calcium, simple/complex spike counts since the last call, CF/PF input,
#   DCN, rebound, corrections (Logbook #383-#387). Observation only, nothing is written
#   back; the 10k references stay bit-identical.
#   0.5.3 (29.11.2026): config.course_zone (default False = unchanged).
#   Logbook #363: locomotor adaptation to a one-sided weakness is cerebellar
#   (split-belt treadmill: Morton & Bastian 2006), and it acts on the
#   coordination between the legs, not on single joints. The existing yaw
#   climbing fibre (section 4) cannot see a drift: yaw_rate / 1 rad/s with
#   threshold 0.05 ignores 0.04-0.09 rad/s, and it goes to the unverified
#   legacy diagonal shoulder mapping. The course zone is a separate pair of
#   Purkinje groups (turn left / turn right) on the same parallel fibres, with
#   the same LTD/LTP rule, taught by a climbing fibre from the gait-cycle
#   average of the yaw rate, and its DCN output is a steering command for the
#   CPG (gait_blend), not a joint offset.
#   0.5.2 (17.10.2026): config.attitude_only (default False = unchanged).
#   Logbook #333: with leg_map 'bittle' the shoulders still received climbing
#   fibres from yaw (diagonal, legacy), the forward model (joint prediction
#   error) and the velocity error; cf_sign only acts on the knee targets. For a
#   clean test of attitude learning: only attitude climbing fibres (roll,
#   pitch, lateral, vestibular, height), forward-model/yaw/velocity/obstacle CF
#   off, and corrections only on the knees (Bittle order: odd actuators).
#   0.5.1 (11.10.2026): optional Bittle climbing-fibre mapping
#   (config.leg_map = 'bittle', config.cf_sign), default 'legacy' = unchanged.
#   Logbook #323: the legacy mapping sends roll errors to front/rear shoulders
#   and pitch errors to right/left knees on the Bittle; measured with
#   scripts/probe_joint_to_attitude.py, both move the OTHER axis.
#   Same day: config.output_mode = 'pf' -- PkC output to the DCN from the
#   learned parallel-fibre drive only; calcium only gates plasticity. Default
#   'legacy' = unchanged. Logbook #324: in legacy mode every climbing-fibre
#   pulse kicks the joints (calcium -> DCN drop) and the rebound kicks them back
#   7 steps later, at 20 Hz (balance pulse step%50==0, forward-model pulse
#   step%50==25), larger than anything learned.
#   Same day: config.output_gain (default 1.0 = unchanged) multiplies the
#   corrections before the clip. Logbook #328/#329: with 'pf' the learned,
#   gait-locked correction plateaus at ~0.0025 rad (200k), too small to act.
#   Same day: config.output_highpass_steps (default 0 = off) subtracts a slow
#   moving average of each joint's correction. Logbook #330: with 'pf' and
#   gain 10 a static per-joint offset (random push/pull PF imbalance, ~0.02
#   rad) dominated the learned gait-locked part (~0.01 rad) and tilted the body.
__logbook__ = 23          # mh-logbuch module entry
__status__  = "active"    # active | veraltet | neu

import zlib
import torch
import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict

from src.brain.multi_compartment import PurkinjeCompartmentLayer, PurkinjeConfig


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class CerebellarConfig:
    """Configuration for cerebellar architecture and learning."""

    # --- Population sizes ---
    n_granule: int = 4000          # GrC: expansion layer (biology: 50B)
    n_golgi: int = 200             # GoC: inhibitory interneurons
    n_purkinje: int = 32           # PkC: 2 per actuator (push/pull), auto-adjusted
    n_dcn: int = 32                # DCN: output neurons, same as PkC, auto-adjusted

    # --- Connectivity ---
    mf_per_granule: int = 4        # Each GrC gets exactly 4 MF inputs (biology: 4 dendrites)
    grc_goc_prob: float = 0.05     # GrC→GoC excitatory feedback
    goc_grc_prob: float = 0.05     # GoC→GrC inhibitory (each GoC inhibits ~20 local GrC)
    pf_pkc_prob: float = 0.4       # Parallel fiber → Purkinje (main plastic site)

    # --- Golgi sparseness control ---
    target_grc_sparseness: float = 0.03   # Target: 3% of GrC active (biology: 1-5%)
    golgi_gain: float = 0.5               # How strongly GoC bias maps to threshold (was 1.0, too aggressive)
    golgi_adaptation_rate: float = 0.01   # How fast GoC adapts (was 0.05, caused oscillation with resets)

    # --- Learning ---
    ltd_rate: float = 0.001        # PF→PkC LTD rate (when CF active = error)
    ltp_rate: float = 0.001        # PF→PkC LTP rate (when CF silent = consolidate)
    # Note: LTP balances LTD. In biology, LTP is slower but runs
    # 10x more often (CF fires ~1Hz, silent ~99% of time).
    # Equal rates ensure weights don't collapse.
    cf_threshold: float = 0.05     # Min error magnitude to activate climbing fiber
    eligibility_decay: float = 0.95  # Parallel fiber eligibility trace decay

    # --- Motor mixing ---
    snn_ramp_steps: int = 3000     # Steps before cerebellar corrections reach full strength (was 5000)
    snn_mix_end: float = 0.35      # Max correction magnitude (35% of CPG, was 15%)

    # --- DCN baseline ---
    dcn_tonic: float = 0.5         # DCN baseline activity (PkC inhibits from this)

    # --- Neuromodulation interface ---
    ne_exploration_boost: float = 0.02   # NE increases GrC noise
    da_ltp_modulation: float = 1.0       # DA boosts LTP (reward reinforces good patterns)
    da_ltd_suppression: float = 0.5       # DA suppresses LTD (reward protects from error correction)

    # --- Climbing-fibre joint mapping (11.10.2026, logbook #323) ---
    # 'legacy': leg grouping by list position (leg < 2 = one side, leg % 2 =
    #           front/back), roll on the first joint, pitch on the second.
    #           Written for another leg order and a body with abduction joints.
    # 'bittle': roll and pitch on the knees, grouped as measured on the model.
    leg_map: str = 'legacy'
    # +1 / -1: which way a climbing fibre on the push PkC turns into a joint
    # correction is not derived here; the sign is tested, not assumed.
    cf_sign: float = 1.0
    # PkC -> DCN output (11.10.2026, logbook #324):
    # 'legacy': apical*0.3 + calcium*0.5 + soma activity*0.2 -- the climbing
    #           fibre's calcium drives the motor output directly.
    # 'pf':     apical (parallel-fibre drive, the learned part) only, with
    #           weight 1.0 instead of 0.3, then the same clamp/normalisation;
    #           calcium still gates LTD/LTP.
    output_mode: str = 'legacy'
    # Multiplies the corrections in compute_corrections() before the clip
    # (11.10.2026, logbook #329). 1.0 = unchanged.
    output_gain: float = 1.0
    # High-pass on the corrections (11.10.2026, logbook #330): subtract an
    # exponential moving average with this time constant in cerebellar steps
    # (one per control step). 0 = off. Keep it well above the gait period
    # (Bittle ~480 control steps), e.g. 2500 = 5 s at 500 Hz.
    output_highpass_steps: float = 0.0
    # Attitude-only cerebellum (17.10.2026, logbook #333). Requires
    # leg_map 'bittle'. True: climbing fibres only from attitude errors
    # (roll, pitch, lateral, vestibular, height); forward-model, yaw,
    # velocity and obstacle CF off; corrections only on the knees.
    attitude_only: bool = False
    # Course zone (29.11.2026, logbook #363). Default False = unchanged.
    course_zone: bool = False
    course_tau: float = 480.0      # yaw-rate average in control steps (~1 gait cycle)
    course_scale: float = 0.1      # rad/s that give a full climbing-fibre pulse
    course_gain: float = 1.0       # DCN difference -> steering command
    course_lr: float = 1.0         # multiplier on ltd_rate / ltp_rate for the zone
    # Learning rule of the course zone (23.12.2026, logbook #416):
    # 'legacy':   pulses every 50 steps while the error exceeds the threshold.
    # 'balanced': random spikes around a spontaneous rate. LTP per step = LTD per spike
    #             x spikes per step at rest, so without an error nothing is learned on
    #             average, and a rate below rest teaches as well as one above it.
    course_rule: str = 'legacy'
    course_dt: float = 0.002       # s per control step, turns the rate into a probability
    course_cf_rate: float = 1.0    # spontaneous climbing-fibre rate in Hz
    course_cf_mod: float = 2.0     # rate at full error = rest x (1 + this); never below 0
    course_ltd: float = 0.3        # LTD per spike and unit eligibility (x course_lr)
    # Purkinje cells per zone, each with its own climbing fibre on the same parallel fibres.
    # Only their mean reaches the DCN, so the zone keeps the mean weight and the mean spike
    # count. A single fibre at 1 Hz would leave the course to the chance of a few spikes.
    course_cells: int = 100
    # Yaw rate in rad/s expected per unit of deliberate steering (#428). The climbing fibres get
    # the measured turn minus this expectation, so only the unexpected part is an error.
    course_efference: float = 0.0


# ============================================================================
# INFERIOR OLIVE — Climbing Fiber Error Signal
# ============================================================================

class InferiorOlive:
    """
    Computes climbing fiber error signals from body state AND motor predictions.

    This is the "teaching signal" — equivalent to the inferior olive
    which computes sensory prediction errors and sends them via
    climbing fibers to Purkinje cells.

    v0.3.5: FORWARD MODEL (Efferenzkopie)
    ========================================
    The biological inferior olive doesn't just detect "am I tilting?"
    It compares PREDICTED sensory outcome (from the motor command)
    with ACTUAL sensory outcome (from proprioception).

    Motor command (efference copy) → Forward Model → predicted joint delta
    Proprioception                 → actual joint delta
    Difference = prediction error  → Climbing Fiber

    This is the Wolpert 1998 forward model. Without it, the cerebellum
    cannot distinguish:
    - "I moved correctly but terrain surprised me" (terrain error)
    - "My motor command produced wrong movement" (motor error)

    Both types generate CF signals, but motor prediction errors are
    MORE informative for learning because they directly tell the
    cerebellum HOW its corrections are wrong.

    Ref: Wolpert, Miall & Kawato 1998 — Internal models in the cerebellum
    Ref: Bastian 2006 — Learning to predict the future
    Ref: Ito 2008 — Control and learning by the cerebellum

    Each Purkinje cell gets a CF: positive = error present, 0 = no error.
    The magnitude encodes error severity.
    """

    # Bittle actuator order: 0 RF_sh, 1 RF_kn, 2 LF_sh, 3 LF_kn,
    #                        4 RR_sh, 5 RR_kn, 6 LR_sh, 7 LR_kn.
    # Measured (probe_joint_to_attitude.py, +0.1 rad, stand pose):
    #   knees right +  -> roll -1.21 deg   knees left +  -> roll +1.21 deg
    #   knees front +  -> pitch -0.80 deg  knees rear +  -> pitch +0.75 deg
    #   (each with < 0.01 deg on the other axis).
    # Entries are (actuator, direction) of the correction that LOWERS a
    # positive error.
    _BITTLE_ROLL = ((1, 1.0), (5, 1.0), (3, -1.0), (7, -1.0))
    _BITTLE_PITCH = ((1, 1.0), (3, 1.0), (5, -1.0), (7, -1.0))

    def _bittle_map(self) -> bool:
        return getattr(self.config, 'leg_map', 'legacy') == 'bittle'

    def _apply_targets(self, cf: np.ndarray, targets, err: float, scale: float):
        """Climbing fibre onto push or pull PkC of each target joint."""
        s = float(getattr(self.config, 'cf_sign', 1.0))
        for j, d in targets:
            e = err * d * scale * s
            push, pull = 2 * j, 2 * j + 1
            if pull < self.n_pkc:
                cf[push] = max(cf[push], max(0.0, e))
                cf[pull] = max(cf[pull], max(0.0, -e))

    def __init__(self, n_actuators: int, config: CerebellarConfig):
        self.n_actuators = n_actuators
        self.config = config
        self.n_pkc = config.n_purkinje

        # Forward model state
        self._prev_joint_pos = np.zeros(n_actuators)
        self._prev_motor_cmd = np.zeros(n_actuators)
        self._initialized = False

        # Learned forward model: simple linear predictor
        # predicted_delta[j] = gain[j] * motor_cmd[j]
        # gain adapts over time to match the actual motor-to-movement ratio.
        # Biology: this is what the cerebellum LEARNS — the mapping from
        # motor commands to expected sensory consequences.
        self._forward_gain = np.ones(n_actuators) * 0.02  # initial guess: small
        self._forward_gain_lr = 0.001  # how fast the forward model adapts
        self._weights_frozen = False   # set by CerebellarLearning.freeze_weights() (#376)
        self._accum_actual_delta = np.zeros(n_actuators)
        self._accum_predicted_delta = np.zeros(n_actuators)

        # ── Vestibular Sensor (Issue #68) ──
        # Biology: vestibular nuclei (VN) in the inner ear detect:
        #   - Angular acceleration (semicircular canals)
        #   - Linear acceleration / gravity (otolith organs)
        # VN projects directly to inferior olive and fastigial nucleus.
        # When the head tilts or rotates unexpectedly, vestibular error
        # drives cerebellar correction via climbing fibers.
        # Ref: Angelaki & Cullen 2008 — Vestibular System
        # Ref: Barmack 2003 — Central vestibular system
        self._prev_angular_vel = np.zeros(3)
        self._angular_accel = np.zeros(3)       # semicircular canals
        self._angular_accel_ema = np.zeros(3)   # smoothed (hair cell adaptation)
        self._vest_ema_decay = 0.85             # ~6-7 step integration

        # Stats
        self._prediction_error_mean = 0.0
        self._terrain_error_mean = 0.0
        self._vestibular_error = 0.0

        # --- Navigation CF (Issue #81: Cerebellar VOR Gain Adaptation) ---
        # Biology: The flocculus of the cerebellum calibrates VOR gain.
        # When the VOR produces a steering command, the cerebellum predicts
        # how much the heading should change. If the actual heading change
        # doesn't match → CF fires → PkC learns → gain adjusts.
        # Ref: Boyden et al. 2004, Raymond & Lisberger 1998
        self._prev_heading = 0.0
        self._prev_steering = 0.0
        self._heading_gain = 0.01  # learned: steering → expected heading change
        self._heading_gain_lr = 0.0005
        self._navigation_cf = 0.0  # exposed for logging
        self._steering_gain_correction = 0.0  # DCN output: VOR gain modifier
        self._obstacle_cf = 0.0  # obstacle proximity CF (Issue #103)

        # --- Vestibular Gain Adaptation (Issue C.1: Drift Learning) ---
        # Biology: The flocculus of the cerebellum calibrates the gain of
        # the vestibulo-ocular reflex (VOR) AND the vestibulo-spinal reflex
        # (VSR). When the animal walks in a circle despite the spinal
        # reflex firing, the cerebellum detects this as a persistent
        # drift-error and learns to INCREASE the reflex gain to compensate.
        # If the animal over-corrects (oscillates around the heading line),
        # the gain is DECREASED. This is lifelong learning — the gain
        # changes as the body changes (growth, injury, leg loss).
        #
        # The CORRECT teaching signal is NOT the per-cycle drift variance
        # (which is dominated by gait-synchronous noise not fully removed
        # by the cycle integrator). It is the CUMULATIVE heading error
        # over many cycles — is the animal actually going straight?
        #
        # We maintain a sliding window of drift estimates and compute the
        # TOTAL rotation they imply over that window. If total |rotation|
        # is large, the reflex is too weak — strengthen it. If total
        # rotation is near zero AND std is low, walk is healthy — no change.
        # If total rotation is near zero but std is very high, the reflex
        # IS working (just noisily) — no change either.
        #
        # This rule is immune to the "oscillating drift from gait noise"
        # false positive that broke the v0.3.2a formulation.
        #
        # Ref: Ito 1984 — Cerebellar control of the vestibular reflexes
        # Ref: Lisberger 1988 — Neural basis of motor learning in VOR
        self._drift_history = np.zeros(20, dtype=np.float64)  # last 20 gait cycles
        self._drift_history_idx = 0
        self._drift_history_full = False
        self._prev_drift_estimate = 0.0
        self._vestibular_gain_correction = 1.0  # multiplicative, 1.0 = unchanged
        self._vestibular_gain_lr = 0.02  # per-cycle learning rate
        self._vestibular_cf = 0.0  # for logging

        # --- Course error (29.11.2026, logbook #363) ---
        self._course_yaw_ema = 0.0
        self._course_err = 0.0

    def course_cf(self, sensor_data: dict, pulse: bool):
        """Climbing fibres for the course zone: (cf_turn_left, cf_turn_right).

        The yaw rate is averaged over about one gait cycle (course_tau control
        steps), so the trot's yaw wobble cancels and a steady drift remains.
        Biology: the olive signals a sustained, direction-specific error to the
        microzone whose output must rise. A drift to the right (negative yaw
        rate) teaches the turn-left zone, and the reverse.
        """
        ang = sensor_data.get('angular_velocity', None)
        if ang is not None and len(ang) > 2:
            tau = max(1.0, float(getattr(self.config, 'course_tau', 480.0)))
            yaw = float(ang[2])
            if self.config.course_efference:
                yaw -= self.config.course_efference * float(sensor_data['course_command'])
            self._course_yaw_ema += (yaw - self._course_yaw_ema) / tau
        if not pulse:
            return 0.0, 0.0
        return self._course_error_cf()

    def course_rates(self, sensor_data: dict):
        """Climbing-fibre rates in Hz of (turn left, turn right), rule 'balanced'.

        The same averaged yaw rate as course_cf(), but as a shift of the spontaneous rate:
        a drift to the right raises the rate of the turn-left zone and lowers the other.
        """
        self.course_cf(sensor_data, False)            # only updates the average
        c = self.config
        err = float(np.clip(self._course_yaw_ema / max(1e-6, float(c.course_scale)), -1.0, 1.0))
        self._course_err = err
        return tuple(c.course_cf_rate * max(0.0, 1.0 + c.course_cf_mod * e) for e in (-err, err))

    def _course_error_cf(self):
        """Pulses of rule 'legacy': size of the error, nothing below the threshold."""
        scale = max(1e-6, float(getattr(self.config, 'course_scale', 0.1)))
        err = float(np.clip(self._course_yaw_ema / scale, -1.0, 1.0))
        self._course_err = err
        if abs(err) <= self.config.cf_threshold:
            return 0.0, 0.0
        if err < 0.0:          # turning right -> more left steering needed
            return -err, 0.0
        return 0.0, err        # turning left -> more right steering needed

    def compute_cf_signal(self, sensor_data: dict) -> np.ndarray:
        """
        Compute climbing fiber activation for each Purkinje cell.

        Biology: Olivary neurons fire at ~1Hz, not every timestep.
        ALL CF signals are pulsed to allow LTP recovery between bursts.
        Without pulsing, continuous terrain errors keep calcium high
        in PkC dendrites → LTP window never opens → weights collapse.

        Returns:
            cf_active: float array [n_purkinje], 0.0 (silent) to 1.0 (max error)
        """
        cf = np.zeros(self.n_pkc)

        step = sensor_data.get('step', 0)

        # --- Pulsing schedule ---
        # Balance errors (roll/pitch/height/yaw/lateral): fire every 50 steps (~4Hz)
        # Velocity error: fire every 100 steps (~2Hz)
        # This gives ~90% CF-silent time for LTP consolidation
        balance_pulse = (step % 50 == 0)
        velocity_pulse = (step % 100 == 0)

        # Forward model accumulation runs EVERY step (Issue #71 fix).
        # Only the CF signal generation is pulsed.
        motor_pred_pulse = (step % 50 == 25)  # offset from balance pulse
        _att_only = bool(getattr(self.config, 'attitude_only', False))
        if _att_only:
            motor_pred_pulse = False   # #333: no forward-model CF
        self._accumulate_forward_model(sensor_data, motor_pred_pulse, cf)

        if not balance_pulse and not velocity_pulse:
            return cf  # Silent — allows LTP

        euler = sensor_data.get('orientation_euler', np.zeros(3))
        roll = euler[0]
        pitch = euler[1]
        height = sensor_data.get('height', 0.3)
        lat_vel = sensor_data.get('velocity', np.zeros(3))[1] if 'velocity' in sensor_data else 0.0

        ang_vel = sensor_data.get('angular_velocity', np.zeros(3))
        yaw_rate = ang_vel[2] if len(ang_vel) > 2 else 0.0

        n_legs = 4
        jpleg = self.n_actuators // n_legs

        if balance_pulse:
            # 1. ROLL → left/right leg correction
            roll_err = np.clip(roll / 0.3, -1.0, 1.0)
            if abs(roll_err) > self.config.cf_threshold and self._bittle_map():
                self._apply_targets(cf, self._BITTLE_ROLL, roll_err, 0.5)
            elif abs(roll_err) > self.config.cf_threshold:
                for leg in range(n_legs):
                    base = leg * jpleg * 2
                    side = -1.0 if leg < 2 else 1.0
                    err = roll_err * side * 0.5
                    if base + 1 < self.n_pkc:
                        cf[base] = max(cf[base], max(0.0, err))
                        cf[base + 1] = max(cf[base + 1], max(0.0, -err))

            # 2. PITCH → front/rear correction
            pitch_err = np.clip(pitch / 0.3, -1.0, 1.0)
            if abs(pitch_err) > self.config.cf_threshold and self._bittle_map():
                self._apply_targets(cf, self._BITTLE_PITCH, pitch_err, 0.3)
            elif abs(pitch_err) > self.config.cf_threshold:
                for leg in range(n_legs):
                    front_back = -1.0 if leg % 2 == 0 else 1.0
                    err = pitch_err * front_back * 0.3
                    knee_idx = leg * jpleg * 2 + 2
                    if knee_idx + 1 < self.n_pkc:
                        cf[knee_idx] = max(cf[knee_idx], max(0.0, err))
                        cf[knee_idx + 1] = max(cf[knee_idx + 1], max(0.0, -err))

            # 3. HEIGHT → extend all when dropping
            standing_h = sensor_data.get('standing_height', 0.28)
            h_err = np.clip((standing_h * 0.6 - height) / 0.1, 0.0, 1.0)
            if h_err > self.config.cf_threshold:
                for leg in range(n_legs):
                    for j in range(jpleg):
                        idx = (leg * jpleg + j) * 2
                        if idx < self.n_pkc:
                            cf[idx] = max(cf[idx], h_err * 0.3)

            # 4. YAW → diagonal hip correction
            yaw_err = np.clip(yaw_rate / 1.0, -1.0, 1.0)
            if abs(yaw_err) > self.config.cf_threshold and not _att_only:
                for leg in range(n_legs):
                    base = leg * jpleg * 2
                    diag = 1.0 if leg in [0, 3] else -1.0
                    err = yaw_err * diag * 0.2
                    if base + 1 < self.n_pkc:
                        cf[base] = max(cf[base], max(0.0, err))
                        cf[base + 1] = max(cf[base + 1], max(0.0, -err))

            # 5. LATERAL DRIFT → push opposite
            lat_err = np.clip(lat_vel / 0.5, -1.0, 1.0)
            if abs(lat_err) > self.config.cf_threshold and self._bittle_map():
                self._apply_targets(cf, self._BITTLE_ROLL, lat_err, 0.2)
            elif abs(lat_err) > self.config.cf_threshold:
                for leg in range(n_legs):
                    base = leg * jpleg * 2
                    side = -1.0 if leg < 2 else 1.0
                    err = lat_err * side * 0.2
                    if base + 1 < self.n_pkc:
                        cf[base] = max(cf[base], max(0.0, err))
                        cf[base + 1] = max(cf[base + 1], max(0.0, -err))

        # 6. VELOCITY ERROR → "you should be moving"
        if velocity_pulse and not _att_only:
            desired_vel = sensor_data.get('desired_velocity', 0.0)
            actual_vel = sensor_data.get('forward_velocity', 0.0)
            if desired_vel > 0:
                vel_err = np.clip((desired_vel - actual_vel) / desired_vel, 0.0, 1.0)
                if vel_err > self.config.cf_threshold:
                    for leg in range(n_legs):
                        for j in range(jpleg):
                            push_idx = (leg * jpleg + j) * 2
                            pull_idx = push_idx + 1
                            if push_idx < self.n_pkc:
                                cf[push_idx] = max(cf[push_idx], vel_err * 0.20)
                            if pull_idx < self.n_pkc:
                                cf[pull_idx] = max(cf[pull_idx], vel_err * 0.05)

        self._terrain_error_mean = float(np.mean(cf))

        # 7. VESTIBULAR ERROR (angular acceleration from semicircular canals)
        # Biology: sudden rotational acceleration = unexpected perturbation.
        # The vestibular nuclei project to the inferior olive which generates
        # CF signals proportional to vestibular error. This is the PRIMARY
        # feedback loop that prevents cerebellar corrections from causing
        # further instability — if a correction makes the animal tilt,
        # the vestibular system immediately signals "wrong direction".
        # Ref: Barmack 2003, Simpson et al. 1996
        if balance_pulse:
            ang_vel_now = sensor_data.get('angular_velocity', np.zeros(3))
            ang_vel_now = np.array(ang_vel_now[:3])

            # Semicircular canals: detect angular ACCELERATION
            self._angular_accel = (ang_vel_now - self._prev_angular_vel)
            self._prev_angular_vel = ang_vel_now.copy()

            # Hair cell adaptation (EMA smoothing)
            self._angular_accel_ema = (self._vest_ema_decay * self._angular_accel_ema
                                       + (1 - self._vest_ema_decay) * self._angular_accel)

            # Roll acceleration → lateral leg correction (same logic as roll error
            # but PREDICTIVE: catches the tilt before it shows in euler angles)
            roll_accel = np.clip(self._angular_accel_ema[0] / 2.0, -1.0, 1.0)
            # Pitch acceleration → front/rear correction
            pitch_accel = np.clip(self._angular_accel_ema[1] / 2.0, -1.0, 1.0)

            vest_err = abs(roll_accel) + abs(pitch_accel)
            self._vestibular_error = float(vest_err)

            if abs(roll_accel) > self.config.cf_threshold and self._bittle_map():
                self._apply_targets(cf, self._BITTLE_ROLL, roll_accel, 0.4)
            elif abs(roll_accel) > self.config.cf_threshold:
                for leg in range(n_legs):
                    base = leg * jpleg * 2
                    side = -1.0 if leg < 2 else 1.0
                    err = roll_accel * side * 0.4  # stronger than static roll
                    if base + 1 < self.n_pkc:
                        cf[base] = max(cf[base], max(0.0, err))
                        cf[base + 1] = max(cf[base + 1], max(0.0, -err))

            if abs(pitch_accel) > self.config.cf_threshold and self._bittle_map():
                self._apply_targets(cf, self._BITTLE_PITCH, pitch_accel, 0.3)
            elif abs(pitch_accel) > self.config.cf_threshold:
                for leg in range(n_legs):
                    front_back = -1.0 if leg % 2 == 0 else 1.0
                    err = pitch_accel * front_back * 0.3
                    knee_idx = leg * jpleg * 2 + 2
                    if knee_idx + 1 < self.n_pkc:
                        cf[knee_idx] = max(cf[knee_idx], max(0.0, err))
                        cf[knee_idx + 1] = max(cf[knee_idx + 1], max(0.0, -err))

        # 8. FORWARD MODEL — CF signals injected by _accumulate_forward_model()
        # which runs BEFORE the early return gate (Issue #71 fix).

        # 9. NAVIGATION CF (Issue #81: Cerebellar VOR Gain Adaptation)
        # Biology: Flocculus of cerebellum calibrates VOR gain in real-time.
        # The inferior olive compares expected heading change (from steering
        # command) with actual heading change (from proprioception).
        # CF = predicted_heading_delta - actual_heading_delta
        #   Under-steering (CF > 0): PkC learns → increase gain
        #   Over-steering (CF < 0): PkC learns → decrease gain
        # This runs every step, not pulsed — navigation needs continuous
        # feedback, unlike balance which is sampled at ~4Hz.
        # Ref: Raymond & Lisberger 1998 (VOR gain adaptation in flocculus)
        current_heading = sensor_data.get('ball_heading', 0.0)
        current_steering = sensor_data.get('steering_offset', 0.0)
        if abs(self._prev_steering) > 0.01:  # Only when actively steering
            # Predicted heading change: steering * learned gain
            predicted_delta = self._prev_steering * self._heading_gain
            # Actual heading change
            actual_delta = current_heading - self._prev_heading
            # Navigation prediction error
            nav_pe = predicted_delta - actual_delta
            # Adapt heading gain (forward model for navigation)
            if not self._weights_frozen:
                self._heading_gain += self._heading_gain_lr * nav_pe * np.sign(self._prev_steering)
                self._heading_gain = np.clip(self._heading_gain, 0.001, 0.1)
            # CF magnitude (for PkC learning and gain correction)
            self._navigation_cf = float(np.clip(nav_pe, -1.0, 1.0))
            # Steering gain correction: integrate navigation CF
            # Positive CF (under-steering) → increase gain
            # Negative CF (over-steering) → decrease gain
            # EMA to prevent jitter
            self._steering_gain_correction = (
                0.95 * self._steering_gain_correction +
                0.05 * self._navigation_cf * 0.3
            )
            self._steering_gain_correction = np.clip(
                self._steering_gain_correction, -0.5, 0.5
            )
        self._prev_heading = current_heading
        self._prev_steering = current_steering

        # 10. OBSTACLE CF (Issue #103: Ultrasonic obstacle avoidance)
        # Biology: Trigeminal reflex — whisker/face contact triggers
        # immediate motor response via brainstem. The cerebellum receives
        # climbing fiber input from the inferior olive when the animal
        # approaches or contacts an obstacle.
        #
        # CRITICAL: CF must be ASYMMETRIC between push and pull PkC.
        # If push and pull get identical CF → identical calcium →
        # identical DCN inhibition → push-pull difference = 0 → 
        # corrections = 0 ALWAYS.
        #
        # Biology: When an animal hits a wall, the correction is:
        #   - REDUCE forward drive (push PkC get strong CF → LTD)
        #   - INCREASE braking (pull PkC get weak/no CF → LTP)
        # Result: DCN push < DCN pull → negative correction → slow down
        #
        # Three zones:
        #   distance < 0.10m: COLLISION — strong CF on push PkC only
        #   distance < 0.30m: DANGER — graded CF, push > pull  
        #   distance < 0.80m: WARNING — hip yaw CF for turning
        obstacle_dist = sensor_data.get('obstacle_distance', -1.0)
        self._obstacle_cf = 0.0  # for logging

        if obstacle_dist >= 0 and obstacle_dist < 4.0 and not _att_only:
            n_legs = 4
            jpleg = self.n_actuators // n_legs

            if obstacle_dist < 0.10:
                # COLLISION: Strong CF on PUSH PkC, weak on PULL
                # This creates asymmetry: push DCN drops, pull DCN stays high
                # → negative correction → all joints retract/brake
                for j in range(min(self.n_actuators, n_legs * jpleg)):
                    push_idx = j * 2
                    pull_idx = push_idx + 1
                    if push_idx < self.n_pkc:
                        cf[push_idx] = max(cf[push_idx], 0.9)  # Strong: suppress push
                    if pull_idx < self.n_pkc:
                        cf[pull_idx] = max(cf[pull_idx], 0.1)  # Weak: preserve pull
                self._obstacle_cf = 0.9
            elif obstacle_dist < 0.30:
                # DANGER: Graded asymmetric CF
                danger = np.clip((0.30 - obstacle_dist) / 0.20, 0.0, 1.0) * 0.7
                for j in range(min(self.n_actuators, n_legs * jpleg)):
                    push_idx = j * 2
                    pull_idx = push_idx + 1
                    if push_idx < self.n_pkc:
                        cf[push_idx] = max(cf[push_idx], danger)        # Push: full CF
                    if pull_idx < self.n_pkc:
                        cf[pull_idx] = max(cf[pull_idx], danger * 0.15)  # Pull: much weaker
                self._obstacle_cf = float(danger)
            elif obstacle_dist < 0.80:
                # WARNING: Hip yaw CF for turning — front legs only
                warn = np.clip((0.80 - obstacle_dist) / 0.50, 0.0, 1.0) * 0.4
                # Front legs (0, 1): hip yaw push CF to turn
                for leg in [0, 1]:  # FL, FR
                    base = leg * jpleg * 2
                    if base + 1 < self.n_pkc:
                        cf[base] = max(cf[base], warn)          # Push: turn
                        cf[base + 1] = max(cf[base + 1], warn * 0.1)  # Pull: preserve
                self._obstacle_cf = float(warn)

        return np.clip(cf, 0.0, 1.0)

    own_joints = False                 # --wire forward

    def _forward_by_joint(self, sensor_data, is_pulse, cf):
        """The same comparison, joint by joint: a servo moves towards its target, and goes on moving.

        expected movement = a * (target - angle) + b * last movement; a and b are learned per joint, every step.
        A climbing fibre fires when a movement misses that by more than twice the usual, and the more the more skilled
        the animal is (sensor_data['forward_model_gain'], developmental_schedule).
        """
        angle, target = (np.asarray(sensor_data[k], dtype=float) for k in ('joint_angles_by_motor', 'joint_targets'))
        f = self.__dict__.setdefault('_own', {'w': np.zeros((self.n_actuators, 2)), 'x': None, 'angle': angle, 'usual': np.full(self.n_actuators, np.nan)})
        moved = angle - f['angle']
        if f['x'] is not None:
            expected = np.sum(f['w'] * f['x'], axis=1)
            error = moved - expected
            if not self._weights_frozen:
                f['w'] += 0.1 * (error / (1e-6 + np.sum(f['x'] ** 2, axis=1)))[:, None] * f['x']
            size = error ** 2
            f['usual'] = np.where(np.isnan(f['usual']), size, f['usual'] + 0.002 * (size - f['usual']))
            self._prediction_error_mean = float(np.mean(np.abs(error)))
            f['z'] = error / np.sqrt(f['usual'] + 1e-14)
            if is_pulse:
                strength = np.clip((np.abs(f['z']) - 2.0) / 2.0, 0.0, 1.0) * 0.4 * float(sensor_data.get('forward_model_gain', 1.0))
                for j in range(self.n_actuators):
                    k = 2 * j + (1 if error[j] > 0 else 0)
                    if strength[j] > self.config.cf_threshold and k < self.n_pkc:
                        cf[k] = max(cf[k], strength[j])
        f['x'], f['angle'] = np.stack([target - angle, moved], axis=1), angle.copy()

    def _accumulate_forward_model(self, sensor_data: dict,
                                   is_pulse: bool, cf: np.ndarray):
        """
        Forward model: Efferenzkopie vs actual joint movement.

        Runs EVERY step to accumulate joint positions and motor commands.
        On pulse steps (step%50==25), computes prediction error and
        adapts forward gain. This fixes Issue #71 where the FM was
        unreachable behind the balance/velocity pulse gate.

        Biology: The inferior olive continuously compares efference copy
        (motor command) with reafference (sensory feedback). The error
        signal is the MOST informative input for cerebellar learning.
        Ref: Wolpert 1998, Miall & Wolpert 1996.
        """
        if self.own_joints:
            return self._forward_by_joint(sensor_data, is_pulse, cf)
        joint_pos = sensor_data.get('joint_positions', None)
        motor_cmd = sensor_data.get('motor_commands', None)

        if joint_pos is None or motor_cmd is None:
            return

        joint_pos = np.array(joint_pos[:self.n_actuators])
        motor_cmd = np.array(motor_cmd[:self.n_actuators])

        if not self._initialized:
            self._prev_joint_pos = joint_pos.copy()
            self._prev_motor_cmd = motor_cmd.copy()
            self._initialized = True
            return

        if is_pulse:
            # Actual joint movement since last pulse
            actual_delta = joint_pos - self._prev_joint_pos

            # Predicted delta from forward model
            predicted_delta = self._prev_motor_cmd * self._forward_gain

            # Prediction error per joint
            pred_error = actual_delta - predicted_delta

            # Adapt forward model (gradient descent on prediction error)
            gain_update = (self._forward_gain_lr * pred_error
                           * np.sign(self._prev_motor_cmd))
            if not self._weights_frozen:
                self._forward_gain += gain_update
                self._forward_gain = np.clip(self._forward_gain, 0.001, 0.5)

            # Convert per-joint prediction error to per-PkC CF signal
            n_legs = 4
            jpleg = self.n_actuators // n_legs
            for j in range(min(self.n_actuators, n_legs * jpleg)):
                err_mag = abs(pred_error[j])
                cf_strength = np.clip(err_mag / 0.05, 0.0, 1.0) * 0.4

                if cf_strength > self.config.cf_threshold:
                    push_idx = j * 2
                    pull_idx = push_idx + 1
                    if pred_error[j] > 0:
                        if pull_idx < self.n_pkc:
                            cf[pull_idx] = max(cf[pull_idx], cf_strength)
                    else:
                        if push_idx < self.n_pkc:
                            cf[push_idx] = max(cf[push_idx], cf_strength)

            self._prediction_error_mean = float(np.mean(np.abs(pred_error)))

        # Always update state for next pulse
        self._prev_joint_pos = joint_pos.copy()
        self._prev_motor_cmd = motor_cmd.copy()

    def get_forward_model_stats(self) -> dict:
        """Stats for logging and debugging."""
        return {
            'prediction_error': self._prediction_error_mean,
            'terrain_error': self._terrain_error_mean,
            'vestibular_error': self._vestibular_error,
            'angular_accel': self._angular_accel_ema.tolist(),
            'forward_gain_mean': float(np.mean(self._forward_gain)),
            'forward_gain_std': float(np.std(self._forward_gain)),
            'navigation_cf': self._navigation_cf,
            'steering_gain_correction': self._steering_gain_correction,
            'heading_gain': self._heading_gain,
            'obstacle_cf': self._obstacle_cf,
        }

    def update_vestibular_gain(self, drift_estimate: float, cycles_completed: int):
        """Cerebellar adaptation of the vestibulospinal reflex gain.

        Learns BOTH the magnitude AND the sign of the gain correction.
        This matches the biological flocculus, which calibrates VOR/VSR by
        adjusting both how strong AND in which direction the reflex acts.

        The key insight: we cannot assume the hardwired reflex circuitry
        points in the "right" direction for any particular body. In a
        young animal (or new robot body), the sign of the motor response
        might fight the drift instead of opposing it. Real cerebella
        handle this by having signed PkC weights that can flip the reflex
        phase if needed (Miles & Lisberger 1981 on VOR phase inversion).

        Algorithm (per gait cycle):
            1. Measure mean drift over last 10+ cycles (cumulative error).
            2. Probe whether recent gain changes helped or hurt:
               - If |mean_drift| got worse after we raised gain → wrong sign.
               - If |mean_drift| got better after we raised gain → right sign.
            3. Adjust gain in the direction that reduces drift.

        Args:
            drift_estimate: Mean yaw_rate over the last gait cycle (rad/s).
            cycles_completed: Total completed cycles from Mogli.
        """
        if cycles_completed <= 0:
            return

        # Only update on a new cycle (Mogli calls every step)
        if drift_estimate == self._prev_drift_estimate:
            return
        self._prev_drift_estimate = drift_estimate

        # Slot into ring buffer
        self._drift_history[self._drift_history_idx] = drift_estimate
        self._drift_history_idx = (self._drift_history_idx + 1) % len(self._drift_history)
        if self._drift_history_idx == 0:
            self._drift_history_full = True

        n_valid = len(self._drift_history) if self._drift_history_full else self._drift_history_idx
        if n_valid < 10:
            return

        hist = self._drift_history if self._drift_history_full else self._drift_history[:n_valid]

        # Current error: mean |drift| over the window
        current_abs_drift = float(np.mean(np.abs(hist)))
        signed_mean_drift = float(np.mean(hist))

        # Track the previous error for gradient probe
        if not hasattr(self, '_prev_abs_drift'):
            self._prev_abs_drift = current_abs_drift
            self._prev_gain_direction = +1.0  # initial probe direction
            self._probe_step_counter = 0

        DEAD_BAND = 0.05  # rad/s averaged

        if current_abs_drift < DEAD_BAND:
            # Walking straight enough — gentle pull toward neutral.
            # We decay magnitude, not sign (sign of successful gain stays).
            decay = 0.002 * self._vestibular_gain_correction
            self._vestibular_gain_correction -= decay * np.sign(self._vestibular_gain_correction)
            self._vestibular_cf = 0.0
            self._prev_abs_drift = current_abs_drift
            return

        # === SIGN-PROBING GRADIENT DESCENT ===
        # We tweaked gain by _prev_gain_direction on the last update.
        # Did the drift get better or worse?
        drift_change = current_abs_drift - self._prev_abs_drift

        if drift_change > 0.02:
            # Drift got WORSE after our last change → we went the wrong way.
            # Flip probe direction and take a step that way.
            self._prev_gain_direction *= -1.0
            self._vestibular_cf = -1.0  # log: we flipped
        elif drift_change < -0.02:
            # Drift got BETTER → keep going in same direction.
            self._vestibular_cf = +1.0  # log: we continued
        else:
            # Drift unchanged — our step was too small to matter.
            # Keep direction, but log neutrality.
            self._vestibular_cf = 0.0

        # Step size scales with current error magnitude
        step_size = self._vestibular_gain_lr * min(1.0, current_abs_drift / 0.3)
        self._vestibular_gain_correction += self._prev_gain_direction * step_size

        # Signed bounds: can invert the reflex entirely if the hardwired
        # direction was wrong. Range [−3, +3] gives plenty of headroom.
        self._vestibular_gain_correction = float(
            np.clip(self._vestibular_gain_correction, -3.0, 3.0)
        )

        self._prev_abs_drift = current_abs_drift

    def get_vestibular_gain_correction(self) -> float:
        """Current multiplicative modifier on the vestibulospinal reflex gain.

        Returned to Mogli every step; Mogli applies it as:
            effective_gain = config.vestibular_gain * correction

        Starts at 1.0 (neutral). Grows when drift persists, shrinks when the
        system oscillates. This is the cerebellum's learned calibration of
        the hardwired brainstem reflex.
        """
        return self._vestibular_gain_correction

    def get_steering_gain_correction(self) -> float:
        """Get cerebellar VOR gain modifier.
        
        Positive = under-steering, increase VOR gain.
        Negative = over-steering, decrease VOR gain.
        Range: -0.5 to +0.5
        
        Usage in training loop:
            cb_mod = cerebellum.inferior_olive.get_steering_gain_correction()
            calibrated_steering = raw_vor_steering * (1.0 + cb_mod)
        """
        return self._steering_gain_correction


# ============================================================================
# CEREBELLAR LEARNING MODULE
# ============================================================================

class CerebellarLearning:
    """
    Cerebellar sensorimotor learning with biologically realistic architecture.

    Manages:
    1. Granule cell sparse coding (Golgi inhibition)
    2. Parallel fiber → Purkinje cell plasticity (LTD/LTP)
    3. Climbing fiber error signals (InferiorOlive)
    4. DCN output (tonic - PkC inhibition)
    5. Motor correction generation

    Population names used (defined by MuJoCoCreatureBuilder):
    - 'mossy_fibers' (= input neurons)
    - 'granule_cells'
    - 'golgi_cells'
    - 'purkinje_cells'
    - 'dcn'
    """

    def __init__(self, snn, n_actuators: int,
                 config: CerebellarConfig = None,
                 device: str = 'cpu'):
        self.snn = snn
        self.n_actuators = n_actuators
        self.config = config or CerebellarConfig()
        self.device = device

        # Auto-adjust PkC/DCN count to match actuators (2 per actuator: push/pull)
        needed = n_actuators * 2
        if self.config.n_purkinje != needed:
            self.config.n_purkinje = needed
            self.config.n_dcn = needed

        self.inferior_olive = InferiorOlive(n_actuators, self.config)

        # Population indices (set by builder)
        self._pop_grc: Optional[torch.Tensor] = None
        self._pop_goc: Optional[torch.Tensor] = None
        self._pop_pkc: Optional[torch.Tensor] = None
        self._pop_dcn: Optional[torch.Tensor] = None
        self._pop_mf: Optional[torch.Tensor] = None

        # PF→PkC weights (managed separately for biological accuracy)
        self._pf_pkc_weights: Optional[torch.Tensor] = None
        self._pf_pkc_mask: Optional[torch.Tensor] = None
        self._pf_eligibility: Optional[torch.Tensor] = None

        # Purkinje Multi-Compartment Layer (Level 14)
        self._pkc_layer: Optional[PurkinjeCompartmentLayer] = None

        # Golgi adaptation
        self._goc_threshold_bias: float = 0.0

        # GrC EMA spike rates
        self._grc_ema: Optional[torch.Tensor] = None
        self._ema_decay: float = 0.92

        # Last DCN output for compute_corrections
        self._last_dcn: Optional[np.ndarray] = None

        # DCN Rebound Burst state (Issue #104)
        # Track PkC inhibition level from previous step.
        # When inhibition drops (PkC stops firing after CF), DCN fires
        # a rebound burst — the biological mechanism for strong, 
        # time-locked motor corrections.
        # Ref: Gauck & Jaeger 2000, Aizenman & Bhatt 2003
        self._prev_pkc_inhibition: Optional[torch.Tensor] = None
        self._rebound_burst: Optional[torch.Tensor] = None
        self._rebound_decay = 0.7  # Burst decays over ~3 steps

        # Course zone state (29.11.2026, logbook #363), built lazily on the
        # first update with config.course_zone, because train_baby sets the
        # flag after construction.
        self._weights_frozen = False          # set by freeze_weights() (#376)
        self._frozen_checksum: Optional[int] = None
        self._course_w: Optional[torch.Tensor] = None
        self._course_mask: Optional[torch.Tensor] = None
        self._course_elig: Optional[torch.Tensor] = None
        self._course_ca: Optional[torch.Tensor] = None
        self._course_steer: float = 0.0

        # Stats for dashboard
        self.stats = {
            'grc_sparseness': 0.0,
            'cf_magnitude': 0.0,
            'pf_pkc_mean_weight': 0.0,
            'ltd_applied': 0.0,
            'ltp_applied': 0.0,
            'correction_magnitude': 0.0,
            'dcn_activity': 0.0,
            'dcn_rebound_strength': 0.0,
        }

        self._step = 0
        self.n_hidden = self.config.n_granule  # compat with llm_bridge

        # Accumulated LTD/LTP for logging (reset each read)
        self._ltd_acc = 0.0
        self._ltp_acc = 0.0

    def set_populations(self, mf_ids, grc_ids, goc_ids, pkc_ids, dcn_ids):
        """Called by builder after defining SNN populations."""
        self._pop_mf = mf_ids
        self._pop_grc = grc_ids
        self._pop_goc = goc_ids
        self._pop_pkc = pkc_ids
        self._pop_dcn = dcn_ids

        n_grc = len(grc_ids)
        n_pkc = len(pkc_ids)

        # PF→PkC: sparse random connectivity, Xavier-like init
        mask = torch.rand(n_grc, n_pkc, device=self.device) < self.config.pf_pkc_prob
        w_init = 0.5 / (self.config.pf_pkc_prob * n_grc) ** 0.5
        weights = torch.rand(n_grc, n_pkc, device=self.device) * w_init + w_init * 0.5
        self._pf_pkc_weights = weights * mask.float()
        self._pf_pkc_mask = mask
        self._pf_eligibility = torch.zeros(n_grc, n_pkc, device=self.device)

        self._grc_ema = torch.zeros(n_grc, device=self.device)

        # Initialize Purkinje multi-compartment layer
        pkc_cfg = PurkinjeConfig(
            n_neurons=n_pkc,
            tau_soma=15.0,
            tau_apical=80.0,   # Slow PF integration
            tau_basal=5.0,     # Fast CF response
            device=self.device,
        )
        self._pkc_layer = PurkinjeCompartmentLayer(pkc_cfg)

    cells_live, _usual_drive, _gaba = False, None, None      # --wire nuclei
    PKC_REST, PKC_DRIVE = 0.55, 0.25   # current of a Purkinje cell: about 25 Hz by itself, more or less with its drive
    DCN_REST, GABA = 0.35, 8.0         # current of a nucleus cell: about 35 Hz by itself; what Purkinje spikes take away

    def wake_cells(self):
        """Give the Purkinje and nucleus cells of the network the connections the cerebellum computes with.

        Each Purkinje cell inhibits its own nucleus cell, as in the rate model; the nuclei reach the motor cortex
        (dentate, thalamus, cortex). The joint correction stays where it is, nothing goes to the legs twice.
        """
        snn = self.snn
        pre, post = snn._weight_indices if snn._weight_indices is not None else ([], [])
        self.cells_live = True
        if len(pre) and bool(torch.isin(pre, self._pop_dcn).any()):
            return                                         # a resumed brain has them already
        snn.neuron_types[self._pop_pkc] = -1.0
        new = [torch.stack([self._pop_pkc, self._pop_dcn])]
        weights = [torch.full((len(self._pop_pkc),), -1.0)]
        cortex = snn.populations.get('motor_hidden')
        if cortex is not None and len(cortex):
            source = self._pop_dcn[torch.randint(0, len(self._pop_dcn), (2 * len(cortex),))]
            new.append(torch.stack([source, cortex.repeat(2)]))
            weights.append(0.3 + 0.3 * torch.rand(2 * len(cortex)))
        idx, w = torch.cat(new, 1).to(snn._weight_indices.device), torch.cat(weights).to(snn._weight_values)
        snn._weight_indices = torch.cat([snn._weight_indices, idx], 1)
        snn._weight_values = torch.cat([snn._weight_values, w])
        snn._eligibility = torch.cat([snn._eligibility, torch.zeros_like(w)])
        snn._rebuild_sparse_weights()

    def _fired(self, creature):
        return creature._accumulated_spikes[self._pop_pkc].float() / creature.SNN_SUBSTEPS

    def _drive_cells(self, pkc_graded, fired):
        """pkc_graded: drive of each Purkinje cell in the rate model; fired: its spikes in the network, per ms.

        The drive is taken against its own usual size (mean over all cells, some 20 s), as it is tiny and grows
        with learning. The inhibition outlasts the spike: a trace of about 50 ms.
        """
        now = float(pkc_graded.mean())
        self._usual_drive = now if self._usual_drive is None else self._usual_drive + 1e-4 * (now - self._usual_drive)
        self._gaba = fired if self._gaba is None else self._gaba + 0.04 * (fired - self._gaba)
        pkc = self.PKC_REST + self.PKC_DRIVE * (pkc_graded / max(self._usual_drive, 1e-6) - 1.0).clamp(-1.0, 2.0)
        self.snn.cell_current = (torch.cat([self._pop_pkc, self._pop_dcn]),
                                 torch.cat([pkc, self.DCN_REST - self.GABA * self._gaba]).to(self.snn.dtype))

    def update(self, creature, sensor_data: dict):
        """
        One cerebellar learning step. Called after SNN.step().

        1. Read GrC spikes, update EMA
        2. Adapt GoC threshold for sparseness
        3. Compute PkC activity via PF→PkC
        4. Compute CF signal from sensor errors
        5. Apply LTD/LTP to PF→PkC weights
        6. Compute DCN output
        """
        if self._pop_grc is None:
            return

        self._step += 1

        # 1. GrC spike rates (accumulated across all substeps)
        # creature._accumulated_spikes sums spikes over 6 substeps
        if hasattr(creature, '_accumulated_spikes') and creature is not None:
            grc_spikes = creature._accumulated_spikes[self._pop_grc]
        else:
            grc_spikes = self.snn.spikes[self._pop_grc].float()
        # Normalize by substep count for rate
        grc_rates = grc_spikes / max(getattr(creature, 'SNN_SUBSTEPS', 6), 1)
        self._grc_ema = self._ema_decay * self._grc_ema + (1 - self._ema_decay) * grc_rates

        # 2. Golgi sparseness control
        # Threshold 0.01: counts GrC that fired recently (within ~10 steps)
        # With substep normalization, a GrC firing 1/6 substeps gives rate ~0.17,
        # EMA with decay 0.92 accumulates to ~0.013 after one step.
        active_frac = (self._grc_ema > 0.01).float().mean().item()
        self.stats['grc_sparseness'] = active_frac

        sp_err = active_frac - self.config.target_grc_sparseness
        # Proportional-Integral controller for sparseness
        # P-term: immediate correction
        # I-term: accumulated bias — BIDIRECTIONAL (was one-way, killed GrC)
        #   If too active (sp_err > 0): raise threshold to suppress
        #   If too quiet (sp_err < 0): lower threshold to reactivate
        self._goc_threshold_bias += sp_err * self.config.golgi_adaptation_rate
        self._goc_threshold_bias = max(-0.5, min(2.0, self._goc_threshold_bias))  # clamp range
        p_term = sp_err * 1.0  # moderate proportional response (was 2.0, too reactive)
        i_term = self._goc_threshold_bias * self.config.golgi_gain
        # Base threshold 0.5 + adaptive component (can go below 0.5 to reactivate GrC)
        new_thr = max(0.1, 0.5 + p_term + i_term)  # floor at 0.1 (never fully disable threshold)
        self.snn._thresholds[self._pop_grc] = new_thr
        self.stats['grc_threshold'] = float(new_thr)

        # 3. PkC via Multi-Compartment (Level 14)
        #    Apical = Parallel Fiber input (weighted GrC rates)
        #    Basal = Climbing Fiber error signal
        pf_rates = self._grc_ema
        pf_to_pkc = pf_rates @ self._pf_pkc_weights  # [n_pkc] — apical input

        # 4. Climbing fiber signal (basal input)
        cf = self.inferior_olive.compute_cf_signal(sensor_data)
        cf_t = torch.tensor(cf, device=self.device, dtype=torch.float32)
        self.stats['cf_magnitude'] = float(cf_t.abs().mean())

        # 5. Step Purkinje compartment layer
        #    apical integrates PF slowly, basal responds to CF fast
        #    calcium spike triggered by CF gates LTD
        self._pkc_layer.step(pf_input=pf_to_pkc, cf_input=cf_t)

        # Per-cell record for the training log (observation only): spike counts
        # since the last export_cell_state() call, last CF and PF input.
        _sp = self._pkc_layer.spikes.detach().float()
        _cs = self._pkc_layer.complex_spike.detach().float()
        if getattr(self, '_rec_simple', None) is None or self._rec_simple.shape != _sp.shape:
            self._rec_simple = torch.zeros_like(_sp)
            self._rec_complex = torch.zeros_like(_cs)
            self._rec_steps = 0
        self._rec_simple += _sp
        self._rec_complex += _cs
        self._rec_steps += 1
        self._rec_cf = cf_t.detach().clone()
        self._rec_pf = pf_to_pkc.detach().clone()

        # 6. Eligibility traces (PF activity)
        self._pf_eligibility = (self._pf_eligibility * self.config.eligibility_decay +
                                pf_rates.unsqueeze(1) * self._pf_pkc_mask.float())

        # 7. LTD/LTP — gated by dendritic calcium (not raw CF)
        #    Calcium persists ~12 steps after CF → wider learning window
        #    This is biologically more accurate than binary CF gating
        ltd_gate = self._pkc_layer.get_ltd_gate()  # [n_pkc], 0..2
        cf_silent = (ltd_gate < 0.05).float()       # No recent CF

        # LTD: calcium x eligibility (dendritic computation)
        ltd = self._pf_eligibility * ltd_gate.unsqueeze(0)
        # LTP: no calcium x eligibility (consolidation)
        ltp = self._pf_eligibility * cf_silent.unsqueeze(0)

        # DA modulation (Level 15: reward → DA → LTP↑, LTD↓)
        # Biology: DA from VTA signals reward. High DA:
        #   - Boosts LTP: consolidate patterns that produced reward
        #   - Suppresses LTD: don't erase patterns that worked
        # Low DA (no reward): normal error correction dominates
        da_level = 0.0
        if hasattr(self.snn, 'neuromod_levels'):
            da_level = self.snn.neuromod_levels.get('da', 0.0)

        # LTP boost: da=0 → 1.0x, da=1.0 → 2.0x (reward doubles consolidation)
        ltp_da_mod = 1.0 + da_level * self.config.da_ltp_modulation
        # LTD suppression: da=0 → 1.0x, da=1.0 → 0.5x (reward halves error correction)
        ltd_da_mod = 1.0 - da_level * self.config.da_ltd_suppression
        ltd_da_mod = max(0.1, ltd_da_mod)  # never fully disable LTD

        dw = -self.config.ltd_rate * ltd_da_mod * ltd + self.config.ltp_rate * ltp_da_mod * ltp

        self.stats['da_level'] = da_level
        self.stats['ltp_da_mod'] = ltp_da_mod
        self.stats['ltd_da_mod'] = ltd_da_mod
        if not self._weights_frozen:
            self._pf_pkc_weights = (self._pf_pkc_weights + dw).clamp(0.0, 2.0)
            self._pf_pkc_weights *= self._pf_pkc_mask.float()

        self._ltd_acc += float(ltd.sum())
        self._ltp_acc += float(ltp.sum())
        self.stats['ltd_applied'] = self._ltd_acc
        self.stats['ltp_applied'] = self._ltp_acc
        self.stats['pf_pkc_mean_weight'] = float(
            self._pf_pkc_weights.sum() / max(1, self._pf_pkc_mask.sum()))

        # 7b. Course zone (logbook #363), off by default.
        if bool(getattr(self.config, 'course_zone', False)):
            self._update_course(pf_rates, sensor_data)

        # 8. DCN output: tonic - PkC inhibition + REBOUND BURST
        #
        # v0.5.0 (Issue #104): DCN Rebound Burst Detection
        # ================================================
        # The v0.4.x model used: DCN = tonic - PkC_graded
        # This produced continuous, weak corrections (~0.01-0.03).
        #
        # Real DCN neurons (Gauck & Jaeger 2000, Aizenman & Bhatt 2003)
        # fire POST-INHIBITORY REBOUND BURSTS when PkC inhibition is
        # released. The burst is 5-10x stronger than tonic firing and
        # precisely time-locked to the climbing fiber signal.
        #
        # Mechanism:
        #   1. CF fires → PkC calcium spike → strong PkC inhibition
        #   2. Calcium decays → PkC inhibition drops
        #   3. DCN rebounds: fires BURST (not just returns to tonic)
        #   4. Burst = strong correction signal, naturally time-locked
        #
        # The rebound is driven by T-type calcium channels in DCN
        # neurons (de-inactivated by hyperpolarization from PkC).
        # With Izhikevich LTS params (a=0.03, b=0.25, c=-52, d=0),
        # this happens automatically in the SNN dynamics. But we also
        # detect it explicitly here for the correction computation,
        # because the SNN step() output is binary spikes — we need
        # graded corrections.
        #
        # Ref: Gauck & Jaeger 2000 — DCN rebound from PkC inhibition
        # Ref: Aizenman & Bhatt 2003 — Post-inhibitory rebound in DCN
        pkc_state = self._pkc_layer.get_compartment_state()
        # Graded PkC output: combine apical (PF drive) + calcium (CF drive)
        # Calcium is the key differentiator — it's high only where CF fires
        if getattr(self.config, 'output_mode', 'legacy') == 'pf':
            # Learned part only (#324). Without the calcium and soma terms the
            # climbing fibre no longer kicks the DCN; it only teaches.
            pkc_graded = pkc_state['apical'].abs()
        else:
            pkc_graded = (pkc_state['apical'].abs() * 0.3 +
                          pkc_state['calcium'] * 0.5 +
                          self._pkc_layer.activity * 0.2)
        # Normalize to 0..1 range
        pkc_graded = pkc_graded.clamp(0.0, 1.5) / 1.5

        if self.cells_live and hasattr(creature, '_accumulated_spikes'):
            self._drive_cells(pkc_graded, self._fired(creature))

        # --- REBOUND BURST DETECTION ---
        # Detect when PkC inhibition DROPS (= CF-triggered calcium fading)
        # rebound = max(0, prev_inhibition - current_inhibition)
        # This is positive only when PkC just stopped inhibiting DCN.
        rebound = torch.zeros_like(pkc_graded)
        if self._prev_pkc_inhibition is not None:
            inhibition_drop = self._prev_pkc_inhibition - pkc_graded
            rebound = torch.clamp(inhibition_drop, 0.0, 1.0)

        # Accumulate rebound burst (persists ~3 steps, like real T-type Ca burst)
        if self._rebound_burst is None:
            self._rebound_burst = torch.zeros_like(pkc_graded)
        self._rebound_burst = self._rebound_burst * self._rebound_decay + rebound

        # Store current inhibition for next step
        self._prev_pkc_inhibition = pkc_graded.clone().detach()

        # DCN output: tonic - graded_inhibition + REBOUND_BURST
        # The rebound burst is the KEY difference from v0.4.x:
        # With burst gain=5.0, a 0.1 inhibition drop produces 0.5 burst
        # → push-pull difference of ~0.5 instead of ~0.01
        REBOUND_BURST_GAIN = 5.0
        dcn_out = (self.config.dcn_tonic
                   - pkc_graded * 0.8
                   + self._rebound_burst * REBOUND_BURST_GAIN)
        dcn_out = dcn_out.clamp(-1.0, 1.5)  # allow above 1.0 during burst

        self.stats['dcn_activity'] = float(dcn_out.abs().mean())
        self.stats['dcn_push_pull_diff'] = float(
            (dcn_out[0::2] - dcn_out[1::2]).abs().mean()) if len(dcn_out) > 1 else 0.0
        self.stats['dcn_rebound_strength'] = float(self._rebound_burst.abs().mean())
        self._last_dcn = dcn_out.detach().cpu().numpy()

        # PkC compartment stats for dashboard (reuse pkc_state from above)
        self.stats['pkc_calcium'] = float(pkc_state['calcium'].mean())
        self.stats['pkc_apical'] = float(pkc_state['apical'].mean())
        self.stats['pkc_complex_spikes'] = int(pkc_state['complex_spike'].sum())

        # Return dict for llm_bridge compatibility
        return {
            'loss': self.stats['cf_magnitude'],
            'grc_sparseness': self.stats['grc_sparseness'],
            'dcn_activity': self.stats['dcn_activity'],
        }

    def _update_course(self, pf_rates: torch.Tensor, sensor_data: dict):
        """Course zone: two Purkinje groups (0 = turn left, 1 = turn right).

        Same parallel fibres and the same LTD/LTP rule as the joint zones:
        a climbing fibre raises dendritic calcium, LTD weakens the parallel
        fibres that were active (eligibility), Purkinje drive falls, the DCN
        is disinhibited and that zone's output rises. LTP consolidates while
        the climbing fibre is silent. Output: steering command
        (DCN turn-left minus DCN turn-right) * course_gain, clipped to [-1, 1].
        """
        n_grc = pf_rates.shape[0]
        rule = self.config.course_rule
        if rule not in ('legacy', 'balanced'):
            raise ValueError(f"course_rule must be 'legacy' or 'balanced', got {rule!r}")
        if rule == 'balanced':
            self._learn_course_balanced(pf_rates, sensor_data)
            self._course_output(pf_rates)
            return
        if self._course_w is None or self._course_w.shape[0] != n_grc:
            mask = torch.rand(n_grc, 2, device=self.device) < self.config.pf_pkc_prob
            w_init = 0.5 / (self.config.pf_pkc_prob * n_grc) ** 0.5
            w = torch.rand(n_grc, 2, device=self.device) * w_init + w_init * 0.5
            self._course_mask = mask
            self._course_w = w * mask.float()
            self._course_elig = torch.zeros(n_grc, 2, device=self.device)
            self._course_ca = torch.zeros(2, device=self.device)
            if self._weights_frozen:          # just created, not learned
                self._frozen_checksum = self.weights_checksum()

        pulse = (self._step % 50 == 0)            # same cadence as the balance CF
        cf_l, cf_r = self.inferior_olive.course_cf(sensor_data, pulse)
        cf = torch.tensor([cf_l, cf_r], device=self.device, dtype=torch.float32)
        # Dendritic calcium: jumps with the climbing fibre, decays over ~12 steps
        self._course_ca = (self._course_ca * 0.85 + cf).clamp(0.0, 2.0)

        self._course_elig = (self._course_elig * self.config.eligibility_decay
                             + pf_rates.unsqueeze(1) * self._course_mask.float())
        lr = float(getattr(self.config, 'course_lr', 1.0))
        silent = (self._course_ca < 0.05).float()
        dw = (-self.config.ltd_rate * lr * self._course_elig * self._course_ca.unsqueeze(0)
              + self.config.ltp_rate * lr * self._course_elig * silent.unsqueeze(0))
        if not self._weights_frozen:
            self._course_w = ((self._course_w + dw).clamp(0.0, 2.0)) * self._course_mask.float()
        self.stats['course_cf_left'] = float(cf_l)
        self.stats['course_cf_right'] = float(cf_r)
        self._course_output(pf_rates)

    def _learn_course_balanced(self, pf_rates: torch.Tensor, sensor_data: dict):
        """Rule 'balanced' (#416): LTD per climbing-fibre spike, constant LTP in between."""
        c = self.config
        if self._course_w is None or self._course_w.shape[0] != pf_rates.shape[0]:
            # Both zones get the same fibres and weights, so their outputs cancel until
            # something is learned. Start in the middle of the range: weights can go both ways.
            n = pf_rates.shape[0]
            mask = (torch.rand(n, 1, device=self.device) < c.pf_pkc_prob).expand(n, 2).clone()
            w = (torch.rand(n, 1, device=self.device) + 0.5).expand(n, 2)
            self._course_mask = mask
            self._course_w = w * mask.float()
            self._course_elig = torch.zeros(n, 2, device=self.device)
            self._course_rng = np.random.default_rng(int(torch.randint(2 ** 31, (1,)).item()))
            if self._weights_frozen:          # just created, not learned
                self._frozen_checksum = self.weights_checksum()
        self._course_elig = (self._course_elig * c.eligibility_decay
                             + pf_rates.unsqueeze(1) * self._course_mask.float())
        if sensor_data.get('course_hold'):    # a manoeuvre with another gait, or lying down
            self.stats['course_cf_left'] = self.stats['course_cf_right'] = 0.0
            return
        p = np.array(self.inferior_olive.course_rates(sensor_data)) * c.course_dt
        cells = int(c.course_cells)
        cf = self._course_rng.binomial(cells, np.minimum(p, 1.0)) / cells     # spikes per cell
        if not self._weights_frozen:
            rest = c.course_cf_rate * c.course_dt
            step = torch.from_numpy(rest - cf).to(self.device, torch.float32)
            dw = c.course_ltd * c.course_lr * self._course_elig * step.unsqueeze(0)
            self._course_w = (self._course_w + dw).clamp(0.0, 2.0) * self._course_mask.float()
        self.stats['course_cf_left'], self.stats['course_cf_right'] = float(cf[0]), float(cf[1])

    def _course_output(self, pf_rates: torch.Tensor):
        """Purkinje drive -> DCN -> steering command, the same for both rules."""
        drive = pf_rates @ self._course_w                       # [2]
        pkc = drive.clamp(0.0, 1.5) / 1.5
        dcn = self.config.dcn_tonic - pkc * 0.8
        gain = float(getattr(self.config, 'course_gain', 1.0))
        steer = float((dcn[0] - dcn[1]).item()) * gain
        self._course_steer = float(np.clip(steer, -1.0, 1.0))

        self.stats['course_err'] = float(self.inferior_olive._course_err)
        self.stats['course_steer'] = self._course_steer
        self.stats['course_drive_left'] = float(drive[0].item())
        self.stats['course_drive_right'] = float(drive[1].item())

    def get_course_steer(self) -> float:
        """Steering command from the course zone (0.0 when it is off)."""
        if not bool(getattr(self.config, 'course_zone', False)):
            return 0.0
        return float(self._course_steer)

    def compute_corrections(self, snn_controls: list,
                             upright: float = 1.0) -> np.ndarray:
        """
        DCN output → motor corrections for CPG blending,
        OR full motor commands in pure SNN mode (no CPG).

        Vestibular safety gate (Issue #68):
        Correction magnitude is scaled by upright value.
        If the creature is tilting (upright < 1.0), corrections
        are proportionally reduced. This prevents the cerebellum
        from amplifying instability — the biological equivalent
        of the vestibulo-cerebellar inhibition loop where
        vestibular nuclei suppress DCN output during falls.

        Ref: Pompeiano 1998 — Vestibulo-cerebellar interactions
        """
        if self._last_dcn is None:
            return np.zeros(self.n_actuators)

        ramp = min(1.0, self._step / max(1, self.config.snn_ramp_steps))
        mix = ramp * self.config.snn_mix_end

        # Vestibular gate: scale corrections by uprightness
        # Linear gate: upright=1.0 → 100%, upright=0.5 → 50%
        # (was squared: too aggressive on slopes where upright=0.95)
        # upright<0.3 → near-zero (creature is falling, don't interfere)
        vest_gate = max(0.0, min(1.0, upright))
        mix *= vest_gate

        corrections = np.zeros(self.n_actuators)
        dcn = self._last_dcn

        for j in range(self.n_actuators):
            push_idx = j * 2
            pull_idx = j * 2 + 1
            if push_idx < len(dcn) and pull_idx < len(dcn):
                corrections[j] = (dcn[push_idx] - dcn[pull_idx]) * mix
            elif push_idx < len(dcn):
                corrections[j] = dcn[push_idx] * mix

        if bool(getattr(self.config, 'attitude_only', False)):
            # #333: only the knees carry attitude-learned corrections
            # (Bittle order RF_sh, RF_kn, LF_sh, LF_kn, ...: knees = odd).
            corrections[0::2] = 0.0

        _hp = float(getattr(self.config, 'output_highpass_steps', 0.0))
        if _hp > 0.0:
            # DCN baseline adaptation: remove the slow per-joint offset, keep
            # what changes faster (the gait-locked part).
            if getattr(self, '_corr_baseline', None) is None:
                self._corr_baseline = corrections.copy()
            else:
                self._corr_baseline += (corrections - self._corr_baseline) / _hp
            corrections = corrections - self._corr_baseline

        _gain = float(getattr(self.config, 'output_gain', 1.0))
        if _gain != 1.0:
            corrections = corrections * _gain

        # Pure SNN mode: full range [-1, 1] (no CPG base to correct)
        # CPG mode: corrections up to ±0.5 (was ±0.3, too restrictive for terrain)
        if self.config.snn_mix_end > 0.4:  # heuristic: >40% = pure mode
            corrections = np.clip(corrections, -1.0, 1.0)
        else:
            corrections = np.clip(corrections, -0.5, 0.5)
        self.stats['correction_magnitude'] = float(np.abs(corrections).mean())
        self._last_corrections = np.asarray(corrections, dtype=float).copy()
        return corrections

    def export_cell_state(self) -> dict:
        """Per-cell cerebellar state for the training log.

        Spike counts are summed since the previous call and reset here. Values are
        copies; nothing is written back.
        """
        L = self._pkc_layer
        if L is None:
            return {}

        def f(t):
            return [round(float(x), 5) for x in t.detach().cpu().reshape(-1)]

        out = {'cb_pkc_soma': f(L.V_soma), 'cb_pkc_apical': f(L.V_apical),
               'cb_pkc_basal': f(L.V_basal), 'cb_pkc_calcium': f(L.calcium),
               'cb_pkc_threshold': float(L.config.v_threshold),
               'cb_pkc_complex_threshold': float(L.config.complex_spike_threshold),
               'cb_output_mode': str(getattr(self.config, 'output_mode', 'legacy'))}
        if getattr(self, '_rec_simple', None) is not None:
            out['cb_pkc_simple_count'] = [int(x) for x in self._rec_simple.cpu()]
            out['cb_pkc_complex_count'] = [int(x) for x in self._rec_complex.cpu()]
            out['cb_steps_since_record'] = int(self._rec_steps)
            out['cb_cf'] = f(self._rec_cf)
            out['cb_pf'] = f(self._rec_pf)
            self._rec_simple.zero_()
            self._rec_complex.zero_()
            self._rec_steps = 0
        if self._last_dcn is not None:
            out['cb_dcn'] = [round(float(x), 5) for x in np.asarray(self._last_dcn).reshape(-1)]
        rb = getattr(self, '_rebound_burst', None)
        if rb is not None:
            out['cb_rebound'] = f(rb)
        lc = getattr(self, '_last_corrections', None)
        if lc is not None:
            out['cb_corrections'] = [round(float(x), 6) for x in lc]
        return out

    def get_stats(self) -> dict:
        """Return stats for dashboard/logging. Resets LTD/LTP accumulators."""
        s = dict(self.stats)
        self._ltd_acc = 0.0
        self._ltp_acc = 0.0
        return s

    def reset_episode(self):
        """Reset per-episode state (called after creature falls/resets).
        
        IMPORTANT: We do NOT reset Golgi threshold/bias or GrC EMA.
        These represent learned network state that must persist across episodes.
        Resetting them causes oscillation: EMA=0 → threshold drops → burst →
        threshold spikes → GrC die → repeat every episode.
        
        We only reset:
        - Eligibility traces (episode-specific credit assignment)
        - PkC layer (compartment voltages)
        - Last DCN output (stale motor command)
        """
        if self._pf_eligibility is not None:
            self._pf_eligibility.zero_()
        # Do NOT zero _grc_ema — it's learned state, not episode state.
        # Instead, gently decay toward target sparseness level.
        if self._grc_ema is not None:
            # Soft reset: blend toward a baseline that matches target sparseness
            # This prevents the post-reset oscillation
            target_val = 0.015  # just above EMA threshold of 0.01
            self._grc_ema = self._grc_ema * 0.5 + target_val * 0.5
        if self._pkc_layer is not None:
            self._pkc_layer.reset()
        self._last_dcn = None
        # Reset rebound burst state (episode-specific)
        self._prev_pkc_inhibition = None
        self._rebound_burst = None

    def get_snn_mix(self) -> float:
        """Current SNN correction mixing level (0..snn_mix_end)."""
        ramp = min(1.0, self._step / max(1, self.config.snn_ramp_steps))
        return ramp * self.config.snn_mix_end

    def get_metrics_summary(self, window: int = 500) -> dict:
        """Metrics summary compatible with llm_bridge console logging."""
        return {
            'avg_loss': self.stats.get('cf_magnitude', 0.0),
            'avg_correction': self.stats.get('correction_magnitude', 0.0),
            'snn_mix': self.get_snn_mix(),
            'grc_sparseness': self.stats.get('grc_sparseness', 0.0),
            'pf_pkc_weight': self.stats.get('pf_pkc_mean_weight', 0.0),
            'dcn_activity': self.stats.get('dcn_activity', 0.0),
        }

    def freeze_weights(self):
        """Hold PF-PkC weights, course zone and the learned gains of the olive (#376)."""
        self._weights_frozen = True
        self.inferior_olive._weights_frozen = True
        self._frozen_checksum = self.weights_checksum()

    def weights_checksum(self) -> int:
        """CRC32 over everything the cerebellum learns."""
        olive = self.inferior_olive
        crc = zlib.crc32(np.asarray(olive._forward_gain, dtype=np.float64).tobytes())
        crc = zlib.crc32(np.float64(olive._heading_gain).tobytes(), crc)
        for t in (self._pf_pkc_weights, self._course_w):
            if t is not None:
                crc = zlib.crc32(t.detach().cpu().contiguous().numpy().tobytes(), crc)
        return crc

    def verify_frozen_weights(self):
        """Raise if a frozen value changed after all."""
        if self._weights_frozen and self.weights_checksum() != self._frozen_checksum:
            raise RuntimeError('frozen cerebellar weights have changed')

    def state_dict(self) -> dict:
        """Serialize for checkpoint."""
        sd = {
            'pf_pkc_weights': self._pf_pkc_weights.cpu() if self._pf_pkc_weights is not None else None,
            'pf_pkc_mask': self._pf_pkc_mask.cpu() if self._pf_pkc_mask is not None else None,
            'goc_threshold_bias': self._goc_threshold_bias,
            'step': self._step,
        }
        if self._pkc_layer is not None:
            sd['pkc_layer'] = self._pkc_layer.state_dict()
        return sd

    def load_state_dict(self, state: dict):
        """Restore from checkpoint: everything, or ValueError and nothing is changed."""
        if self._weights_frozen:
            raise RuntimeError('cerebellar weights are frozen; load them before freeze_weights()')
        current = self.state_dict()
        wrong = []

        def check(name, saved, own):
            if own is not None and saved is not None and tuple(saved.shape) != tuple(own.shape):
                wrong.append(f'{name} saved {tuple(saved.shape)}, expected {tuple(own.shape)}')

        for key in ('pf_pkc_weights', 'pf_pkc_mask'):
            if current[key] is not None and state.get(key) is None:
                wrong.append(f'{key} missing')
            check(key, state.get(key), current[key])
        for key, own in current.get('pkc_layer', {}).items():
            check(f'pkc_layer.{key}', state.get('pkc_layer', {}).get(key), own)
        if wrong:
            raise ValueError('cerebellum state does not fit: ' + '; '.join(wrong))

        if state.get('pf_pkc_weights') is not None:
            self._pf_pkc_weights = state['pf_pkc_weights'].to(self.device)
        if state.get('pf_pkc_mask') is not None:
            self._pf_pkc_mask = state['pf_pkc_mask'].to(self.device)
        self._goc_threshold_bias = state.get('goc_threshold_bias', 0.0)
        self._step = state.get('step', 0)
        if self._pkc_layer is not None and 'pkc_layer' in state:
            self._pkc_layer.load_state_dict(state['pkc_layer'])
