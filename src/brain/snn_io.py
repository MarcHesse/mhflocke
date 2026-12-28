"""
MH-FLOCKE -- shared SNN input/output for simulation and hardware
================================================================
11.10.2026, logbook #318.

One definition of how sensor values become SNN input current and how output
spikes become joint corrections, used by BOTH the simulator (train_baby via
MuJoCoCreature, --snn-io hardware) and the Bittle hardware bridge
(scripts/bridge_bittle_wifi.py, _snn_step). Same idea as snn_builder (#159)
for the topology: sim and hardware cannot drift apart if they call the same
code.

Version 0.1.0 holds exactly the behaviour the Bittle bridge had (bridge 3.4):

  encode_hardware_bittle()
    19 input neurons, values put in DIRECTLY as current (no population code,
    no gain; snn_controller multiplies by 10 for Izhikevich):
      0-7   commanded joint angle, rad/pi + 0.5, clipped to [0, 1]
            (actuator order; the real Bittle reports no servo positions, so the
            bridge feeds back what it sent)
      8-9   sin, cos of the CPG phase, SIGNED (negative current is possible)
      10-12 pitch/90, roll/90, yaw/180 in degrees, clipped to [-1, 1], SIGNED
      13    upright = 1 - min(1, (|pitch| + |roll|) / 90)
      14-18 zero
    plus the tonic current on 'hidden', as before.

  decode_push_pull()
    push-pull difference of one step divided by substeps * half, clipped --
    identical to mujoco_creature.decode_motor_spikes(); kept here as its own
    copy so this module has no import back into src.body (no cycle).

  ramp()
    linear ramp to full correction. The bridge counts steps (200 steps at
    ~5 Hz = ~40 s); the simulator runs at 500 Hz, so it is given in seconds.

Version 0.2.0 (11.10.2026) adds one alternative input code, not yet used by
the bridge (a bridge switch follows once it proves itself in simulation):

  encode_unsigned_bittle()
    Same channels, but every value mapped to [0, 1] without loss: CPG sin/cos
    and pitch/roll/yaw via (v + 1) / 2, joints over the actuator range
    (+-2.6 rad, BITTLE_JOINT_RANGE_RAD) instead of rad/pi + 0.5. Reason,
    measured 11.10.2026 (logbook #322): with the raw code the cerebellum learns
    far less (PF->PkC 0.12 vs 0.52 in 50k). A signed value gives the single
    input neuron negative current for half the cycle, which silences it; and
    since the knee correction (stand 110 deg, trot ~60-134 deg) the knee
    channels sit at the clip of rad/pi + 0.5 (= +-90 deg) most of the time.
    The input neurons are the mossy fibres, so both starve the cerebellum.

Version 0.3.0 (11.10.2026) adds the ON/OFF code:

  encode_onoff_bittle()
    Rest = silence, both signs on separate neurons, no negative current.
    Channels 0-13 as encode_hardware_bittle but rectified at 0 (the bridge
    puts negative current on the signed channels, which only silences the
    neuron); channels 14-18, empty in the bridge code, carry the negative
    halves of the five signed channels: -sin, -cos, -pitch, -roll, -yaw.
    Reason, measured with scripts/probe_granule_phase.py (logbook #325): with
    the raw bridge code granule cells carry the gait phase (R^2 0.58), with
    the unsigned code they lose it entirely (0.00) although the mossy fibres
    carry it best (0.91). The unsigned code drives pitch/roll/yaw at rest with
    0.5 and upright with 1.0, so the granule cells follow that standing level
    and the phase modulation drowns in it.

Version 0.4.0 (17.10.2026) adds full_scale to decode_push_pull (default 1.0 =
unchanged). The decoder divides by substeps * half, i.e. full scale = every
push neuron spikes in every substep. Izhikevich output neurons reach about
one spike in five substeps even under very strong drive (measured,
scripts/probe_rstdp.py, logbook #340: decoded 0.20 at drive 10), so the
bridge's 0.3 rad maximum was in practice 0.06 rad. full_scale = 0.2 divides
by the reachable rate instead.

Known mismatch this module cannot remove: control rate. Hardware: the bridge
assumes dt = 0.2 s (~5 Hz) for its SNN step; the gait loop itself is reported
at ~50 Hz (logbook #306), so the real SNN step rate is still to be read from
the 'hz' field of a hardware telemetry.jsonl. Either way it is far below the
simulator's 500 Hz with 10 substeps. Anything time-dependent must be expressed
in seconds of body time, and SNN dynamics per body second are not comparable.
"""

__version__ = "0.5.0"     # module version (MAJOR.MINOR.PATCH)
#   0.5.0 (24.12.2026): add_range_channels(), optional ultrasonic input (Logbook #432).
__logbook__ = 321
__status__  = "neu"

import math
from typing import List, Optional, Sequence

import numpy as np
import torch

# Constants of the Bittle bridge (bridge_bittle_wifi.py 3.4)
BITTLE_HW_SUBSTEPS = 6          # _SNN_SUBSTEPS
BITTLE_HW_MAX_CORR = 0.3        # _SNN_MAX_CORR, radians
BITTLE_HW_RAMP_STEPS = 200      # _SNN_RAMP_STEPS
BITTLE_HW_STEP_S = 0.2          # bridge loop period, approximate
BITTLE_HW_RAMP_S = BITTLE_HW_RAMP_STEPS * BITTLE_HW_STEP_S   # ~40 s
BITTLE_JOINT_RANGE_RAD = 2.6    # actuator ctrlrange half-width in bittle.xml


def upright_hw(pitch_deg: float, roll_deg: float) -> float:
    """Upright measure of the bridge: 1 - min(1, (|pitch| + |roll|) / 90)."""
    return 1.0 - min(1.0, (abs(pitch_deg) + abs(roll_deg)) / 90.0)


def encode_hardware_bittle(snn, joints_rad: Sequence[float],
                           cpg_sin: float, cpg_cos: float,
                           pitch_deg: float, roll_deg: float, yaw_deg: float,
                           tonic_default: float = 0.0) -> torch.Tensor:
    """SNN input current exactly as bridge_bittle_wifi._snn_step built it (3.4).

    tonic_default: value used if the SNN has no _hidden_tonic_current; the
    bridge used 0.0. Returns a float32 tensor of length n_neurons on the CPU
    (as the bridge did).
    """
    n = snn.config.n_neurons
    snn_input = torch.zeros(n)
    for i, j in enumerate(list(joints_rad)[:8]):
        snn_input[i] = max(0.0, min(1.0, float(j) / math.pi + 0.5))
    snn_input[8] = float(cpg_sin)
    snn_input[9] = float(cpg_cos)
    snn_input[10] = max(-1.0, min(1.0, pitch_deg / 90.0))
    snn_input[11] = max(-1.0, min(1.0, roll_deg / 90.0))
    snn_input[12] = max(-1.0, min(1.0, yaw_deg / 180.0))
    snn_input[13] = upright_hw(pitch_deg, roll_deg)

    tonic = getattr(snn, '_hidden_tonic_current', tonic_default)
    if tonic > 0:
        hid_pop = snn.populations.get('hidden')
        if hid_pop is not None:
            snn_input[hid_pop] += tonic
    return snn_input


def _u01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def encode_unsigned_bittle(snn, joints_rad: Sequence[float],
                           cpg_sin: float, cpg_cos: float,
                           pitch_deg: float, roll_deg: float, yaw_deg: float,
                           gain: float = 1.0,
                           joint_range_rad: float = BITTLE_JOINT_RANGE_RAD,
                           tonic_default: float = 0.0) -> torch.Tensor:
    """Like encode_hardware_bittle, but every channel in [0, 1] (see module doc).

    gain multiplies all 14 channels; 1.0 keeps the bridge's current scale
    (a channel at 1.0 gives the same current as before).
    """
    n = snn.config.n_neurons
    snn_input = torch.zeros(n)
    rng = max(1e-6, float(joint_range_rad))
    for i, j in enumerate(list(joints_rad)[:8]):
        snn_input[i] = gain * _u01((float(j) / rng + 1.0) * 0.5)
    snn_input[8] = gain * _u01((float(cpg_sin) + 1.0) * 0.5)
    snn_input[9] = gain * _u01((float(cpg_cos) + 1.0) * 0.5)
    snn_input[10] = gain * _u01((pitch_deg / 90.0 + 1.0) * 0.5)
    snn_input[11] = gain * _u01((roll_deg / 90.0 + 1.0) * 0.5)
    snn_input[12] = gain * _u01((yaw_deg / 180.0 + 1.0) * 0.5)
    snn_input[13] = gain * upright_hw(pitch_deg, roll_deg)

    tonic = getattr(snn, '_hidden_tonic_current', tonic_default)
    if tonic > 0:
        hid_pop = snn.populations.get('hidden')
        if hid_pop is not None:
            snn_input[hid_pop] += tonic
    return snn_input


def encode_onoff_bittle(snn, joints_rad: Sequence[float],
                        cpg_sin: float, cpg_cos: float,
                        pitch_deg: float, roll_deg: float, yaw_deg: float,
                        gain: float = 1.0,
                        tonic_default: float = 0.0) -> torch.Tensor:
    """ON/OFF code: rest = silence, both signs on separate neurons (module doc).

    gain 1.0 = bridge current scale (a full-scale channel gives the same
    current as in encode_hardware_bittle).
    """
    n = snn.config.n_neurons
    snn_input = torch.zeros(n)
    for i, j in enumerate(list(joints_rad)[:8]):
        snn_input[i] = gain * _u01(float(j) / math.pi + 0.5)
    signed = (float(cpg_sin), float(cpg_cos),
              max(-1.0, min(1.0, pitch_deg / 90.0)),
              max(-1.0, min(1.0, roll_deg / 90.0)),
              max(-1.0, min(1.0, yaw_deg / 180.0)))
    for k, v in enumerate(signed):
        snn_input[8 + k] = gain * max(0.0, v)       # ON half: channels 8-12
        snn_input[14 + k] = gain * max(0.0, -v)     # OFF half: channels 14-18
    snn_input[13] = gain * upright_hw(pitch_deg, roll_deg)

    tonic = getattr(snn, '_hidden_tonic_current', tonic_default)
    if tonic > 0:
        hid_pop = snn.populations.get('hidden')
        if hid_pop is not None:
            snn_input[hid_pop] += tonic
    return snn_input


RANGE_CENTRES_M = (0.15, 0.30, 0.60, 1.20)
RANGE_WIDTH = 0.5              # standard deviation in natural-log units


def add_range_channels(snn_input: torch.Tensor, distance_m: float, first: int) -> None:
    """Ultrasonic distance on four neurons, each tuned to one distance (#432). In place.

    Range tuning on a logarithmic axis, as in the delay-tuned neurons of echolocating bats.
    Nothing in range (4 m) leaves all four silent.
    """
    x = math.log(max(0.02, float(distance_m)))
    for k, c in enumerate(RANGE_CENTRES_M):
        snn_input[first + k] = math.exp(-(x - math.log(c)) ** 2 / (2.0 * RANGE_WIDTH ** 2))


def decode_push_pull(spike_counts: torch.Tensor, n_per_joint: int,
                     substeps: int, full_scale: float = 1.0) -> List[float]:
    """Push-pull vote per joint; identical to decode_motor_spikes() at full_scale 1.0.

    full_scale: spike fraction per substep that counts as a full correction
    (1.0 = one spike per substep, unchanged; 0.2 = reachable for Izhikevich).
    """
    controls = []
    half = max(1, n_per_joint // 2)
    fs = max(1e-6, float(full_scale))
    for j in range(0, len(spike_counts), n_per_joint):
        push = spike_counts[j:j + half].sum().item()
        pull = spike_counts[j + half:j + n_per_joint].sum().item()
        total = push + pull
        if total > 0:
            ctrl = (push - pull) / (substeps * half * fs)
        else:
            ctrl = 0.0
        controls.append(np.clip(ctrl, -1.0, 1.0))
    return controls


def ramp(step: Optional[int] = None, ramp_steps: Optional[int] = None,
         t_s: Optional[float] = None, ramp_s: Optional[float] = None) -> float:
    """Linear ramp 0 -> 1, either by steps (bridge) or by seconds (simulator)."""
    if t_s is not None and ramp_s is not None:
        return min(1.0, max(0.0, float(t_s)) / max(1e-9, float(ramp_s)))
    if step is not None and ramp_steps is not None:
        return min(1.0, step / max(1, ramp_steps))
    return 1.0
