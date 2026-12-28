"""
MH-FLOCKE — World Model v0.4.1
========================================
Spiking world model with prediction error and dream-based consolidation.
"""

__version__ = "0.4.4"
__logbook__ = 104

import torch
import numpy as np
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
from collections import deque
from src.brain.snn_controller import SNNController, SNNConfig


@dataclass
class WorldModelConfig:
    """Configuration of the world model."""
    n_input: int = 20
    n_hidden: int = 500
    n_output: int = 10
    tau_base: float = 30.0
    learning_rate: float = 0.02
    prediction_window: int = 5
    device: str = 'cpu'


class SpikingWorldModel:
    """
    Spiking world model with LTC dynamics.
    Lernt: (sensor_t, action_t) → sensor_{t+1}
    """

    def __init__(self, config: WorldModelConfig):
        self.config = config
        self.device = config.device

        # Dimensionen
        n_sensors = config.n_output  # Sensor-Dimensionen
        n_motors = config.n_input - config.n_output  # Motor-Dimensionen
        self.n_sensors = n_sensors
        self.n_motors = max(n_motors, 1)

        # SNN as world model
        total = n_sensors + self.n_motors + config.n_hidden + config.n_output
        snn_config = SNNConfig(
            n_neurons=total,
            connectivity_prob=0.05,
            device=config.device,
        )
        self.snn = SNNController(snn_config)

        # Populationen
        idx = 0
        self._input_start = idx
        self._input_end = idx + n_sensors + self.n_motors
        idx = self._input_end

        self._hidden_start = idx
        self._hidden_end = idx + config.n_hidden
        idx = self._hidden_end

        self._output_start = idx
        self._output_end = idx + config.n_output

        # connections
        input_ids = torch.arange(self._input_start, self._input_end)
        hidden_ids = torch.arange(self._hidden_start, self._hidden_end)
        output_ids = torch.arange(self._output_start, self._output_end)

        self.snn.define_population('wm_input', input_ids)
        self.snn.define_population('wm_hidden', hidden_ids)
        self.snn.define_population('wm_output', output_ids)

        self.snn.connect_populations('wm_input', 'wm_hidden', prob=0.1, weight_range=(0.2, 0.8))
        self.snn.connect_populations('wm_hidden', 'wm_output', prob=0.1, weight_range=(0.2, 0.8))
        self.snn.connect_populations('wm_hidden', 'wm_hidden', prob=0.02, weight_range=(0.05, 0.3))

        # membrane potential of the output as an analogue signal
        self._prediction_history: deque = deque(maxlen=2000)

    readout = None                     # --wire prediction

    def enable_readout(self):
        """Read the hidden cells with a delta rule instead of the membrane potential of the output cells.

        said = sensors now + usual size of a change * (W @ trace of the hidden spikes); W learns from the difference.
        """
        n = self._hidden_end - self._hidden_start
        self.readout = {'W': torch.zeros(self.config.n_output, n + 1), 'trace': torch.zeros(n + 1),
                        'size': torch.zeros(self.config.n_output), 'seen': 0}

    def _read_out(self, sensors):
        r = self.readout
        r['trace'][:-1] = 0.95 * r['trace'][:-1] + self.snn.spikes[self._hidden_start:self._hidden_end].float().cpu()
        r['trace'][-1] = 1.0
        return sensors[:self.config.n_output].cpu() + r['size'] * (r['W'] @ r['trace'])

    def _learn_readout(self, sensors, came) -> float:
        """The part of the change that came unexpected: 0 = foreseen, 1 = as much as without any model."""
        r, n = self.readout, self.config.n_output
        change = came[:n].cpu() - sensors[:n].cpu()
        rate = max(0.001, 1.0 / (r['seen'] + 1))
        r['size'] = torch.sqrt((1 - rate) * r['size'] ** 2 + rate * change ** 2)
        r['seen'] += 1
        moves = r['size'] > 1e-7
        if not moves.any():
            return 0.0
        came_z = torch.where(moves, change / r['size'].clamp(min=1e-7), torch.zeros(n)).clamp(-5.0, 5.0)
        x = r['trace']
        error = came_z - torch.where(moves, r['W'] @ x, torch.zeros(n))
        r['W'] += 0.2 * torch.outer(error, x) / (1e-3 + x @ x)
        return float(min(2.0, (error[moves] ** 2).mean()))

    def predict(self, sensor_input: torch.Tensor,
                motor_command: torch.Tensor) -> torch.Tensor:
        """Prediction of the next sensor state."""
        n = self.snn.config.n_neurons

        # Input zusammenbauen
        snn_input = torch.zeros(n, device=self.device)
        s_len = min(len(sensor_input), self.n_sensors)
        m_len = min(len(motor_command), self.n_motors)
        snn_input[self._input_start:self._input_start + s_len] = sensor_input[:s_len] * 3.0
        snn_input[self._input_start + self.n_sensors:self._input_start + self.n_sensors + m_len] = motor_command[:m_len] * 3.0

        # SNN step
        self.snn.step(snn_input)

        if self.readout is not None:
            return self._read_out(sensor_input)

        # output: membrane potential of the output neurons, normalised
        V_out = self.snn.V[self._output_start:self._output_end]
        predicted = torch.sigmoid(V_out)

        return predicted

    def train_step(self, sensor_input: torch.Tensor,
                   motor_command: torch.Tensor,
                   actual_next_sensors: torch.Tensor) -> float:
        """Ein Trainingsschritt. Returns prediction_error."""
        predicted = self.predict(sensor_input, motor_command)
        if self.readout is not None:
            error = self._learn_readout(sensor_input, actual_next_sensors)
            self._prediction_history.append(error)
            return error

        # Prediction Error
        error = torch.mean((predicted - actual_next_sensors[:self.config.n_output]) ** 2).item()

        # R-STDP: Negative error as reward (less error = more reward)
        reward = -error * self.config.learning_rate * 10.0
        self.snn.apply_rstdp(reward_signal=reward)

        self._prediction_history.append(error)
        return error

    def get_prediction_error(self, sensor_input: torch.Tensor,
                              motor_command: torch.Tensor,
                              actual_next_sensors: torch.Tensor) -> float:
        """Prediction Error ohne Training."""
        predicted = self.predict(sensor_input, motor_command)
        error = torch.mean((predicted - actual_next_sensors[:self.config.n_output]) ** 2).item()
        return error

    def get_state(self) -> Dict:
        """Internal state."""
        return {
            'n_neurons': self.snn.config.n_neurons,
            'n_input': self.config.n_input,
            'n_hidden': self.config.n_hidden,
            'n_output': self.config.n_output,
            'mean_prediction_error': np.mean(self._prediction_history[-50:]) if self._prediction_history else 0.0,
        }


class DreamEngine:
    """
    Dream mode: offline learning by replay and hallucination.
    """

    def __init__(self, world_model: SpikingWorldModel,
                 creature_snn: SNNController):
        self.world_model = world_model
        self.creature_snn = creature_snn
        self._buffer = deque(maxlen=10000)

    def record_experience(self, sensor: torch.Tensor,
                           action: torch.Tensor,
                           reward: float):
        """Stores an experience in the replay buffer."""
        self._buffer.append((
            sensor.detach().cpu().clone(),
            action.detach().cpu().clone(),
            reward,
        ))

    def dream(self, n_steps: int = 100,
              replay_ratio: float = 0.7) -> Dict:
        """
        Dream phase: offline learning.
        replay_ratio of the steps are replay, the rest is hallucination.
        mean_prediction_error is measured on the replayed steps against the state that followed. A
        hallucinated step has nothing to compare with, so without a replayed step it is None (#461).
        """
        # The log reports the learning signal of the waking network. A dream calls apply_rstdp too, and
        # with --log-every 1000 every log line falls on a dream step, so its values were logged (#463).
        shown = ('_last_pe', '_last_reward_in', '_last_combined', '_last_modulator')
        awake = {k: getattr(self.creature_snn, k, 0.0) for k in shown}

        n_replay = 0
        n_hallucination = 0
        errors = []
        rewards = []

        buffer_size = len(self._buffer)
        n_sensors = self.world_model.n_sensors
        n_motors = self.world_model.n_motors

        for i in range(n_steps):
            use_replay = (buffer_size > 0 and
                          np.random.random() < replay_ratio)

            if use_replay:
                # Replay: repeat random experience
                idx = np.random.randint(0, buffer_size)
                sensor, action, reward = self._buffer[idx]
                sensor = sensor.to(self.world_model.device)
                action = action.to(self.world_model.device)

                # World model predicts next state
                predicted = self.world_model.predict(sensor[:n_sensors], action[:n_motors])

                # the creature SNN learns on the replay
                snn_input = torch.zeros(self.creature_snn.config.n_neurons,
                                        device=self.creature_snn.config.device)
                s_len = min(len(sensor), snn_input.shape[0])
                snn_input[:s_len] = sensor[:s_len] * 3.0
                self.creature_snn.step(snn_input)
                self.creature_snn.apply_rstdp(reward_signal=reward * 0.5)

                n_replay += 1
                rewards.append(reward)
                if idx + 1 < buffer_size:        # what really came next is stored: compare, same measure as train_step
                    after = self._buffer[idx + 1][0].to(predicted.device)[:self.world_model.config.n_output]
                    errors.append(torch.mean((predicted - after) ** 2).item())

            else:
                # Halluzination: World Model generiert
                fake_sensor = torch.randn(n_sensors, device=self.world_model.device) * 0.5
                fake_action = torch.randn(n_motors, device=self.world_model.device) * 0.5
                predicted = self.world_model.predict(fake_sensor, fake_action)

                # the SNN of the creature learns on imagined data
                snn_input = torch.zeros(self.creature_snn.config.n_neurons,
                                        device=self.creature_snn.config.device)
                p_len = min(len(predicted), snn_input.shape[0])
                snn_input[:p_len] = predicted[:p_len] * 3.0
                self.creature_snn.step(snn_input)

                n_hallucination += 1

        for k, v in awake.items():
            setattr(self.creature_snn, k, v)

        return {
            'n_replay_steps': n_replay,
            'n_hallucination_steps': n_hallucination,
            'mean_prediction_error': float(np.mean(errors)) if errors else None,
            'mean_reward': float(np.mean(rewards)) if rewards else 0.0,
        }

    def get_replay_buffer_size(self) -> int:
        """Number of stored experiences."""
        return len(self._buffer)

    def clear_buffer(self):
        """Empties the replay buffer."""
        self._buffer = deque(maxlen=10000)
