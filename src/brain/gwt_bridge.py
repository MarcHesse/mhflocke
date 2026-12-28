"""
MH-FLOCKE — Global Workspace v0.4.1
========================================
Module competition for attentional broadcast (Baars, 1988).
"""

__version__ = "0.4.2"
__logbook__ = 99

import torch
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class GWTBridgeConfig:
    """Configuration of the bridge between GWT and SNN."""
    n_neurons: int = 500_000
    n_modules: int = 4
    broadcast_strength: float = 0.5
    competition_method: str = 'softmax'  # 'softmax' or 'winner_takes_all'
    broadcast_duration: int = 10
    attention_decay: float = 0.95
    device: str = 'cpu'


class GWTModule:
    """A module that competes for the broadcast of the global workspace."""

    def __init__(self, name: str, n_neurons: int, device: str = 'cpu'):
        self.name = name
        self.n_neurons = n_neurons
        self.device = device

        self._signal = torch.zeros(n_neurons, device=device)
        self._salience = 0.0
        self._input_history: List[float] = []

    def compute_salience(self, input_signal: torch.Tensor) -> float:
        """
        Salience: strength of the signal combined with novelty.
        Strong or suddenly changed signals = high salience.
        """
        strength = input_signal.abs().mean().item()

        # novelty: how different is the signal from the last one?
        novelty = 0.0
        if self._input_history:
            novelty = abs(strength - self._input_history[-1])

        self._input_history.append(strength)
        if len(self._input_history) > 50:
            self._input_history = self._input_history[-50:]

        self._salience = 0.7 * strength + 0.3 * novelty
        return self._salience

    def get_broadcast_signal(self) -> torch.Tensor:
        """The signal that is broadcast if this module wins."""
        return self._signal.clone()

    def update(self, input_signal: torch.Tensor):
        """Updates the internal state."""
        n = min(len(input_signal), self.n_neurons)
        self._signal = torch.zeros(self.n_neurons, device=self.device)
        self._signal[:n] = input_signal[:n].to(self.device)


class GlobalWorkspaceBridge:
    """
    Connects the GWT with the multi-compartment SNN.

    Pro Step:
    1. Module aktualisieren
    2. Salienz-Wettbewerb
    3. Broadcast → Apikaler Kontext
    """

    def __init__(self, config: GWTBridgeConfig):
        self.config = config
        self.device = config.device

        self._modules: Dict[str, GWTModule] = {}
        self._broadcast_signal = torch.zeros(config.n_neurons, device=self.device)
        self._winning_module = ''
        self._broadcast_age = 0
        self._attention_map = torch.zeros(config.n_neurons, device=self.device)
        self._history: List[Dict] = []

        # Override
        self._override_module: Optional[str] = None
        self._override_remaining: int = 0

    def register_module(self, module: GWTModule):
        """Registers a GWT module."""
        self._modules[module.name] = module

    relative = False                   # --wire attention

    def _against_usual(self, name, strength, gain):
        """How far a module stands above its own usual strength, in its own usual spread; slow enough to dwell."""
        u = self.__dict__.setdefault('_usual', {}).setdefault(name, [strength, 0.0, 0.0, 0])
        u[3] += 1
        rate = max(0.001, 1.0 / u[3])
        u[0] += rate * (strength - u[0])
        u[1] += rate * ((strength - u[0]) ** 2 - u[1])
        z = (strength - u[0]) / (u[1] ** 0.5 + 1e-9) if u[1] > 1e-18 else 0.0
        u[2] += 0.05 * (min(5.0, max(0.0, z)) * gain - u[2])
        return u[2]

    def step(self, module_inputs: Dict[str, torch.Tensor], gains: Optional[Dict[str, float]] = None) -> Dict:
        """One step of the global workspace."""
        salience_scores = {}

        # 1. Module aktualisieren + Salienz berechnen
        for name, module in self._modules.items():
            if name in module_inputs:
                module.update(module_inputs[name])
                salience_scores[name] = module.compute_salience(module_inputs[name])
                if self.relative:
                    salience_scores[name] = self._against_usual(name, float(module_inputs[name].abs().mean()), (gains or {}).get(name, 1.0))
            else:
                salience_scores[name] = 0.0

        # 2. Wettbewerb
        if self._override_module and self._override_remaining > 0:
            winner = self._override_module
            self._override_remaining -= 1
        elif salience_scores:
            if self.relative:                              # the winner keeps the floor until another is clearly stronger
                winner = max(salience_scores, key=lambda n: salience_scores[n] + (0.2 if n == self._winning_module else 0.0))
            elif self.config.competition_method == 'winner_takes_all':
                winner = max(salience_scores, key=salience_scores.get)
            else:  # softmax
                names = list(salience_scores.keys())
                scores = torch.tensor([salience_scores[n] for n in names])
                if scores.sum() > 1e-8:
                    probs = torch.softmax(scores * 5.0, dim=0)
                    idx = torch.multinomial(probs, 1).item()
                    winner = names[idx]
                else:
                    winner = names[0] if names else ''
        else:
            winner = ''

        # 3. Broadcast-Signal
        if winner and winner in self._modules:
            new_signal = self._modules[winner].get_broadcast_signal()
            self._broadcast_signal = new_signal * self.config.broadcast_strength
            self._winning_module = winner
            self._broadcast_age = 0
        else:
            self._broadcast_age += 1

        # 4. attention map: broadcast with decay
        self._attention_map = (self.config.attention_decay * self._attention_map +
                               (1 - self.config.attention_decay) * self._broadcast_signal.abs())

        # 5. Broadcast decay over time
        if self._broadcast_age > self.config.broadcast_duration:
            self._broadcast_signal *= self.config.attention_decay

        # Historie
        entry = {
            'winning_module': winner,
            'salience_scores': dict(salience_scores),
            'broadcast_strength': self._broadcast_signal.abs().mean().item(),
        }
        self._history.append(entry)
        if len(self._history) > 200:
            self._history = self._history[-200:]

        return {
            'broadcast_signal': self._broadcast_signal.clone(),
            'winning_module': winner,
            'salience_scores': salience_scores,
            'attention_map': self._attention_map.clone(),
        }

    def get_apical_context(self) -> torch.Tensor:
        """Current apical context for the multi-compartment layer."""
        return self._broadcast_signal.clone()

    def get_attention_focus(self) -> str:
        """What is attention directed at?"""
        return self._winning_module

    def get_broadcast_history(self, n_steps: int = 50) -> List[Dict]:
        """The last N broadcast decisions."""
        return self._history[-n_steps:]

    def override_attention(self, module_name: str, duration: int = 10):
        """Erzwingt Aufmerksamkeit (willentliche Kontrolle)."""
        if module_name in self._modules:
            self._override_module = module_name
            self._override_remaining = duration
