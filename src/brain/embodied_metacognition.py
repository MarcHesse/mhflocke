"""
MH-FLOCKE — Embodied Metacognition v0.4.1
=========================================
Self-assessment of confidence, learning progress, and integration level.

The integration level (field consciousness_level, c_level in the FLOG) is a checklist from 0 to 12
that shows how far the build has come. It is a heuristic of this project and no evidence of
consciousness. World model, body schema, emotions, drives, consistency and planner count as
present because they are always part of the build. Measured are only: accuracy of the world model
(levels 2 and 6), confidence of the body schema (5), number of behaviours (8) and of skills (9).
It is independent of the PCI.
"""

__version__ = "0.4.2"
__logbook__ = 108

import numpy as np
from typing import Dict, Optional, List
from collections import deque


class EmbodiedMetacognition:
    """
    Metacognition: the creature watches its own learning.
    
    Taken from the running system:
    - how good are my predictions? (accuracy of the world model)
    - how well do I know my body? (body schema)
    - am I still learning? (learning progress = trend of the fitness)
    - how many parts are running and working? (integration level)
    """

    # Window sizes for running averages
    ACCURACY_WINDOW = 50
    PROGRESS_WINDOW = 100

    def __init__(self):
        # tracked values
        self.world_model_accuracy = 0.5   # 0..1, how good the predictions are
        self.body_schema_confidence = 0.0  # 0..1, knowledge of the body
        self.learning_progress = 0.0       # -1..1, trend of the fitness
        self.consciousness_level = 0       # 0..12, integration level
        
        # History for trend calculation
        self._pe_history = deque(maxlen=self.ACCURACY_WINDOW)
        self._fitness_history = deque(maxlen=self.PROGRESS_WINDOW)
        self._confidence_history = deque(maxlen=50)
        
        # which modules are present
        self._modules_active = {
            'world_model': False,
            'body_schema': False,
            'emotions': False,
            'memory': False,
            'drives': False,
            'synaptogenesis': False,
            'theory_of_mind': False,
            'consistency': False,
        }
        
        self._step_count = 0
        
        # Level 8-12 Tracking
        self._behavior_count = 0      # number of different behaviours
        self._skill_count = 0         # number of learned skills

    def assess_situation(self, prediction_error: float,
                         body_anomaly: float,
                         body_confidence: float,
                         fitness: float = 0.0,
                         n_episodes: int = 0,
                         modules_active: Optional[dict] = None,
                         behavior_count: int = 0,
                         skill_count: int = 0) -> dict:
        """
        Assessment of the situation: how is the creature doing?
        
        Args:
            prediction_error: World Model PE (0..1+)
            body_anomaly: anomaly of the body schema (0..1+)
            body_confidence: confidence of the body schema (0..1)
            fitness: current fitness
            n_episodes: episodes in memory
            modules_active: which modules are present
            
        Returns:
            dict with confidence, completeness, learning_progress, consciousness_level
        """
        # update the state of the modules
        if modules_active:
            self._modules_active.update(modules_active)
        
        # Level 8-12 Tracking
        self._behavior_count = behavior_count
        self._skill_count = skill_count
        
        # === World Model Accuracy ===
        self._pe_history.append(prediction_error)
        avg_pe = np.mean(self._pe_history) if self._pe_history else 0.5
        self.world_model_accuracy = max(0, 1.0 - avg_pe * 3)  # prediction error -> accuracy
        
        # === Body Schema Confidence ===
        self.body_schema_confidence = body_confidence
        
        # === Learning progress (trend of the fitness) ===
        self._fitness_history.append(fitness)
        if len(self._fitness_history) >= 10:
            recent = list(self._fitness_history)
            half = len(recent) // 2
            old_avg = np.mean(recent[:half])
            new_avg = np.mean(recent[half:])
            self.learning_progress = float(np.clip(new_avg - old_avg, -1, 1))
        
        # === Confidence (situation-dependent) ===
        # "I understand this situation"
        confidence = (
            self.world_model_accuracy * 0.4 +
            self.body_schema_confidence * 0.3 +
            min(n_episodes / 100, 1.0) * 0.3  # experience
        )
        
        # === Completeness ===
        # share of the modules that are present
        active_count = sum(1 for v in self._modules_active.values() if v)
        completeness = active_count / max(len(self._modules_active), 1)
        
        # === Integration level ===
        self.consciousness_level = self._compute_consciousness_level()
        
        self._step_count += 1
        
        return {
            'confidence': round(float(confidence), 3),
            'completeness': round(float(completeness), 3),
            'learning_progress': round(self.learning_progress, 3),
            'consciousness_level': self.consciousness_level,
            'world_model_accuracy': round(self.world_model_accuracy, 3),
            'body_schema_confidence': round(self.body_schema_confidence, 3),
        }

    def should_explore(self) -> bool:
        """
        Should the creature explore?
        
        Yes, with high confidence and little learning progress
        (Schmidhuber: curiosity fades when there is nothing new to learn)
        """
        return (self.world_model_accuracy > 0.6 and 
                abs(self.learning_progress) < 0.05)

    def _compute_consciousness_level(self) -> int:
        """
        Integration level: a checklist, each step needs all steps below it.
        
        Level  0: nothing active
        Level  1: SNN and reflexes
        Level  2: world model, accuracy above 0.3 (measured)
        Level  3: emotions present
        Level  4: drives present
        Level  5: body schema, confidence above 0.2 (measured)
        Level  6: accuracy of the world model above 0.5 (measured)
        Level  7: six or more modules and the consistency check present
        Level  8: three or more behaviours shown (measured)
        Level  9: one or more skills learned (measured)
        Level 10: has dreamed
        Level 11: theory of mind present
        Level 12: language bridge present
        """
        m = self._modules_active
        
        if not any(m.values()):
            return 0
        
        level = 1  # SNN and reflexes
        
        # Level 2: world model
        if m.get('world_model') and self.world_model_accuracy > 0.3:
            level = 2
        else:
            return level
        
        # Level 3: emotions
        if m.get('emotions'):
            level = 3
        else:
            return level
        
        # Level 4: drives
        if m.get('drives'):
            level = 4
        else:
            return level
        
        # Level 5: body schema
        if m.get('body_schema') and self.body_schema_confidence > 0.2:
            level = 5
        else:
            return level
        
        # Level 6: good predictions
        if self.world_model_accuracy > 0.5:
            level = 6
        else:
            return level
        
        # Level 7: enough modules and the consistency check
        active_count = sum(1 for v in m.values() if v)
        if active_count >= 6 and m.get('consistency'):
            level = 7
        else:
            return level
        
        # Level 8: three or more different behaviours
        if m.get('behavior_planner') and self._behavior_count >= 3:
            level = 8
        else:
            return level
        
        # Level 9: at least one skill learned
        if self._skill_count >= 1:
            level = 9
        else:
            return level
        
        # Level 10: has dreamed
        if m.get('dream_engine'):
            level = 10
        else:
            return level
        
        # Level 11: theory of mind
        if m.get('theory_of_mind'):
            level = 11
        else:
            return level
        
        # Level 12: language bridge
        if m.get('language_bridge'):
            level = 12
        
        return level

    def get_state(self) -> dict:
        """For dashboard and log."""
        return {
            'world_model_accuracy': round(self.world_model_accuracy, 3),
            'body_schema_confidence': round(self.body_schema_confidence, 3),
            'learning_progress': round(self.learning_progress, 3),
            'consciousness_level': self.consciousness_level,
            'should_explore': self.should_explore(),
            'modules_active': dict(self._modules_active),
        }
