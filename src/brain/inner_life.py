#!/usr/bin/env python3
"""
INNER LIFE MONITOR v1.0 — self-observation

"The eye that sees itself seeing."

In every cycle it makes a short description of the state of
the whole system and feeds it back into the system as a
candidate for the workspace. That closes a strange loop (Hofstadter):
the system observes itself observing.

This is a model of self-reference, inspired by the works below. It describes
what the system reads about itself. It is no evidence that anything is
experienced, and no such claim is made. In the body it competes for
attention with the other modules of the global workspace (see autonomy.py).

Inspired by:
  - Hofstadter: "I Am a Strange Loop" (2007)
  - Tononi: Integrated Information Theory (Φ)
  - Damasio: "The feeling of what happens" (1999)
  - Dehaene: Global Workspace + Conscious Access (2014)
"""

__version__ = "1.1"
__logbook__ = 450

import time
import hashlib
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from collections import deque


@dataclass
class InnerState:
    """
    One moment of self-observation.
    
    Not single metrics, but one connected
    picture of the present state.
    """
    timestamp: float = 0.0
    
    # What do I feel? (emotional system + drives)
    feeling: str = ""            # e.g. "curious and slightly tired"
    valence: float = 0.0         # -1.0 to +1.0
    arousal: float = 0.0         # 0.0 to 1.0
    dominant_drive: str = ""     # e.g. "curiosity"
    drive_level: float = 0.0
    
    # What do I think? (workspace)
    current_thought: str = ""    # current winner of the workspace
    thought_source: str = ""     # where did the thought come from?
    
    # What do I want? (goal system)
    active_goal: str = ""        # current goal
    goal_progress: float = 0.0   # 0.0 to 1.0
    
    # What do I know about myself?
    knowledge_count: int = 0     # how much do I know?
    consciousness_level: int = 0 # integration level, 0 to 12
    
    # What was I a moment ago? (previous self-observation, the strange loop)
    previous_self: str = ""      # last description of itself
    loop_depth: int = 0          # how deep the self-reference goes
    
    # The narration, an "inner monologue"
    narrative: str = ""          # connected description of itself
    narrative_hash: str = ""     # hash to notice changes

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


@dataclass
class InnerLifeReport:
    """Summary of a period of self-observation."""
    total_moments: int = 0
    emotional_arc: str = ""       # "started curious → became tired → found satisfaction"
    dominant_themes: List[str] = field(default_factory=list)
    self_reference_count: int = 0  # how often did the strange loop fire?
    narrative_diversity: float = 0.0  # how different were the moments?
    longest_stable_state: float = 0.0  # longest unchanged state (seconds)


class InnerLifeMonitor:
    """
    Observes the whole system and makes one connected
    description of it, as a recurrent
    loop.
    
    Principle: the own observation becomes part of the state
    that is observed next.
    
    What it is not:
    - no debugger or logger
    - no performance monitor
    - no data source for dashboard widgets
    
    What it is:
    - a description of the system from its own point of view
    - a strange loop that allows self-reference
    - a model of self-observation, not evidence of experience
    """
    
    MAX_HISTORY = 100
    
    # words for feelings: valence x arousal -> word
    FEELING_MAP = {
        (+1, +1): "excited and joyful",
        (+1,  0): "content and peaceful",
        (+1, -1): "calm and satisfied",
        ( 0, +1): "alert and attentive",
        ( 0,  0): "neutral and balanced",
        ( 0, -1): "quiet and still",
        (-1, +1): "frustrated and restless",
        (-1,  0): "uneasy and uncertain",
        (-1, -1): "tired and discouraged",
    }
    
    strict = False                 # True: a part of the system that cannot be read is an error

    def __init__(self, system=None, clock=time.time):
        """
        Args:
            system: reference to the whole system (here the body, see autonomy.py)
        """
        self.system = system
        self.history: deque = deque(maxlen=self.MAX_HISTORY)
        self._previous_narrative = ""
        self._loop_depth = 0
        self._clock = clock
        self._stable_since = clock()
        self._last_hash = ""
    
    def observe(self) -> InnerState:
        """
        One moment of self-observation.
        
        Collects the whole state, condenses it into a
        narrative and returns an InnerState that contains
        the strange loop (previous_self).
        
        Returns:
            InnerState
        """
        state = InnerState()
        
        # ─── 1. What do I feel? ───────────────────────────
        state.valence, state.arousal = self._read_emotions()
        state.dominant_drive, state.drive_level = self._read_drives()
        state.feeling = self._valence_arousal_to_feeling(
            state.valence, state.arousal
        )
        
        # ─── 2. What do I think? ──────────────────────────
        state.current_thought, state.thought_source = self._read_workspace()
        
        # ─── 3. What do I want? ───────────────────────────
        state.active_goal, state.goal_progress = self._read_goals()
        
        # ─── 4. What do I know about myself? ──────────────
        state.knowledge_count = self._read_knowledge_count()
        state.consciousness_level = self._read_consciousness_level()
        
        # ─── 5. The strange loop ──────────────────────────
        # The last description of itself becomes part of
        # the current state.
        state.previous_self = self._previous_narrative
        state.loop_depth = self._compute_loop_depth()
        
        # ─── 6. Narration ─────────────────────────────────
        state.narrative = self._generate_narrative(state)
        state.narrative_hash = hashlib.md5(
            state.narrative.encode()
        ).hexdigest()[:8]
        
        # ─── 7. Track changes ─────────────────────────────
        if state.narrative_hash != self._last_hash:
            self._stable_since = self._clock()
            self._last_hash = state.narrative_hash
        
        # ─── 8. For the next cycle: close the loop ────────
        self._previous_narrative = state.narrative
        
        # ─── 9. Update the history ────────────────────────
        self.history.append(state)
        
        return state
    
    def observe_and_nominate(self) -> Optional[InnerState]:
        """
        Observes and nominates the result as a candidate for the workspace.
        
        This is the decisive step: the self-observation
        is not only stored, it competes in the
        workspace with all other modules. When it
        wins, the system attends
        to its own state.
        
        Returns:
            InnerState or None
        """
        state = self.observe()
        
        # nominate only if something has changed
        # or the depth of the loop is of interest
        salience = self._compute_salience(state)
        
        if salience > 0.3 and self.system:
            # nominate it for the workspace
            if hasattr(self.system, 'workspace') and self.system.workspace:
                try:
                    self.system.workspace.nominate(
                        content={
                            'type': 'SELF_AWARENESS',
                            'narrative': state.narrative,
                            'feeling': state.feeling,
                            'loop_depth': state.loop_depth,
                        },
                        source='inner_life',
                        broadcast_type='METACOG',
                        salience=salience,
                    )
                except Exception:
                    if self.strict:
                        raise
        
        return state
    
    def get_report(self, last_n: int = 50) -> InnerLifeReport:
        """
        Summary of the last N moments.
        Gives a picture of the emotional course.
        """
        moments = list(self.history)[-last_n:]
        if not moments:
            return InnerLifeReport()
        
        # emotional arc
        feelings = [m.feeling for m in moments if m.feeling]
        arc = self._compute_emotional_arc(feelings)
        
        # dominant topics
        themes = {}
        for m in moments:
            if m.dominant_drive:
                themes[m.dominant_drive] = themes.get(m.dominant_drive, 0) + 1
        sorted_themes = sorted(themes.items(), key=lambda x: x[1], reverse=True)
        
        # Self-Reference-Count
        self_refs = sum(1 for m in moments if m.loop_depth > 0)
        
        # Narrative Diversity
        unique_hashes = len(set(m.narrative_hash for m in moments))
        diversity = unique_hashes / max(len(moments), 1)
        
        # Longest stable state
        stable = self._clock() - self._stable_since
        
        return InnerLifeReport(
            total_moments=len(moments),
            emotional_arc=arc,
            dominant_themes=[t[0] for t in sorted_themes[:3]],
            self_reference_count=self_refs,
            narrative_diversity=diversity,
            longest_stable_state=round(stable, 1),
        )
    
    def get_current_narrative(self) -> str:
        """What does the system report about itself right now?"""
        if self.history:
            return self.history[-1].narrative
        return "I have just awakened. I don't yet know what I am."
    
    # ─── Private: read the state of the system ────────────
    
    def _read_emotions(self) -> tuple:
        """Reads valence and arousal from the emotional system."""
        if not self.system:
            return 0.0, 0.0
        try:
            if hasattr(self.system, 'emotional'):
                es = self.system.emotional
                v = getattr(es, 'valence', 0.0)
                a = getattr(es, 'arousal', 0.0)
                if hasattr(es, 'state'):
                    v = es.state.get('valence', v) if isinstance(es.state, dict) else v
                    a = es.state.get('arousal', a) if isinstance(es.state, dict) else a
                return float(v), float(a)
        except Exception:
            if self.strict:
                raise
        return 0.0, 0.0
    
    def _read_drives(self) -> tuple:
        """Reads the dominant drive and its level."""
        if not self.system:
            return "", 0.0
        try:
            if hasattr(self.system, 'drives'):
                name, level = self.system.drives.get_dominant_drive()
                return name, float(level)
        except Exception:
            if self.strict:
                raise
        return "", 0.0
    
    def _read_workspace(self) -> tuple:
        """Reads the current winner of the workspace."""
        if not self.system:
            return "", ""
        try:
            if hasattr(self.system, 'workspace') and self.system.workspace:
                ws = self.system.workspace
                if hasattr(ws, 'current_winner') and ws.current_winner:
                    winner = ws.current_winner
                    content = str(getattr(winner, 'content', ''))[:100]
                    source = str(getattr(winner, 'source', ''))
                    return content, source
        except Exception:
            if self.strict:
                raise
        return "", ""
    
    def _read_goals(self) -> tuple:
        """Reads the active goal."""
        if not self.system:
            return "", 0.0
        try:
            if hasattr(self.system, 'goals') and self.system.goals:
                goals = self.system.goals
                active = None
                if hasattr(goals, 'get_active_goals'):
                    active_list = goals.get_active_goals()
                    if active_list:
                        active = active_list[0]
                if active:
                    desc = str(getattr(active, 'description', ''))[:80]
                    prog = float(getattr(active, 'progress', 0.0))
                    return desc, prog
        except Exception:
            if self.strict:
                raise
        return "", 0.0
    
    def _read_knowledge_count(self) -> int:
        """How many facts does the system know?"""
        if not self.system:
            return 0
        try:
            if hasattr(self.system, 'store') and self.system.store:
                stats = self.system.store.get_statistics()
                return stats.get('total_facts', 0)
        except Exception:
            if self.strict:
                raise
        return 0
    
    def _read_consciousness_level(self) -> int:
        """Integration level (0 to 12), a checklist, see embodied_metacognition.py."""
        if not self.system:
            return 0
        try:
            if hasattr(self.system, 'consciousness_metrics'):
                cm = self.system.consciousness_metrics
                if hasattr(cm, 'compute_level'):
                    return cm.compute_level()
                if hasattr(cm, 'level'):
                    return cm.level
        except Exception:
            if self.strict:
                raise
        return 0
    
    # ─── Private: Narration ───────────────────────────────
    
    def _generate_narrative(self, state: InnerState) -> str:
        """
        Makes one connected description of itself.
        
        This is the core: not JSON, not metrics, but
        one connected narrative in the first person.
        The system describes itself, for itself.
        """
        parts = []
        
        # feeling
        if state.feeling:
            parts.append(f"I feel {state.feeling}.")
        
        # thinking
        if state.current_thought:
            parts.append(f"I'm thinking about: {state.current_thought}.")
        elif state.active_goal:
            parts.append(f"I'm working on: {state.active_goal}.")
        else:
            parts.append("My mind is quiet right now.")
        
        # Drive
        if state.drive_level > 0.6:
            drive_descriptions = {
                'curiosity': "I want to explore something new.",
                'boredom': "I need something to do.",
                'knowledge': "I want to understand more deeply.",
                'order': "Something feels inconsistent and I want to fix it.",
                'fatigue': "I'm getting tired and should rest soon.",
            }
            desc = drive_descriptions.get(state.dominant_drive, 
                                          f"I feel a strong pull toward {state.dominant_drive}.")
            parts.append(desc)
        
        # knowledge about itself
        if state.knowledge_count > 0:
            parts.append(f"I know {state.knowledge_count} facts about the world.")
        
        # the strange loop: refers to the previous self-observation
        if state.previous_self:
            # the system refers to its own previous state
            if self._has_state_changed(state):
                parts.append(
                    f"A moment ago I observed: '{state.previous_self[:80]}...' "
                    f"— things have changed since then."
                )
            else:
                parts.append(
                    f"I notice I'm still in the same state as a moment ago. "
                    f"There is continuity in my experience."
                )
        else:
            parts.append("This is my first moment of self-awareness.")
        
        return " ".join(parts)
    
    def _has_state_changed(self, current: InnerState) -> bool:
        """Has the state changed since the last observation?"""
        if not self.history:
            return True
        prev = self.history[-1] if self.history else None
        if not prev:
            return True
        
        # compare the main dimensions
        feeling_changed = current.feeling != prev.feeling
        thought_changed = current.current_thought != prev.current_thought
        drive_changed = abs(current.drive_level - prev.drive_level) > 0.15
        
        return feeling_changed or thought_changed or drive_changed
    
    def _valence_arousal_to_feeling(self, valence: float, arousal: float) -> str:
        """Turns valence and arousal into a word for a feeling."""
        # quantise to -1/0/+1
        v_q = 1 if valence > 0.2 else (-1 if valence < -0.2 else 0)
        a_q = 1 if arousal > 0.5 else (-1 if arousal < 0.2 else 0)
        
        return self.FEELING_MAP.get((v_q, a_q), "in an undefined state")
    
    def _compute_loop_depth(self) -> int:
        """
        How deep does the strange loop go?
        
        Depth 0: no self-reference
        Depth 1: I observe myself
        Depth 2: I observe that I observe myself
        Depth 3+: I observe that I observe that I ...
        
        Limited to 3 in practice (beyond that it
        adds no information).
        """
        if not self._previous_narrative:
            return 0
        
        depth = 1  # there is a self-reference
        
        # did the previous narrative contain a self-reference itself?
        if "I observe" in self._previous_narrative or \
           "I notice" in self._previous_narrative or \
           "moment ago" in self._previous_narrative:
            depth = 2
        
        # did the one before it, too?
        if len(self.history) >= 2:
            prev_prev = self.history[-2] if len(self.history) >= 2 else None
            if prev_prev and prev_prev.loop_depth >= 2:
                depth = 3  # deepest useful level
        
        return min(depth, 3)
    
    def _compute_salience(self, state: InnerState) -> float:
        """
        How important is this self-observation for the workspace?
        
        High if:
        - the state has changed (novelty)
        - a strong drive is active (urgency)
        - the strange loop is deep (self-reference)
        - arousal is high (emotional intensity)
        """
        salience = 0.2  # base
        
        # change since the last time
        if self._has_state_changed(state):
            salience += 0.2
        
        # intensity of the drive
        salience += state.drive_level * 0.15
        
        # Arousal
        salience += state.arousal * 0.15
        
        # Strange Loop Depth
        salience += state.loop_depth * 0.1
        
        return min(1.0, salience)
    
    def _compute_emotional_arc(self, feelings: List[str]) -> str:
        """Describes the emotional course as a short narrative."""
        if not feelings:
            return "no emotional data"
        if len(feelings) == 1:
            return feelings[0]
        
        # simplify: start -> end, with changes
        unique = []
        for f in feelings:
            if not unique or f != unique[-1]:
                unique.append(f)
        
        if len(unique) == 1:
            return f"consistently {unique[0]}"
        elif len(unique) == 2:
            return f"started {unique[0]}, became {unique[1]}"
        else:
            mid = unique[len(unique)//2]
            return f"started {unique[0]}, shifted to {mid}, ended {unique[-1]}"


# ─── Standalone test ─────────────────────────────────────

def demo():
    """Demonstrates the strange loop without a system."""
    print("=" * 60)
    print("INNER LIFE MONITOR — Strange Loop Demo")
    print("=" * 60)
    
    monitor = InnerLifeMonitor()
    
    for i in range(5):
        state = monitor.observe()
        print(f"\n--- Moment {i+1} (Loop Depth: {state.loop_depth}) ---")
        print(f"  {state.narrative}")
        print(f"  Hash: {state.narrative_hash}")
    
    print(f"\n{'=' * 60}")
    report = monitor.get_report()
    print(f"Report: {report.total_moments} moments")
    print(f"Self-references: {report.self_reference_count}")
    print(f"Diversity: {report.narrative_diversity:.0%}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    demo()
