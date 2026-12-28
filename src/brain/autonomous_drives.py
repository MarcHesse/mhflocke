#!/usr/bin/env python3
"""
HOMEOSTATIC DRIVE SYSTEM v1.0

Five inner drives that rise over time and are satisfied
by actions. They keep the autonomous loop going.

Drives:
  1. Curiosity:  rises while no new concepts are learned
  2. Boredom:    rises with inactivity
  3. Knowledge:  rises with weak concepts in the graph
  4. Order:      rises with contradictions
  5. Fatigue:    rises with uptime and activity

Inspired by: Damasio (somatic markers), Schmidhuber (artificial curiosity)
"""

__version__ = "1.1"
__logbook__ = 450

import time
from typing import Dict, Tuple, Optional, Any, List
from dataclasses import dataclass, field


@dataclass
class Drive:
    """One homeostatic drive."""
    name: str
    level: float = 0.0         # 0.0 = satisfied, 1.0 = urgent
    growth_rate: float = 0.01  # rise per tick() (1.0 = one second)
    decay_on_satisfy: float = 0.5  # how much is taken away when it is satisfied
    
    def tick(self, dt: float = 1.0):
        """Natural rise over time."""
        self.level = min(1.0, self.level + self.growth_rate * dt)
    
    def increase(self, amount: float = 0.1):
        """Rise from outside (e.g. by a sensor)."""
        self.level = min(1.0, self.level + amount)
    
    def satisfy(self, amount: float = None):
        """Satisfaction (e.g. after a successful action)."""
        amt = amount if amount is not None else self.decay_on_satisfy
        self.level = max(0.0, self.level - amt)
    
    def is_urgent(self, threshold: float = 0.7) -> bool:
        """Is the drive urgent enough to act on?"""
        return self.level >= threshold


class DriveSystem:
    """
    Holds all homeostatic drives.
    
    Decides which need is the most urgent
    and passes it on to the goal system.
    """
    
    def __init__(self):
        self.drives: Dict[str, Drive] = {
            'curiosity': Drive(
                name='curiosity',
                growth_rate=0.02,     # rises rather fast
                decay_on_satisfy=0.4
            ),
            'boredom': Drive(
                name='boredom',
                growth_rate=0.03,     # rises fastest
                decay_on_satisfy=0.5
            ),
            'knowledge': Drive(
                name='knowledge',
                growth_rate=0.01,     # rises slowly
                decay_on_satisfy=0.3
            ),
            'order': Drive(
                name='order',
                growth_rate=0.005,    # rises very slowly
                decay_on_satisfy=0.4
            ),
            'fatigue': Drive(
                name='fatigue',
                growth_rate=0.008,    # rises steadily
                decay_on_satisfy=0.8  # sleep helps a lot
            ),
        }
        self._last_tick = time.time()
        self._action_count = 0
    
    def tick(self, dt: float = 1.0) -> None:
        """Updates all drives. Call it in every cycle of the loop."""
        for drive in self.drives.values():
            drive.tick(dt)
        self._last_tick = time.time()
    
    def get_dominant_drive(self) -> Tuple[str, float]:
        """Which need is the strongest?"""
        name, drive = max(self.drives.items(), key=lambda d: d[1].level)
        return name, drive.level
    
    def get_urgent_drives(self, threshold: float = 0.7) -> List[Tuple[str, float]]:
        """All drives above their threshold."""
        return [
            (name, d.level) for name, d in self.drives.items()
            if d.is_urgent(threshold)
        ]
    
    def signal_action(self, action_type: str, success: bool = True) -> None:
        """
        Signals that an action was carried out.
        Satisfies the drive that belongs to it.
        """
        self._action_count += 1
        
        # any activity lowers boredom
        self.drives['boredom'].satisfy(0.3)
        
        if action_type == 'learn' and success:
            self.drives['curiosity'].satisfy()
            self.drives['knowledge'].satisfy(0.2)
        elif action_type == 'organize' and success:
            self.drives['order'].satisfy()
        elif action_type == 'sleep':
            self.drives['fatigue'].satisfy()
            # after sleep curiosity rises a little
            self.drives['curiosity'].increase(0.1)
        elif action_type == 'improve' and success:
            self.drives['order'].satisfy(0.2)
            self.drives['curiosity'].satisfy(0.1)
        
        # every action tires a little
        self.drives['fatigue'].increase(0.02)
    
    def signal_sensor_input(self, perception_type: str) -> None:
        """
        What the senses report changes the drives.
        """
        if perception_type == 'curiosity':
            self.drives['curiosity'].increase(0.15)
        elif perception_type == 'health_alert':
            self.drives['order'].increase(0.2)
        elif perception_type == 'file_change':
            self.drives['boredom'].satisfy(0.1)
    
    def get_recommended_action(self) -> Optional[str]:
        """
        Suggests an action from the dominant drive.
        
        Returns:
            Name of the action, or None if no drive is urgent
        """
        dominant_name, level = self.get_dominant_drive()
        
        if level < 0.3:
            return None  # all is well, nothing to do
        
        action_map = {
            'curiosity': 'learn',
            'boredom': 'explore',
            'knowledge': 'deepen',
            'order': 'organize',
            'fatigue': 'sleep',
        }
        
        return action_map.get(dominant_name)
    
    def get_state(self) -> Dict[str, Any]:
        """Complete state of all drives."""
        dominant_name, dominant_level = self.get_dominant_drive()
        return {
            'drives': {
                name: {
                    'level': round(d.level, 3),
                    'growth_rate': d.growth_rate,
                    'is_urgent': d.is_urgent(),
                }
                for name, d in self.drives.items()
            },
            'dominant': dominant_name,
            'dominant_level': round(dominant_level, 3),
            'recommended_action': self.get_recommended_action(),
            'action_count': self._action_count,
        }
    
    def to_emotional_signal(self) -> Tuple[float, float]:
        """
        Turns the state of the drives into valence and arousal
        for the emotional system.
        
        Returns:
            (valence, arousal), -1.0 to +1.0 and 0.0 to 1.0
        """
        # positive signals: low drives mean contentment
        avg_level = sum(d.level for d in self.drives.values()) / len(self.drives)
        
        valence = 0.5 - avg_level  # high drives -> negative valence
        arousal = max(d.level for d in self.drives.values())  # strongest drive = arousal
        
        return (
            max(-1.0, min(1.0, valence)),
            max(0.0, min(1.0, arousal))
        )


# =========================================================================
# STANDALONE TEST
# =========================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("DRIVE SYSTEM TEST")
    print("=" * 60)
    
    # Test 1: Initialize
    print("\n1. Initialize DriveSystem...")
    ds = DriveSystem()
    print(f"   Drives: {len(ds.drives)}")
    for name, drive in ds.drives.items():
        print(f"     - {name}: level={drive.level:.2f}, growth={drive.growth_rate}")
    
    # Test 2: Tick
    print("\n2. Simulate 100 seconds...")
    ds.tick(dt=100.0)
    state = ds.get_state()
    print(f"   Dominant: {state['dominant']} ({state['dominant_level']:.2f})")
    print(f"   Recommended: {state['recommended_action']}")
    
    # Test 3: Signal actions
    print("\n3. Signal action: learn...")
    ds.signal_action('learn', success=True)
    dominant = ds.get_dominant_drive()
    print(f"   New dominant: {dominant[0]} ({dominant[1]:.2f})")
    
    # Test 4: Emotional signal
    print("\n4. Emotional signal...")
    valence, arousal = ds.to_emotional_signal()
    print(f"   Valence: {valence:.2f}")
    print(f"   Arousal: {arousal:.2f}")
    
    # Test 5: Urgent drives
    print("\n5. Urgent drives...")
    urgent = ds.get_urgent_drives(threshold=0.5)
    print(f"   Count: {len(urgent)}")
    for name, level in urgent:
        print(f"     - {name}: {level:.2f}")
    
    print("\n" + "=" * 60)
    print("Drive System working!")
