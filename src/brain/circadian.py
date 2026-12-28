#!/usr/bin/env python3
"""
CIRCADIAN RHYTHM v1.0 — cycle of waking and sleeping

Simulates a biological daily rhythm:
- waking phase: the system is active, learns, processes
- sleeping phase: dream mode (consolidation)

The rhythm follows the time since the start, not the time of day.
Configurable with wake_minutes and sleep_minutes.
"""

__version__ = "1.1"
__logbook__ = 450

import time
from typing import Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum


class CircadianPhase(Enum):
    WAKE = "wake"
    DROWSY = "drowsy"    # transition before sleep
    SLEEP = "sleep"
    WAKING_UP = "waking_up"  # transition after sleep


@dataclass
class CircadianState:
    """Current state of the circadian rhythm."""
    phase: CircadianPhase
    phase_progress: float     # 0.0 to 1.0, progress in the current phase
    time_in_phase: float      # seconds in the current phase
    total_wake_time: float    # total time awake
    total_sleep_time: float   # total time asleep
    cycle_count: int          # number of complete cycles
    sleep_pressure: float     # 0.0 to 1.0, rises with the time awake


class CircadianRhythm:
    """
    Manages the cycle of waking and sleeping.
    
    Default cycle (configurable):
    - awake: 30 minutes
    - drowsy: 2 minutes (transition)
    - asleep: 5 minutes (dream mode)
    - waking up: 1 minute (transition)
    
    Sleep pressure rises linearly with the time awake and is
    reset by sleep. The drive system can use it
    as its 'fatigue' signal.
    """
    
    def __init__(self, wake_minutes: float = 30.0,
                 sleep_minutes: float = 5.0,
                 drowsy_minutes: float = 2.0,
                 wakeup_minutes: float = 1.0, clock=time.time):
        """
        Args:
            wake_minutes: time awake per cycle
            sleep_minutes: time asleep per cycle (dream mode)
            drowsy_minutes: transition before sleep
            wakeup_minutes: transition after sleep
        """
        self._clock = clock            # seconds; the body uses world time (#450)
        self.wake_duration = wake_minutes * 60.0
        self.sleep_duration = sleep_minutes * 60.0
        self.drowsy_duration = drowsy_minutes * 60.0
        self.wakeup_duration = wakeup_minutes * 60.0
        
        self.phase = CircadianPhase.WAKE
        self._phase_start = self._clock()
        self._start_time = self._clock()
        self._total_wake = 0.0
        self._total_sleep = 0.0
        self._cycle_count = 0
        self._sleep_pressure = 0.0
        self._last_update = self._clock()
    
    def update(self) -> Optional[str]:
        """
        Updates the circadian rhythm.
        
        Returns:
            'enter_sleep' if sleep should begin
            'exit_sleep' if sleep should end
            None if the phase does not change
        """
        now = self._clock()
        elapsed = now - self._phase_start
        signal = None
        passed, self._last_update = now - self._last_update, now
        
        if self.phase == CircadianPhase.WAKE:
            self._total_wake += passed
            self._sleep_pressure = min(1.0, 
                (now - self._phase_start) / self.wake_duration)
            
            if elapsed >= self.wake_duration:
                self.phase = CircadianPhase.DROWSY
                self._phase_start = now
        
        elif self.phase == CircadianPhase.DROWSY:
            self._total_wake += passed
            
            if elapsed >= self.drowsy_duration:
                self.phase = CircadianPhase.SLEEP
                self._phase_start = now
                signal = 'enter_sleep'
        
        elif self.phase == CircadianPhase.SLEEP:
            self._total_sleep += passed
            
            if elapsed >= self.sleep_duration:
                self.phase = CircadianPhase.WAKING_UP
                self._phase_start = now
                signal = 'exit_sleep'
        
        elif self.phase == CircadianPhase.WAKING_UP:
            if elapsed >= self.wakeup_duration:
                self.phase = CircadianPhase.WAKE
                self._phase_start = now
                self._cycle_count += 1
                self._sleep_pressure = 0.0
        
        return signal
    
    def force_sleep(self) -> None:
        """Forces sleep at once (e.g. on command or when very tired)."""
        self.phase = CircadianPhase.SLEEP
        self._phase_start = self._clock()
    
    def force_wake(self) -> None:
        """Forces waking up at once (e.g. on user input)."""
        if self.phase in (CircadianPhase.SLEEP, CircadianPhase.DROWSY):
            self.phase = CircadianPhase.WAKE
            self._phase_start = self._clock()
            self._sleep_pressure *= 0.5  # partly recovered
    
    def is_awake(self) -> bool:
        """Is the system awake (drowsy included)?"""
        return self.phase in (CircadianPhase.WAKE, CircadianPhase.DROWSY, 
                              CircadianPhase.WAKING_UP)
    
    def is_sleeping(self) -> bool:
        """Is the system asleep right now?"""
        return self.phase == CircadianPhase.SLEEP
    
    def get_state(self) -> CircadianState:
        """Current state."""
        now = self._clock()
        elapsed = now - self._phase_start
        
        # length of the phase, for the progress
        durations = {
            CircadianPhase.WAKE: self.wake_duration,
            CircadianPhase.DROWSY: self.drowsy_duration,
            CircadianPhase.SLEEP: self.sleep_duration,
            CircadianPhase.WAKING_UP: self.wakeup_duration,
        }
        phase_dur = durations.get(self.phase, 1.0)
        progress = min(1.0, elapsed / phase_dur)
        
        return CircadianState(
            phase=self.phase,
            phase_progress=round(progress, 3),
            time_in_phase=round(elapsed, 1),
            total_wake_time=round(self._total_wake, 1),
            total_sleep_time=round(self._total_sleep, 1),
            cycle_count=self._cycle_count,
            sleep_pressure=round(self._sleep_pressure, 3),
        )
    
    def get_fatigue_level(self) -> float:
        """Sleep pressure as a value for the drive system (0.0 to 1.0)."""
        return self._sleep_pressure


# =========================================================================
# STANDALONE TEST
# =========================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("CIRCADIAN RHYTHM TEST")
    print("=" * 60)
    
    # Test 1: Initialize
    print("\n1. Initialize CircadianRhythm...")
    cr = CircadianRhythm(wake_minutes=1.0, sleep_minutes=0.5)
    print(f"   Wake duration: {cr.wake_duration}s")
    print(f"   Sleep duration: {cr.sleep_duration}s")
    print(f"   Is awake: {cr.is_awake()}")
    
    # Test 2: State
    print("\n2. Get state...")
    state = cr.get_state()
    print(f"   Phase: {state.phase.value}")
    print(f"   Progress: {state.phase_progress:.1%}")
    print(f"   Sleep pressure: {state.sleep_pressure:.2f}")
    
    # Test 3: Force sleep
    print("\n3. Force sleep...")
    cr.force_sleep()
    print(f"   Is sleeping: {cr.is_sleeping()}")
    
    # Test 4: Force wake
    print("\n4. Force wake...")
    cr.force_wake()
    print(f"   Is awake: {cr.is_awake()}")
    
    # Test 5: Fatigue level
    print("\n5. Fatigue level...")
    fatigue = cr.get_fatigue_level()
    print(f"   Fatigue: {fatigue:.2f}")
    
    print("\n" + "=" * 60)
    print("Circadian Rhythm working!")
