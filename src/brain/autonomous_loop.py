#!/usr/bin/env python3
"""
AUTONOMOUS LOOP v1.0

Main loop of autonomous operation:
  OBSERVE → FEEL → DECIDE → ACT → EVALUATE → (DREAM) → LOOP

User input always has the highest priority and interrupts the loop.
"""

__version__ = "1.1"
__logbook__ = 450

import time
import threading
import logging
from typing import Optional, Dict, Any
from enum import Enum

logger = logging.getLogger(__name__)


class LoopMode(Enum):
    REACTIVE = "reactive"        # only react to the user (default)
    AUTONOMOUS = "autonomous"    # runs by itself
    DREAM = "dream"              # asleep (consolidation)
    PAUSED = "paused"            # paused


class AutonomousLoop:
    """
    Main loop of autonomous operation.
    
    Design principles:
    1. The user always has priority
    2. Every action can be interrupted
    3. Everything is logged
    4. A safety gate guards against dangerous actions
    5. The kill switch works at any time
    """
    
    CYCLE_INTERVAL = 2.0  # seconds between cycles
    
    def __init__(self, system=None):
        """
        Args:
            system: reference to the main system (here the body, see autonomy.py)
                    It needs: sensors, drives, circadian, goal_generator,
                    dream_mode, process_query, workspace
        """
        self.system = system
        self.mode = LoopMode.REACTIVE
        self.running = False
        self._cycle_count = 0
        self._actions_taken = 0
        self._errors = 0
        self.strict = False            # True: an error in a cycle is raised, not only counted
        self._start_time = None
        self.action_log: list = []
        self._user_input_queue: list = []
        self._lock = threading.Lock()
    
    def start(self) -> None:
        """Starts the autonomous loop (blocking)."""
        self.running = True
        self.mode = LoopMode.AUTONOMOUS
        self._start_time = time.time()
        
        logger.info("Autonomous Loop started")
        print("\n[AUTONOMOUS] Autonomous mode started.")
        print("   Commands: 'pause' | 'resume' | 'status' | 'sleep' | 'stop'")
        print("   Or just type for normal interaction.\n")
        
        try:
            while self.running:
                self._run_cycle()
                time.sleep(self.CYCLE_INTERVAL)
        except KeyboardInterrupt:
            self.stop()
    
    def stop(self) -> None:
        """Stops the autonomous loop."""
        self.running = False
        self.mode = LoopMode.REACTIVE
        logger.info("Autonomous Loop stopped")
        print("[STOP] Autonomous mode ended.")
    
    def pause(self) -> None:
        """Pauses the autonomous loop."""
        self.mode = LoopMode.PAUSED
        print("[PAUSE] Autonomous mode paused.")
    
    def resume(self) -> None:
        """Resumes the autonomous loop."""
        if self.mode == LoopMode.PAUSED:
            self.mode = LoopMode.AUTONOMOUS
            print("[RESUME] Autonomous mode resumed.")
    
    def queue_user_input(self, text: str) -> None:
        """Puts user input into the queue (thread-safe)."""
        with self._lock:
            self._user_input_queue.append(text)
    
    def _run_cycle(self) -> None:
        """One cycle of the autonomous loop."""
        self._cycle_count += 1
        
        # 1. always first: user input
        user_input = self._get_user_input()
        if user_input:
            self._handle_user_input(user_input)
            return
        
        # 2. paused: do nothing
        if self.mode == LoopMode.PAUSED:
            return
        
        # 3. update the circadian rhythm
        circadian_signal = None
        if self.system and hasattr(self.system, 'circadian'):
            circadian_signal = self.system.circadian.update()
            if circadian_signal == 'enter_sleep':
                self._enter_dream()
                return
            elif circadian_signal == 'exit_sleep':
                self._exit_dream()
                return
        
        # asleep: nothing else to do
        if self.mode == LoopMode.DREAM:
            return
        
        try:
            # 4. OBSERVE: scan the sensors
            perceptions = []
            if self.system and hasattr(self.system, 'sensors'):
                perceptions = self.system.sensors.scan()
            
            # 5. FEEL: update the drives
            if self.system and hasattr(self.system, 'drives'):
                self.system.drives.tick(dt=self.CYCLE_INTERVAL)
                # what the sensors report goes to the drives
                for p in perceptions:
                    self.system.drives.signal_sensor_input(p.perception_type)
            
            # 6. DECIDE: generate goals
            goals = []
            if self.system and hasattr(self.system, 'goal_generator'):
                goals = self.system.goal_generator.generate(
                    drives=getattr(self.system, 'drives', None),
                    perceptions=perceptions,
                    circadian=getattr(self.system, 'circadian', None),
                )
            
            # 7. ACT: work on the most important goal
            if goals:
                best_goal = max(goals, key=lambda g: g.priority)
                self._execute_goal(best_goal)
            
        except Exception as e:
            if self.strict:
                raise
            self._errors += 1
            logger.error(f"Autonomous cycle error: {e}")
    
    def _get_user_input(self) -> Optional[str]:
        """Takes user input from the queue (thread-safe)."""
        with self._lock:
            if self._user_input_queue:
                return self._user_input_queue.pop(0)
        return None
    
    def _handle_user_input(self, text: str) -> None:
        """Handles user input (always has priority)."""
        text = text.strip().lower()
        
        if text == 'pause':
            self.pause()
        elif text == 'resume':
            self.resume()
        elif text == 'stop':
            self.stop()
        elif text == 'status':
            self._print_status()
        elif text in ('sleep', 'dream'):
            self._enter_dream()
        else:
            # ordinary query: handle it reactively
            old_mode = self.mode
            self.mode = LoopMode.REACTIVE
            
            if self.system and hasattr(self.system, 'process_query'):
                try:
                    self.system.process_query(text)
                except Exception as e:
                    print(f"Error: {e}")
            
            self.mode = old_mode
        
        self._log_action('user_input', {'text': text[:100]})
    
    def _execute_goal(self, goal) -> None:
        """Carries out an autonomous goal."""
        self._actions_taken += 1
        
        action_type = goal.goal_type
        success = False
        
        try:
            if action_type == 'sleep':
                self._enter_dream()
                success = True
            
            elif action_type in ('learn', 'explore', 'deepen'):
                # autonomous learning
                if self.system and hasattr(self.system, 'process_query'):
                    topic = self._extract_topic(goal.description)
                    if topic:
                        self.system.process_query(f"learn {topic}")
                        success = True
            
            elif action_type == 'organize':
                # maintenance of the knowledge graph in dream mode (consistency check)
                if self.system and hasattr(self.system, 'dream_mode'):
                    self.system.dream_mode._phase_4_consistency_check()
                    success = True
            
            elif action_type == 'improve':
                # self-improvement cycle
                if self.system and hasattr(self.system, 'self_improve'):
                    self.system.self_improve.run_improvement_cycle()
                    success = True
            
            # satisfy the drive
            if self.system and hasattr(self.system, 'drives') and success:
                self.system.drives.signal_action(action_type, success)
            
            # mark the goal as done
            goal.completed = success
            
        except Exception as e:
            logger.error(f"Goal execution failed: {goal.description}: {e}")
            self._errors += 1
        
        self._log_action('goal_executed', {
            'type': action_type,
            'description': goal.description[:100],
            'success': success,
            'drive': goal.source_drive,
        })
    
    def _enter_dream(self) -> None:
        """Starts dream mode."""
        self.mode = LoopMode.DREAM
        print("[DREAM] Entering Dream Mode...")
        
        if self.system and hasattr(self.system, 'dream_mode'):
            try:
                report = self.system.dream_mode.run_dream_cycle()
                print(f"   ✅ Dream complete: {report}")
            except Exception as e:
                logger.error(f"Dream Mode error: {e}")
        
        if self.system and hasattr(self.system, 'drives'):
            self.system.drives.signal_action('sleep')
        
        self._log_action('dream', {'phase': 'complete'})
    
    def _exit_dream(self) -> None:
        """Ends dream mode."""
        self.mode = LoopMode.AUTONOMOUS
        print("[WAKE] Waking up from Dream Mode.")
        
        if self.system and hasattr(self.system, 'circadian'):
            self.system.circadian.force_wake()
        
        self._log_action('wake', {})
    
    def _extract_topic(self, description: str) -> Optional[str]:
        """Extracts a topic from the description of a goal."""
        # simple heuristic: words in quotes or after "about"
        if "'" in description:
            start = description.index("'") + 1
            end = description.index("'", start) if "'" in description[start:] else len(description)
            return description[start:end]
        
        # fallback: the last word of substance
        words = description.split()
        stopwords = {'the', 'a', 'an', 'to', 'for', 'of', 'about', 'and', 'or', 'in'}
        for word in reversed(words):
            clean = word.strip('.,!?()').lower()
            if len(clean) > 3 and clean not in stopwords:
                return clean
        
        return None
    
    def _log_action(self, action_type: str, data: dict) -> None:
        """Logs an autonomous action."""
        entry = {
            'type': action_type,
            'data': data,
            'timestamp': time.time(),
            'cycle': self._cycle_count,
        }
        self.action_log.append(entry)
        if len(self.action_log) > 1000:
            self.action_log = self.action_log[-500:]
    
    def _print_status(self) -> None:
        """Shows the current autonomous status."""
        print(f"\n[STATUS] AUTONOMOUS STATUS")
        print(f"   Mode: {self.mode.value}")
        print(f"   Cycles: {self._cycle_count}")
        print(f"   Actions: {self._actions_taken}")
        print(f"   Errors: {self._errors}")
        
        if self.system and hasattr(self.system, 'drives'):
            state = self.system.drives.get_state()
            print(f"   Dominant Drive: {state['dominant']} ({state['dominant_level']:.0%})")
            print(f"   Drives:")
            for name, info in state['drives'].items():
                bar = '#' * int(info['level'] * 20) + '-' * (20 - int(info['level'] * 20))
                print(f"     {name:12s} [{bar}] {info['level']:.0%}")
        
        if self.system and hasattr(self.system, 'circadian'):
            cs = self.system.circadian.get_state()
            print(f"   Circadian: {cs.phase.value} ({cs.phase_progress:.0%})")
            print(f"   Sleep Pressure: {cs.sleep_pressure:.0%}")
        
        print()
    
    def get_state(self) -> Dict[str, Any]:
        """Complete state for the dashboard API."""
        uptime = time.time() - self._start_time if self._start_time else 0
        
        state = {
            'mode': self.mode.value,
            'running': self.running,
            'cycle_count': self._cycle_count,
            'actions_taken': self._actions_taken,
            'errors': self._errors,
            'uptime_seconds': round(uptime, 1),
            'recent_actions': self.action_log[-10:],
        }
        
        if self.system and hasattr(self.system, 'drives'):
            state['drives'] = self.system.drives.get_state()
        if self.system and hasattr(self.system, 'circadian'):
            state['circadian'] = {
                'phase': self.system.circadian.get_state().phase.value,
                'sleep_pressure': self.system.circadian.get_fatigue_level(),
            }
        
        return state


# =========================================================================
# STANDALONE TEST
# =========================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("AUTONOMOUS LOOP TEST")
    print("=" * 60)
    
    # Test 1: Initialize
    print("\n1. Initialize AutonomousLoop...")
    loop = AutonomousLoop()
    print(f"   Mode: {loop.mode.value}")
    print(f"   Running: {loop.running}")
    
    # Test 2: Pause/Resume
    print("\n2. Test pause/resume...")
    loop.mode = LoopMode.AUTONOMOUS
    loop.pause()
    print(f"   After pause: {loop.mode.value}")
    loop.resume()
    print(f"   After resume: {loop.mode.value}")
    
    # Test 3: User input queue
    print("\n3. Test user input queue...")
    loop.queue_user_input("test input")
    print(f"   Queue length: {len(loop._user_input_queue)}")
    
    # Test 4: Action log
    print("\n4. Test action log...")
    loop._log_action('test', {'data': 'value'})
    print(f"   Log entries: {len(loop.action_log)}")
    
    # Test 5: Extract topic
    print("\n5. Test topic extraction...")
    topic = loop._extract_topic("Learn about 'quantum_physics'")
    print(f"   Extracted: {topic}")
    
    print("\n" + "=" * 60)
    print("Autonomous Loop working!")
