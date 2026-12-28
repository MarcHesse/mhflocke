#!/usr/bin/env python3
"""
SENSOR SYSTEM v1.0

Collects information from different sources and
nominates it as perceptions for the workspace.

Default sensors (of the former chat program; the body registers its own senses, see autonomy.py):
  1. Filesystem: new or changed .py files in src/
  2. Metrics: health of the system (memory, energy, consciousness)
  3. Curiosity: weak concepts in the knowledge graph
  4. Time: uptime, time of day
  5. Code: changes in the own source code
  6. User: input check (non-blocking)
"""

__version__ = "1.1"
__logbook__ = 450

import os
import time
import hashlib
import logging
from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Perception:
    """One perception of a sensor."""
    source: str              # name of the sensor
    perception_type: str     # 'file_change' | 'health_alert' | 'curiosity' | 'time' | 'code_change'
    data: Dict[str, Any]     # data of this sensor
    salience: float = 0.5    # importance (0.0 to 1.0)
    timestamp: float = 0.0   # time stamp

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()


@dataclass
class SensorConfig:
    """Configuration of one sensor."""
    name: str
    func: Callable
    interval_seconds: float
    enabled: bool = True
    last_run: float = 0.0
    error_count: int = 0
    max_errors: int = 5      # switched off after this many errors


class SensorSystem:
    """
    Collects what all sensors report.
    
    Each sensor is a function that returns Optional[Perception].
    Sensors are sampled at configurable intervals.
    """
    
    def __init__(self, project_dir: str = None, store=None, defaults: bool = True, clock=time.time):
        """
        Args:
            project_dir: path of the project directory (for the filesystem sensor)
            store: HybridDataStore instance (for metrics and curiosity)
        """
        self.project_dir = project_dir or os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        self.store = store
        self.sensors: List[SensorConfig] = []
        self.perception_history: List[Perception] = []
        self._file_hashes: Dict[str, float] = {}
        self._clock = clock
        self._start_time = clock()
        
        # register the default sensors
        self.strict = not defaults           # senses of the body: an error ends the run
        if defaults:
            self._register_default_sensors()
    
    def register_sensor(self, name: str, func: Callable,
                        interval_seconds: float = 30.0) -> None:
        """Registers a new sensor."""
        self.sensors.append(SensorConfig(
            name=name, func=func, interval_seconds=interval_seconds
        ))
    
    def scan(self) -> List[Perception]:
        """
        Asks all sensors whose interval has passed.
        
        Returns:
            List of new perceptions since the last scan
        """
        now = self._clock()
        perceptions = []
        
        for sensor in self.sensors:
            if not sensor.enabled:
                continue
            if sensor.last_run and now - sensor.last_run < sensor.interval_seconds:
                continue
            
            try:
                result = sensor.func()
                sensor.last_run = now
                sensor.error_count = 0
                
                if result is not None:
                    if isinstance(result, Perception):
                        perceptions.append(result)
                    elif isinstance(result, list):
                        perceptions.extend(r for r in result if isinstance(r, Perception))
                        
            except Exception as e:
                if self.strict:
                    raise
                sensor.error_count += 1
                if sensor.error_count >= sensor.max_errors:
                    sensor.enabled = False
                    logger.warning(
                        f"Sensor '{sensor.name}' disabled after {sensor.max_errors} errors: {e}"
                    )
        
        self.perception_history.extend(perceptions)
        # limit the history
        if len(self.perception_history) > 1000:
            self.perception_history = self.perception_history[-500:]
        
        return perceptions
    
    def get_statistics(self) -> Dict[str, Any]:
        """Statistics of all sensors."""
        return {
            'total_sensors': len(self.sensors),
            'active_sensors': sum(1 for s in self.sensors if s.enabled),
            'total_perceptions': len(self.perception_history),
            'sensors': [
                {
                    'name': s.name,
                    'enabled': s.enabled,
                    'interval': s.interval_seconds,
                    'errors': s.error_count,
                }
                for s in self.sensors
            ]
        }
    
    # ─── Default Sensors ──────────────────────────────────────
    
    def _register_default_sensors(self):
        """Registers the default sensors."""
        self.register_sensor('filesystem', self._sensor_filesystem, 30.0)
        self.register_sensor('metrics', self._sensor_metrics, 10.0)
        self.register_sensor('curiosity', self._sensor_curiosity, 60.0)
        self.register_sensor('time', self._sensor_time, 60.0)
        self.register_sensor('code', self._sensor_code_changes, 60.0)
    
    def _sensor_filesystem(self) -> Optional[Perception]:
        """Finds new or changed .py files in the project directory."""
        src_dir = os.path.join(self.project_dir, 'src')
        if not os.path.isdir(src_dir):
            return None
        
        changes = []
        try:
            for root, dirs, files in os.walk(src_dir):
                # ignore __pycache__
                dirs[:] = [d for d in dirs if d != '__pycache__']
                for f in files:
                    if f.endswith('.py'):
                        path = os.path.join(root, f)
                        try:
                            mtime = os.path.getmtime(path)
                        except OSError:
                            continue
                        if path not in self._file_hashes:
                            self._file_hashes[path] = mtime
                        elif self._file_hashes[path] != mtime:
                            self._file_hashes[path] = mtime
                            changes.append(os.path.relpath(path, self.project_dir))
        except OSError:
            return None
        
        if changes:
            return Perception(
                source='filesystem',
                perception_type='file_change',
                data={'files': changes, 'count': len(changes)},
                salience=min(0.8, 0.3 + len(changes) * 0.1)
            )
        return None
    
    def _sensor_metrics(self) -> Optional[Perception]:
        """Checks the health of the system with the statistics of the store."""
        if not self.store:
            return None
        
        try:
            stats = self.store.get_statistics()
            alerts = []
            
            total_facts = stats.get('total_facts', 0)
            total_nodes = stats.get('total_nodes', 0)
            
            if total_facts == 0:
                alerts.append('no_facts')
            if total_nodes == 0:
                alerts.append('no_nodes')
            
            if alerts:
                return Perception(
                    source='metrics',
                    perception_type='health_alert',
                    data={'alerts': alerts, 'stats': stats},
                    salience=0.7
                )
        except Exception:
            pass
        return None
    
    def _sensor_curiosity(self) -> Optional[Perception]:
        """Finds concepts with low confidence (gaps in the knowledge)."""
        if not self.store:
            return None
        
        try:
            nodes = self.store.get_all_nodes() if hasattr(self.store, 'get_all_nodes') else []
            weak_nodes = []
            
            for node in nodes:
                if isinstance(node, dict):
                    conf = node.get('confidence', 1.0)
                    energy = node.get('energy', 0.0)
                    concept = node.get('concept', '')
                else:
                    continue
                
                if conf < 0.5 and energy > 0.3:
                    weak_nodes.append({
                        'concept': concept,
                        'confidence': conf,
                        'energy': energy,
                    })
            
            if weak_nodes:
                # sort by energy (most interesting first)
                weak_nodes.sort(key=lambda n: n['energy'], reverse=True)
                top = weak_nodes[0]
                return Perception(
                    source='curiosity',
                    perception_type='curiosity',
                    data={
                        'topic': top['concept'],
                        'confidence': top['confidence'],
                        'reason': f"Low confidence ({top['confidence']:.2f}) but high energy ({top['energy']:.2f})",
                        'total_weak': len(weak_nodes),
                    },
                    salience=0.6
                )
        except Exception:
            pass
        return None
    
    def _sensor_time(self) -> Optional[Perception]:
        """Sense of time: uptime and relative time of day."""
        uptime = time.time() - self._start_time
        
        # report only every 5 minutes
        minutes = int(uptime / 60)
        if minutes > 0 and minutes % 5 == 0:
            return Perception(
                source='time',
                perception_type='time',
                data={
                    'uptime_minutes': minutes,
                    'uptime_hours': round(uptime / 3600, 1),
                },
                salience=0.2  # low salience, background information
            )
        return None
    
    def _sensor_code_changes(self) -> Optional[Perception]:
        """Notices changes in the own code since the start."""
        # same logic as the filesystem sensor, but only for src/,
        # and with more specific information
        src_dir = os.path.join(self.project_dir, 'src')
        if not os.path.isdir(src_dir):
            return None
        
        try:
            py_files = []
            for root, dirs, files in os.walk(src_dir):
                dirs[:] = [d for d in dirs if d != '__pycache__']
                for f in files:
                    if f.endswith('.py'):
                        path = os.path.join(root, f)
                        try:
                            size = os.path.getsize(path)
                            py_files.append((path, size))
                        except OSError:
                            continue
            
            total_size = sum(s for _, s in py_files)
            total_files = len(py_files)
            
            return Perception(
                source='code',
                perception_type='code_state',
                data={
                    'total_files': total_files,
                    'total_size_kb': round(total_size / 1024, 1),
                },
                salience=0.1  # very low salience, mere self-perception
            )
        except Exception:
            return None


# =========================================================================
# STANDALONE TEST
# =========================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("SENSOR SYSTEM TEST")
    print("=" * 60)
    
    # Test 1: Initialize
    print("\n1. Initialize SensorSystem...")
    ss = SensorSystem()
    print(f"   Registered sensors: {len(ss.sensors)}")
    
    # Test 2: Statistics
    print("\n2. Statistics...")
    stats = ss.get_statistics()
    print(f"   Total: {stats['total_sensors']}")
    print(f"   Active: {stats['active_sensors']}")
    
    # Test 3: Scan
    print("\n3. Running scan...")
    perceptions = ss.scan()
    print(f"   Perceptions: {len(perceptions)}")
    for p in perceptions:
        print(f"     - {p.source}: {p.perception_type} (salience={p.salience:.2f})")
    
    # Test 4: Custom sensor
    print("\n4. Register custom sensor...")
    def my_sensor():
        return Perception(
            source='custom',
            perception_type='test',
            data={'message': 'Hello from custom sensor'},
            salience=0.9
        )
    
    ss.register_sensor('custom', my_sensor, 0.0)
    perceptions = ss.scan()
    custom = [p for p in perceptions if p.source == 'custom']
    print(f"   Custom perceptions: {len(custom)}")
    
    print("\n" + "=" * 60)
    print("Sensor System working!")
