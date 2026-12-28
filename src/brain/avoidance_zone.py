"""
MH-FLOCKE -- learned avoidance: a cerebellar zone turns before the reflex has to
================================================================================
24.12.2026, logbook #434, #435. Switch: train_baby --avoid learn.

Classical conditioning in the cerebellum (Hofstoetter, Mintz & Verschure 2002; Herreros &
Verschure 2013): the parallel fibres carry the distance to an obstacle, the climbing fibres
report that the emergency reflex had to act. The zone learns to turn before that happens.

Two Purkinje groups (turn left, turn right) share the same fibres and start with the same
weights, so the zone does not steer until it has learned something.

Learning rule: weight change = trace of the parallel fibres, measured from their running mean,
times the deviation of the climbing-fibre rate from rest (covariance rule: Sejnowski 1977;
adaptive filter model of the cerebellum: Fujita 1982). Measured from zero instead of from the
mean, the zone only learns to walk in circles (logbook #435).

Nucleo-olivary inhibition: the zone's own output lowers the climbing-fibre rate, so a response
that is no longer needed fades.
"""
__version__ = "0.1.0"     # module version (MAJOR.MINOR.PATCH)
__logbook__ = 435
__status__ = "neu"

import zlib

import numpy as np


class AvoidanceZone:
    RATE = 6.0             # weight change per s, unit trace and Hz, times lr
    TRACE_S = 0.25         # eligibility of the parallel fibres
    MEAN_S = 60.0          # running mean of each parallel fibre
    OUT_S = 0.1            # smoothing of the output
    REST_HZ = 1.0          # spontaneous climbing-fibre rate
    REFLEX_HZ = 10.0       # added while the reflex reports
    CELLS = 100            # climbing fibres per group
    PROB = 0.4             # parallel fibre -> Purkinje connection probability
    TONIC = 0.8 / 1.5      # Purkinje drive -> nucleus, as in the other zones

    def __init__(self, n_fibres, dt, seed, lr=3.0, gain=100.0, olive=0.1):
        self.dt, self.lr, self.gain, self.olive = float(dt), float(lr), float(gain), float(olive)
        self.rng = np.random.default_rng([int(seed), 435])
        self.mask = self.rng.random(n_fibres) < self.PROB
        w = (self.rng.random(n_fibres) + 0.5) * self.mask
        self.w = np.stack([w, w])                  # [turn left, turn right]
        self.mean = np.zeros(n_fibres)
        self.trace = np.zeros(n_fibres)
        self.steps, self.steer, self.frozen = 0, 0.0, False
        self.cf = (0.0, 0.0)

    def update(self, fibres, reflex, hold=False):
        """One control step. reflex: the climbing fibres report an emergency. Returns the steering."""
        p = np.asarray(fibres, dtype=float)
        if p.shape != self.mean.shape:
            raise ValueError(f'{p.shape[0]} parallel fibres, expected {self.mean.shape[0]}')
        self.steps += 1
        self.mean += (p - self.mean) * max(1.0 / self.steps, self.dt / self.MEAN_S)
        d = p - self.mean
        self.trace += (d - self.trace) * self.dt / self.TRACE_S
        target = -self.TONIC * self.gain * float(d @ (self.w[0] - self.w[1]))
        self.steer += (float(np.clip(target, -1.0, 1.0)) - self.steer) * self.dt / self.OUT_S
        if hold or self.frozen:
            self.cf = (0.0, 0.0)
            return self.steer
        shift = (self.REFLEX_HZ if reflex else 0.0) - 2.0 * self.olive * self.steer * self.REST_HZ
        rate = np.maximum(0.0, [self.REST_HZ + shift, self.REST_HZ - shift])
        cf = self.rng.poisson(rate * self.dt * self.CELLS) / (self.CELLS * self.dt)      # Hz
        self.cf = (float(cf[0]), float(cf[1]))
        self.w += (self.lr * self.RATE * self.dt) * np.outer(self.REST_HZ - cf, self.trace)
        self.w = np.clip(self.w, 0.0, 2.0) * self.mask
        return self.steer

    def checksum(self):
        return f'{zlib.crc32(self.w.tobytes()):08x}'
