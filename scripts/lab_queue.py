"""Deterministic single-dispatcher simulation. No live GPU or Docker calls."""
from contextlib import contextmanager

from .lab_job import claim_devices


class Simulation:
    def __init__(self, lab, granted, probe, capacity):
        if capacity < 1:
            raise ValueError("Waiting capacity must be positive")
        self.lab = lab
        self.granted = frozenset(granted)
        self.probe = probe
        self.capacity = capacity
        self.waiting = {}
        self.states = {}

    def submit(self, name, devices=()):
        devices = tuple(devices)
        if name in self.states or len(set(devices)) != len(devices):
            raise ValueError("Duplicate job or device")
        if not self.granted.issuperset(devices):
            raise ValueError("Device outside reservation")
        if len(self.waiting) >= self.capacity:
            raise BufferError("Waiting queue full")
        self.waiting[name] = devices
        self.states[name] = "queued"

    def cancel(self, name):
        state = self.states[name]
        if state == "queued":
            del self.waiting[name]
            self.states[name] = "cancelled"
        elif state == "running":
            self.states[name] = "cancelling"

    @contextmanager
    def next_job(self):
        if not self.waiting:
            raise LookupError("Empty queue")
        name = next(iter(self.waiting))
        devices = self.waiting.pop(name)
        self.states[name] = "rejected"
        with claim_devices(self.lab, devices, self.probe):
            self.states[name] = "running"
            try:
                yield name
            except BaseException:
                self.states[name] = "failed"
                raise
            else:
                cancelled = self.states[name] == "cancelling"
                self.states[name] = "cancelled" if cancelled else "complete"
