"""Camera driver: road-geometry planner or learned CNN, radar traffic layer, speed cap, mandatory pit stop.

`driver_config.json` in the weights directory selects the policy:
  "policy": "cv" (default, hand-written planner) or "learned" (needs inertia.weights.npz).
Traffic keys (see participants/traffic.py): "traffic" (default true), "traffic_headway_s", ...
"""

import json
import math

import numpy as np

from simulation.grand_prix.policy import Action, Observation

from . import cv_planner
from .traffic import TrafficLayer

DEFAULTS = {"speed_cap": 5.4, "lost_speed": 1.5, "policy": "cv",
            # Learned policy only: weight of the new steering value in an EMA, and max change per step.
            "steer_ema": 0.5, "steer_rate": 0.25,
            # Learned policy only: multiplier on the predicted target speed (before grip scaling and
            # the speed_cap clamp). The training experts never exceed 5.4 m/s; the sim allows 8.
            "speed_gain": 1.0,
            # Practice only: report the camera frame's size and colour stats in the first two actions,
            # so the portal telemetry shows what the server renders (see _probe).
            "practice_probe": True}


class Driver:
    def __init__(self):
        self.config = dict(DEFAULTS)
        self.planner = cv_planner.Driver()
        self.last_steer = 0.0
        self.learned = None
        self.traffic = TrafficLayer(self.config)

    def load(self, weights_dir):
        if weights_dir is not None and (weights_dir / "driver_config.json").is_file():
            self.config.update(json.loads((weights_dir / "driver_config.json").read_text()))
        if self.config["policy"] == "learned":
            from .learned_policy import LearnedPolicy  # warms itself up

            if weights_dir is None:
                raise FileNotFoundError("policy 'learned' needs a weights directory")
            self.learned = LearnedPolicy(weights_dir)
        if self.config["policy"] not in ("cv", "learned"):
            raise ValueError(f"unknown policy {self.config['policy']!r}")
        self.traffic = TrafficLayer(self.config)
        # Warm the projection cache before the first timed action (also the learned fallback).
        cv_planner._centerline(np.zeros((240, 320, 3), dtype=np.uint8))

    def choose_starting_tyre(self, race_info):
        return "medium"

    def drive(self, observation: Observation) -> Action:
        self._calls = getattr(self, "_calls", 0) + 1
        if self.config.get("practice_probe") and self._calls <= 2 and observation.phase == "practice":
            return self._probe(observation, self._calls)
        result = self._drive_learned(observation) if self.learned is not None else None
        if result is None:
            result = self._drive_cv(observation)
        steer, speed = result
        situation = observation.situation
        grip = getattr(situation, "grip_fraction", None)
        if grip is not None:
            speed *= math.sqrt(min(1.0, max(0.4, grip)))
        speed = float(min(max(speed, self.config["lost_speed"]), self.config["speed_cap"]))
        # Traffic last: it may lower the speed below lost_speed (down to traffic_min_speed) to avoid a car.
        steer, speed = self.traffic.apply(steer, speed, observation)
        steer = float(min(max(steer, -0.4), 0.4))

        pit, compound = self._pit(situation)
        return Action(steer, speed, pit, compound)

    @staticmethod
    def _probe(observation, call):
        """Encode frame facts into the logged action (practice only, first two calls, ~0.1 s of driving).

        call 1: target_speed = 2 + height/1000 + width/1e6;  steering = mean pixel value / 1e4
        call 2: target_speed = 2 + fraction of red pixels (R > G+40 and R > B+40; the Python
                renderer's kerbs are red);  steering = fraction of green pixels (G > R+20 and G > B+20) / 100
        """
        frame = np.asarray(observation.frame)
        h, w = frame.shape[:2]
        if call == 1:
            return Action(float(frame.mean()) / 1e4, 2.0 + h / 1000 + w / 1e6)
        r, g, b = (frame[..., i].astype(np.int16) for i in range(3))
        red = float(((r > g + 40) & (r > b + 40)).mean())
        green = float(((g > r + 20) & (g > b + 20)).mean())
        return Action(green / 100, 2.0 + red)

    def _drive_learned(self, observation):
        steer, speed = self.learned.predict(observation.frame, observation.speed_mps)
        if not (math.isfinite(steer) and math.isfinite(speed)):
            return None  # fall back to the planner for this step
        a = self.config["steer_ema"]
        steer = a * steer + (1 - a) * self.last_steer
        rate = self.config["steer_rate"]
        steer = min(max(steer, self.last_steer - rate), self.last_steer + rate)
        self.last_steer = steer
        return steer, speed * self.config["speed_gain"]

    def _drive_cv(self, observation):
        distances, _ = cv_planner._centerline(observation.frame)
        if len(distances):
            action = self.planner.drive(observation)
            steer, speed = action.steering_rad, action.target_speed_mps
            self.last_steer = steer
        else:
            # Never stop dead: the view would not change and the car would stay stuck.
            steer, speed = self.last_steer, self.config["lost_speed"]
        return steer, speed

    @staticmethod
    def _pit(situation):
        """Stop at the first opportunity and keep asking until the stop is served."""
        if (situation is None or not getattr(situation, "pit_window_open", False)
                or getattr(situation, "mandatory_stop_served", False)):
            return False, None
        used = set(getattr(situation, "compounds_used", ()) or ())
        used.add(getattr(situation, "tyre_compound", "medium"))
        compound = next((c for c in ("hard", "medium", "soft") if c not in used), "hard")
        return True, compound
