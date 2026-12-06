"""Closed-loop rollouts in the public simulator with access to privileged state (for oracle laps + DAgger).

Mirrors simulation.grand_prix.time_trial.run_lap, but exposes the pose to an expert, can inject
steering noise / expert takeovers, and records (frame, expert label) pairs.
Run with the sim venv's python (needs the public `simulation` package).
"""
import math

import numpy as np

from simulation.grand_prix import pov
from simulation.grand_prix.policy import CarState, FrameHistory, Observation
from simulation.grand_prix.race import TrackGeometry
from simulation.grand_prix.runoff import wheel_track_excesses
from simulation.grand_prix.time_trial import (TimeTrialConfig, load_track_assets, make_env,
                                              start_pose_from_centerline)

from expert import expert_action

_CACHE = {}


def _assets(track, seed=0):
    if track not in _CACHE:
        assets = load_track_assets(track)
        geometry = TrackGeometry(*assets.centerline_widths.T)
        texture, origin = pov.build_texture(geometry.xs, geometry.ys, geometry.w_left, geometry.w_right, seed=seed)
        _CACHE[track] = (assets, geometry, texture, origin)
    return _CACHE[track]


def rollout(track, *, driver=None, expert_kwargs=None, seed=0, start_s=None, start_lateral=0.0,
            start_yaw=0.0, cutoff_s=130.0, record=False, noise_prob=0.0, noise_std=0.15,
            expert_prob=0.0, rng=None, stop_after_length=True):
    """driver: callable(Observation)->Action, or None for the oracle (expert drives).

    Returns (summary, records). records is a dict of arrays when record=True, else None.
    """
    expert_kwargs = expert_kwargs or {}
    rng = rng or np.random.default_rng(seed)
    config = TimeTrialConfig(map_name=track, seed=seed)
    assets, geometry, texture, origin = _assets(track)
    camera = pov.PovCamera(texture, origin, width=config.image_width, height=config.image_height,
                           supersample=config.camera_supersample)
    history = FrameHistory()
    interval = config.control_interval_steps()
    steps = math.floor(cutoff_s / config.physics_timestep_s)
    env = make_env(assets, config)
    rec = {k: [] for k in ("frame", "speed", "x", "y", "yaw", "expert_steer", "expert_speed", "exec_steer",
                           "exec_speed", "source", "tick", "progress")} if record else None
    if start_s is None:
        pose = start_pose_from_centerline(assets.centerline_widths)
    else:
        x0, y0, h0 = geometry.point_at(start_s, start_lateral)
        pose = np.array([[x0, y0, h0 + start_yaw]])
    laps, reason, excursions, off_track, traveled, previous_station, elapsed = 0, "cutoff", 0, False, 0.0, 0.0, 0.0
    max_excess, max_lateral_frac = -1e9, 0.0
    noise_left, noise_value, expert_left = 0, 0.0, 0
    try:
        state, _ = env.reset(seed=seed, options={"poses": pose})
        params = env.unwrapped.sim.agents[0].params
        previous_station = geometry.project(float(pose[0, 0]), float(pose[0, 1])).s_m

        def project_wheel(x, y):
            p = geometry.project(x, y)
            return p.s_m, p.lateral_m

        for step in range(steps):
            x, y, yaw, speed = (float(state[k][0]) for k in ("poses_x", "poses_y", "poses_theta", "linear_vels_x"))
            if step % interval == 0:
                tick = step // interval
                e_steer, e_speed = expert_action(geometry, x, y, yaw, speed, **expert_kwargs)
                source = 1
                if driver is None:
                    steer, target = e_steer, e_speed
                else:
                    frame = camera.render(x, y, yaw)
                    obs = Observation(frame, speed, tick, "practice", car_state=CarState(track_limit_strikes=excursions),
                                      previous_frame=history.advance(frame, tick))
                    if expert_left > 0:
                        expert_left -= 1
                        steer, target, source = e_steer, e_speed, 1
                    elif rng.random() < expert_prob:
                        expert_left = int(rng.integers(5, 20))
                        steer, target, source = e_steer, e_speed, 1
                    else:
                        action = driver(obs)
                        steer, target, source = action.steering_rad, action.target_speed_mps, 0
                    if noise_left > 0:
                        noise_left -= 1
                        steer, source = steer + noise_value, 2
                    elif noise_prob and rng.random() < noise_prob:
                        noise_left, noise_value = int(rng.integers(4, 12)), float(rng.normal(0, noise_std))
                    steer = float(np.clip(steer, -0.4, 0.4))
                if record:
                    if driver is None:
                        frame = camera.render(x, y, yaw)
                    rec["frame"].append(frame)
                    for k, v in (("speed", speed), ("x", x), ("y", y), ("yaw", yaw), ("expert_steer", e_steer),
                                 ("expert_speed", e_speed), ("exec_steer", steer), ("exec_speed", target),
                                 ("source", source), ("tick", tick), ("progress", geometry.project(x, y).s_m)):
                        rec[k].append(v)
                control = np.array([[steer, min(target, 8.0)]])
            state, _, terminated, truncated, _ = env.step(control)
            elapsed = (step + 1) * config.physics_timestep_s
            if bool(state["collisions"][0]):
                reason = "collision"
                break
            x, y, yaw = (float(state[k][0]) for k in ("poses_x", "poses_y", "poses_theta"))
            station = geometry.project(x, y).s_m
            length = geometry.length_m
            traveled += (station - previous_station + length / 2) % length - length / 2
            previous_station = station
            excess = max(wheel_track_excesses(x, y, yaw, project_wheel, geometry.width_at, params))
            max_excess = max(max_excess, excess)
            proj = geometry.project(x, y)
            right_w, left_w = geometry.width_at(proj.s_m)
            max_lateral_frac = max(max_lateral_frac, abs(proj.lateral_m) / (left_w if proj.lateral_m > 0 else right_w))
            outside = excess > 1e-12
            if outside and not off_track:
                excursions += 1
            off_track = outside
            if start_s is None and env.unwrapped.lap_counts[0] > 0 and traveled >= 0.9 * length:
                laps, reason = 1, ("track_limits" if excursions else "completed")
                break
            if start_s is not None and stop_after_length and traveled >= length:
                reason = "length"
                break
            if terminated or truncated:
                reason = "stopped"
                break
    finally:
        env.close()
    summary = {"track": track, "seed": seed, "valid": reason == "completed", "reason": reason, "laps": laps,
               "lap_time_s": round(elapsed, 3) if laps else None, "sim_time_s": round(elapsed, 3),
               "track_limit_excursions": excursions, "progress_m": round(traveled, 3),
               "track_length_m": round(geometry.length_m, 3),
               "max_wheel_excess_m": round(max_excess, 4), "max_lateral_frac": round(max_lateral_frac, 3)}
    if record:
        rec = {k: np.asarray(v) for k, v in rec.items()}
    return summary, rec
