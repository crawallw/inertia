"""Multi-car traffic test in the public simulator's physics (it has no race mode, so we build one).

The ego car runs our real driver (camera frames + a radar computed from true poses); opponents are the
privileged map expert at lower speed limits. f1tenth's GJK check reports car-to-car contact.
The camera does not render other cars, so this tests the radar traffic layer, not vision.

    <sim venv>/bin/python research/scripts/traffic/race_harness.py OUT.json --weights <dir> \
        [--config '{"overtake_bias": 0.05}'] [--tracks Spielberg Spa] [--seconds 60]

Radar conventions used here (and assumed by participants/traffic.py): ego frame, longitudinal > 0 ahead,
lateral > 0 left, closing speed > 0 when the range is shrinking.
"""
import argparse
import itertools
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "dagger"))
sys.path.insert(0, str(REPO))

import gymnasium as gym  # noqa: E402
from simulation.grand_prix import pov  # noqa: E402
from simulation.grand_prix.policy import CarState, FrameHistory, Observation, OpponentReading  # noqa: E402
from simulation.grand_prix.time_trial import TimeTrialConfig  # noqa: E402

from expert import expert_action  # noqa: E402
from rollout import _assets  # noqa: E402

TRACKS = ["Spielberg", "Silverstone", "Spa", "Zandvoort"]


def radar(i_ego, xs, ys, yaws, vxs, vys, stations, length, params):
    ex, ey, eyaw = xs[i_ego], ys[i_ego], yaws[i_ego]
    c, s = math.cos(eyaw), math.sin(eyaw)
    ev = np.array([c * vxs[i_ego] - s * vys[i_ego], s * vxs[i_ego] + c * vys[i_ego]])
    readings = []
    for j in range(len(xs)):
        if j == i_ego:
            continue
        dx, dy = xs[j] - ex, ys[j] - ey
        rng = math.hypot(dx, dy)
        cj, sj = math.cos(yaws[j]), math.sin(yaws[j])
        ov = np.array([cj * vxs[j] - sj * vys[j], sj * vxs[j] + cj * vys[j]])
        closing = -float(np.dot([dx, dy], ov - ev)) / max(rng, 1e-6)
        lon, lat = c * dx + s * dy, -s * dx + c * dy
        gap = (stations[j] - stations[i_ego] + length / 2) % length - length / 2
        readings.append(OpponentReading(
            valid=True, range_m=rng, longitudinal_m=lon, lateral_m=lat, side=int(np.sign(lat)), track_gap_m=gap,
            closing_speed_mps=closing, track_closing_speed_mps=closing,
            relative_heading_rad=(yaws[j] - eyaw + math.pi) % (2 * math.pi) - math.pi,
            length_m=params["length"], width_m=params["width"]))
    readings.sort(key=lambda r: r.range_m)
    readings = readings[:4]
    return tuple(readings) + (OpponentReading(),) * (4 - len(readings))


def race(job):
    track, scenario, opp_speed, cfg_name, cfg, weights, seconds, seed = job
    from participants.baseline import Driver

    assets, geometry, texture, origin = _assets(track)
    config = TimeTrialConfig(map_name=track, seed=seed)
    camera = pov.PovCamera(texture, origin, width=config.image_width, height=config.image_height,
                           supersample=config.camera_supersample)
    rng = np.random.default_rng(seed)
    # Opponents ahead of ego on the racing line (or slightly offset), like a grid / a slower car to pass.
    if scenario == "one_ahead":
        offsets = [(4.0, 0.0)]
    elif scenario == "stopped":  # a retired car parked on the line, slightly off-centre
        offsets = [(12.0, float(rng.uniform(-0.3, 0.3)))]
    elif scenario == "grid":
        offsets = [(2.5, 0.25), (5.0, -0.25), (7.5, 0.25)]
    else:  # "train": cars in line on the centre
        offsets = [(3.0, 0.0), (5.0, 0.0), (7.0, 0.0)]
    s0 = float(rng.uniform(0, geometry.length_m))
    poses = [geometry.point_at(s0, 0.0)]
    poses += [geometry.point_at(s0 + d, lat) for d, lat in offsets]
    poses = np.array([[x, y, h] for x, y, h in poses])
    n = len(poses)
    env = gym.make("f1tenth_gym:f1tenth-v0", config={
        "map": assets.track, "seed": seed, "num_agents": n, "timestep": config.physics_timestep_s, "model": "st",
        "integrator": "rk4", "control_input": ["speed", "steering_angle"], "observation_config": {"type": "original"}})
    assets.runoff.install(env)
    drv = Driver()
    wdir = Path(weights)
    drv.load(wdir)
    drv.config.update(cfg)
    from participants.traffic import TrafficLayer
    drv.traffic = TrafficLayer(drv.config)
    history = FrameHistory()
    interval = config.control_interval_steps()
    length = geometry.length_m
    out = {"track": track, "scenario": scenario, "opp_speed": opp_speed, "config": cfg_name, "seed": seed,
           "collision": None, "ego_progress_m": 0.0, "min_gap_m": 99.0, "passes": 0, "time_s": seconds}
    try:
        state, _ = env.reset(seed=seed, options={"poses": poses})
        params = env.unwrapped.sim.agents[0].params
        prev_st = [geometry.project(p[0], p[1]).s_m for p in poses]
        travelled = np.zeros(n)
        control = np.zeros((n, 2))
        for step in range(int(seconds / config.physics_timestep_s)):
            xs, ys, yaws = (np.asarray(state[k], float) for k in ("poses_x", "poses_y", "poses_theta"))
            vxs = np.asarray(state["linear_vels_x"], float)
            vys = np.asarray(state.get("linear_vels_y", np.zeros(n)), float)
            if step % interval == 0:
                tick = step // interval
                stations = [geometry.project(xs[i], ys[i]).s_m for i in range(n)]
                frame = camera.render(xs[0], ys[0], yaws[0])
                obs = Observation(frame, float(vxs[0]), tick, "race", car_state=CarState(),
                                  previous_frame=history.advance(frame, tick),
                                  opponents=radar(0, xs, ys, yaws, vxs, vys, stations, length, params))
                action = drv.drive(obs)
                control[0] = [action.steering_rad, min(action.target_speed_mps, 8.0)]
                for i in range(1, n):
                    st, sp = expert_action(geometry, xs[i], ys[i], yaws[i], vxs[i], max_speed=opp_speed,
                                           lateral_accel=4.0, braking=5.6,
                                           lateral_offset=offsets[i - 1][1])
                    control[i] = [st, sp]
                for r in obs.opponents:
                    if r.valid and r.longitudinal_m > 0:
                        out["min_gap_m"] = min(out["min_gap_m"], r.range_m - params["length"])
            state, _, terminated, truncated, _ = env.step(control)
            if bool(state["collisions"][0]):
                idx = int(env.unwrapped.sim.collision_idx[0]) if hasattr(env.unwrapped.sim, "collision_idx") else -1
                out["collision"] = "car" if idx >= 0 else "wall"
                out["time_s"] = round((step + 1) * config.physics_timestep_s, 2)
                break
            for i in range(n):
                st_i = geometry.project(float(state["poses_x"][i]), float(state["poses_y"][i])).s_m
                travelled[i] += (st_i - prev_st[i] + length / 2) % length - length / 2
                prev_st[i] = st_i
        # A pass = ego finished ahead of an opponent it started behind.
        start_gaps = [d for d, _ in offsets]
        out["passes"] = int(sum(travelled[0] > travelled[i] + start_gaps[i - 1] for i in range(1, n)))
        out["ego_progress_m"] = round(float(travelled[0]), 2)
        out["opp_progress_m"] = round(float(np.mean(travelled[1:])), 2)
    finally:
        env.close()
    out["min_gap_m"] = round(out["min_gap_m"], 3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--configs", default='{"off": {"traffic": false}, "follow": {}}',
                    help="JSON {name: driver_config overrides}")
    ap.add_argument("--tracks", nargs="+", default=TRACKS)
    ap.add_argument("--scenarios", nargs="+", default=["one_ahead", "grid", "train"])
    ap.add_argument("--opp-speeds", nargs="+", type=float, default=[3.0, 4.5])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    configs = json.loads(a.configs)
    jobs = [(t, sc, v, name, cfg, str(Path(a.weights).resolve()), a.seconds, seed)
            for t, sc, v, (name, cfg), seed in itertools.product(a.tracks, a.scenarios, a.opp_speeds,
                                                               configs.items(), a.seeds)]
    with Pool(a.jobs) as pool:
        results = pool.map(race, jobs, chunksize=1)
    a.out.write_text(json.dumps(results, indent=1))
    for name in configs:
        rs = [r for r in results if r["config"] == name]
        car = sum(r["collision"] == "car" for r in rs)
        wall = sum(r["collision"] == "wall" for r in rs)
        passes = sum(r["passes"] for r in rs)
        prog = np.mean([r["ego_progress_m"] for r in rs])
        print(f"{name:14s} races {len(rs):3d}  car-contact {car:3d}  wall {wall:3d}  passes {passes:3d}  "
              f"mean ego progress {prog:6.1f} m  min gap {min(r['min_gap_m'] for r in rs):.2f} m")


if __name__ == "__main__":
    main()
