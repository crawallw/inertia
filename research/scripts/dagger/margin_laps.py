"""Solo laps that report how close the car gets to the track limits (not just pass/fail).

    <sim venv>/bin/python research/scripts/dagger/margin_laps.py OUT.json --weights DIR [DIR ...] [--gains 0.9 1.0]

max_wheel_excess_m: largest wheel distance beyond the track edge (negative = margin left).
max_lateral_frac: largest |centre offset| / half-width on that side (1.0 = centre of car on the edge).
"""
import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
TRACKS = ["Spielberg", "Silverstone", "Spa", "Zandvoort"]


def work(job):
    wdir, gain, track, seed = job
    sys.path.insert(0, str(REPO))
    from participants.baseline import Driver
    from rollout import rollout

    drv = Driver()
    drv.load(Path(wdir))
    drv.config["speed_gain"] = gain
    summary, _ = rollout(track, driver=drv.drive, seed=seed, cutoff_s=130.0)
    return {**summary, "weights": Path(wdir).name, "gain": gain}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--gains", nargs="+", type=float, default=[1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    jobs = list(itertools.product(a.weights, a.gains, TRACKS, a.seeds))
    with Pool(a.jobs) as pool:
        res = pool.map(work, jobs, chunksize=1)
    a.out.write_text(json.dumps(res, indent=1))
    for (w, g), rows in itertools.groupby(sorted(res, key=lambda r: (r["weights"], r["gain"])), key=lambda r: (r["weights"], r["gain"])):
        rows = list(rows)
        laps = {r["track"]: r["lap_time_s"] for r in rows}
        print(f"{w:12s} gain {g:4.2f}  valid {sum(r['valid'] for r in rows)}/{len(rows)}  "
              f"worst wheel excess {max(r['max_wheel_excess_m'] for r in rows):+.3f} m  "
              f"worst lateral frac {max(r['max_lateral_frac'] for r in rows):.2f}  laps {laps}")


if __name__ == "__main__":
    main()
