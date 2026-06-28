#!/usr/bin/env python3
"""
OrbitalForge command-line interface.

Usage examples:
  python -m orbital_forge.cli simulate --planes 8 --sats-per-plane 22 --altitude-km 550 --duration-min 40
  python -m orbital_forge.cli optimize --baseline --iterations 60
  python -m orbital_forge.cli report --last
"""

import argparse
import json
from pathlib import Path
import numpy as np

from .orbit import WalkerConstellation, make_walker_phasing
from .simulator import SimConfig, run_simulation
from .optimizer import optimize_constellation
from .integrations.joint_evaluator_adapter import ConstellationProposal, evaluate_constellation_proposal


def cmd_simulate(args):
    phasing = make_walker_phasing(args.planes, args.sats_per_plane, f=args.f, random=args.random_phasing, seed=args.seed)
    const = WalkerConstellation(
        altitude_m=args.altitude_km * 1000.0,
        inclination_rad=np.deg2rad(args.inclination_deg),
        n_planes=args.planes,
        sats_per_plane=args.sats_per_plane,
        phasing=phasing,
    )
    cfg = SimConfig(
        dt_s=args.dt_s,
        duration_s=args.duration_min * 60.0,
        min_elevation_deg=args.min_elev,
        n_ground_points=args.ground_points,
        seed=args.seed,
    )
    result = run_simulation(const, cfg, demand_gbps_per_cell=args.demand_per_cell, verbose=not args.quiet)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\n=== Simulation complete ===")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))
    print(f"\nWrote full results to {out_dir}/metrics.json")


def cmd_optimize(args):
    if args.real:
        print("=== Real multi-objective optimizer (topological router active) ===")
        base = None
        if args.warm_start:
            try:
                data = json.loads(Path(args.warm_start).read_text())
                base = data if isinstance(data, dict) else None
                print(f"Warm-starting from {args.warm_start}")
            except Exception as e:
                print(f"Could not load warm-start: {e}")

        res = optimize_constellation(
            base_proposal=base,
            n_iterations=args.iterations,
            popsize=10,
            workers=4 if args.dgx else -1,
            verbose=True,
        )
        print("\n=== Best found ===")
        print(json.dumps(res.best_params, indent=2))
        print("Metrics:", res.best_metrics)
        print(f"Evaluations: {res.n_evaluations}")

        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "best_params.json").write_text(json.dumps(res.best_params, indent=2))
        (out_dir / "best_metrics.json").write_text(json.dumps(res.best_metrics, indent=2))
        print(f"\nSaved to {out_dir}")
        return

    # Legacy small grid (still useful for quick sanity)
    print("Running small grid over relative phasing (legacy). Use --real for the full optimizer.")
    best = None
    best_score = -1e9

    for f in range(0, max(1, args.sats_per_plane)):
        phasing = make_walker_phasing(args.planes, args.sats_per_plane, f=f, random=False)
        const = WalkerConstellation(
            altitude_m=args.altitude_km * 1000,
            inclination_rad=np.deg2rad(args.inclination_deg),
            n_planes=args.planes,
            sats_per_plane=args.sats_per_plane,
            phasing=phasing,
        )
        cfg = SimConfig(duration_s=900, n_ground_points=800, seed=123)
        res = run_simulation(const, cfg, demand_gbps_per_cell=0.15, verbose=False)
        score = res["median_of_p05_delivered_gbps"] - 0.3 * res.get("mean_outage_fraction", 0)
        print(f"f={f:2d}  p05={res['median_of_p05_delivered_gbps']:.4f}  outage={res.get('mean_outage_fraction',0):.3f}  score={score:.4f}")
        if score > best_score:
            best_score = score
            best = (f, res)

    print("\nBest phasing parameter f found:", best[0] if best else None)
    if best:
        print("Best metrics:", {k: v for k, v in best[1].items() if k != "history"})


def main():
    p = argparse.ArgumentParser(prog="orbital_forge")
    sub = p.add_subparsers(dest="cmd", required=True)

    # simulate
    ps = sub.add_parser("simulate", help="Run a single constellation simulation")
    ps.add_argument("--planes", type=int, default=6)
    ps.add_argument("--sats-per-plane", type=int, default=20)
    ps.add_argument("--altitude-km", type=float, default=550.0)
    ps.add_argument("--inclination-deg", type=float, default=53.0)
    ps.add_argument("--f", type=int, default=1, help="Walker phasing parameter")
    ps.add_argument("--random-phasing", action="store_true")
    ps.add_argument("--duration-min", type=float, default=30.0)
    ps.add_argument("--dt-s", type=float, default=30.0)
    ps.add_argument("--min-elev", type=float, default=10.0)
    ps.add_argument("--ground-points", type=int, default=1200)
    ps.add_argument("--demand-per-cell", type=float, default=0.18)
    ps.add_argument("--seed", type=int, default=42)
    ps.add_argument("--out", type=str, default="runs/last_sim")
    ps.add_argument("--quiet", action="store_true")
    ps.set_defaults(func=cmd_simulate)

    # optimize
    po = sub.add_parser("optimize", help="Search for better constellation parameters")
    po.add_argument("--planes", type=int, default=6)
    po.add_argument("--sats-per-plane", type=int, default=20)
    po.add_argument("--altitude-km", type=float, default=550.0)
    po.add_argument("--inclination-deg", type=float, default=53.0)
    po.add_argument("--iterations", type=int, default=60)
    po.add_argument("--real", action="store_true", help="Use the full multi-objective optimizer (topological router + DE/EA)")
    po.add_argument("--warm-start", type=str, default="", help="Path to a JSON proposal from the Invention Machine (for warm start)")
    po.add_argument("--dgx", action="store_true", help="Hint that we are on a DGX / multi-node setup (affects parallel workers)")
    po.add_argument("--out", type=str, default="runs/optimizer_best")
    po.add_argument("--baseline", action="store_true", help="Also run a standard evenly-phased baseline (legacy grid)")
    po.set_defaults(func=cmd_optimize)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
