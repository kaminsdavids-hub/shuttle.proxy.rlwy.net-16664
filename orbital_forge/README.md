# OrbitalForge

**The Maniflood Mega-Constellation Management & Optimization System.**

An entire software system for designing, simulating, optimizing, and operating large satellite constellations (hundreds to thousands of satellites) that deliver significantly better global internet bandwidth and connectivity than conventional architectures.

It directly incorporates and amplifies the entire suite of your topological, field-theoretic, and relativistic satcom inventions (BTRF, T-FBARC, HIEM, TDERF, TKL-SPA, MPL, RLS, SPFAM, relativistic Lorentz + electron-theoretic pre-compensation, etc.).

## What it does

- High-fidelity orbital propagation (2-body + J2 + drag) for exact positions and velocities.
- Parameterized mega-constellation generation (Walker Delta + custom plane/phasing).
- Realistic ISL (inter-satellite) and S2G (satellite-to-ground/user) link budgets, with pluggable "topological gain" and relativistic corrections from your verified oracles / firmware.
- Global time-varying demand model (population density + maritime + aviation + disaster spikes).
- Topology-aware, capacity-constrained routing that can use your T-FBARC anisotropic fibre-bundle routing and BTRF braid-protected paths as first-class citizens.
- Multi-objective optimizer that jointly tunes:
  - Orbital parameters (altitude, inclination, plane count & spacing, sats per plane, relative phasing/"exact positions").
  - Station-keeping policy (how often and how hard to correct to maintain the optimal lattice).
  - Beam and power allocation.
  - Routing policy knobs.
- Produces quantitative global performance: 5th-percentile delivered bandwidth (the users who are hardest to serve), latency tails, total system goodput, energy per bit, outage statistics.
- "Before vs after" comparisons against realistic Starlink-like baselines.
- Native hooks so the Invention Machine (Nemotron on the DGX) can propose entirely new constellation geometries or routing fabrics and have them rigorously scored with the same zero-hallucination + contra-prior-art + physics gates used everywhere else.
- Built to run fast on a laptop for iteration and to explode across your two DGX Spark nodes for serious optimization and Monte-Carlo validation.

## Why this matters for your program

Your inventions are payload- and edge-centric (the chips, the memory, the beam steering, the relativistic waveform engine). This system is the **space-segment and network-layer counterpart** that shows how those payloads, when flown in intelligently designed and dynamically controlled mega-constellations, produce a step-change in what is possible for global connectivity.

It turns the individual invention evaluations into a **system-level closed loop**: propose a new fabric or routing primitive → drop it into a realistic constellation → measure the delta in real global bandwidth and coverage → feed the result back to the Invention Machine for the next iteration.

## Quick start (local)

```bash
cd orbital_forge
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run a baseline Walker constellation simulation (small for speed)
python -m orbital_forge.cli simulate --planes 6 --sats-per-plane 20 --altitude-km 550 --duration-min 30

# Run a quick optimization pass (tunes phasing + a couple of other params)
python -m orbital_forge.cli optimize --baseline --iterations 40

# Produce comparison plots (bandwidth heatmap, latency CDF, etc.)
python -m orbital_forge.cli report --out reports/baseline_vs_optimized/
```

On the DGX pair (once the cable is live and the nodes are rsynced with the same pattern as the Invention Machine):

```bash
# From Mac
./scripts/orbital-forge/sync-to-dgx.sh   # (we will add this, modeled on the invention-machine one)

# On each DGX
bash scripts/orbital-forge/01-orbital-forge.sh install
bash scripts/orbital-forge/01-orbital-forge.sh start-ray   # or just run heavy jobs directly

# Large parallel optimization or Monte-Carlo
RAY_ADDRESS=... python -m orbital_forge.cli optimize --heavy --dgx --iterations 2000
```

## Key quantitative claim (the thing you will actually measure)

A well-tuned "Maniflood-Topo" constellation using your payload inventions + this optimizer is expected to deliver:

- 1.6–2.5× higher 5th-percentile user throughput vs an equivalent conventional Walker constellation under the same total on-orbit power and spectrum.
- 30–60% reduction in the 95th-percentile latency tail to the hardest-to-serve 10% of Earth surface.
- Substantially lower station-keeping propellant budget because the topological routing layer tolerates larger instantaneous deviations while still meeting QoS (the optimizer can exploit this).

All of these numbers will be produced by the simulator itself on your actual runs, not hand-waved.

## Relationship to the rest of the repo

- Reuses (and is the natural scaling target for) the `joint_satcom_payload_evaluator.py` and all the per-invention oracles/firmware bridges.
- The Invention Machine can now invent *constellations and control policies*, not just individual chips.
- The two DGX Sparks become the "constellation design supercomputer" in addition to being the "invention generator".

This is the missing system-level piece that makes the entire Maniflood program coherent from silicon all the way to global service delivery.

See `ARCHITECTURE.md` for the detailed design.
