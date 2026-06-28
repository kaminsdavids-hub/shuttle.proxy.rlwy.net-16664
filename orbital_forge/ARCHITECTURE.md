# OrbitalForge Architecture

## Philosophy

Mega-constellations are not just "lots of satellites in Walker shells." The performance (especially the floor performance for users in remote, high-latitude, or oceanic regions) is dominated by a small number of coupled decisions:

- Exact relative positions and velocities (phasing within and across planes) — this is where "near exact" optimization lives.
- The routing topology and how gracefully it degrades when geometry is imperfect.
- How the on-board hardware (your topological fabrics, homotopy memory, anisotropic routers, relativistic engines) turns raw link budgets into usable end-to-end capacity and resilience.

OrbitalForge makes those couplings first-class and optimizable.

## Layers (bottom-up)

1. **Orbital Mechanics (orbit.py)**
   - ECI state vectors (r, v) for every satellite.
   - Propagator: Keplerian + J2 + simple atmospheric drag (enough for multi-day station-keeping studies).
   - Constellation model: N planes, M sats/plane, altitude, inclination, RAAN spacing, relative mean anomalies (the "phasing" variables the optimizer lives and dies on).
   - "Exact position maintenance" is expressed as a station-keeping policy: periodic small delta-v in along-track / cross-track that the optimizer also designs.

2. **Payload & Link Layer (link_model.py)**
   - For every potential ISL and every potential S2G link at a given time, compute:
     - Free-space loss, pointing loss, atmospheric loss (elevation-dependent).
     - Modulation/coding margin.
     - "Topological enhancement factors" and relativistic pre-compensation gains, obtained by calling the exact same verified oracles / firmware bridges used in the joint evaluator (T-FBARC section energy, BTRF braid invariants, HIEM homotopy class, TDERF defect routing cost, relativistic Lorentz boost predictors, ponderomotive lens gain, etc.).
   - Result: time-varying edge capacities (Gbps) and latencies (ms) that already embed the advantage of flying your inventions.

3. **Demand (traffic.py)**
   - Quasi-uniform global grid (Fibonacci or equal-area).
   - Base offered load per cell derived from population + known high-value routes (trans-oceanic cables substitutes, polar routes, aviation corridors).
   - Time modulation (diurnal, weekly, event-driven spikes).
   - Each cell also carries a "minimum QoS floor" requirement (the thing the optimizer is usually trying to raise for the worst cells).

4. **Network & Routing (routing.py)**
   - At each simulation step the visible + feasible graph (sats + ground gateways) with capacities from the link layer.
   - Multiple routing modes, selectable per run or per policy:
     - Classical: shortest-path latency, or max-flow with linear costs.
     - Topological (the Maniflood advantage):
       - Prefer paths whose cumulative T-FBARC section energy or BTRF braid curvature is low (lower power, higher protection).
       - Use HIEM-style homotopy classes to remember "good" route families across geometry changes so handovers don't cause full re-convergence.
       - TDERF defect fabrics on the payload allow the router to treat certain ISLs as "almost free" in energy when the defect lanes are aligned.
   - The router returns, for every demand cell: delivered rate, latency, and drop indicator.

5. **Simulation Engine (simulator.py)**
   - Discrete time steps (1–60 s typical for optimization, 0.1 s for high-fidelity handover studies).
   - At each step: propagate all sats, recompute all links, run routing against current demand, accumulate metrics.
   - Metrics emitted:
     - Global delivered goodput (Tbps).
     - Per-cell delivered rate time series → 5th, 50th, 95th percentile over the surface and over time.
     - Latency CDF (user-experienced).
     - Outage fraction (cells below QoS floor for >T seconds).
     - Total station-keeping delta-v expended.
     - On-board power and compute headroom (cross-checked against the joint payload evaluator constraints).
   - Can be run in "frozen geometry" mode for very fast optimization or full dynamic mode.

6. **Optimizer (optimizer.py)**
   - Decision vector (example):
     - altitude, inclination
     - n_planes, sats_per_plane
     - RAAN offsets (or just relative plane spacing)
     - per-plane mean-anomaly offsets (the critical "exact positions" — often  M values per plane)
     - ISL connectivity degree / topology class (ring, mesh, +cross-plane)
     - station-keeping interval and max delta-v per correction
     - beam power allocation policy parameters
     - routing policy weights (how heavily to favor topological vs classical paths)
   - Objectives (simultaneously):
     - Maximize surface 5th-percentile delivered bandwidth (primary "over all of Earth" metric).
     - Minimize 95th-percentile user latency.
     - Minimize total station-keeping propellant proxy.
     - (Soft) respect per-satellite power/mass/TID from the payload evaluator.
   - Algorithm: NSGA-II (pymoo) or differential evolution + local polish, or a custom evolutionary + gradient-free method that can exploit the topological structure. All evaluations are embarrassingly parallel → perfect for the two DGX nodes.
   - The optimizer can be warm-started from real ephemerides or from a known good Walker shell.

7. **Ground Segment & Control (control.py)**
   - Models the command link: uploading new phasing targets, routing tables, beam weights, software-defined payload configurations.
   - On-board state persistence via HIEM-style homotopy memory (so after a radiation hit or eclipse the satellite knows which "topological sector" it is in without a full ground reload).
   - Telemetry model for what comes down (actual vs commanded positions, link quality, on-board oracle health).

8. **Invention Machine Integration Layer (integrations/)**
   - `joint_evaluator_adapter.py`: given a proposed payload configuration (or even a new invention description), map it to oracle parameters, run the joint evaluator for the per-satellite budgets, then run a full OrbitalForge simulation with that payload "flying" on the constellation, and return a rich score vector + pass/fail for the Invention Machine's physics + novelty gates.
   - This closes the loop: the same Nemotron that invents new chips can now invent new *constellations that are optimal for those chips*.

## Scaling to the DGX pair

- Every simulation step for a 1000-satellite constellation with a 0.5° demand grid is compute-heavy but vectorizable (numpy).
- A single optimization run may need 10^3–10^5 full simulations (or surrogate-assisted fewer).
- Ray or joblib makes it trivial to farm independent constellation evaluations across the two nodes.
- The heavy fine-tuning of any learned policy (e.g. a small neural net that outputs station-keeping commands from current geometry + demand) can be done on one node while the other serves as the fast evaluator.

## Relationship to existing code

- Re-exports and calls the same firmware bridges and physics surrogates that `joint_satcom_payload_evaluator.py` already uses.
- LEO kinematics generators in the individual inventions become special cases or validation traces.
- The "verified oracle" discipline is preserved end-to-end.

This is the system that turns seven brilliant payload inventions into a coherent, order-of-magnitude-better global communications service.
