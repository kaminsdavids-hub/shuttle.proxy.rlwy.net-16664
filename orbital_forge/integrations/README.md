# Invention Machine ↔ Joint Evaluator ↔ OrbitalForge Wiring

This directory contains the adapter that closes the loop between the three major Maniflood systems:

- **Invention Machine** (`invention_machine/`): Nemotron proposer + PatentsView RAG (contra-prior-art) + constraint validators. Now capable of proposing not only individual chips/fabrics but entire coordinated payload suites + mega-constellation geometries + routing policies.

- **Joint Multi-Invention Evaluator** (`invention-machine/system_evaluator/joint_satcom_payload_evaluator.py`): Given a `JointConfig`, computes per-satellite power, mass, TID margin, availability, composite performance, and feasibility for the full coordinated suite (BTRF, T-FBARC, HIEM, TDERF, TKL-SPA, relativistic Lorentz + electron-theoretic pre-compensation, ponderomotive/MPL beam steering, etc.). Uses the exact same firmware bridges and physics surrogates as the rest of the program.

- **OrbitalForge** (`orbital_forge/`): High-fidelity constellation propagator + link model (with live hooks to the topological oracles) + time-stepped simulator + (future) multi-objective optimizer. Measures the *system-level* outcome: 5th-percentile global delivered bandwidth (the floor for the worst-served users on Earth), latency tails, outage fraction, total goodput, and station-keeping cost.

## The adapter

`joint_evaluator_adapter.py` is the single place that:

1. Normalizes a proposal coming from the LLM (or a JSON file, or the optimizer) into:
   - A `JointConfig` for the per-satellite joint evaluator.
   - A `WalkerConstellation` + `SimConfig` for OrbitalForge (including phasing strategy and routing policy hints).

2. Runs both evaluators (with graceful fallbacks when firmware bridges are not present).

3. Produces a `ConstellationEvaluationResult` containing:
   - Joint numbers (`joint_power_w`, `joint_mass_g`, `joint_feasible`, `joint_composite`, availability, etc.).
   - Constellation system numbers (`const_p05_gbps`, `const_outage_frac`, `const_p95_latency_ms`, goodput, station-keeping proxy).
   - A combined `system_feasible` bool + `system_errors` list (the hard "physics gate" for the whole system).
   - A scalar `system_score` that the proposer or the OrbitalForge optimizer can climb.
   - Rich `diagnostics` (claimed vs computed budgets, raw joint/sim outputs, routing policy, etc.) so the proposer can self-correct.

`to_invention_machine_dict(...)` flattens the result into something the existing Invention Machine schema, PatentRAG, and validators can consume directly.

## How the Invention Machine uses it

- `invention_machine/pipelines/constellation_invention_pipeline.py` is the direct parallel of the regular chip/fabric pipeline.
- It uses a specialized `generate_constellation_proposal` prompt on the NemotronClient.
- After schema + textual novelty (RAG), it calls the adapter.
- It then runs `SystemConstraintValidator` (the system-level analogue of `PhysicsConstraintValidator`).
- Only proposals that pass **all** gates (schema, novelty, joint feasibility, system floor performance) are accepted.

You can invoke it with:

```bash
cd invention_machine
INVENTION_MOCK=1 PYTHONPATH=. python pipelines/constellation_invention_pipeline.py \
  --prompt "Design a 300-400 satellite LEO constellation at ~535 km that uses TDERF + T-FBARC + HIEM + relativistic pre-compensation to raise 5th-percentile global bandwidth >1.8× vs a conventional Walker of the same total power."
```

Or via the unified entry point:

```bash
INVENTION_MOCK=1 PYTHONPATH=. python pipelines/invention_pipeline.py --mode constellation --prompt "..."
```

There is also `examples/run_constellation_proposal.py` for a self-contained demo.

## On the DGX pair

Once the two DGX Sparks are online (and have the full `invention-machine/` + `invention_machine/` + `orbital_forge/` trees), the same adapter path works at full fidelity:

- The heavy joint evaluator Monte-Carlo and long OrbitalForge simulations can be farmed across the two nodes (Ray or joblib).
- The Invention Machine (Nemotron) can run on one node while the other acts as a fast evaluator farm.
- High-quality accepted constellation proposals become seeds for the full multi-objective OrbitalForge optimizer (altitude, planes, full phasing, ISL topology, station-keeping policy, routing weights).

This is how the program goes from "I invented a new topological fabric" to "I invented a complete mega-constellation whose global service is materially better because of that fabric, and here is the rigorous proof."

## Future extensions (already planned)

- Full multi-objective optimizer in OrbitalForge that can take adapter results as warm-start candidates.
- Learned station-keeping / routing policy (small net) trained with the adapter as the reward model.
- "System-level prior art" RAG that searches for previous constellation + payload system patents instead of (or in addition to) single-device patents.
- Direct feedback of adapter diagnostics into the proposer prompt for tighter self-correction loops.
