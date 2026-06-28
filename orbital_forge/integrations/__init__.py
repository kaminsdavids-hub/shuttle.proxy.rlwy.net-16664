"""
Invention Machine + Joint Evaluator + OrbitalForge integration layer.

This package wires the three major Maniflood systems together so that:

- The Invention Machine (Nemotron proposer + PatentsView RAG + physics gates)
  can generate proposals not only for individual chips/fabrics but for
  complete payload configurations + constellation geometries + routing policies.

- Those proposals are rigorously scored by:
  1. The Joint Multi-Invention Evaluator (per-satellite power/mass/TID/thermal/
     feasibility for the coordinated suite: BTRF, T-FBARC, HIEM, TDERF, TKL-SPA,
     relativistic pre-comp, ponderomotive/MPL, etc.).
  2. A full (or shortened) OrbitalForge simulation that measures the *system-level*
     impact on global broadband: 5th-percentile delivered bandwidth (the floor
     for the worst-served users on Earth), latency tails, outage fraction,
     total goodput, and station-keeping cost.

- The combined result is returned in a form that the Invention Machine's
  existing acceptance gates (schema, novelty, physics/system constraints) can
  consume, plus rich diagnostics for the proposer (LLM or human) to self-correct.

This closes the loop from "invent a new topological fabric" all the way to
"invent a mega-constellation whose global performance is materially better
because of that fabric, and prove it with the same zero-hallucination discipline."

See joint_evaluator_adapter.py for the main entry point.
"""
from .joint_evaluator_adapter import (  # noqa: F401
    evaluate_constellation_proposal,
    ConstellationProposal,
    ConstellationEvaluationResult,
    DEFAULT_JOINT_CONFIG,
)
