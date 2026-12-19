"""Frontier-Eng benchmark access (user plan 2026-12-03): task list, task config, evaluation through the benchmark's own
unified evaluator (third_party/Frontier-Engineering, frontier_eval.tasks.unified.evaluator.python.evaluate), unchanged.

Runs inside the benchmark's driver environment (.venvs/frontier-eval-driver). A task's config is the benchmark's own
conf/task/<unified|engdesign>.yaml plus the per-task overrides of the released v1 matrix (conf/batch/v1.yaml); the
evaluator timeout is the matrix's algorithm.oe.evaluator.timeout (default 300 s), passed as the benchmark does
(FRONTIER_EVAL_EVALUATOR_TIMEOUT_S).

Agent-facing context ("the task") is what the unified evaluator itself attaches for an agent: the constraints text and
the agent_files (file contents, directory listings) - the artifact keys "constraints" and "agent_file::*".
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

FE = Path(__file__).resolve().parents[1] / "third_party" / "Frontier-Engineering"
if str(FE) not in sys.path:
    sys.path.insert(0, str(FE))
os.environ.setdefault("FRONTIER_ENGINEERING_ROOT", str(FE))

import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

# The paper's five categories (arXiv 2604.12290, section 3 / lab page) for the benchmark ids of the v1 matrix.
CATEGORY = {
    "KernelEngineering/FlashAttention": "computing_quantum", "KernelEngineering/MLA": "computing_quantum",
    "KernelEngineering/TriMul": "computing_quantum", "ComputerSystems/MallocLab": "computing_quantum",
    "Cryptographic/AES-128": "computing_quantum", "Cryptographic/SHA-256": "computing_quantum",
    "Cryptographic/SHA3-256": "computing_quantum",
    "QuantumComputing/task_01_routing_qftentangled": "computing_quantum",
    "QuantumComputing/task_02_clifford_t_synthesis": "computing_quantum",
    "QuantumComputing/task_03_cross_target_qaoa": "computing_quantum",
    "InventoryOptimization/tree_gsm_safety_stock": "operations_research",
    "InventoryOptimization/general_meio": "operations_research",
    "InventoryOptimization/joint_replenishment": "operations_research",
    "InventoryOptimization/finite_horizon_dp": "operations_research",
    "InventoryOptimization/disruption_eoqd": "operations_research",
    "JobShop/abz": "operations_research", "JobShop/swv": "operations_research", "JobShop/ta": "operations_research",
    "PyPortfolioOpt/robust_mvo_rebalance": "operations_research",
    "Robotics/DynamicObstacleAvoidanceNavigation": "robotics_control_energy", "Robotics/PIDTuning": "robotics_control_energy",
    "Robotics/QuadrupedGaitOptimization": "robotics_control_energy",
    "Robotics/RobotArmCycleTimeOptimization": "robotics_control_energy",
    "Robotics/UAVInspectionCoverageWithWind": "robotics_control_energy",
    "EnergyStorage/BatteryFastChargingProfile": "robotics_control_energy",
    "EnergyStorage/BatteryFastChargingSPMe": "robotics_control_energy",
    "SustainableDataCenterControl/hand_written_control": "robotics_control_energy",
    "Optics/adaptive_fault_tolerant_fusion": "optics_communication",
    "Optics/adaptive_temporal_smooth_control": "optics_communication",
    "Optics/phase_dammann_uniform_orders": "optics_communication",
    "Optics/phase_fourier_pattern_holography": "optics_communication",
    "Optics/fiber_wdm_channel_power_allocation": "optics_communication",
    "Optics/fiber_mcs_power_scheduling": "optics_communication",
    "Optics/fiber_guardband_spectrum_packing": "optics_communication",
    "Optics/holographic_multifocus_power_ratio": "optics_communication",
    "Optics/holographic_multiplane_focusing": "optics_communication",
    "WirelessChannelSimulation/HighReliableSimulation": "optics_communication",
    "StructuralOptimization/ISCSO2015": "physical_engineering", "StructuralOptimization/ISCSO2023": "physical_engineering",
    "StructuralOptimization/TopologyOptimization": "physical_engineering",
    "ReactionOptimisation/snar_multiobjective": "physical_engineering",
    "ReactionOptimisation/mit_case1_mixed": "physical_engineering",
    "ReactionOptimisation/reizman_suzuki_pareto": "physical_engineering",
    "Astrodynamics/MannedLunarLanding": "physical_engineering",
    "Aerodynamics/CarAerodynamicsSensing": "physical_engineering",
    "SingleCellAnalysis/predict_modality": "physical_engineering",
    "EngDesign": "physical_engineering",
}
# In the repository's v1 matrix but not among the paper's 47 tasks.
NOT_IN_PAPER = {"StructuralOptimization/PyMOTOSIMPCompliance"}


def v1_tasks() -> list[dict]:
    """The released v1 matrix as [{id, conf, overrides, timeout}], ids as benchmark paths ("EngDesign" for engdesign)."""
    m = yaml.safe_load(open(FE / "frontier_eval" / "conf" / "batch" / "v1.yaml"))
    default_timeout = 300
    for o in m["algorithms"][0]["overrides"]:
        if o.startswith("algorithm.oe.evaluator.timeout="):
            default_timeout = int(o.split("=", 1)[1])
    out = []
    for t in m["tasks"]:
        ov = [o for o in t.get("overrides", []) if o.startswith("task.")]
        to = [int(o.split("=", 1)[1]) for o in t.get("overrides", []) if o.startswith("algorithm.oe.evaluator.timeout=")]
        if t["name"] == "engdesign":
            tid, conf = "EngDesign", "engdesign"
        else:
            tid = next(o.split("=", 1)[1] for o in ov if o.startswith("task.benchmark="))
            conf = "unified"
        out.append({"id": tid, "conf": conf, "overrides": ov, "timeout": to[-1] if to else default_timeout,
                    "category": CATEGORY.get(tid), "in_paper": tid not in NOT_IN_PAPER})
    return out


def task_cfg(t: dict):
    base = OmegaConf.load(FE / "frontier_eval" / "conf" / "task" / f"{t['conf']}.yaml")
    if t["conf"] != "unified":       # engdesign.yaml is a partial override of unified.yaml (name: unified)
        base = OmegaConf.merge(OmegaConf.load(FE / "frontier_eval" / "conf" / "task" / "unified.yaml"), base)
    dotlist = [o[len("task."):] for o in t["overrides"]]
    cfg = OmegaConf.merge(base, OmegaConf.from_dotlist(dotlist))
    return cfg


def spec_of(t: dict):
    from frontier_eval.tasks.unified.spec import load_unified_task_spec
    return load_unified_task_spec(task_cfg=task_cfg(t), repo_root=FE)


def evaluate(t: dict, program_path: str | Path) -> dict:
    """One call of the benchmark's evaluator. Returns {"metrics", "artifacts", "seconds"}."""
    from frontier_eval.tasks.unified.evaluator.python import evaluate as fe_evaluate
    os.environ["FRONTIER_EVAL_EVALUATOR_TIMEOUT_S"] = str(t["timeout"])
    t0 = time.time()
    r = fe_evaluate(str(program_path), spec=spec_of(t))
    dt = time.time() - t0
    metrics = dict(getattr(r, "metrics", r))
    artifacts = dict(getattr(r, "artifacts", {}) or {})
    return {"metrics": metrics, "artifacts": artifacts, "seconds": dt}


def agent_context(artifacts: dict) -> str:
    """The task as the benchmark gives it to an agent: constraints + agent_files (contents or listings)."""
    parts = []
    if artifacts.get("constraints"):
        parts.append("## constraints\n" + str(artifacts["constraints"]))
    for k, v in artifacts.items():
        if k.startswith("agent_file::") and not k.endswith("::error"):
            parts.append(f"## {k[len('agent_file::'):]}\n{v}")
    return "\n\n".join(parts)


def feasible(metrics: dict) -> bool:
    return float(metrics.get("valid", 0.0)) > 0 and float(metrics.get("timeout", 0.0)) == 0


def score(metrics: dict) -> float:
    return float(metrics.get("combined_score"))


def infeasible_reason(metrics: dict | None, note: str = "") -> str | None:
    """Why a candidate is infeasible, from what the benchmark's evaluator reports (None if feasible).

    timeout: the evaluator's timeout flag; crash: the benchmark command failed (non-zero return code) or reported no
    metrics; readonly_violation: the candidate modified read-only benchmark files; constraint_violated: the evaluator ran
    to the end and marked the candidate invalid; no_code / llm_error: no candidate (no evaluator call).
    """
    if metrics is None:
        return "llm_error" if note.startswith("llm_error") else "no_code"
    if feasible(metrics):
        return None
    if float(metrics.get("timeout", 0.0)) > 0:
        return "timeout"
    if float(metrics.get("readonly_violation", 0.0)) > 0:
        return "readonly_violation"
    rc = metrics.get("benchmark_returncode")
    if rc is None or float(rc) != 0:
        return "crash"
    return "constraint_violated"
