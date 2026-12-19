| task | category | evaluator needs | s/eval (median of 3; runs) | deterministic | start score | selected / why not |
|---|---|---|---|---|---|---|
| Astrodynamics/MannedLunarLanding | physical_engineering | special software: GNU Octave (run here from a Singularity image) | 20.4 (41.5; 18.5; 20.4) | True | 4577.437 | yes |
| SingleCellAnalysis/predict_modality | physical_engineering | CPU + OpenProblems data download (public S3) | 54.3 (68.5; 47.0; 54.3) | True | 0.0 | starting solution not feasible in every run (could not prepare candidate inputs: Failed to download https://openproblems-data) |
| QuantumComputing/task_01_routing_qftentangled | computing_quantum | CPU | 31.3 (42.4; 31.3; 29.5) | True | 0.209 | yes |
| QuantumComputing/task_02_clifford_t_synthesis | computing_quantum | CPU | 295.1 (299.0; 295.1; 295.1) | True | -1e+18 | starting solution not feasible in every run (benchmark timeout: Command '['bash', '-c', 'bash frontier_eval/run_eval.sh /scra); evaluation 295 s >= 120 s |
| QuantumComputing/task_03_cross_target_qaoa | computing_quantum | CPU | 108.4 (125.2; 108.4; 99.0) | True | 1.4743 | yes |
| Cryptographic/AES-128 | computing_quantum | CPU (C++ build, OpenSSL check) | 16.4 (20.6; 16.4; 16.4) | False | 23.008 | not deterministic (score varies across the 3 runs; no seed controls it) |
| Cryptographic/SHA-256 | computing_quantum | CPU (C++ build, OpenSSL check) | 8.1 (18.1; 8.1; 7.8) | False | 38.5893 | not deterministic (score varies across the 3 runs; no seed controls it) |
| Cryptographic/SHA3-256 | computing_quantum | CPU (C++ build, OpenSSL check) | 6.4 (16.9; 6.4; 4.7) | False | 75.3246 | not deterministic (score varies across the 3 runs; no seed controls it) |
| EnergyStorage/BatteryFastChargingProfile | robotics_control_energy | CPU | 1.3 (16.9; 1.3; 1.3) | True | 71.2806 | yes |
| EnergyStorage/BatteryFastChargingSPMe | robotics_control_energy | CPU | 1.4 (17.0; 1.2; 1.4) | True | 66.1636 | yes |
| SustainableDataCenterControl/hand_written_control | robotics_control_energy | CPU + dc-rl checkout (public GitHub) | 19.8 (35.9; 19.8; 19.6) | False | 8.3149 | not deterministic (score varies across the 3 runs; no seed controls it) |
| ReactionOptimisation/snar_multiobjective | physical_engineering | CPU (Summit emulator, python 3.9 env) | 187.6 (211.1; 184.9; 187.6) | True | 57.5234 | evaluation 188 s >= 120 s |
| ReactionOptimisation/mit_case1_mixed | physical_engineering | CPU (Summit emulator, python 3.9 env) | 142.7 (157.9; 142.7; 129.1) | True | 87.3082 | evaluation 143 s >= 120 s |
| ReactionOptimisation/reizman_suzuki_pareto | physical_engineering | CPU (Summit emulator, python 3.9 env) | 137.5 (159.9; 136.8; 137.5) | True | 63.5202 | evaluation 138 s >= 120 s |
| Optics/adaptive_temporal_smooth_control | optics_communication | CPU | 61.5 (81.0; 50.3; 61.5) | True | 0.3152 | yes |
| Optics/adaptive_fault_tolerant_fusion | optics_communication | CPU | 71.1 (91.6; 71.1; 69.2) | True | 0.3959 | yes |
| Optics/phase_fourier_pattern_holography | optics_communication | CPU | 98.4 (153.8; 98.4; 79.7) | True | 32.6457 | yes |
| Optics/phase_dammann_uniform_orders | optics_communication | CPU | 87.2 (127.7; 87.2; 73.5) | True | 26.8969 | yes |
| Optics/fiber_wdm_channel_power_allocation | optics_communication | CPU | 31.0 (41.0; 30.4; 31.0) | True | 0.3255 | yes |
| Optics/fiber_mcs_power_scheduling | optics_communication | CPU | 17.0 (24.4; 17.0; 16.9) | True | 0.3297 | yes |
| Optics/fiber_guardband_spectrum_packing | optics_communication | CPU | 31.1 (51.3; 31.1; 31.1) | True | 0.3861 | yes |
| Optics/holographic_multifocus_power_ratio | optics_communication | CPU | 38.7 (59.6; 38.7; 37.6) | True | 0.3927 | yes |
| Optics/holographic_multiplane_focusing | optics_communication | CPU | 74.5 (107.5; 74.5; 71.4) | True | 0.3302 | yes |
| ComputerSystems/MallocLab | computing_quantum | CPU + WebAssembly toolchain (wasi-sdk, wasmtime; benchmark setup script) | 10.1 (20.9; 9.0; 10.1) | False | 27.2463 | not deterministic (score varies across the 3 runs; no seed controls it) |
| InventoryOptimization/tree_gsm_safety_stock | operations_research | CPU | 21.3 (30.6; 20.6; 21.3) | True | 0.3813 | yes |
| InventoryOptimization/general_meio | operations_research | CPU | 19.4 (25.5; 18.4; 19.4) | True | 0.1825 | yes |
| InventoryOptimization/joint_replenishment | operations_research | CPU | 21.3 (29.9; 21.3; 18.4) | True | 0.3034 | yes |
| InventoryOptimization/finite_horizon_dp | operations_research | CPU | 39.2 (52.5; 36.7; 39.2) | True | 0.3673 | yes |
| InventoryOptimization/disruption_eoqd | operations_research | CPU | 26.7 (36.4; 26.7; 18.9) | True | 0.3642 | yes |
| PyPortfolioOpt/robust_mvo_rebalance | operations_research | CPU | 5.7 (14.5; 5.7; 3.6) | True | 32.9827 | yes |
| JobShop/abz | operations_research | CPU | 67.6 (73.6; 67.6; 61.4) | True | 80.5042 | yes |
| JobShop/swv | operations_research | CPU | 226.8 (240.0; 224.3; 226.8) | True | 81.6325 | evaluation 227 s >= 120 s |
| JobShop/ta | operations_research | CPU | 368.8 (352.4; 368.8; 371.9) | True | 78.8 | evaluation 369 s >= 120 s |
| StructuralOptimization/ISCSO2015 | physical_engineering | CPU | 29.7 (44.7; 29.0; 29.7) | True | -5401.589 | yes |
| StructuralOptimization/ISCSO2023 | physical_engineering | CPU | 33.5 (45.5; 33.2; 33.5) | True | -77813242.90462679 | yes |
| StructuralOptimization/TopologyOptimization | physical_engineering | CPU | 37.8 (51.1; 37.8; 36.7) | True | -195.9153 | yes |
| Robotics/DynamicObstacleAvoidanceNavigation | robotics_control_energy | CPU | 7.4 (11.1; 7.4; 5.6) | True | 0.0722 | yes |
| Robotics/PIDTuning | robotics_control_energy | CPU | 10.8 (19.7; 10.8; 10.6) | True | 0.0366 | yes |
| Robotics/UAVInspectionCoverageWithWind | robotics_control_energy | CPU | 25.5 (31.5; 23.1; 25.5) | True | 28.8519 | yes |
| WirelessChannelSimulation/HighReliableSimulation | optics_communication | CPU | 41.1 (50.0; 32.2; 41.1) | False | -1e+18 | starting solution not feasible in every run (evaluation run modified the SOURCE benchmark tree at /scratch/pioneer/users/yxs1); not deterministic (score varies across the 3 runs; no seed controls it) |
| Robotics/QuadrupedGaitOptimization | robotics_control_energy | CPU | 32.0 (39.0; 32.0; 29.3) | True | 0.0221 | yes |
| Robotics/RobotArmCycleTimeOptimization | robotics_control_energy | CPU | 32.4 (47.4; 24.4; 32.4) | True | 0.2922 | yes |
| Aerodynamics/CarAerodynamicsSensing | physical_engineering | GPU + PhySense data/checkpoint (public) | 14.8 (32.0; 14.8; 14.2) | True | -1e+18 | needs a GPU; starting solution not feasible in every run (submission.json not generated: expected output 'submission.json' not produced (r) |
| KernelEngineering/MLA | computing_quantum | GPU (CUDA/Triton kernel timing) | 4.1 (16.1; 4.1; 3.7) | True | 0.0 | needs a GPU; starting solution not feasible in every run (candidate worker closed its response pipe (returncode=1); stderr: bwrap: pivot_r) |
| KernelEngineering/TriMul | computing_quantum | GPU (CUDA/Triton kernel timing) | 3.7 (5.2; 3.7; 3.6) | True | 0.0 | needs a GPU; starting solution not feasible in every run (candidate worker closed its response pipe (returncode=1); stderr: bwrap: pivot_r) |
| KernelEngineering/FlashAttention | computing_quantum | GPU (CUDA/Triton kernel timing) | 3.7 (5.3; 3.7; 3.6) | True | 0.0 | needs a GPU; starting solution not feasible in every run (candidate worker closed its response pipe (returncode=1); stderr: bwrap: pivot_r) |
| EngDesign | physical_engineering | container: Docker image built from the benchmark's Dockerfile (webots base); README asks for a Docker Hub login | None () | None | None | needs a Docker image (no Docker here; Singularity cannot build from the Dockerfile; Docker Hub login asked); not measured |
