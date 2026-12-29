# AeroWM-Bench: Project Plan & Architecture

> **Compiled:** 2026-12-26  
> **Target Venues:** **NeurIPS 2027 Evaluations & Datasets (ED) Track**, **CoRL 2027**, **ICRA 2028** *(optional early pilot: IROS 2027 / IEEE RA-L)*  
> **Team & Scope:** 2–4 students, 10–12 months, **simulation-first** (no physical drone required) with **real-flight offline grounding** (`NeuroBEM`, `UZH-FPV`).  
> **Companion catalogs:** [`fyp-sim-benchmark-non-humanoid-ideas-2026.md`](fyp-sim-benchmark-non-humanoid-ideas-2026.md) (Idea 9 summary) · [`fyp-sim-benchmark-world-model-ideas-2026.md`](fyp-sim-benchmark-world-model-ideas-2026.md) (venue calendar & NeurIPS ED acceptance checklist).

---

## 1. Core Idea & Contrast with `DroneWAM` (`arXiv:2609.33148`)

Think of **`AeroWM-Bench`** as building the **actual stormy obstacle-course flight exam** for AI drone "brains" (world models), rather than only grading them on a prerecorded written test:

- **What `DroneWAM` did (`arXiv:2609.33148`, Sept 2026):** Built a fast JEPA-based visual world-action model and released the simulated `DroneNav-6D` dataset, evaluated largely **open-loop**—measuring trajectory error (ATE) against prerecorded flights and single-pass inference latency.
- **What `AeroWM-Bench` does:** Puts existing drone world-model families **in the pilot's seat in closed-loop, real-time simulation** under unseen physical faults, visual degradation, and hard control deadlines—to discover whether models that win open-loop tests actually **survive flying**, and **when/why they crash**.

### The Concrete Example: "The Pillar & Wind-Gust Test"
Suppose a drone flies at **10 m/s** through pillars while carrying a suspended package:
- **Open-loop test (`DroneWAM`-style):** Model A (big, 60 ms inference) gets ATE = `0.15 m` vs. Model B (small, 12 ms inference) at `0.28 m`. **Model A looks better.**
- **Live closed-loop exam (`AeroWM-Bench`):** At $t = 2.0\text{ s}$, a strong crosswind gust hits, the payload swings, and rapid pitching triggers camera motion blur.
  - **Model A (60 ms):** While thinking, the drone moves **0.60 m** forward and drifts sideways in the gust. Its delayed command arrives for the wrong position, errors compound, and it **clips the pillar and crashes**.
  - **Model B (12 ms, IMU-fused):** Moves only **0.12 m** while thinking, feels the drift despite camera blur, corrects early, and **clears the pillar**.

**Core thesis:** *Open-loop trajectory accuracy on clean recorded flights can rank the wrong model as the winner once compounding closed-loop error, real-time latency, and coupled physical/visual shocks are included.*

---

## 2. Research Questions (RQ1–RQ4)

| RQ | Plain-English Question | Primary Measurement |
|---|---|---|
| **RQ1: Open-Loop vs. Closed-Loop** | If Model A beats Model B on prerecorded flight error (ATE / prediction MSE), does it actually crash *less* when flying closed-loop? | Rank correlation ($\tau$) between offline prediction error and live flight survival rate. |
| **RQ2: Real-Time Latency Crossover** | When physics keeps moving while the world model thinks (10 / 20 / 50 / 100 ms deadlines), where do small/fast WMs (or reactive `PPO` / classical MPC) overtake larger, more accurate WMs? | **Success-vs-Latency Pareto curve**, deadline-miss rate, stale-action fraction. |
| **RQ3: Physical & Visual Shock Boundaries** | Which unseen disturbances break each WM family first—wind gusts/shear, slung-payload sway, partial rotor fault (15–35%), or speed-coupled motion blur / low light / dropped frames? | Per-axis survival rate, tracking RMSE, **Credible Rollout Horizon (ms)**. |
| **RQ4: Rescue Modalities & Real-Flight Grounding** | How much do **IMU/proprioception** or **physics-residual priors** recover performance—and do our sim findings match real high-speed ETH Zurich drone flights? | Modality ablations + offline validation on real **`NeuroBEM`** (up to 65 km/h) and **`UZH-FPV`** (up to 100 km/h). |

---

## 3. System Architecture: Two-Level Closed-Loop Control + Latency Wrapper

Real agile drones do **not** run a visual world model at 500 Hz directly commanding rotor RPMs. Our harness follows standard two-level aerial autonomy with realistic **latency injection**:

```text
  [ High-Level World Model + Planner: 20–50 Hz (every 20–50 ms) ]
      ┌──────────────────────────────────────────────────────────┐
      │ 1. Observe: RGB image + IMU + (optional) state  (o_t)    │
      │ 2. Encode:  z_t = Encoder(o_t)                           │
      │ 3. Imagine: Roll out K candidate action plans            │
      │             over horizon H steps (~0.5 s ahead):         │
      │             z_{t+1} = WorldModel(z_t, a_t)               │
      │ 4. Score:   Pick lowest-cost / safest sequence a*_t      │
      └──────────────────────────┬───────────────────────────────┘
                                 │  High-level command a*_t
                                 │  (Collective Thrust + Body Rates [CTBR]
                                 │   or 3D velocity/accel setpoint)
                                 ▼
  [ Low-Level Flight Controller: 200–500 Hz (every 2–5 ms) ]
      PID / Geometric Rate Controller  ──►  4 Rotor Speeds (ω_1..ω_4)
                                 │
                                 ▼
  [ Physics Simulator (Genesis / OmniDrones; RotorPy sandbox) ]
      + 5 Trouble Switches: Wind Gusts · Slung Payload · Rotor Fault ·
                            Camera Blur/Degradation · Latency Clock
      + Latency wrapper: physics advances by measured Δt while WM thinks!
```

---

## 4. Simulator & Data-Generation Plan

### Why `RotorPy` Alone Isn't Enough
`RotorPy` provides clean 6-DoF quadrotor aerodynamics, wind, and fault hooks, but its camera renders **simple colored blocks**—not textured RGB scenes needed to train or stress-test visual world models (`DroneWAM`, `DINO-WM`, `V-JEPA 2`). We therefore commit to **one primary GPU visual-physics engine** and keep `RotorPy` only as an early prototyping sandbox:

| Path | Engine | Why Pick It | How the 5 Trouble Switches Plug In | GPU Need |
|---|---|---|---|---|
| **Plan A *(Recommended)*** | **`Genesis`** (`genesis-world`) | Clean Python `pip install` (far simpler than Isaac Sim). Native `DroneEntity` (RPM → thrust/torque), built-in cable-suspended payloads, PBR textured RGB cameras (`LuisaRender` / rasterizer). | • **Rotor fault:** scale Rotor $i$ thrust by `0.65–0.85` at $t_{\text{fault}}$<br>• **Wind gust:** apply external 3D force wrench per step<br>• **Slung payload:** built-in cable + rigid mass<br>• **Blur/low-light:** velocity-coupled motion blur filter on RGB<br>• **Latency:** step physics by $\Delta t$ holding last command | 1–2 × NVIDIA GPU (16–24+ GB VRAM) |
| **Plan B *(If Isaac Sim is already set up)*** | **`OmniDrones`** (Isaac Sim) | RTX RGB-D + IMU sensors, pre-built payload tasks (`PayloadTrack`, `PayloadFlyThrough`), and ready-made `PPO` baselines. | Same fault/wind/blur/latency hooks wrapped around the Isaac Sim `OmniDrones` env. | 24+ GB VRAM + Isaac Sim container |
| **Week 1–2 Sandbox** | **`RotorPy`** (pure Python) | Runs on any laptop with zero GPU setup; ideal for prototyping latency wrapper, wind/fault math, and `NeuroBEM` alignment while Plan A/B installs on the server. | N/A (state/IMU prototyping only; not used for final RGB dataset). | CPU / Laptop |

### Automated Data-Generation Pipeline (Zero Manual Flying)
1. **Privileged Expert Autopilot:** Build one geometric/PID/MPC trajectory tracker (or pretrained PPO policy) inside the simulator with cheat access to exact 3D obstacle positions and drone state.
2. **Batch Rollouts (~1–2 days automated on 1 GPU):**
   - **Scale:** ~4,000 episodes × ~10–15 s @ 50 Hz ≈ **13–15 hours of flight**.
   - **Resolution & Storage:** `128×128` or `224×224` RGB encoded as MP4/H.264 + Parquet inside **`LeRobot` format** → roughly **25–60 GB compressed** (fits cleanly on university storage and free Hugging Face hosting).
3. **Real-Flight Converter:** Convert selected flights from **`NeuroBEM`** (75 min real 400 Hz flights up to 65 km/h) and **`UZH-FPV`** (real racing FPV RGB + IMU up to 100 km/h with real motion blur) into the exact same schema.

---

## 5. Dataset Design (`AeroWM-6D`): Synthetic Exam + Real-Flight Grounding

### Why Synthetic Data Is Justified (and How We Ground It)
- **Why synthetic is required:** You cannot ethically or financially crash 2,000 real drones by cutting 30% motor thrust mid-flight; fair comparison requires a deterministic **reset button** putting every model in the exact same millisecond, gust, and pillar layout; and simulation provides exact hidden ground truth (wind vector, rotor health, payload swing, collision distance).
- **How we neutralize "sim-only" objections:** Pair the synthetic closed-loop crash exam with **offline validation on real ETH Zurich logs (`NeuroBEM` + `UZH-FPV`)**—proving the same failure modes appear on real high-speed hardware without owning a drone.

### 4-Split Folder Structure
```text
AeroWM-6D/
├── 1_train_nominal/        # ~2,500 eps — normal physics (for training WMs)
│   ├── expert_flights/     # ~65%: smooth, successful flights (calm/light breeze)
│   └── noisy_exploratory/  # ~35%: sharp turns, near-misses & recoveries (teaches physics!)
│
├── 2_eval_clean/           # ~300 eps — unseen maps, normal physics ("written test")
│
├── 3_eval_faults_ood/      # ~1,200 eps — unseen disturbances + crashes ("storm exam")
│   ├── wind_gusts/         # Sudden strong crosswinds & Dryden turbulence
│   ├── slung_payload/      # Unseen hanging mass & cable length swinging
│   ├── rotor_faults/       # 1 motor loses 15–35% thrust mid-flight
│   ├── visual_degraded/    # Speed-coupled motion blur, low light, dropped frames
│   └── compound_shocks/    # Combos (e.g., wind gust + blur + swinging payload)
│   # Note: records BOTH oracle recoveries AND blind-controller real crashes!
│
└── 4_eval_real_flights/    # Real ETH Zurich logs converted to the SAME schema
    ├── neurobem_split/     # Real agile flights up to 65 km/h (aerodynamics/IMU/pose)
    └── uzh_fpv_split/      # Real racing FPV RGB + IMU up to 100 km/h (real blur)
```

### Per-Timestep Schema (50 Hz)

| Group | Fields Saved at Timestep $t$ | Seen by AI? |
|---|---|---|
| **Sensors** | Front RGB (`128×128` / `224×224`), IMU (`accel_xyz`, `gyro_xyz`), optional depth | **Yes** |
| **Control (Action)** | High-level flight command (CTBR or 3D velocity setpoint) | **Yes** |
| **Exact Drone State** | Ground-truth 6-DoF position, orientation (quaternion), linear & angular velocity | Track 1: Yes / Track 2: Eval only |
| **Hidden Fault & Grading Labels** | Exact wind vector `(wx, wy, wz)`, rotor health `[1.0, 1.0, 0.75, 1.0]`, payload mass & swing angle, blur severity, `fault_onset_t`, min obstacle distance, `crashed` (`True/False`) | **No (grading & analysis only)** |

---

## 6. Baselines, Evaluation Metrics & Headline Figure

### Model Zoo (Reusing Open-Source Codebases Trained on `1_train_nominal/`)
You do **not** invent 5 new architectures from scratch—you adapt existing open-source world-model codebases to our drone data:
- **Compact latent / JEPA world models:** `LeWM` (~15M params, trains in hours on 1 GPU), `DroneWAM`-style JEPA, `DINO-WM` (frozen `DINOv2` encoder + lightweight predictor).
- **Model-based RL world models:** `TD-MPC2`, `DreamerV3`.
- **Anchor baselines (crucial for ICRA/CoRL):** Model-free RL (`PPO`, fast <1 ms reactive reference), Classical Geometric / NMPC, and an optional `NeuroBEM`-style physics-residual baseline.

### Key Metrics
- **Flight survival:** Crash / collision rate, trajectory tracking RMSE, recovery time after gust/fault.
- **World-model fidelity:** Open-loop ATE / MSE vs. closed-loop survival rank correlation ($\tau$), **Credible Rollout Horizon (ms until divergence past safety threshold)**.
- **Real-time efficiency:** Deadline-miss rate, stale-action fraction, **Success-vs-Latency Pareto frontier** (evaluated over 3–5 seeds with bootstrap 95% CIs).

### Page-1 "Money Figure"
- **Panel A — The Latency Crossover:** X-axis = control deadline (`10 ms → 200 ms`, log scale); Y-axis = flight success rate under wind gusts. Highlights where the small/fast WM flips ahead of the offline-most-accurate heavy WM.
- **Panel B — 5-Axis OOD Stress Heatmap:** World-model families vs. *Wind Gusts, Slung Payload, Rotor Fault, Motion Blur, Real `NeuroBEM`/`UZH-FPV`*, revealing exactly where RGB-only models collapse vs. where IMU/physics priors rescue them.

---

## 7. Optional Phase-2 Proposed Method (Lightweight Plug-In Fix)

- **NeurIPS 2027 ED:** Pure benchmark + `AeroWM-6D` + real-flight grounding + deep analysis is fully sufficient.
- **CoRL 2027 / ICRA 2028 & FYP thesis:** Adding **one clean, targeted fix** built directly on top of our benchmark's biggest failure mode makes acceptance and thesis grading significantly stronger.

Pick **one** after Phase-1 benchmark results arrive:
1. **Option A — Delay & Surprise-Adaptive Rollout *(Direct upgrade over `DroneWAM`)*:** Propagate the state forward by measured latency $\Delta t$ using fast IMU + recent commands, and dynamically shrink imagination horizon $H$ (blending to a fast stabilizing fallback) whenever 1-step prediction surprise spikes.
2. **Option B — `PhysRes-JEPA`:** Pair a <0.1 ms nominal 6-DoF rigid-body physics step (immune to camera blur) with a compact neural latent residual fed by RGB + IMU history that learns only unmodeled forces and obstacle dynamics.
3. **Option C — Fast Online Fault Adaptation:** Freeze the base world model and update a tiny 8–16D disturbance context vector every step (<2 ms) from the last 0.5 s of IMU/prediction errors to recover mid-flight from damaged rotors or unseen payloads.

---

## 8. Team Split (4 People) & 12-Month Execution Roadmap

| Member | Owns |
|---|---|
| **A** | `Genesis` (or `OmniDrones`) scenes, `DroneEntity` tasks, and privileged expert autopilot |
| **B** | 5 trouble switches (wind, payload, rotor fault, motion blur, latency wrapper) + `LeRobot` dataset generation & real `NeuroBEM`/`UZH-FPV` converters |
| **C** | World-model baseline zoo (`LeWM`, `DroneWAM`-style, `DINO-WM`, `TD-MPC2`, `DreamerV3`, `PPO`/NMPC anchors) |
| **D** | Closed-loop evaluation harness, metrics/Pareto plots, bootstrap stats, and Phase-2 lightweight proposed fix |

### Timeline
- **Months 1–2 (Jan–Feb 2027):** Verify GPU stack (`Genesis` vs. `OmniDrones`) + `RotorPy` laptop sandbox; finalize task specs & fresh arXiv scoop check; reproduce 2 baselines end-to-end.
- **Months 3–5 (Mar–May 2027):** Generate `AeroWM-6D` (~4,000 sim eps + `NeuroBEM`/`UZH-FPV` splits); evaluate 5–6 model families → **Benchmark v1 ready for NeurIPS 2027 ED / 2027 workshop**.
- **Months 6–8 (Jun–Aug 2027):** Implement chosen Phase-2 lightweight fix (Option A, B, or C); run full 3–5 seed ablations & latency sweeps → **ICRA 2028 (~Sep 2027 est.) / CoRL 2027**.
- **Months 9–12 (Sep–Dec 2027):** Finalize FYP thesis, demo videos, open-source GitHub repo, Hugging Face dataset/leaderboard, and Zenodo DOI.

---

## 9. Related Work: Current UAV + World Model Papers (2025–2026)

Below is a map of the key recent UAV/quadrotor world-model papers grouped into **four architectural families**, with plain-English high-level summaries and what each leaves open for `AeroWM-Bench`.

### Family 1: JEPA & Compact Latent World Models for Quadrotors
- **`SkyJEPA`** (*Learning Long-Horizon World Models for Zero-Shot Sim-to-Real Control of Quadrotors*, [`arXiv:2606.23444`](https://arxiv.org/abs/2606.23444), Jun 2026 — Rao, Zhang, Balestriero, LeCun, Loianno)  
  Learns high-frequency quadrotor physical dynamics inside a compact JEPA latent space (skipping expensive pixel decoding) paired with a physics-inspired prober that maps frozen latents back to interpretable physical states. Coupled with MPPI planning on embedded hardware, it achieves stable long-horizon forecasting and zero-shot sim-to-real control.
- **`DroneWAM`** (*Efficient World Action Model for Drone Visual Navigation*, [`arXiv:2609.33148`](https://arxiv.org/abs/2609.33148), Sep 2026 — Yao et al.)  
  Builds a JEPA-based visual world-action model using a pretrained Resampler to compress visual tokens and a preference-trained adaptive rollout gate that dynamically selects prediction depth based on scene complexity. Releases `DroneNav-6D` (RGB + 6-DoF + randomized wind), evaluated largely **open-loop** (ATE and single-pass latency).
- **`FlowPilot`** (2026)  
  Adapts action-conditioned latent world-action modeling to agile UAV navigation via a depth-conditioned mixture-of-transformers, targeting low-latency onboard flight through cluttered forests on NVIDIA Jetson hardware.

### Family 2: Model-Based RL ("Dreamer"-Family) for Agile & Cluttered Flight
- **`SkyDreamer`** (*Interpretable End-to-End Vision-Based Drone Racing with Model-Based RL*, [`arXiv:2510.14783`](https://arxiv.org/abs/2510.14783), Oct 2025 — Verraest, Bahnam, Ferede, de Croon, De Wagter; alongside *Dream to Fly*, ICRA 2026)  
  Uses an *Informed Dreamer* world model that decodes privileged simulator state and dynamics parameters during training so it acts as an implicit onboard state estimator. At test time, it flies high-speed drone racing maneuvers (loops and split-S up to 21 m/s) directly from onboard visual inputs while handling visual ambiguity and battery sag.
- **`AirDreamer`** (*Generalist Drone Navigation with World Models*, [`arXiv:2606.03252`](https://arxiv.org/abs/2606.03252), Jun 2026 — Liu, Yang et al.)  
  Applies a Dreamer-style world model over forward-facing depth images and sparse goals—without global maps or shaped waypoints—letting drones escape local-minima traps (like C-shaped obstacles, caves, and cluttered buildings) via latent imagination and transfer zero-shot sim-to-real.
- **`MAD`** (*Mapping-Aware World Models for Agile Quadrotor Flight*, [`arXiv:2606.04534`](https://arxiv.org/abs/2606.04534), Jun 2026)  
  Introduces *Mapping-Aware Dreamer*: instead of reconstructing raw images, its recurrent latent world model predicts robocentric occupancy and visibility grids, ensuring safe obstacle avoidance during agile flight (tested up to 5.05 m/s in real forests).
- **`ScanDreamer`** (*A Map-Grounded World Model for Quadrotor Navigation*, [`arXiv:2611.11605`](https://arxiv.org/abs/2611.11605), Nov 2026 — Gao et al.)  
  Directly addresses narrow-FOV forgetting by maintaining an online 2D scan-memory map inside the Dreamer world model, actor, and critic. Imagined rollouts stay grounded to persistent obstacle geometry even after walls leave the camera frame.

### Family 3: Physics-Informed Quadcopter World Models
- **`Dreaming Falcon`** (*Physics-Informed Model-Based RL for Quadcopters*, [`arXiv:2511.18243`](https://arxiv.org/abs/2511.18243), Nov 2025 — Vytla et al.)  
  Replaces standard black-box RNN state transitions with a neural net predicting net free-body forces and moments, integrated forward through a 6-DoF Runge–Kutta ODE solver to curb long-horizon trajectory divergence.  
  *Note:* Essential prior work to cite—and differentiate from—if we pursue Phase-2 **Option B (`PhysRes-JEPA`)**, which fuses rigid-body physics steps with visual JEPA + IMU latents.

### Family 4: Generative Video & Vision-Language-Action (VLA) Aerial World Models
- **`AirScape`** (*An Aerial Generative World Model with Motion Controllability*, [`arXiv:2507.08885`](https://arxiv.org/abs/2507.08885), Jul 2025 — Zhao et al.)  
  A 6-DoF motion-controllable video world model that predicts future aerial video given current frames and motion intentions, backed by an 11k video-intention dataset spanning over 1,000 hours of drone footage.
- **`ANWM`** (*Aerial World Model for Long-horizon Visual Generation and Navigation in 3D Space*, [`arXiv:2512.21887`](https://arxiv.org/abs/2512.21887), Dec 2025 — Zhang et al.)  
  Predicts future observations conditioned on past frames and 4-DoF UAV trajectories using a physics-inspired *Future Frame Projection (FFP)* module to geometrically warp past frames into future viewpoints and rank candidate trajectories.
- **`ImagineUAV`** (*Aerial Vision-Language Navigation via World-Action Modeling and Kinodynamic Planning*, [`arXiv:2606.01205`](https://arxiv.org/abs/2606.01205), Jun 2026 — Liu et al.)  
  Uses a latent video diffusion model to imagine language-conditioned future camera views, extracts 6-DoF motion commands from those imagined videos, and refines them with a kinodynamic planner for collision-free navigation.
- **`WorldFly`** (*A World-Model-Based VLA Model for UAV Navigation*, [`arXiv:2606.06147`](https://arxiv.org/abs/2606.06147), Jun 2026 — Zheng et al.)  
  Uses dual-branch coupled flow matching to jointly generate future video predictions and navigation actions, helping UAVs handle sharp viewpoint changes and occlusions in dense urban environments.
- *Other recent adjacent works:* **`WorldVLN`** (2026, autoregressive aerial VLN world-action model with GRPO post-training) and **`WorldUAV`** (Nov 2026, scaling synthetic perception/detection data via generative UAV world models).

### What All 12+ Papers Leave Open (Why `AeroWM-Bench` Fills a Real Gap)

| Gap Across Current Papers | What `AeroWM-Bench` Uniquely Provides |
|---|---|
| **Fragmented, bespoke evaluations:** Every paper tests on its own simulator, sensor setup, and metrics (`DroneNav-6D`, private forest sims, racing gates, urban VLN). | One standardized **apples-to-apples leaderboard** comparing JEPA, Dreamer/RSSM, Physics-Informed, and Video/VLA paradigms side by side. |
| **Missing coupled physical + visual stress tests:** Almost none systematically injects **mid-flight rotor faults (15–35%), slung-payload sway, severe speed-coupled motion blur, and extreme wind shear** together in closed loop. | Controlled **5-trouble-switch OOD suite** with exact hidden ground truth, recording both oracle recoveries and realistic crashes. |
| **Under-measured real-time latency trap:** Most report single-pass latency or open-loop ATE; few step physics forward *while the world model is thinking*. | **Hard deadline-aware closed-loop harness** (10 / 20 / 50 / 100 ms) mapping the true Success-vs-Latency Pareto crossover. |
| **No shared real-flight grounding dataset:** Real hardware demos are small, unrepeatable, and cannot be re-run by other labs. | Offline real-flight evaluation splits from **`NeuroBEM`** (up to 65 km/h) and **`UZH-FPV`** (up to 100 km/h real motion blur) in the same `LeRobot` schema. |

---

### Immediate Next Action
Confirm available university GPU(s) & OS so we can lock **Plan A (`Genesis`)** vs. **Plan B (`OmniDrones`)**, then run a 2-day smoke test: spawn a textured scene with `DroneEntity`, attach a cable payload + RGB camera, apply a step wind force + 0.75 rotor scaling, and verify episodes/minute throughput.
