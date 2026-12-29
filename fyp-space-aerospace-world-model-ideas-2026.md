# Space, Rockets, Satellites & High-Altitude World-Model FYP Ideas (Dec 2026)

> **Compiled:** 2026-12-29  
> **Related workspace docs:** [`aerowm-bench-plan.md`](aerowm-bench-plan.md) (UAVs / `AeroWM-Bench`) · [`fyp-sim-benchmark-non-humanoid-ideas-2026.md`](fyp-sim-benchmark-non-humanoid-ideas-2026.md) (Ideas 7–12) · [`fyp-sim-benchmark-world-model-ideas-2026.md`](fyp-sim-benchmark-world-model-ideas-2026.md) (Ideas 1–6, venue calendar & NeurIPS ED checklist) · [`1d345/space-eo/README.md`](1d345/space-eo/README.md) (Earth Observation & space-ops background).

## Why Space & High-Altitude Is a Simulation-First "Cheat Code"
On a drone or robot-arm paper, ICRA/CoRL reviewers frequently ask: *"Why didn't you test on real hardware?"*  
On **orbital docking, reusable rocket landing, lunar powered descent, or global satellite forecasting**, **nobody owns a rocket or satellite**—so simulation grounded in open real-world datasets (`SPEED+`/`SHIRT`, `AlphaEarth`/`Sentinel-2`, `ERA5`) is the accepted gold standard, **and late-2026 competition is dramatically less crowded than drones** (`12+` UAV world-model papers in 2026 vs. `~1` orbital world-model paper!).

---

## 1. The 4 Space & High-Altitude World-Model Ideas

### Idea S1: `OrbitWM-Bench` — Autonomous Spacecraft Docking & Tumbling-Debris Capture

- **Plain-English Problem:** A repair satellite must fly up and grab a broken/dead satellite (or dock with a space station) without crashing into it or wasting fuel.
- **What the World Model Imagines:** *"If I fire my left gas thruster for 0.5 seconds, where will I float—and which way will that spinning satellite rotate?"*
- **Concrete Example:** Picture floating in zero gravity trying to grab a **slowly spinning school bus** using only an onboard camera. Suddenly the Earth blocks the Sun → **total pitch darkness (eclipse)**. Ten seconds later the Sun shines straight into the lens → **blinding white glare**. Meanwhile, one tiny thruster gets **half-clogged**, so pushing left gives less thrust than expected. A naive AI misjudges the spin during the glare and smashes into a solar panel; a strong world model tracks the orbital physics and docks safely.
- **Why It Is Open (Late-2026 Context):** In **September 2026**, one of the very first space world-model papers appeared (*"GPU-Accelerated Astrodynamics World Models for Spacecraft Rendezvous and Proximity Operations"* — *Out-of-this-World-Model*, open-source JAX ISS docking + flow-matching latent WM). Clean ISS docking is only the easiest case: **uncooperative tumbling targets (unknown spin axis/inertia), eclipse & direct sun glare, thruster faults, keep-out-zone safety, and multi-family benchmarking** remain wide open.
- **What You Build & Release:**
  1. Fast zero-gravity 6-DoF orbital docking benchmark with configurable trouble switches: *target tumble rate, eclipse blackout, sun glare, stuck/degraded thruster, fuel/mass shift, and keep-out zone violations*.
  2. Standardized synthetic dataset (`LeRobot` / Parquet + MP4) + **offline optical sanity-check split** from **Stanford SLAB's real testbed datasets (`SPEED+` / `SHIRT`)**.
  3. Head-to-head leaderboard comparing latent, RL, flow-matching, and physics-hybrid world models on docking survival, fuel consumption, collision rate, and anomaly detection.
- **Tools, Datasets & Baselines:**
  - *Sim:* Pure JAX 6-DoF Hill–Clohessy–Wiltshire (CW) orbital dynamics (or `Basilisk`) + `Genesis` / Blender space-lighting renderer.
  - *Real Grounding:* Stanford SLAB **`SPEED+` / `SHIRT`** real satellite mockup optical datasets.
  - *Baselines:* `LeWM`, `DINO-WM`, `TD-MPC2`, `DreamerV3`, Flow-Matching WM (*Out-of-this-World-Model*-style), and CW physics-residual / NMPC anchors.
- **Compute & Feasibility:** **Low–Medium.** Zero-gravity 6-DoF dynamics has no messy ground friction or soft-body contact bugs—runs at tens of thousands of FPS on 1 university GPU.
- **Target Venues:** **NeurIPS 2027 ED Track**, **CoRL 2027**, **ICRA 2028**.

---

### Idea S2: `DescentWM-Bench` — Reusable Rocket Landing (VTVL) & Lunar Powered Descent

- **Plain-English Problem:** A falling rocket booster (SpaceX Falcon 9-style) or Lunar South-Pole lander has **one shot** to fire its engine, dodge boulders, and land upright before running out of fuel.
- **What the World Model Imagines:** *"If I tilt 5° right and burn 70% engine power now, where will I be 2 seconds later—will I hit that boulder or tip over?"*
- **Concrete Example:** A rocket is 200 m above the landing pad, dropping fast. Because it burns tons of fuel every second, **the rocket gets much lighter mid-landing**—so the exact same 70% throttle suddenly pushes it *harder* than it did 10 seconds ago. At 50 m up, a **strong crosswind** shoves it sideways, and its own exhaust kicks up a **dust cloud** blocking the downward camera near rocky craters. An AI that only memorized calm nominal landings panics and tips over.
- **Why It Is Open (Late-2026 Context):** Existing powered-descent learning papers focus mostly on model-free RL or bespoke GNC controllers—there is **no standardized world-model benchmark** for vertical takeoff/vertical landing (VTVL) or lunar Terrain Relative Navigation (TRN) under shifting mass, engine throttle faults, wind shear, and dust-occluded cameras.
- **What You Build & Release:**
  1. 6-DoF powered-descent benchmark (Earth VTVL booster pad + Lunar South-Pole boulder/crater landing) with switches for *rapidly shrinking propellant mass, crosswind shear, thrust-vector gimbal lag, partial engine throttle fault, low-angle lunar shadows, and exhaust dust occlusion*.
  2. Standardized trajectory + downward-camera dataset + closed-loop crash/touchdown exam.
  3. Head-to-head comparison of learned world models vs. classic aerospace rocket guidance (`G-FOLD` / NMPC).
- **Tools, Datasets & Baselines:**
  - *Sim:* Custom JAX 6-DoF VTVL dynamics / `RocketPy` + `Genesis` or Blender crater/pad terrain rendering with dust & shadow knobs.
  - *Baselines:* `TD-MPC2`, `DreamerV3`, `LeWM`, physics-informed ODE WM (`Dreaming Falcon`-style), and classical **Convex Optimization (`G-FOLD`) / NMPC** anchors.
- **Compute & Feasibility:** **Medium.** Core 6-DoF rocket physics is blazingly fast; lunar/pad RGB rendering with dust adds moderate GPU work (1–2 × 24 GB GPUs).
- **Target Venues:** **ICRA 2028**, **CoRL 2027**, **NeurIPS 2027 ED Track**, **AIAA SciTech**.

---

### Idea S3: `EarthLatent-Bench` — Planetary World Models Forecasting Real Satellite Embeddings *(100% Real Data, Zero Simulator)*

- **Plain-English Problem:** Instead of flying a vehicle, the **entire surface of the Earth** is the "world." Governments, farmers, and disaster teams have years of satellite records and want to predict: *"What will this forest, river basin, or farmland look like next month or next year?"*
- **What the World Model Imagines:** Google DeepMind's free **`AlphaEarth`** compresses every 10 m × 10 m patch of Earth into a 64-number summary ("fingerprint" of trees, water, crops, buildings). Given past satellite fingerprints **plus weather/human triggers** (*"heavy drought + new road built"* or *"cyclone rainfall"*), the world model predicts the **next satellite fingerprint**.
- **Concrete Example:** Take a real region of farmland or forest (e.g., Sri Lanka or the Amazon) from 2018–2024. Feed the AI: *"Here are the real satellite fingerprints from 2018–2023, PLUS the 2024 rainfall and road-construction map."* Ask it: *"Predict 2024—will this patch lose forest, flood, or suffer crop stress?"* Then grade the prediction directly against the **real 2024 satellite observation**.
- **Why It Is Open (Late-2026 Context):** As noted in [`1d345/space-eo/README.md`](1d345/space-eo/README.md), recent top benchmarks evaluate *static* tasks or compression (`REOBench`, NeurIPS 2025; `NeuCo-Bench`, CVPR 2026)—**multi-step forecasting of land-surface change in latent satellite embedding space is still almost unpublished**.
- **What You Build & Release:**
  1. Multi-region, multi-year **conditioning + forecasting benchmark** pairing satellite embeddings with exogenous forcings (rainfall, temperature/drought, road/urban expansion, wildfire events) and downstream land-change probes (deforestation, flood recovery, urban growth, crop stress).
  2. Reproducible evaluation harness + Hugging Face / Croissant metadata release covering multi-step horizon decay and distribution shift (unseen climate regions / extreme events).
- **Tools, Datasets & Baselines:**
  - *100% Real Free Data:* **`AlphaEarth`** (CC-BY 4.0 annual 64-D embeddings), **`Sentinel-1/2`**, **`Landsat`**, and **`ERA5`** weather forcings.
  - *Open EO Backbones:* `Prithvi`, `TerraMind`, `Clay`, `OlmoEarth`.
  - *Forecasting Baselines:* Autoregressive spatiotemporal transformers, latent diffusion / flow-matching forecasters, neural operators (`FNO` / `U-Net`), plus persistence & seasonal baselines.
- **Compute & Feasibility:** **Very Low–Low.** Zero 3D physics engines or renderers; compact 64-D embedding cubes train quickly on 1 university GPU.
- **Target Venues:** **NeurIPS 2027 ED Track**, **ICLR 2028**, **CVPR EarthVision**.

---

### Idea S4: `StratoWM-Bench` — High-Altitude Stratospheric Balloons & eVTOL Transition Flight

Two clean high-altitude / aviation options—pick **4A** for pure data-driven minimalism or **4B** for nonlinear flight control:

#### Option 4A — Stratospheric Balloons (Google Loon-style)
- **Plain-English Problem:** A giant internet/weather balloon floats 20 km up with **no horizontal propellers**. Its *only* steering control is **go UP or go DOWN**.
- **Concrete Example:** At 19 km altitude the wind blows **East**; at 21 km it blows **West**. To stay floating over one city for 3 days, the balloon's world model must imagine: *"If I climb 1 km now, will that upper wind carry me back over the city in 6 hours—or blow me out to sea?"*
- **What You Build & Release:** Drop virtual balloons into **real free global 3D atmospheric wind archives (`ERA5`)** across 24–72 hour horizons with realistic wind-forecast uncertainty, benchmarking probabilistic world models (`DreamerV3`, `TD-MPC2`, diffusion/ensemble wind forecasters, classical planners) on station-keeping time, altitude-energy cost, and storm/jet-stream robustness. *(Zero 3D rendering; super clean math & Python.)*

#### Option 4B — Electric Air-Taxi (eVTOL) Hover-to-Cruise Transition
- **Plain-English Problem & Example:** An air-taxi takes off straight up like a helicopter, then **tilts its rotors forward mid-air** to fly like an airplane. During that messy 5-second flip, rotor-wing interference can cause sudden lift loss or stall if a crosswind hits.
- **What You Build & Release:** A nonlinear transition-envelope simulation benchmark testing latent vs. physics-residual world models under unseen crosswinds, center-of-gravity shifts, and tilt-actuator/motor faults.

- **Target Venues:** **NeurIPS 2027 ED Track**, **ICRA 2028**, **CoRL 2027**.

---

## 2. Comparison Matrix: Space / High-Altitude vs. `AeroWM-Bench` (Drones)

| Idea | Sim vs. Real Data | Engineering Difficulty | Late-2026 Novelty / Crowdedness | Day-to-Day Coding Feel | Best Target Venue |
|---|---|---|---|---|---|
| **`AeroWM-Bench`** *(Drones)* ([plan](aerowm-bench-plan.md)) | Synthetic + `NeuroBEM` / `UZH-FPV` | Medium (`Genesis` / `OmniDrones`) | High *(crowding fast: `12+` 2026 papers)* | 3D drone sim + control + PyTorch WMs | ICRA / CoRL / NeurIPS ED |
| **`OrbitWM-Bench`** *(Spacecraft Docking)* | Synthetic (JAX) + real `SPEED+` / `SHIRT` | **Low–Med** *(clean zero-g 6-DoF!)* | **Very High** *(~1 WM paper so far)* | Fast orbital math + space lighting + WMs | **NeurIPS ED / CoRL / ICRA** |
| **`DescentWM-Bench`** *(Rocket / Lunar Landing)* | Synthetic (6-DoF VTVL + crater RGB) | Medium *(rocket physics + dust/terrain)* | **Very High** | Rocket GNC + landing demos + WMs | ICRA / CoRL / NeurIPS ED |
| **`EarthLatent-Bench`** *(Satellite EO Forecasting)* | **100% Real** (`AlphaEarth` / `Sentinel` / `ERA5`) | **Very Low** *(no 3D simulator!)* | High | Pure PyTorch ML on real satellite cubes | **NeurIPS ED / ICLR / CVPR** |
| **`StratoWM-Bench`** *(Balloons on `ERA5` / eVTOL)* | Real `ERA5` 3D winds + lightweight sim | Low | High | Probabilistic forecasting + planning | NeurIPS ED / ICRA |

### How to Decide Quickly
- **Want the coolest 3D robotics/space demo + lowest competition?** → **`OrbitWM-Bench`** (easier zero-g physics + real `SPEED+` images) or **`DescentWM-Bench`** (iconic rocket/lunar landing visuals).
- **Want 100% real data + zero simulator debugging + fastest path to NeurIPS ED?** → **`EarthLatent-Bench`** (satellite embedding forecasting).
- **Want classic aerospace control + forecasting on real weather data?** → **`StratoWM-Bench` (4A Balloons on `ERA5`)**.

---

## 3. Quick 48-Hour Smoke Tests (Before Committing)

1. **`OrbitWM-Bench`:** Inspect the open-source JAX docking setup from *"Out-of-this-World-Model"* (Sept 2026) and download a small sample of Stanford **`SPEED+`** images; verify one CW orbital trajectory rollout with lighting/glare augmentation.
2. **`DescentWM-Bench`:** Build a minimal 2D/3D variable-mass rocket vertical landing loop in Python/JAX with a simple `G-FOLD`/MPC controller and confirm you can toggle crosswind + thrust loss cleanly.
3. **`EarthLatent-Bench`:** Pull a small regional tile of **`AlphaEarth`** 64-D embeddings + matching **`ERA5`** rainfall/temperature time series and verify shape alignment and one-step forecasting MSE on 1 GPU.
4. **`StratoWM-Bench` (4A):** Download 1 month of multi-altitude **`ERA5`** wind `(u, v)` slices (e.g., 50–100 hPa pressure levels) and run a simple virtual balloon drift simulation to confirm altitude steering produces opposing trajectories.

---

## 4. Plain-English Glossary (What Each Tool, Dataset & Model Does)

Quick reference explaining the technical terms used across Ideas **S1–S4** in simple language.

### 4.1 Simulators & Physics Engines
| Term | What It Does (Plain English) |
|---|---|
| **`JAX`** | Google's Python math library (like NumPy/PyTorch) that runs physics equations super fast on a GPU—letting you simulate thousands of docking attempts or landings in parallel. |
| **`Hill–Clohessy–Wiltshire (CW) orbital dynamics`** | Classic, standard aerospace math equations describing how two satellites float relative to each other in orbit across 6-DoF (3D movement + pitch/roll/yaw rotation). |
| **`Basilisk`** | Open-source, ready-made spacecraft physics simulator from the University of Colorado—an alternative if you don't want to write orbital equations yourself in `JAX`. |
| **`Genesis` / `Blender`** | 3D rendering/simulation tools that generate realistic camera images—harsh space sunlight, pitch-black shadows, lens glare, lunar craters, or rocket exhaust dust—for the AI to look at. |
| **`RocketPy`** | Open-source Python rocket flight-dynamics library for simulating realistic booster trajectories, atmosphere, wind, and shifting propellant mass. |

### 4.2 Real-World Open Datasets
| Term | What It Does (Plain English) |
|---|---|
| **`SPEED+` / `SHIRT`** | Free datasets by Stanford's Space Rendezvous Lab (SLAB). They mounted a physical scale-model satellite in a pitch-black lab under a blinding sun-simulator lamp and moved a real spacecraft camera around it—used to sanity-check AI models on real photos instead of only computer graphics. |
| **`AlphaEarth`** | Google DeepMind's free annual map (CC-BY 4.0) that compresses every 10 m × 10 m patch of Earth into a 64-number "fingerprint" summarizing trees, water, crops, soil, and buildings. |
| **`Sentinel-1/2` & `Landsat`** | Free public Earth-observation satellites (radar + optical imagery) tracking forests, floods, farms, and cities over time. |
| **`ERA5`** | Free global historical 3D weather archive (wind speed/direction at many altitudes, rainfall, temperature) used to drive real-wind balloon steering (**S4A**) and climate forcings (**S3**). |

### 4.3 AI World Models, EO Backbones & Classical Anchors
| Term | What It Does (Plain English) |
|---|---|
| **`LeWM` (LeWorldModel)** | Tiny, fast latent world model (~15M parameters) that trains in a few hours on 1 GPU by predicting compact mathematical features instead of full video frames. |
| **`DINO-WM`** | World model that uses Meta's pretrained vision brain (`DINOv2`) to "see" camera frames, then learns a small dynamics network predicting how those features change after an action. |
| **`TD-MPC2`** | Popular model-based RL world model that imagines short future rollouts and uses a fast sampling planner (`MPPI`) to choose the best action sequence in real time. |
| **`DreamerV3`** | Famous RL world model that learns control by "dreaming" millions of practice trajectories inside its own imagination rather than needing real trial-and-error. |
| **`Flow-Matching WM`** (*Out-of-this-World-Model*) | Sept 2026 space world-model approach using *flow matching* (a fast cousin of diffusion models) to predict future spacecraft motion cleanly in one step while capturing uncertainty. |
| **`Dreaming Falcon`-style ODE WM** | Physics-informed world model where a neural net predicts net forces/moments and feeds them through a classic differential-equation (ODE) solver so long-horizon motion obeys physics. |
| **`Prithvi` / `TerraMind` / `Clay` / `OlmoEarth`** | Open-source Earth-observation vision backbones pretrained on massive satellite archives—used to extract or fine-tune satellite features without training from scratch. |
| **`FNO` / `U-Net`** | Standard spatiotemporal forecasting architectures (*Fourier Neural Operator* and convolutional *U-Net*) used as baselines for predicting future grid maps (like land-change embeddings). |
| **`NMPC` & `CW physics-residual`** | Classical aerospace reference baselines: **`NMPC`** (*Nonlinear Model Predictive Control*) plans burns using exact math equations; **`CW physics-residual`** pairs exact `CW` equations with a tiny neural net fixing leftover errors (like a clogged thruster or unknown spin). |
| **`G-FOLD`** | Famous classic aerospace convex-optimization algorithm used for fuel-optimal rocket powered-descent landing—serves as the traditional rocket autopilot baseline in **S2**. |
