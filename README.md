<div align="center">

# 🏎️ Offline AWS DeepRacer — Reinforcement Learning Platform

### Building, training, debugging & analysing a complete PPO autonomous-driving pipeline entirely on local hardware

**Docker · WSL2 · MinIO · SageMaker · RoboMaker · TensorFlow · CUDA · PPO**

<!-- Badges -->
![Reinforcement Learning](https://img.shields.io/badge/Reinforcement%20Learning-PPO-E76F51?style=for-the-badge)
![AWS DeepRacer](https://img.shields.io/badge/AWS-DeepRacer-FF9900?style=for-the-badge&logo=amazonaws&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-GPU-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Swarm-2496ED?style=for-the-badge&logo=docker&logoColor=white)

![Status](https://img.shields.io/badge/TRL-4%20·%20Lab%20Validated-2E9E5B?style=flat-square)
![Episodes](https://img.shields.io/badge/Episodes-~1000-1F6FEB?style=flat-square)
![Checkpoints](https://img.shields.io/badge/Checkpoints-100-6A4C93?style=flat-square)
![Reward](https://img.shields.io/badge/Final%20Reward-%3E300-2A9D8F?style=flat-square)
![GPU](https://img.shields.io/badge/GPU-RTX%203050-76B900?style=flat-square&logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

</div>

---

> **TL;DR** — Instead of clicking "Train" in the AWS cloud console, this project rebuilds the *entire* DeepRacer ecosystem locally and trains a PPO agent from scratch. Episode reward climbs from **~20 → >300** over **~1,000 episodes**, policy entropy decays from **1.60 → 0.43**, and the whole pipeline — from `dr-start-training` to `model_100.pb` — is documented, diagrammed, and reproducible.

## 📑 Table of Contents

- [Why this project](#-why-this-project)
- [Highlights](#-highlights)
- [System architecture](#-system-architecture)
- [Results](#-results)
- [The reward function](#-the-reward-function)
- [Repository structure](#-repository-structure)
- [Quick start](#-quick-start)
- [Documentation](#-documentation)
- [Research roadmap](#-research-roadmap)
- [Citation](#-citation)
- [Author & License](#-author--license)

---

## 🎯 Why this project

Most DeepRacer tutorials stop at *"write a reward function and press Train."* This project goes the other way — it treats DeepRacer as a **research platform** and owns every layer of the stack:

- 🧠 **Reinforcement learning** — PPO, actor–critic, reward shaping, entropy/KL diagnostics
- 🐳 **Infrastructure** — Docker Desktop, Docker Swarm, WSL2, MinIO local S3
- ⚡ **GPU compute** — TensorFlow + CUDA on an NVIDIA RTX 3050
- 🔧 **Engineering discipline** — checkpoint recovery, systematic debugging, log forensics

The result reaches **Technology Readiness Level 4** and forms the foundation for future work in ROS 2, CARLA/AWSIM, multi-agent RL, and cooperative platooning.

## ✨ Highlights

| | |
|---|---|
| 🏗️ **Fully offline** | No AWS cloud dependency — everything runs on one laptop |
| 📈 **Convergence** | Reward 20 → 300+, entropy 1.60 → 0.43, controlled KL |
| 🎛️ **Reproducible** | Reward fn, hyperparameters & model metadata included in [`src/`](src/) |
| 📚 **Documented** | Full [thesis](docs/THESIS.md) + 12-chapter [handbook](docs/HANDBOOK.md) |
| 🖼️ **15 diagrams** | Native Mermaid on GitHub + rendered images for Word/PDF |

## 🏛️ System architecture

```mermaid
flowchart TB
    subgraph HOST["Windows 11 Host"]
        WIN["Windows 11<br/>GPU driver · Docker Desktop"]:::blue
        GPU["NVIDIA RTX 3050<br/>CUDA · cuDNN"]:::orange
        subgraph WSL["WSL2 · Ubuntu"]
            DRFC["DeepRacer-for-Cloud<br/>Bash · AWS CLI · Python"]:::teal
            SWARM["Docker Swarm"]:::teal
            subgraph CTR["Docker Containers"]
                COACH["RL Coach<br/>SageMaker · PPO"]:::purple
                ROBO["RoboMaker<br/>Gazebo sim"]:::purple
                REDIS["Redis<br/>experience buffer"]:::purple
                MINIO["MinIO<br/>local S3 storage"]:::amber
            end
        end
    end
    TF["TensorFlow + PPO<br/>Actor · Critic networks"]:::orange
    MODEL["Checkpoints + Frozen Graph<br/>model_100.pb"]:::green
    WIN --> DRFC --> SWARM
    SWARM --> COACH & ROBO & MINIO
    COACH <--> REDIS
    ROBO <--> REDIS
    ROBO -- experience --> COACH
    COACH --> TF
    GPU -. CUDA .-> TF
    TF --> MODEL
    MINIO -. persist .-> MODEL
    classDef blue fill:#EAF2FB,stroke:#1F6FEB,color:#16233A;
    classDef teal fill:#E4F3F0,stroke:#2A9D8F,color:#16233A;
    classDef purple fill:#EFE9F5,stroke:#6A4C93,color:#16233A;
    classDef amber fill:#FBF3DE,stroke:#E9C46A,color:#16233A;
    classDef orange fill:#FCEBE4,stroke:#E76F51,color:#16233A;
    classDef green fill:#E4F3EA,stroke:#2E9E5B,color:#16233A;
```

## 📊 Results

```mermaid
xychart-beta
    title "Reward Progression over 1,000 PPO Episodes"
    x-axis [1, 20, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
    y-axis "Cumulative reward" 0 --> 350
    line [26, 74, 120, 180, 215, 238, 252, 268, 285, 300, 310, 307]
```

| Metric | Value |
|--------|-------|
| Episodes | ≈ 1,000 |
| Training iterations | ≈ 100 |
| Environment steps | ≈ 319,000 |
| Checkpoints | 100 (best ≈ 97–98) |
| Entropy | 1.60 → 0.43 |
| Final reward band | > 300 |
| GPU memory | ≈ 3.6 GB (RTX 3050) |

## 🧮 The reward function

Centerline-following with a steering penalty — deliberately simple, and enough to produce stable lane-keeping. Full source in [`src/reward_function.py`](src/reward_function.py).

```python
def reward_function(params):
    d = params['distance_from_center']
    W = params['track_width']
    steering = abs(params['steering_angle'])

    if   d <= 0.10 * W: reward = 1.0
    elif d <= 0.25 * W: reward = 0.5
    elif d <= 0.50 * W: reward = 0.1
    else:               reward = 1e-3

    if steering > 20:   reward *= 0.8   # discourage zig-zag
    return float(reward)
```

## 🗂️ Repository structure

```text
.
├── README.md                 ← you are here
├── docs/
│   ├── THESIS.md             ← full thesis report (with diagrams)
│   ├── HANDBOOK.md           ← 12-chapter research & engineering handbook
│   └── diagrams/             ← 15 rendered diagrams (PNG)
├── src/
│   ├── reward_function.py    ← centerline reward + steering penalty
│   ├── hyperparameters.json  ← PPO hyperparameters
│   └── model_metadata.json   ← sensor, action space, network
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── CITATION.cff
├── LICENSE
└── .github/                  ← issue templates + docs CI
```

## 🚀 Quick start

> Prerequisites: Windows 11 + WSL2 (Ubuntu), Docker Desktop with WSL integration, an NVIDIA GPU + drivers, and the [DeepRacer-for-Cloud](https://aws-deepracer-community.github.io/deepracer-for-cloud/) framework.

```bash
# 1. Activate the DeepRacer environment
cd /mnt/c/deepracer/deepracer-for-cloud
source bin/activate.sh

# 2. Drop your reward function & configs into custom_files/
cp src/reward_function.py   custom_files/
cp src/hyperparameters.json custom_files/
cp src/model_metadata.json  custom_files/

# 3. Validate the reward function
python3 -c "import ast; ast.parse(open('src/reward_function.py').read()); print('Syntax OK')"

# 4. Train (‑w streams logs)
dr-start-training -w

# 5. Watch services / logs
docker service ls
docker service logs deepracer-0_robomaker
```

## 📚 Documentation

| Document | Description |
|----------|-------------|
| 📘 [**Thesis Report**](docs/THESIS.md) | Formal report — abstract, methodology, results, analysis, roadmap |
| 📗 [**Engineering Handbook**](docs/HANDBOOK.md) | 12 chapters, 7 volumes — RL theory → architecture → debugging |
| 🖼️ [**Diagrams**](docs/diagrams/) | Architecture, PPO, data flow, reward zones, roadmap & more |

## 🧭 Research roadmap

```mermaid
flowchart LR
    DR["AWS DeepRacer<br/>this work · TRL 4"]:::green
    ROS["ROS 2 mobile robots"]:::blue
    SIM["CARLA / AWSIM / Autoware"]:::teal
    MARL["Multi-Agent RL"]:::purple
    COMM["Comm. delay + packet loss"]:::orange
    PLAT["Adaptive Cooperative Platooning"]:::amber
    PUB["Thesis + Journal Publication"]:::navy
    DR --> ROS --> SIM --> MARL --> COMM --> PLAT --> PUB
    classDef green fill:#E4F3EA,stroke:#2E9E5B,color:#16233A;
    classDef blue fill:#EAF2FB,stroke:#1F6FEB,color:#16233A;
    classDef teal fill:#E4F3F0,stroke:#2A9D8F,color:#16233A;
    classDef purple fill:#EFE9F5,stroke:#6A4C93,color:#16233A;
    classDef orange fill:#FCEBE4,stroke:#E76F51,color:#16233A;
    classDef amber fill:#FBF3DE,stroke:#E9C46A,color:#16233A;
    classDef navy fill:#22314E,stroke:#22314E,color:#fff;
```

## 📌 Citation

If you reference this work, please cite it (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{reddy_deepracer_2026,
  author       = {Madhu Reddy},
  title        = {Development, Training and Analysis of an Offline AWS DeepRacer
                  Reinforcement Learning Platform using Docker, WSL2 and GPU Acceleration},
  year         = {2026},
  howpublished = {\url{https://github.com/<your-username>/offline-aws-deepracer-rl}},
  note         = {M.Tech reinforcement-learning engineering project}
}
```

## 👤 Author & License

**Madhu Reddy** · M.Tech — Artificial Intelligence for Autonomous Vehicles.

Released under the [MIT License](LICENSE). Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

<div align="center">

⭐ *If this helped you understand offline DeepRacer training, consider starring the repo.*

</div>
