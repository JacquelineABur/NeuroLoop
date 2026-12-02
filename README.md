# NeuroLoop

<img width="1089" height="490" alt="download" src="https://github.com/user-attachments/assets/251a67a8-7c25-4602-a0a4-a69bccf6af8e" />

**Neural decoding and movement prediction from motor cortex activity using machine learning.**

NeuroLoop is a computational neuroscience project that explores how neural activity recorded from motor cortex can be translated into movement predictions. Neural recordings were used from a non-human primate performing a center-out reaching task. With this dataset I developed an offline decoding pipeline to classify movement, predict two-dimensional hand velocity, and reconstruct cursor trajectories.

The project combines neural signal processing, machine learning, and movement decoding to explore computational approaches relevant to brain-computer interfaces (BCIs).

## Project Overview

NeuroLoop implements an end-to-end offline neural decoding workflow:

- **Neural preprocessing:** Organizes spike activity into 50 ms time bins and constructs temporal history windows.
- **Movement classification:** Predicts whether the subject is moving or stationary.
- **Velocity decoding:** Uses Ridge regression to predict two-dimensional hand velocity from motor cortex activity.
- **Movement gating:** Uses movement-classification probabilities to gate velocity predictions.
- **Trajectory reconstruction:** Integrates decoded velocity to reconstruct cursor movement for offline replay.
- **Model evaluation:** Evaluates performance on held-out trials and compares predictions against a zero-velocity baseline.

## Dataset

The project uses publicly available neural recordings from a non-human primate performing a center-out delayed reaching task.

| Attribute | Description |
|---|---|
| Subject | Jenkins |
| Task | Center-out delayed reaching |
| Brain regions | Primary motor cortex (M1) and dorsal premotor cortex (PMd) |
| Neural features | 142 neural units/features |
| Recording date | September 28, 2009 |
| Data format | Neurodata Without Borders (NWB) |

The analysis uses neural activity and behavioral measurements to learn the relationship between motor cortex activity and hand movement.

## Analysis Workflow

### **1. Data Ingestion and Signal Extraction**
- Loads the NWB dataset and extracts neural activity, behavioral measurements, and trial metadata.

### **2. Event-Aligned Neural Activity Visualization**
- Visualizes neural activity in relation to behavioral events to examine temporal patterns in the recordings.

### **3. Temporal Binning and Neural Feature Engineering**
- Bins neural activity into 50 ms intervals and constructs 300 ms temporal history windows (six consecutive bins).

### **4. Trial-Level Data Partitioning**
- Separates trials into fitting, development-validation, and independent test sets to prevent trial-level data leakage.

### **5. Movement-State Classification**
- Trains a classifier to distinguish movement from stationary periods using a movement probability threshold of 0.50.

### **6. Continuous Velocity Decoding and Hyperparameter Tuning**
- Uses Ridge regression to predict two-dimensional hand velocity from neural activity and selects the regularization parameter using validation data.

### **7. Development-Validation Evaluation**
- Measures classification and velocity decoding performance on held-out validation trials to guide model selection.

### **8. Independent Test Evaluation and Baseline Benchmarking**
- Evaluates the selected model on 15 independent test trials (760 time bins) and compares velocity predictions against a zero-velocity baseline.

### **9. Per-Trial Performance Analysis**
- Examines decoding performance across individual test trials to assess variability and consistency.

### **10. Performance Visualization and Offline Cursor Replay**
- Renders model predictions and reconstructs cursor trajectories from decoded velocity for offline replay.

## Independent Test Results

### Movement classification

| Metric | Independent Test |
|---|---:|
| Accuracy | 95.13% |
| Precision | 83.12% |
| Recall | 92.09% |
| F1 score | 87.37% |

### Velocity decoding

| Metric | Gated Decoder | Zero-Velocity Baseline |
|---|---:|---:|
| MAE (m/s) | 0.03596 | 0.05077 |
| RMSE (m/s) | 0.09930 | 0.15322 |

The movement-gated decoder reduced overall velocity MAE by **29.17%** and RMSE by **35.19%** compared with the zero-velocity baseline.

**Interpreting velocity performance:** Overall velocity error includes both moving and stationary periods. The moving-only MAE was 0.17447 m/s, while stationary-only MAE was 0.00496 m/s. These values provide additional context for interpreting the overall metrics.

## Repository Structure

```text
NeuroLoop/
├── docs/
│   ├── methodology.md
│   ├── results.md
│   └── limitations.md
├── notebooks/
│   └── neuroloop_analysis.ipynb
├── results/
│   ├── figures/
│   └── metrics/
├── src/
│   └── neuroloop/
│       ├── __init__.py
│       ├── preprocessing.py
│       ├── decoding.py
│       ├── evaluation.py
│       └── trajectory.py
├── scripts/
│   └── run_pipeline.py
├── tests/
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
├── requirements.txt
└── pyproject.toml
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/JacquelineABur/NeuroLoop.git
cd NeuroLoop
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the virtual environment**

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
pip install -e .
```

## Limitations

- This is an **offline neural decoding and cursor-replay prototype**, not a real-time or closed-loop BCI.
- Evaluation is based on one subject and one recording session.
- Generalization across subjects, sessions, and recording conditions has not been established.
- Overall velocity metrics include stationary periods and should be interpreted alongside moving-only performance.
- Cursor trajectories are reconstructed from offline velocity predictions.

See [Limitations](docs/limitations.md) for further discussion.

## Future Directions

- Evaluate decoding performance across additional recording sessions.
- Explore alternative neural decoding architectures.
- Investigate recurrent neural networks and deep learning approaches.
- Improve trajectory reconstruction and movement continuity.
- Work toward real-time neural decoding and closed-loop BCI applications.

## Author

**Jacqueline Bursalyan**

M.S. Biotechnology | B.S. Neuroscience

Interests: Computational Neuroscience, Neural Engineering, Brain-Computer Interfaces, and AI/ML.

## Citation

If you use or reference this project, please cite it using the information in [CITATION.cff](CITATION.cff).

### Dataset Citation

The neural recordings used in NeuroLoop were obtained from the MC_Maze_Small dataset hosted by the DANDI Archive.

### Dataset reference:

MC_Maze_Small: macaque primary motor and dorsal premotor cortex spiking activity during delayed reaching. DANDI Archive, DANDI:000140.

https://doi.org/10.48324/dandi.000140/0.220113.0408

Contributors: Mark Churchland and Matthew Kaufman.

License: Creative Commons Attribution 4.0 International (CC BY 4.0).
