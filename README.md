# Brain–Body Emotion Decoding with Physiologically Aligned Multimodal Networks

A multimodal physiological emotion recognition framework that integrates EEG
and peripheral physiological signals through structured brain–body interaction
modeling, with hierarchical explainability decomposing learned representations
into node-level contributions and pathway-level coupling patterns.

> **Status:** This project is a research manuscript submitted to IEEE
> Transactions on Affective Computing. The full paper is not included in this
> repository while under review.

## Overview

Emotion involves coordinated cortical activity, autonomic regulation, and
their reciprocal interactions — not isolated brain regions or bodily responses.
However, existing multimodal fusion methods often treat EEG and peripheral
signals as weakly structured features, weakening EEG spatial organization and
obscuring how brain and body systems jointly support affective discrimination.

**PAM-Framework** (Physiologically Aligned Multimodal Framework) addresses this
by:

1. **Preserving physiological structure** — EEG is encoded with spatial
   topology preserved on an 8×9 2D grid; peripheral channels (EOG, EMG, GSR,
   respiration, plethysmograph, temperature) are treated as distinct
   physiologically meaningful tokens.
2. **Constrained cross-modal attention** — Bidirectional brain–body message
   passing with temperature gating, constrained by coarse EEG-derived
   brain-region nodes (Brain nodes grouped per the 10–20 system).
3. **Explicit interaction fusion** — Multiplicative brain–body co-activation
   encodes joint representations rather than simple concatenation.
4. **Hierarchical explainability** — Integrated Gradients quantify node-level
   physiological contributions; an extended H-statistic quantifies pathway-level
   interactions organized as Brain–Brain, Brain–Body, and Body–Body patterns.

## Key Results (DEAP Dataset)

Under a subject-dependent trial-wise protocol (all 3-second segments from the
same 60-second trial kept in the same fold to prevent data leakage):

| Task     | PAM-Framework Accuracy | Best Baseline         |
|----------|------------------------|-----------------------|
| Valence  | **67.48%** (±0.49)     | 66.36% (DCCA_AM)      |
| Arousal  | **69.45%** (±0.06)     | 67.61% (DCCA_AM)      |

The hierarchical explainability analysis revealed a **three-layer
organization** of brain–body interactions:

- **Layer 1 — Pan-emotion core:** A shared, brain–brain-dominated scaffold
  centered on posterior and centro-temporal regions, with stable body–body
  and brain–body components.
- **Layer 2 — Dimension-specific reorganization:** Valence and arousal
  reconfigure specific pathways within the shared scaffold — not a simple
  brain-vs-body split, but pathway-selective rerouting.
- **Layer 3 — Level-specific resource reallocation:** High-vs-low affective
  states reallocate coupling mass across Body–Body, Brain–Body, and
  Brain–Brain pathways rather than globally amplifying all interactions.

## Methods Summary

| Component              | Approach                                                       |
|------------------------|----------------------------------------------------------------|
| EEG encoding           | 4-band (θ, α, β, γ) topographic grid, 8×9 spatial layout      |
| Peripheral encoding    | 8 channels × 8 descriptors (temporal, spectral, nonlinear)     |
| Cross-modal fusion     | Brain-node-constrained bidirectional gated attention           |
| Interaction modeling   | Multiplicative brain–body co-activation + task-specific heads  |
| Node attribution       | Integrated Gradients (IG)                                      |
| Pathway attribution    | Extended H-statistic with adaptive sigmoid damping             |
| Evaluation             | Subject-dependent trial-wise 5-fold CV on DEAP (32 subjects)   |
| Baselines compared     | SVM, RF, XGBoost, LightGBM, ANN, BimodalLSTM, CRNN, DCCA, DCCA_AM |

## Repository Structure

```
brain-body-emotion-decoding/
├── README.md
├── .gitignore
├── requirements.txt
├── assets/
│   ├── diagrams/              # Architecture diagram (to generate)
│   └── figures/               # Selected result figures from the paper
│       ├── flowchart.png      # PAM-Framework architecture overview
│       ├── trend.png          # Hierarchical brain–body synergy overview
│       └── coupling.png       # Pan-emotion core interaction topology
├── docs/
│   └── project_summary.md     # Extended technical summary
└── src/
    ├── model.py               # PAM-Framework neural architecture
    ├── train.py               # Trial-wise cross-validation training
    ├── data_load.py            # DEAP data loading & preprocessing
    ├── main.py                 # Experiment entry point
    ├── utils.py                # Training utilities (LR scheduler, etc.)
    ├── compute_h.py            # H-statistic interaction computation
    ├── cross_dim_coupling.py   # Cross-dimension partial dependence
    ├── see_IG.py               # Integrated Gradients analysis
    └── see_matrix.py           # Interaction matrix visualization
```

> **Note:** The full manuscript, LaTeX source, remaining figures, and trained
> model weights are not included in this public repository while the paper is
> under review.

## How to Run

### Requirements

- Python 3.9+
- TensorFlow 2.x (GPU recommended)
- DEAP dataset (publicly available at https://www.eecs.qmul.ac.uk/mmv/datasets/deap/)

### Setup

```bash
pip install -r requirements.txt
```

### Data Preparation

Download the preprocessed DEAP dataset (`.mat` format) and place it in a
`data/` directory. The `data_load.py` module expects `.mat` files named
as `DE_s01.mat`, `PSD_s01.mat`, etc.

### Training

The entry point is `src/main.py`. Training uses a subject-dependent trial-wise
5-fold cross-validation protocol — all 3-second segments from the same
60-second trial are kept within the same fold.

```bash
cd src
python main.py --data_dir ../data/ --output_dir ../results/
```

Key configuration options are set at the top of `main.py` and `train.py`.

## Skills Demonstrated

- **Multimodal deep learning** — Cross-modal attention, gated fusion,
  multi-task learning for physiological signals
- **Physiological signal processing** — EEG band-power extraction, peripheral
  feature engineering (temporal, spectral, nonlinear descriptors)
- **Model interpretability** — Integrated Gradients, H-statistic interaction
  analysis, hierarchical explanation design
- **Rigorous evaluation** — Trial-wise cross-validation preventing segment-level
  leakage, multi-baseline comparison, ablation studies, pair-aware interaction
  validation
- **Scientific communication** — LaTeX academic writing, figure design, IEEE
  journal formatting

## Team & Acknowledgments

This work was conducted collaboratively across two institutions (SUSTech &
UESTC) with seven co-authors. The project was supported by the Brain Science
and Brain-like Intelligence Technology National Science and Technology Major
Project (2022ZD0208500) and the Sichuan Science and Technology Program
(2024ZDZX0014).

## Notes

- The DEAP dataset is publicly available; this study performed secondary
  analysis only and did not collect new human-subject data.
- Brain-node definitions refer to coarse scalp-EEG electrode groupings
  (international 10–20 system), not source-localized cortical areas.
- The interaction analysis is model-based and discriminative; it does not
  establish causal neural or physiological connectivity.
- Cross-subject generalization and cross-dataset validation remain future work.
