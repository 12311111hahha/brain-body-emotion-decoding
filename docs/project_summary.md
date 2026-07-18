# Technical Summary: PAM-Framework

## Problem Statement

Multimodal physiological emotion recognition requires interpretable modeling
of how EEG and peripheral physiological signals jointly support affective
discrimination. Existing fusion methods (feature concatenation, decision
fusion, low-rank multimodal fusion) often:

- Weaken EEG spatial organization
- Obscure peripheral-channel identities
- Provide limited insight into brain–body interaction

## Proposed Approach

PAM-Framework (Physiologically Aligned Multimodal Framework) integrates two
components:

### 1. Physiologically Structured Neural Decoding Network

- **Physiological token encoding:** EEG channels mapped to an 8×9 topographic
  grid with learnable positional embeddings. Peripheral channels encoded as
  distinct Body-node tokens with learnable identity embeddings.
- **Brain-node-constrained cross-modal attention:** EEG tokens pooled into 8
  coarse Brain nodes (L-F, R-F, L-CT, R-CT, L-P, R-P, M-A, M-P per 10–20
  system). Bidirectional multi-head attention between Brain-node and Body-node
  representations. Temperature gating (τ=0.5) adaptively filters cross-modal
  messages.
- **Brain-node write-back:** Brain-node-level messages redistributed to
  individual EEG channel tokens via a learnable gating mechanism.
- **Backbone processing:** 2D separable convolution for EEG grid features; 1D
  convolution for peripheral features.
- **Explicit interaction fusion:** Element-wise multiplication of brain and
  body representations, concatenated with unimodal features, fed to
  task-specific heads for valence and arousal prediction.
- **Modality-level dropout:** During training, at most one modality is dropped
  at a time, preventing co-adaptation collapse.

### 2. Hierarchical Explainability Strategy

- **Node-level (Integrated Gradients):** Quantifies the contribution of each
  Brain node and Body node to model predictions. Uses a zero baseline
  (participant-specific average physiological state) with m=50 Riemann steps.
- **Pathway-level (Extended H-statistic):** Quantifies non-additive interaction
  effects between any pair of physiological nodes (Brain–Brain, Brain–Body,
  Body–Body). Adaptive sigmoid damping stabilizes estimates against low-SNR
  physiological data.
- **Shared interaction decomposition:** Least-squares projection separates
  multi-task interaction patterns into shared (pan-emotion) and
  dimension-specific residual components.

## Dataset

**DEAP** (Database for Emotion Analysis using Physiological Signals):
- 32 healthy participants, 40 trials each
- Each trial: 3-s baseline + 60-s stimulus (music video)
- EEG: 32 channels, preprocessed to 128 Hz
- Peripheral: 8 channels — EOG_h, EOG_v, EMG_z, EMG_t, GSR, Resp, Pleth, Temp
- Labels: Valence and arousal ratings (thresholded at 5 for binary classification)

## Preprocessing

- **EEG:** 4 frequency bands (θ: 4–8 Hz, α: 8–14 Hz, β: 14–31 Hz, γ: 31–45 Hz)
  via 3rd-order Butterworth filter. Mean band power extracted per 3-s segment.
  Trial-level baseline subtraction. Sample-wise z-score normalization.
- **Peripheral:** 8 descriptors per channel (temporal statistics, waveform
  length, spectral centroid/flatness/skewness, band energy ratios, Shannon
  entropy, Hjorth mobility, channel-specific indices). Signed logarithmic
  relative change from trial baseline.
- Each 60-s trial yields 20 non-overlapping 3-s segments.

## Evaluation Protocol

**Subject-dependent trial-wise 5-fold cross-validation:**
- All segments from the same 60-second trial assigned to the same fold
- Prevents segment-level data leakage (neighboring 3-s windows are not
  independent)
- ~32 trials training, ~8 trials testing per fold
- Stratified by combined valence–arousal label where possible
- Performance averaged across folds within each participant, then across
  participants

## Results

### Predictive Performance

| Model Category | Model        | Valence Acc. (%) | Arousal Acc. (%) |
|----------------|--------------|------------------|------------------|
| Traditional ML | SVM          | 55.91            | 58.27            |
| Traditional ML | RF           | 56.88            | 60.73            |
| Traditional ML | XGBoost      | 56.64            | 59.34            |
| Traditional ML | LightGBM     | 56.66            | 59.16            |
| Traditional ML | ANN          | 65.76            | 66.36            |
| Multimodal Deep| BimodalLSTM  | 65.25            | 66.45            |
| Multimodal Deep| CRNN         | 66.21            | 67.16            |
| Multimodal Deep| DCCA         | 65.33            | 66.04            |
| Multimodal Deep| DCCA_AM      | 66.36            | 67.61            |
| **Proposed**   | **PAM**      | **67.48**        | **69.45**        |

### Ablation

| Variant        | Valence Acc. (%) | Arousal Acc. (%) |
|----------------|------------------|------------------|
| NoCross        | 66.87            | 69.01            |
| NoGate         | 66.93            | 69.17            |
| Concat         | 66.60            | 69.15            |
| FusionAdd      | 66.47            | 69.20            |
| **PAM-Full**   | **67.48**        | **69.45**        |

### Three-Layer Brain–Body Organization

1. **Pan-emotion core:** Brain–Brain dominated (47.0% coupling mass) but
   multisystem — Brain–Body (30.0%) and Body–Body (23.1%) remain stable
   components. Centered on posterior and centro-temporal Brain nodes.

2. **Dimension-specific reorganization:** Valence and arousal share similar
   block-level composition but differ in specific pathway weights —
   pathway-selective rerouting rather than global brain-vs-body shift.

3. **Level-specific reallocation:** High-intensity states recruit stronger
   Body–Body coupling and selected Brain–Body pathways; low-intensity states
   show their own organized patterns rather than merely reduced activation.

### Interaction Attribution Validation

H-statistic-selected cross-modal pairs outperformed mutual information (MI)
and Pearson correlation (CORR) across three pair-aware validators (PairAttn,
PairSetTransformer, PairBilinear), demonstrating that model-used non-additive
interactions capture more discriminative information than statistical
dependence alone.

## Key Findings

- Body signals are **pathway-dependent** — the same peripheral channel can
  support different affective distinctions depending on the Brain-node or
  Body-node context.
- Electrodermal activity (GSR) appears in shared, dimension-specific, and
  level-specific patterns with different Brain-node routing in each context.
- Affective differences reflect **reconfiguration of interaction pathways**
  rather than monotonic changes in individual physiological indicators.

## Limitations

- Subject-dependent protocol — does not establish cross-subject generalization
- Single dataset (DEAP) — requires cross-dataset validation
- Segment-level representations — no explicit temporal transition modeling
- Model-based interaction analysis — does not establish causal physiological
  connectivity
- Brain nodes are scalp-EEG electrode groupings, not source-localized areas
