# Region-Specialized Probability Ensembling for Enhancing-Tumor Segmentation

Computer Vision final project (Fall 2026), Team 11.
3D brain tumor segmentation on **BraTS 2023 adult glioma**, focused on the
**enhancing tumor (ET)**, the smallest and hardest tumor sub-region.

📄 **Report:** [`report/Team11_FinalReport_Region_Specialized_Probability_Ensembling.pdf`](report/Team11_FinalReport_Region_Specialized_Probability_Ensembling.pdf)  
📓 **Pipeline notebook** (data loading, preprocessing, training, validation; our work vs. borrowed code marked): [`notebooks/Team11_Pipeline_Notebook.ipynb`](notebooks/Team11_Pipeline_Notebook.ipynb)  
🖥️ **Slides:** [`presentation/Team11_FinalPresentation_Region_Specialized_Probability_Ensembling.pdf`](presentation/Team11_FinalPresentation_Region_Specialized_Probability_Ensembling.pdf)

## Results (204-scan patient-grouped development set, Dice)

| Model | ET | TC | WT | Mean |
|---|---:|---:|---:|---:|
| Baseline SegResNet (same scans) | 0.8789 | 0.9116 | 0.9150 | 0.9018 |
| Regional model (expert 1) | 0.8955 | 0.9216 | 0.9218 | 0.9129 |
| ET specialist (expert 2) | 0.8967 | 0.9216 | 0.9218 | 0.9134 |
| **Ours: probability fusion** | **0.8993** | **0.9216** | **0.9218** | **0.9142** |

On **BraTS 2018** the same method exceeds the 2018 challenge winner (Myronenko,
SegResNet + VAE) on all three regions (validation ET/TC/WT 0.8593 / 0.8670 / 0.9230).

## Method

```mermaid
flowchart LR
    IN["4 MRI sequences<br/>T1c, T1n, T2w, FLAIR"] --> R["Regional model<br/>SegResNet + T1c-guided ET decoder"]
    IN --> S["ET specialist<br/>SegResNet, 1 output, ET-only loss"]
    R -- "p_R" --> F["p_ET = 0.5·p_R + 0.5·p_S<br/>threshold 0.5"]
    S -- "p_S" --> F
    F --> OUT["ET: fused<br/>TC, WT: regional model"]
    R -. "TC, WT unchanged" .-> OUT
```

1. **Regional model.** Adds a dedicated three-stage ET decoder (adapted from
   Rezk et al., 2025) to the baseline's encoder features. A T1c guidance block
   and a modified squeeze-and-excitation gate let the contrast-enhanced sequence
   decide which decoder channels to amplify. Its output is a *residual*
   correction to the baseline ET logit, initialised near zero, so training
   starts exactly at the baseline.
2. **ET specialist.** A single-output SegResNet with weights copied from the
   regional model and fine-tuned with a binary Dice loss on ET only.
3. **Fusion.** The two ET probability maps are averaged with fixed 0.5/0.5
   weights and thresholded at 0.5. No extra training or post-processing.

Training settings of the regional model were chosen with an Optuna TPE search
(median pruning) on an inner split of the training data.

### Baseline backbone (SegResNet)

Both experts are built on the MONAI SegResNet (no VAE branch) trained by
[Valerio et al.](https://github.com/albertovalerio/from-segmentation-to-explanation):
32 convolution layers and 4.70 M parameters. Sizes below are for a
224×224×144 training crop. RB is a residual block: GroupNorm → ReLU → Conv 3³, twice, plus an identity shortcut.

```mermaid
flowchart LR
    I["Input<br/>4 × 224×224×144"] --> E0["Stem + Enc 0<br/>16 ch · 1 RB"]
    E0 -- "stride 2" --> E1["Enc 1<br/>32 ch · 112²×72 · 2 RB"]
    E1 -- "stride 2" --> E2["Enc 2<br/>64 ch · 56²×36 · 2 RB"]
    E2 -- "stride 2" --> E3["Enc 3 (bottleneck)<br/>128 ch · 28²×18 · 4 RB"]
    E3 -- "×2 up" --> D2["Dec 2<br/>64 ch · RB"]
    D2 -- "×2 up" --> D1["Dec 1<br/>32 ch · RB"]
    D1 -- "×2 up" --> D0["Dec 0<br/>16 ch · RB"]
    D0 --> H["Head: 1³ conv 16→3<br/>sigmoid → ET, TC, WT"]
    E2 -. "skip (add)" .-> D2
    E1 -. "skip (add)" .-> D1
    E0 -. "skip (add)" .-> D0
```

## Repository layout

| Path | Contents |
|---|---|
| `official_src/` | Baseline code from Valerio et al. (MIT), unmodified. |
| `src/proposed/` | **Our code**: modules for every experiment. The final method uses `letr_seg.py`, `et_refinement.py`, `b7_finetune.py`, `b9_regional_et.py`, `b9_hpo.py`, `b14_et_specialist.py` and `b16_probability_ensemble.py`. |
| `src/data/` | BraTS loading, label conversion, validation and visualisation helpers. |
| `experiments/` | One script per experiment: data preparation, training, HPO, evaluation, figures. |
| `notebooks/` | Executed pipeline notebook with sources and our-work markings. |
| `tests/` | Unit tests for the fusion. |
| `data/splits/` | Patient-grouped train/dev split CSVs and metadata. The MRI data is not included. |
| `results/proposed_method/` | Logs, configs, training histories, per-case metrics and summaries of the final runs. |
| `docs/` | Architecture mapping, HPO rationale, fusion sources. |
| `report/` | Final report: LaTeX source (CVPR template), figures, PDF. |
| `presentation/` | Final presentation: Beamer source, assets, PDF. |

Run IDs used in the code: **B1** ET adapter, **B7** decoder fine-tuning,
**B9** regional ET decoder, **B9\*** regional model after HPO, **B14** ET
specialist, **B16** final fusion. B2–B6, B8, B10–B13, B15 and B17–B20 are
experiments that were tested and not adopted (listed in the report's appendix).

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12.3, PyTorch 2.8.0 (CUDA 12.8), MONAI 1.5.1 and Optuna 4.9.0
on one NVIDIA RTX 5090 (about 10 min per training epoch).

**Data.** Download the BraTS 2023 adult glioma training data
(ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData) from Synapse and place the
case folders in `data/BraTS2023-GLI/`, matching the paths in `data/splits/*.csv`.

**Checkpoints.** Download the trained weights from this repository's
[Releases](../../releases) page and place them at:

| Model | Path | SHA-256 |
|---|---|---|
| Regional model (B9\*) | `results/proposed_method/b9_hpo/b9_hpo_final/best.pth` | `c9b6c3c6…b253` |
| ET specialist (B14) | `checkpoints/proposed_method/b14_et_specialist/run_001/best_et.pth` | `8d336722…00d0` |

Training from scratch also needs the baseline SegResNet weights; set
`BASELINE_CHECKPOINT=/path/to/SegResNet_best.pth`. Every checkpoint is
verified by SHA-256 before it is loaded.

## Reproduce

```bash
python experiments/train_b9_regional_et.py          # regional ET decoder (B9)
python experiments/run_b9_hpo.py                    # hyperparameter search + final regional model (B9*)
python experiments/train_b14_et_specialist.py full  # ET specialist (B14)
python experiments/evaluate_b16_b9star_b14_ensemble.py   # fusion + evaluation (B16)
python experiments/render_demo_masks.py             # qualitative figure panels
pytest tests/
```

## Acknowledgements and references

- Baseline: A. Valerio et al., *from-segmentation-to-explanation*,
  <https://github.com/albertovalerio/from-segmentation-to-explanation>.
- SegResNet: A. Myronenko, "3D MRI brain tumor segmentation using autoencoder regularization", BrainLes 2018.
- ET decoder and T1c guidance: A. Rezk et al., "Regional-aware and sequence-informed multi-decoder network for robust brain glioma segmentation in multi-parametric MRI", *Computers in Biology and Medicine*, 2025.
- Data: BraTS 2023 adult glioma (Baid et al., 2021; Menze et al., 2015) and BraTS 2018 (Bakas et al., 2018).
- Report template: CVPR author kit, <https://github.com/cvpr-org/author-kit>.
