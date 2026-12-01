# B9-HPO research basis

## Scope

B9-HPO freezes the complete B9 architecture and searches training
hyperparameters only. The Rezk-derived regional ET decoder, T1ce guidance,
modified SE module, B7 feature mapping, residual integration, overlapping
ET/TC/WT labels, Dice loss, preprocessing, crop and augmentations are unchanged.
EMA and auxiliary-loss searches are explicitly excluded.

The selection set is a new patient-group split made exclusively from the 792
original TRAIN scans. Official validation and test data are excluded until the
single final B9* configuration has been frozen.

## Family A — current B9 control

The control is the successful B9 recipe: Adam, regional/B7 learning rates
`1e-4/1e-5`, 10:1 ratio, weight decay `1e-5`, cosine decay, and no warm-up.
It is reproduced on the inner split before other recipes are compared.

## Family B — Adam with polynomial decay

Bukhari and Mohy-Ud-Din, *A systematic evaluation of learning rate policies in
training CNNs for brain tumor segmentation* (Physics in Medicine & Biology,
2021; DOI `10.1088/1361-6560/abe3d3`) evaluated nine optimizer/schedule pairs
on U-Net and DeepMedicRes. Adam with polynomial decay ranked best or among the
top methods for tumor-subregion segmentation. This motivates the fixed anchor
`Adam`, `1e-4/1e-5`, weight decay `1e-5`, polynomial power `0.9`.

Source: <https://pubmed.ncbi.nlm.nih.gov/33545703/>

## Family C — AdamW with warm-up and cosine decay

Warm-up plus cosine scheduling is used in published/open BraTS pipelines. The
MONAI Swin UNETR BraTS21 contribution exposes AdamW and a
`LinearWarmupCosineAnnealingLR` training path. The modified nnU-Net BraTS 2023
pipeline also documents cosine decay with a 250-step warm-up. GDNet reports an
AdamW, warm-up, cosine and AMP pipeline; EMA from that pipeline is deliberately
excluded because this project already tested EMA in B8.

Sources:

- <https://github.com/Project-MONAI/research-contributions/blob/main/SwinUNETR/BRATS21/main.py>
- <https://github.com/i-sahajmistry/nnunet_brats2023>
- <https://pubmed.ncbi.nlm.nih.gov/42506134/>

The predeclared anchor uses AdamW, `2e-4/2e-5`, weight decay `1e-2`, two
warm-up epochs, cosine decay, and global gradient clipping at L2 norm 1.0.

## Optuna method

Phase II uses Optuna `TPESampler(seed=314159, n_startup_trials=4,
multivariate=True)`. TPE models promising and less-promising parameter regions,
which is more sample-efficient than an exhaustive grid for ten expensive 3D
runs. `MedianPruner(n_startup_trials=4, n_warmup_steps=15, interval_steps=1)`
can stop weak runs only after the mandated 15-epoch protection window.
Hyperband is excluded because the study has few, long trials and the protocol
requires a fixed late pruning boundary.

Optuna documentation: <https://optuna.readthedocs.io/>

## Fixed scientific selection rule

The objective is inner-validation ET Dice, subject to arithmetic mean Dice at
least `HPO_BASELINE_MEAN - 0.001`. Anchor selection, TPE feasibility filtering,
two-seed confirmation and final B9* training all use the rules predeclared in
the experiment protocol. Subgroup results never select checkpoints.
