# B9 — Regional ET Decoder with Sequence-Informed T1ce Guidance

## A. Source provenance

Paper: Rezk et al., *Regional-aware and sequence-informed multi-decoder network for robust brain glioma segmentation in multi-parametric MRI*  
DOI: 10.1016/j.compbiomed.2025.111387  
Official repository: abbas695/Regional_aware_U-NET  
Source commit: fe65cdee3e14625bb323b8e23cce868a0b901bbb  
License: Apache-2.0  
Source audit completed: YES

## B. Paper-derived components

ET decoder: `nnunet/regional_aware_model.py` / `UpsampleBlock`, `UpsampleBlock_withguidance`  
SIB/T1ce guidance: `guidance_input_block_et` / `InputBlock`  
Modified SE: `SqueezeExcitation`  
Paper loss audited: YES; deliberately not ported to preserve the B7 Dice-loss comparison.

## C. B9 adaptations

B7 scales: `down_layers.3`, `.2`, `.1`, `.0` (128/64/32/16 channels).  
Projection layers: none required.  
Residual integration: B9 ET = B7 ET + regional residual.  
Label semantics: overlapping ET / TC / WT regions retained; B7 TC and WT retained.

## D. Initialization

B7 checkpoint: /home/yasar/Documents/Computer Vision v2 /brats23-segmentation-explanation-improvement/checkpoints/proposed_method/b7_decoder_finetune/run_001/best_mean.pth  
Epoch-0 ET/TC/WT/Mean: 0.887019157 / 0.918967962 / 0.921281397 / 0.909089506  
Max ET/TC/WT logit difference: 1.1920928955078125e-07 / 0.0 / 0.0

## E. Parameters

B7 parameters: 4713973  
ET regional decoder: 581073  
SIB: 28576  
Modified SE: 162  
Projections: 0  
B9 total/trainable: 5323784 / 635528  
Increase vs B7: 12.9362%

## F. Training

Completed epochs: 64  
Best mean epoch: 54  
Best ET epoch: 54  
Optimizer: Adam; new path LR 1e-4; B7 LR 1e-5; CosineAnnealingLR T_max=100  
Batch/seed: 1 / 3  
AMP overflows/skipped: 21 / 21  
NaN/Inf: 0 / 0

## G. Main comparison

| Model | ET | TC | WT | Mean |
|---|---:|---:|---:|---:|
| B0 | 0.878922 | 0.911577 | 0.914963 | 0.901821 |
| B1 | 0.885171 | 0.911577 | 0.914963 | 0.903904 |
| B7 | 0.887019 | 0.918968 | 0.921281 | 0.909090 |
| B9 | 0.892721 | 0.920319 | 0.921424 | 0.911488 |

B9-B7 ET/TC/WT/Mean: 0.005702198 / 0.001350820 / 0.000142992 / 0.002398670  
B9-B0 ET/Mean: 0.013799012 / 0.009667277  
Gap to ET 0.900: 0.007278645

## H. ET size groups

SMALL B1/B7/B9: 0.819441 / 0.825206 / 0.833535  
MEDIUM B1/B7/B9: 0.904778 / 0.905503 / 0.909888  
LARGE B1/B7/B9: 0.918206 / 0.918113 / 0.922849

## I. ET diagnostics

B7 precision/recall/HD95/Surface Dice@2mm: 0.909210 / 0.911345 / inf / 0.933197  
B9 precision/recall/HD95/Surface Dice@2mm: 0.909321 / 0.920907 / inf / 0.936884

## J. Checkpoints

Best mean: /home/yasar/Documents/Computer Vision v2 /brats23-segmentation-explanation-improvement/checkpoints/proposed_method/b9_regional_et/run_001/best_mean.pth (d821e5577e4c010d7e832786becbb389d2cab1f768ec38fe91dba0e15082edfd)  
Best ET: /home/yasar/Documents/Computer Vision v2 /brats23-segmentation-explanation-improvement/checkpoints/proposed_method/b9_regional_et/run_001/best_et.pth (d2105a38dea8de7a48b5000e35fb48033f95d0667900ece9de6fafe9cbae9dd6)  
Last: /home/yasar/Documents/Computer Vision v2 /brats23-segmentation-explanation-improvement/checkpoints/proposed_method/b9_regional_et/run_001/last.pth (8489586ca32f02d786dece1ee4d87241f419abf71d564ae23cf4d05d08304009)

## K. Tests and integrity

Tests total/passed/failed: 135 / 135 / 0  
B0-B8 artifacts modified: NO  
Test scans accessed: 0

## L. Scientific conclusion

Paper-derived regional ET decoding beat B7: YES  
T1ce-guided B9 improved ET: YES  
B9 improved SMALL ET: YES  
TC/WT remained competitive: YES  
Overall mean improved: YES  
ET reached 0.895 / 0.900: NO / NO  
B9 replaces B7: YES

The regional decoder, T1ce guidance, and SE recalibration are derived from Rezk et al.; the SegResNet feature mapping, residual fusion, partial B7 fine-tuning, overlapping-region supervision, and evaluation protocol are this project's adaptation.

Test Dice computed: NO  
Next experiment started: NO
