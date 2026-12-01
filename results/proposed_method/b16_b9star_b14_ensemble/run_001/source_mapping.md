# B16 probability-ensemble source mapping

## Paper-derived principle

Fadillah Maani et al., *Advanced Tumor Segmentation in Medical Imaging: An Ensemble Approach for BraTS 2023 Adult Glioma and Pediatric Tumor Tasks* (arXiv:2403.09262, DOI 10.48550/arXiv.2403.09262), Section 2.3 and Algorithm 1, ensemble model outputs at the probability level using channel-specific weighted averaging.

Mariia Dobko et al., *Combining CNNs With Transformer for Multimodal 3D MRI Brain Tumor Segmentation With Self-Supervised Pretraining* (arXiv:2110.07919, DOI 10.48550/arXiv.2110.07919), Section 2.7 and Table 1, average class probabilities from independently trained models. Their reported BraTS 2021 ET Dice is 0.81536 for nnU-Net, 0.81912 for modified TransBTS, 0.84565 for the two-model probability ensemble, and 0.8496 for the final three-model ensemble.

Primary sources:

- <https://arxiv.org/html/2403.09262v1>
- <https://arxiv.org/html/2110.07919v1>

## B16 adaptation

B16 imports only the probability-level ensemble principle. For ET voxel probability maps produced by the immutable B9* and B14 checkpoints:

`P_B16 = 0.5 * sigmoid(B9*_ET_logit) + 0.5 * sigmoid(B14_ET_logit)`

The final ET mask is `P_B16 >= 0.5`. The two weights and threshold were fixed before evaluation. B16 performs no training, weight search, threshold search, TTA, postprocessing, gating, logit averaging, binary-mask averaging, or test-set access. TC and WT are the voxel-identical B9* masks.
