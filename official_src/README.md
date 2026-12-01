# Baseline source (third-party)

These modules are copied, unmodified, from the baseline repository by Valerio et al.:
<https://github.com/albertovalerio/from-segmentation-to-explanation> (MIT License).

They provide the SegResNet model, preprocessing, the training loop and sliding-window
inference that every model in this project builds on. Our own code is in `src/proposed/`
and `experiments/`; `src/__init__.py` adds this folder to the `src` package path so that
`from src.models.segresnet import SegResNet` resolves here.
