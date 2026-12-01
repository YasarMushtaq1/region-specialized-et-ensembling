"""Read-only audit of the frozen B7 multi-scale feature hierarchy for B9."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments import train_b1_et_refinement as b1
from experiments import train_b7_decoder_finetune as b7
from src.modules.preprocessing import get_transformations


def main() -> None:
    model = b7.build_b1_source("cuda")
    b7.load_checkpoint(b7.CHECKPOINT_ROOT / "best_mean.pth", model)
    model.eval(); model.record_diagnostics = False
    train_rows, _ = b1.load_split("train")
    train_transform, _, _, _ = get_transformations((224, 224, 144))
    batch = next(iter(b1.make_loader(train_rows, train_transform, 0, 1, 0, False)))
    image = batch["image"].cuda()
    trace: dict[str, object] = {}
    handles = []

    def hook(name: str):
        def capture(module, inputs, output):
            trace[name] = {
                "input_shape": list(inputs[0].shape),
                "output_shape": list(output.shape),
                "channels": int(output.shape[1]),
                "module_parameter_count": sum(p.numel() for p in module.parameters()),
            }
        return capture

    modules = {"backbone.convInit": model.backbone.convInit}
    modules.update({f"backbone.down_layers.{i}": module for i, module in enumerate(model.backbone.down_layers)})
    modules.update({f"backbone.up_samples.{i}": module for i, module in enumerate(model.backbone.up_samples)})
    modules.update({f"backbone.up_layers.{i}": module for i, module in enumerate(model.backbone.up_layers)})
    for name, module in modules.items():
        handles.append(module.register_forward_hook(hook(name)))
    with torch.no_grad():
        output = model(image)
    for handle in handles:
        handle.remove()
    trace["B7_output"] = {"shape": list(output.shape)}
    trace["subject"] = batch["subject"][0]
    trace["B7_checkpoint"] = str(b7.CHECKPOINT_ROOT / "best_mean.pth")
    trace["B7_checkpoint_sha256"] = b7.sha256(b7.CHECKPOINT_ROOT / "best_mean.pth")
    trace["test_samples_accessed"] = 0
    print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
