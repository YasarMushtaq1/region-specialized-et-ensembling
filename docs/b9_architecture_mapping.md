# B9 architecture mapping

## Frozen B7 feature inventory

The frozen B7 epoch-67 checkpoint (`SHA256 434a3349923978792d76e165e8f49328415b17f4d4a1c226f60144bbe1b70250`) was traced on a 224×224×144 TRAIN crop. Candidate tensors are:

| B7 module output | Shape | Role |
|---|---:|---|
| `backbone.down_layers.3` | `1×128×28×28×18` | deepest shared representation |
| `backbone.down_layers.2` | `1×64×56×56×36` | deep/intermediate skip |
| `backbone.down_layers.1` | `1×32×112×112×72` | intermediate skip |
| `backbone.down_layers.0` | `1×16×224×224×144` | high-resolution skip |
| `backbone.up_layers.0` | `1×64×56×56×36` | existing B7 decoded feature |
| `backbone.up_layers.1` | `1×32×112×112×72` | existing B7 decoded feature |
| `backbone.up_layers.2` | `1×16×224×224×144` | existing B7 final decoded feature |

The complete trace is saved during B9 preflight as `results/proposed_method/b9_regional_et/run_001/b7_feature_inventory.txt`.

## Decoder mapping

| Rezk ET tensor | B9 B7 tensor | Rezk channels | B9 channels | Adaptation |
|---|---|---:|---:|---|
| shared bottleneck | `down_layers.3` | 384 | 128 | direct input |
| first available ET skip | `down_layers.2` | 256 | 64 | ×2 upsample, concat, two 3³ convs to 64 |
| intermediate ET skip | `down_layers.1` | 192/128 | 32 | ×2 upsample, concat, two 3³ convs to 32 |
| final guided ET skip | `down_layers.0` | 64 | 16 | T1ce-SE-gated ×2 upsample, concat, two 3³ convs to 16 |
| ET regional output | residual logit | 1 | 1 | `1×1×1` residual projection |

B7 has four encoder resolutions rather than the source network's six, so the closest faithful mapping uses all four B7 resolutions and three ET decoder stages. The source operations and ordering are retained; only stage count and channel widths follow the actual SegResNet hierarchy.

No compatibility `1×1×1` projections are required because each dedicated decoder block maps concatenated B7 tensors directly to the next B7 channel width. Projection parameter count is therefore zero. The final `1×1×1` ET residual output is reported separately from compatibility projections.

## T1ce guidance mapping

The source T1ce `InputBlock(1,96)` becomes `InputBlock(1,32)` because the B9 feature immediately before the final guided stage has 32 channels. The source squeeze ratio is 96→8 (12:1), so B9 uses 32→2 as the nearest integer-preserving ratio. The exact source sequence—global pooling, `1×1×1`, LeakyReLU(0.01), `1×1×1`, sigmoid, multiplication—is retained.

The same augmented and normalized tensor passed to B7 is used, specifically `image[:,0:1]`. There is no separately augmented T1ce copy.

## Baseline-preserving integration

Only ET changes:

```text
B9_ET = B7_ET + regional_ET_residual
B9_TC = B7_TC
B9_WT = B7_WT
```

This residual integration is project-specific, not from Rezk et al. A mathematically zero final projection would make all upstream regional-decoder gradients zero on the first step. B9 therefore uses the protocol-permitted tiny nonzero final-projection initialization and evaluates that projection in FP32 under AMP. The initialization scale is frozen before validation and must satisfy a full pre-training maximum ET-logit difference of at most `1e-6`; TC and WT remain bit-identical.

## AMP stability decision

The B7 path and Dice loss use CUDA AMP. The complete new Rezk-derived regional
branch is evaluated in an FP32 stability island. With the baseline-safe `1e-9`
final projection, float16 backward rounded SIB and SE gradients to zero even
with GradScaler. Increasing the projection to `1e-8` reached the `1e-6`
logit-difference limit on a TRAIN case and still did not restore those
gradients. FP32 preserves the architecture and baseline-equivalence while
allowing every new module to learn immediately. Its memory cost is checked by
the full-crop VRAM preflight.
