# Packaging notes

- Separated the active implementation into modules; removed unused alternative model blocks and duplicate visualization definition.
- Renamed stale dataset/model identifiers and routed all results into `outputs/`.
- Removed redundant data loader construction. This may change random-number consumption (PCA can use a randomized solver), so numerical equivalence is not guaranteed.
- Changed default GPU from 3 to 0, with environment override; disabled AMP when running on CPU.
- Preserved model layer definitions, loss direction, hyperparameters, and original CUDA gradient clipping order. The latter clips scaled gradients before unscaling; a corrected experimental variant would need `scaler.unscale_(optimizer)` before clipping and fresh validation. No such training change is included.
- The source uses a 22-class palette with two identical colors; preserved as supplied.
- No full training or checkpoint verification performed. Dataset and e2cnn were unavailable during packaging.
- The original source has no global seed; no new deterministic training protocol was introduced.
