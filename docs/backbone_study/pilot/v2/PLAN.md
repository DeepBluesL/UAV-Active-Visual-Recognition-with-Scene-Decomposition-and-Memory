# Post hoc check for the large difference from the historical ResNet50

Repeat the same probe with TorchVision ResNet50 ImageNet-1K V2 weights, leaving the 128 input size, folds, head, scoring and masks unchanged. Keep the original ResNet50 ImageNet-1K V1 results and publish all five rows together. Quantify the gain from replacing only the checkpoint, and compare ConvNeXt and Swin to that stronger control. No architecture-only causal inference.
