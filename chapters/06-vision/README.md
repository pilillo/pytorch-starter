# 06 · Vision: CNNs & transfer learning

## Key ideas
- **Image layout:** batches are `(B, C, H, W)` float tensors.
  - Normalize per channel (ImageNet: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`).
  - Use `torchvision.transforms.v2` for augmentation.
- **CNN block:** `Conv2d → BatchNorm2d → ReLU`, then downsample (`MaxPool2d` or stride 2). Finish with global average pooling and a `Linear`.
- **Augment only training data.** Typical: random crop and horizontal flip. Validation gets resize and normalize only.
- **Transfer learning beats training from scratch** for nearly every real task:
  1. Load pretrained weights: `resnet18(weights=ResNet18_Weights.DEFAULT)`.
  2. Replace the head (`model.fc = nn.Linear(512, n_classes)`).
  3. Either **freeze** the backbone and train the head (fast, little data), or **fine-tune** everything with a smaller LR.
     - Freezing BatchNorm weights doesn't freeze its running stats: `model.train()` keeps updating them. Put frozen BN layers in `eval()` (`train_mode()` in `06b_transfer.py`).
  4. Use the transforms the weights expect: `weights.transforms()`.
- **More models:** `torchvision.models` has ResNet, EfficientNet, ConvNeXt, ViT, … For anything else, use the `timm` library (`timm.create_model("convnext_tiny", pretrained=True, num_classes=10)`).
- **Speed:** `model.to(memory_format=torch.channels_last)` plus bf16 autocast (ch08) gives a big boost for CNNs on modern GPUs.

## Expected results (CIFAR-10, single GPU)
| Script | Epochs | Val acc |
|---|---|---|
| `06_cnn_scratch.py` | 10 | ~85% |
| `06b_transfer.py` (ResNet18 @ 224px) | 3 | ~94% |
