# Comparative SR Effective Receptive Field Analysis Plan

**Goal:** Produce reproducible, paper-ready ERF measurements for AID-trained EDSR, RDN, SwinIR, RGT, and FAT under the same protocol already used for Ours.

**Protocol:** AID x4 validation LR images (all 900), 64x64 LR center crop, center 4x4 HR target, absolute RGB input gradient, per-image L1 normalization, arithmetic mean, seed 10, CUDA. Every checkpoint must load strictly into the architecture used for training.

## Tasks

1. Add isolated factory adapters for the five external repositories. Match checkpoint shapes and training configurations exactly. FAT must reproduce its official [-1, 1] normalization and differentiable reflect padding to a multiple of 12, followed by HR output cropping.
2. Extend the ERF manifest with absolute local source/checkpoint paths and fixed model order: EDSR, RDN, SwinIR, RGT, FAT, Ours.
3. Add focused tests for factory construction, strict checkpoint compatibility, output geometry, FAT padding/cropping, and input-gradient propagation.
4. Run a one-image CUDA smoke test for every model. Reject any model with missing/unexpected keys, non-finite output/gradient, or wrong x4 output size.
5. Run all 900 images for every accepted model, keeping one raw NPZ and one provenance JSON per model.
6. Generate a shared-scale comparison figure and machine-readable summary. Audit manifest/checkpoint hashes, image-list equality, protocol equality, sample counts, finite maps, and plotted model order.
7. Record limitations and exact commands in the paper-preparation documentation. Do not interpret a broader ERF as automatically superior reconstruction quality.

