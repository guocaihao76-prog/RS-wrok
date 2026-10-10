# PairedImageDataset Read Recovery Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add bounded image decode retries and traceable bad-pair skipping for EFMSR training without changing validation/test membership or unrelated SR transformations.

**Architecture:** Introduce a dedicated `ImageReadError` raised only by a retrying decode helper. Keep the existing sample pipeline in `_getitem_once`; `__getitem__` catches only `ImageReadError` during training and tries subsequent pairs within a fixed bound.

**Tech Stack:** Python, PyTorch Dataset, BasicSR FileClient, pytest.

## Global Constraints

- Retry the same path 8 times by default with a 0.05-second base delay.
- Skip at most 20 subsequent pairs by default and only during training.
- Every skipped candidate must report index, GT path, LQ path, and error.
- Validation and test reads remain strict.
- Crop, augmentation, color conversion, normalization, and sample fields remain unchanged.
- Non-read exceptions must never be swallowed by the skip mechanism.

---

### Task 1: Add failing recovery tests

**Files:**
- Create: `tests/test_paired_image_dataset_recovery.py`
- Test: `tests/test_paired_image_dataset_recovery.py`

**Interfaces:**
- Consumes: `PairedImageDataset` and `ImageReadError` from `basicsr.data.paired_image_dataset`.
- Produces: regression tests for retry, bounded skip, strict mode, and non-read error propagation.

- [ ] **Step 1: Test that a decode returning `None` once is retried on the same path and succeeds on the second call.**
- [ ] **Step 2: Test that exhausted retries raise `ImageReadError` containing the path and last decode error.**
- [ ] **Step 3: Test that training mode warns and substitutes the next valid pair after one unreadable pair.**
- [ ] **Step 4: Test that strict mode propagates `ImageReadError`, and that unrelated exceptions propagate even when skipping is enabled.**
- [ ] **Step 5: Run the focused tests and verify failure because the recovery interfaces do not exist.**

Run: `C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_paired_image_dataset_recovery.py -q`

Expected: import or attribute failure for `ImageReadError` and recovery methods.

### Task 2: Implement bounded read recovery

**Files:**
- Modify: `basicsr/data/paired_image_dataset.py`
- Test: `tests/test_paired_image_dataset_recovery.py`

**Interfaces:**
- Produces: `ImageReadError`, `_imfrombytes_with_retry(path, client_key, flag='color', float32=True)`, `_getitem_once(index)`, and bounded `__getitem__(index)`.

- [ ] **Step 1: Add `time` and `warnings` imports plus a dedicated `ImageReadError(RuntimeError)`.**
- [ ] **Step 2: Read and clamp `io_retry`, `io_retry_sleep`, `max_skip`, and `skip_on_error` options in `__init__`.**
- [ ] **Step 3: Add `_imfrombytes_with_retry` that re-fetches bytes, validates decode results, delays between attempts, and raises `ImageReadError` with the full path.**
- [ ] **Step 4: Rename the existing sample pipeline to `_getitem_once` and replace both direct read/decode sequences with the helper.**
- [ ] **Step 5: Add `__getitem__` that catches only `ImageReadError`, emits `RuntimeWarning`, tries subsequent indices with wraparound, and raises after the configured bound.**
- [ ] **Step 6: Run focused tests and the existing EFMSR tests.**

Run: `C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_paired_image_dataset_recovery.py tests/test_efmsr_all_mepa.py -q`

Expected: PASS.

### Task 3: Verify syntax and unchanged normal reads

**Files:**
- Verify: `basicsr/data/paired_image_dataset.py`
- Verify: `tests/test_paired_image_dataset_recovery.py`

**Interfaces:**
- Produces: final verification evidence and modified-file inventory.

- [ ] **Step 1: Compile both Python files.**

Run: `C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m py_compile basicsr/data/paired_image_dataset.py tests/test_paired_image_dataset_recovery.py`

Expected: exit code 0.

- [ ] **Step 2: Run the focused tests with warnings visible.**

Run: `C:\Users\64867\.conda\envs\basicsr-lab\python.exe -m pytest tests/test_paired_image_dataset_recovery.py -q`

Expected: PASS, with warnings captured only in the intentional bad-pair test.

- [ ] **Step 3: Inspect changed files and report the exact upload target.**
