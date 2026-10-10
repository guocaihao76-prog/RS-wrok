# Parameter–PSNR Trade-off Figure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate a reproducible parameter-count versus average-PSNR scatter plot with uniform, small, borderless points.

**Architecture:** The plotting script will read the existing extracted paper table, select the ten learned comparison methods, and compute each method's average PSNR across AID, DIOR, and DOTA at ×4. It will render a PNG preview and vector PDF using a fixed layout, blue comparison markers, and a red marker for EBSFFormer.

**Tech Stack:** Python 3, Matplotlib, JSON, unittest.

## Global Constraints

- Read numerical inputs from `_paper_openxml3/tables.json`; do not hand-copy plotted PSNR values.
- Calculate `Average PSNR (dB)` as the arithmetic mean of the three reported ×4 PSNR values.
- Use a single fixed marker area of 100 points² for every method; do not encode a secondary metric with size.
- Use `edgecolors="none"` and `linewidths=0` for every scatter point.
- Produce both `figures/parameter_psnr_tradeoff.png` and `figures/parameter_psnr_tradeoff.pdf`.

---

### Task 1: Implement reproducible data extraction and rendering

**Files:**
- Create: `scripts/plot_parameter_psnr_tradeoff.py`
- Create: `tests/test_plot_parameter_psnr_tradeoff.py`
- Consumes: `_paper_openxml3/tables.json`
- Produces: `load_plot_data(table_path) -> list[MethodPoint]` and `render_figure(points, output_dir) -> tuple[Path, Path]`

- [ ] **Step 1: Write the failing test**

```python
points = load_plot_data(Path("_paper_openxml3/tables.json"))
assert len(points) == 10
assert next(point for point in points if point.name == "EBSFFormer").average_psnr == 32.2898
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_plot_parameter_psnr_tradeoff -v`

Expected: FAIL because the plotting module does not yet exist.

- [ ] **Step 3: Write minimal implementation**

```python
ax.scatter(x_values, y_values, s=100, c=colors, edgecolors="none", linewidths=0)
fig.savefig(output_dir / "parameter_psnr_tradeoff.png", dpi=300)
fig.savefig(output_dir / "parameter_psnr_tradeoff.pdf")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m unittest tests.test_plot_parameter_psnr_tradeoff -v`

Expected: PASS with ten extracted methods and the calculated EBSFFormer average PSNR of 32.2898 dB.

- [ ] **Step 5: Generate and inspect the artifact**

Run: `python scripts/plot_parameter_psnr_tradeoff.py`

Expected: the two files exist under `figures/`; every marker is small, borderless, and colored blue or red only.

### Self-Review

- [ ] The output contains all ten learned methods from the comparison table.
- [ ] Marker size is uniform and no marker has an outline.
- [ ] All values are extracted from the paper table and averaged by the script.
