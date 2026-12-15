# Lab 7: Compression by pruning and distillation

Alina Muradova, 73686

The code is in `src`, the graph is in `results`, and the report is `Report.pdf`.

- `src/lab_07_73686.py`: trains a Fashion-MNIST CNN baseline, then compares:
  - unstructured pruning (global and layer-wise, 0% to 95% sparsity) with fine-tuning
  - structured pruning (removing whole conv filters) and shrinking the model
  - size (dense vs sparse CSR) and latency (1 and 128 images, 1 thread)
  - knowledge distillation (small student, with and without the teacher, T=4, alpha=0.5)
- `results/sparsity_curve.png`: accuracy against sparsity for global and layer-wise pruning

Run: `cd src` then `python lab_07_73686.py` (the dataset is downloaded to `./data` on the first run).

Requirements: `pip install torch torchvision numpy matplotlib`
