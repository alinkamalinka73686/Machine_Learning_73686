# Lab 8: Quantization and export

Alina Muradova, 73686

The code is in `src`, the results are in `results`, and the report is `Report.pdf`.

- `src/Lab_08_73686.py`: manual quantization, dynamic and static quantization, ONNX export, and variant comparison (FashionMNIST CNN from Lab 7)
- `src/train_baseline.py`: project baseline model and `metrics.json` (UCI Adult, Lab 4 pipeline)
- `results/`: `lab8_results.json`, `manual_mse.png`, `variants.png`, `metrics.json`, `baseline_model.joblib`

Requirements: `pip install torch torchvision onnx onnxscript onnxruntime matplotlib numpy pandas scikit-learn joblib`
