# Lab 5: Frameworks and Automatic Differentiation

Alina Muradova, 73686

The code is in `src` and the report is `report.md`. Run the scripts from inside `src` (e.g. `cd src` then `python verify.py`).

- `src/engine.py`: scalar autodiff engine (`Value` class with forward graph building and `backward()`)
- `src/test1.py` to `src/test4.py`: step-by-step checks of the engine (node creation, graph, gradients, sigmoid/log)
- `src/verify.py`: compares engine gradients with PyTorch autograd and numerical gradients
- `src/train_moons.py`: trains a 2-8-1 network on make_moons with the engine and with PyTorch, and compares time, loss and accuracy
- `src/torch_inspect.py`, `src/test6.py`: PyTorch graph inspection, eager vs traced execution, and tensor contiguity timing

Requirements: `pip install torch numpy scikit-learn`
