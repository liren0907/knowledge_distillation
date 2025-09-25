# Knowledge Distillation Tutorial

A simple PyTorch implementation of knowledge distillation techniques using CIFAR-10 dataset.

## What is Knowledge Distillation?

Knowledge distillation transfers knowledge from a large "teacher" model to a smaller "student" model, enabling deployment on less powerful hardware while maintaining performance.

## Features

- Standard Knowledge Distillation with softened targets
- Cosine Similarity Loss on hidden representations
- Regressor-based Distillation with MSE loss

## Quick Start

1. Install dependencies:
```bash
uv sync
```

2. Run the tutorial:
```bash
python main.py
```

The script trains a teacher model, then applies different distillation techniques to improve a smaller student model.

## Project Structure

```
knowledge_distillation/    # Core package
├── models.py             # Neural network architectures
├── train.py             # Training functions
└── distillation.py      # KD implementations

main.py                  # Tutorial script
```
