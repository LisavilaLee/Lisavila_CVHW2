# CS272 HW2: Unsupervised Domain Adaptation (Sim-to-Real)

## Project Structure

```
CS272_HW2/
├── datasets/
│   ├── cityscapes_dataset.py
│   └── gta_dataset.py
├── models/
│   └── deeplabv3.py
├── utils/
│   ├── fda_utils.py
│   ├── metric.py
│   ├── transforms.py
│   └── visualization.py
├── train_source.py         # Task 1.1: Source-Only Training
├── train_fda.py            # Task 1.2: FDA Training
├── visualize_fda.py        # Task 1.2: Visualize FDA Effect
├── generate_pseudo.py      # Task 1.3: Generate Pseudo Labels
├── train_self.py           # Task 1.3: Self-Training
├── requirements.txt
└── README.md
```

## Requirements

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Task 1.1: Source-Only Training
Train on GTA5 and evaluate on Cityscapes.
```bash
python train_source.py
```
- Outputs checkpoints to `checkpoints/`
- Outputs visualization to `results_source/`

### 2. Task 1.2: Fourier Domain Adaptation (FDA)
Visualize FDA effect:
```bash
python visualize_fda.py
```
- Output: `results_fda/fda_visualization.png`

Train with FDA:
```bash
python train_fda.py
```
- Saves best model to `checkpoints/best_fda_model.pth`

### 3. Task 1.3: Self-Training
First, generate pseudo-labels using the best FDA model:
```bash
python generate_pseudo.py
```
- Saves labels to `pseudo_labels/`

Then, run self-training:
```bash
python train_self.py
```
- Saves best model to `checkpoints/best_self_model.pth`

