# Pokemon Classifier 🎮

A Pokemon image classification app using Transfer Learning with PyTorch.

## Demo


![Demo Screenshot](main.png)

## Dataset

- **7,000 Labeled Pokemon** (Kaggle)
- Number of classes: 150
- Train / Val / Test split: 80% / 10% / 10%

## Project Structure

```
pokeclassifier/
├── models.py       # 모델 정의 (ResNet50, EfficientNet)
├── train.py        # 학습 코드
├── evaluate.py     # 평가 코드
├── demo.py         # Streamlit 데모 GUI
├── utils.py        # 유틸리티 함수
└── results/        # 학습 결과 및 그래프
```

## Experiments

총 4가지 실험을 진행하여 성능을 비교하였습니다.

| 실험 | Backbone | Fine-tuning | Pretrained | Accuracy | Recall | Precision |
|------|----------|-------------|------------|----------|--------|-----------|
| exp1 | ResNet50 | FC layer only | ✅ ImageNet | 0.9575 | 0.9617 | 0.9611 |
| exp2 | ResNet50 | Full fine-tune | ✅ ImageNet | 0.9633 | 0.9511 | 0.9571 |
| exp3 | EfficientNet-B0 | FC layer only | ✅ ImageNet | 0.9487 | 0.9416 | 0.9452 |
| exp4 | ResNet50 | Full train | ❌ Scratch | 0.4751 | 0.4608 | 0.4890 |

### Key Findings

- **Pretrained weights의 효과**: scratch로 학습한 exp4(47.5%)와 pretrained를 사용한 exp1~3(94%+)의 성능 차이가 매우 큼
- **Fine-tuning 범위**: FC layer만 학습한 exp1보다 전체를 fine-tune한 exp2가 accuracy 기준 소폭 높음 (95.75% → 96.33%)
- **최고 성능**: exp2 (ResNet50 + Full fine-tune + Pretrained) — Accuracy 96.33%

## Learning Curves

![Learning Curves](results/learning_curves.png)

## Sample Predictions

![Sample Predictions](result.png)

## Installation

```bash
pip install torch torchvision streamlit matplotlib scikit-learn pillow
```

## Usage

### Train
```bash
python train.py
```

### Evaluate
```bash
python evaluate.py
```

### Demo
```bash
streamlit run demo.py
```
