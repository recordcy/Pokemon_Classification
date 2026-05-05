import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
import json, os


# ── 1. 학습 곡선 저장 ────────────────────────────────────
def plot_learning_curve(history, exp_name, save_dir='results'):
    """
    history: {'train_loss': [...], 'val_loss': [...],
               'train_acc': [...], 'val_acc': [...]}
    """
    os.makedirs(save_dir, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'],   label='Val Loss')
    ax1.set_title(f'{exp_name} — Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()

    ax2.plot(history['train_acc'], label='Train Acc')
    ax2.plot(history['val_acc'],   label='Val Acc')
    ax2.set_title(f'{exp_name} — Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(save_dir, f'{exp_name}_curve.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Learning curve 저장: {path}")


# ── 2. 실험 결과 비교표 출력 ─────────────────────────────
def print_results_table(results):
    """
    results: [{'name': ..., 'accuracy': ..., 'recall': ..., 'precision': ...}, ...]
    """
    print(f"\n{'실험':<30} {'Accuracy':>10} {'Recall':>10} {'Precision':>10}")
    print('-' * 62)
    for r in results:
        print(f"{r['name']:<30} {r['accuracy']:>10.4f} "
              f"{r['recall']:>10.4f} {r['precision']:>10.4f}")


# ── 3. 이미지 전처리 (추론용) ────────────────────────────
def get_inference_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])


# ── 4. 단일 이미지 예측 ──────────────────────────────────
def predict_image(model, image_path, class_names, device='cpu', top_k=5):
    """
    image_path: 이미지 파일 경로 (또는 PIL Image)
    반환: [(클래스명, 확률), ...] top_k개
    """
    if isinstance(image_path, str):
        image = Image.open(image_path).convert('RGB')
    else:
        image = image_path  # PIL Image 그대로 받을 수도 있음

    transform = get_inference_transform()
    tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]

    top_probs, top_idxs = probs.topk(top_k)
    return [(class_names[i], p.item()) for p, i in zip(top_probs, top_idxs)]


# ── 5. 예측 결과 시각화 ──────────────────────────────────
def visualize_predictions(model, dataset, class_names, device='cpu', n=8):
    """
    랜덤 n개 샘플에 대해 예측 결과를 이미지로 보여줌
    맞으면 초록, 틀리면 빨간 테두리
    """
    model.eval()
    indices = np.random.choice(len(dataset), n, replace=False)

    fig, axes = plt.subplots(2, n // 2, figsize=(n * 2, 8))
    axes = axes.flatten()

    inv_normalize = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )

    for ax, idx in zip(axes, indices):
        image_tensor, true_label = dataset[idx]
        input_tensor = image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            pred_label = model(input_tensor).argmax(1).item()

        # 정규화 역변환해서 이미지 복원
        img = inv_normalize(image_tensor).permute(1, 2, 0).clamp(0, 1).numpy()

        correct = pred_label == true_label
        color   = 'green' if correct else 'red'

        ax.imshow(img)
        ax.set_title(
            f"정답: {class_names[true_label]}\n예측: {class_names[pred_label]}",
            color=color, fontsize=9
        )
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3)

    plt.tight_layout()
    plt.savefig('results/sample_predictions.png', dpi=150)
    plt.close()
    print("샘플 예측 이미지 저장: results/sample_predictions.png")


# ── 6. 히스토리 저장 / 불러오기 ─────────────────────────
def save_history(history, exp_name, save_dir='results'):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f'{exp_name}_history.json')
    with open(path, 'w') as f:
        json.dump(history, f, indent=2)

def load_history(exp_name, save_dir='results'):
    path = os.path.join(save_dir, f'{exp_name}_history.json')
    with open(path) as f:
        return json.load(f)


# ── 7. 학습 가능한 파라미터 수 출력 ─────────────────────
def count_parameters(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"전체 파라미터:    {total:,}")
    print(f"학습 가능 파라미터: {trainable:,}")
    print(f"동결 비율:        {(1 - trainable/total)*100:.1f}%")
    return trainable