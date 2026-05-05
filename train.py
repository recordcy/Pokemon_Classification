import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from models import get_model
import json, os

# ── 실험 설정 ──────────────────────────────────────────
EXPERIMENTS = [
    {'name': 'exp1_resnet50_fc',        'backbone': 'resnet50',       'pretrained': True,  'freeze': True},
    {'name': 'exp2_resnet50_finetune',  'backbone': 'resnet50',       'pretrained': True,  'freeze': False},
    {'name': 'exp3_efficientnet_fc',    'backbone': 'efficientnet_b0','pretrained': True,  'freeze': True},
    {'name': 'exp4_resnet50_scratch',   'backbone': 'resnet50',       'pretrained': False, 'freeze': False},
]

DATA_DIR   = './data/PokemonData'
BATCH_SIZE = 32
EPOCHS     = 10
LR         = 0.001
DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── 데이터 전처리 ───────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),       # 데이터 증강
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],  # ImageNet 평균/표준편차
                         [0.229, 0.224, 0.225])
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ── 데이터 로드 ─────────────────────────────────────────
full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transform)
NUM_CLASSES  = len(full_dataset.classes)
print(f"클래스 수: {NUM_CLASSES}")

# 8:1:1 비율로 train/val/test 분할
n_total = len(full_dataset)
n_train = int(0.8 * n_total)
n_val   = int(0.1 * n_total)
n_test  = n_total - n_train - n_val
train_set, val_set, test_set = random_split(full_dataset, [n_train, n_val, n_test],
                        generator=torch.Generator().manual_seed(42)                    )

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE)

# ── 학습 함수 ───────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct = 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
    return total_loss / len(loader), correct / len(loader.dataset)

def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item()
            correct += (outputs.argmax(1) == labels).sum().item()
    return total_loss / len(loader), correct / len(loader.dataset)

# ── 실험 루프 ───────────────────────────────────────────
os.makedirs('results', exist_ok=True)

from utils import plot_learning_curve, save_history, count_parameters

for exp in EXPERIMENTS:
    print(f"\n===== {exp['name']} =====")

    model = get_model(exp['backbone'], NUM_CLASSES,
                      pretrained=exp['pretrained'],
                      freeze_backbone=exp['freeze']).to(DEVICE)

    count_parameters(model)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )
    criterion = nn.CrossEntropyLoss()

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(EPOCHS):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion)

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(vl_acc)

        print(f"Epoch {epoch+1}/{EPOCHS} | "
              f"train_loss: {tr_loss:.3f} | val_acc: {vl_acc:.3f}")

    # 모델 저장
    torch.save(model.state_dict(), f"results/{exp['name']}.pth")
    save_history(history, exp['name'])
    plot_learning_curve(history, exp['name'])
    # 히스토리 저장 (나중에 그래프용)
    with open(f"results/{exp['name']}_history.json", 'w') as f:
        json.dump(history, f)

    print(f"저장 완료: results/{exp['name']}.pth")