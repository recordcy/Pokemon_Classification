import torch
import json
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from models import get_model

DEVICE    = 'cuda' if torch.cuda.is_available() else 'cpu'
DATA_DIR  = './data/PokemonData'
EXPERIMENTS = [
    {'name': 'exp1_resnet50_fc',       'backbone': 'resnet50',        'pretrained': True,  'freeze': True},
    {'name': 'exp2_resnet50_finetune', 'backbone': 'resnet50',        'pretrained': True,  'freeze': False},
    {'name': 'exp3_efficientnet_fc',   'backbone': 'efficientnet_b0', 'pretrained': True,  'freeze': True},
    {'name': 'exp4_resnet50_scratch',  'backbone': 'resnet50',        'pretrained': False, 'freeze': False},
]

# 데이터 로드 (train.py와 동일한 split)
full_dataset = datasets.ImageFolder(DATA_DIR, transform=transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
]))
NUM_CLASSES = len(full_dataset.classes)
n_total = len(full_dataset)
n_train = int(0.8 * n_total)
n_val   = int(0.1 * n_total)
n_test  = n_total - n_train - n_val

train_set, val_set, test_set = random_split(
    full_dataset,
    [n_train, n_val, n_test],
    generator=torch.Generator().manual_seed(42)
)
test_loader = DataLoader(test_set, batch_size=32)

# ── Learning Curve 그래프 ───────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(20, 8))

for i, exp in enumerate(EXPERIMENTS):
    with open(f"results/{exp['name']}_history.json") as f:
        h = json.load(f)

    axes[0][i].plot(h['train_loss'], label='Train')
    axes[0][i].plot(h['val_loss'],   label='Val')
    axes[0][i].set_title(exp['name'])
    axes[0][i].set_xlabel('Epoch')
    axes[0][i].set_ylabel('Loss')
    axes[0][i].legend()

    axes[1][i].plot(h['train_acc'], label='Train')
    axes[1][i].plot(h['val_acc'],   label='Val')
    axes[1][i].set_xlabel('Epoch')
    axes[1][i].set_ylabel('Accuracy')
    axes[1][i].legend()

plt.tight_layout()
plt.savefig('results/learning_curves.png', dpi=150)
print("그래프 저장: results/learning_curves.png")

# ── Test Recall / Precision 출력 ────────────────────────
for exp in EXPERIMENTS:
    model = get_model(exp['backbone'], NUM_CLASSES,
                      pretrained=False, freeze_backbone=False).to(DEVICE)
    model.load_state_dict(torch.load(f"results/{exp['name']}.pth"))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images.to(DEVICE)).argmax(1).cpu()
            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())

    report = classification_report(all_labels, all_preds,
                                   output_dict=True)
    print(f"\n{exp['name']}")
    print(f"  Test Accuracy : {report['accuracy']:.4f}")
    print(f"  Macro Recall  : {report['macro avg']['recall']:.4f}")
    print(f"  Macro Precision: {report['macro avg']['precision']:.4f}")