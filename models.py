import torch
import torch.nn as nn
from torchvision import models

def get_model(backbone_name, num_classes, pretrained=True, freeze_backbone=True):
    """
    backbone_name: 'resnet50' 또는 'efficientnet_b0'
    num_classes: 포켓몬 클래스 수 (150)
    pretrained: ImageNet 가중치 사용 여부
    freeze_backbone: True면 FC 레이어만 학습, False면 전체 학습
    """

    if backbone_name == 'resnet50':
        # 미리 학습된 ResNet50 불러오기
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)

        if freeze_backbone:
            # 모든 파라미터 동결 (학습 안 함)
            for param in model.parameters():
                param.requires_grad = False

        # 마지막 FC 레이어를 150개 출력으로 교체
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif backbone_name == 'efficientnet_b0':
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)

        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False

        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    return model
