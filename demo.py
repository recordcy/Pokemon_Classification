import streamlit as st
import torch
from torchvision import transforms, datasets
from PIL import Image
from models import get_model

st.title("🎮 Pokemon Classifier")
st.write("포켓몬 이미지를 업로드하면 이름을 맞춰드려요!")

# 클래스 이름 로드
dataset = datasets.ImageFolder('./data/PokemonData')
CLASS_NAMES = dataset.classes
NUM_CLASSES = len(CLASS_NAMES)

# 모델 선택
exp_choice = st.selectbox("모델 선택", [
    'exp1_resnet50_fc',
    'exp2_resnet50_finetune',
    'exp3_efficientnet_fc',
    'exp4_resnet50_scratch',
])

backbone = 'efficientnet_b0' if 'efficientnet' in exp_choice else 'resnet50'

@st.cache_resource
def load_model(exp_name, backbone):
    model = get_model(backbone, NUM_CLASSES, pretrained=False, freeze_backbone=False)
    model.load_state_dict(torch.load(f"results/{exp_name}.pth", map_location='cpu'))
    model.eval()
    return model

model = load_model(exp_choice, backbone)

# 이미지 업로드
uploaded = st.file_uploader("이미지 업로드", type=['jpg', 'png', 'jpeg'])

if uploaded:
    image = Image.open(uploaded).convert('RGB')
    st.image(image, caption="업로드된 이미지", width=300)

    # 전처리
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    tensor = transform(image).unsqueeze(0)  # 배치 차원 추가

    # 예측
    with torch.no_grad():
        outputs = torch.softmax(model(tensor), dim=1)[0]

    # Top-5 출력
    top5_prob, top5_idx = outputs.topk(5)
    st.subheader("Top-5 예측 결과")
    for prob, idx in zip(top5_prob, top5_idx):
        st.write(f"**{CLASS_NAMES[idx]}** — {prob.item()*100:.2f}%")
        st.progress(prob.item())
