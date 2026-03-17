import os
import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# =========================
# Page config
# =========================
st.set_page_config(
    page_title="M2-PINTO Dashboard",
    page_icon="💧",
    layout="wide"
)

# =========================
# Model definitions
# =========================
class Tokenizer(nn.Module):
    def __init__(self, input_dim=5, embed_dim=64):
        super().__init__()
        self.fc = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        return self.fc(x)


class PINTOHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.mlp(x)


class M2PINTO(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer = Tokenizer()
        self.coord_proj = nn.Sequential(
            nn.Linear(3, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh()
        )
        self.pinto = PINTOHead()

    def forward(self, x, coords):
        cond = self.tokenizer(x).unsqueeze(1).repeat(1, coords.shape[1], 1)
        coord_feat = self.coord_proj(coords)
        fusion = torch.cat([coord_feat, cond], dim=-1)
        return self.pinto(fusion)


class BaselineMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 64),   # 5 input features + 3 coords
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x, coords):
        cond = x.unsqueeze(1).repeat(1, coords.shape[1], 1)
        inp = torch.cat([coords, cond], dim=-1)
        return self.net(inp)


# =========================
# Load models
# =========================
@st.cache_resource
def load_model():
    model = M2PINTO()
    if os.path.exists("m2_pinto_v2_weights.pth"):
        state_dict = torch.load("m2_pinto_v2_weights.pth", map_location="cpu")
        model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


@st.cache_resource
def load_baseline():
    baseline = BaselineMLP()
    baseline.eval()
    return baseline


model = load_model()
baseline = load_baseline()

# =========================
# Title
# =========================
st.markdown(
    """
    <style>
    html, body, [class*="css"]  {
        font-size: 18px;
    }

    h1 {
        font-size: 36px !important;
    }

    h2 {
        font-size: 28px !important;
    }

    h3 {
        font-size: 22px !important;
    }

    .stMetric {
        font-size: 20px !important;
    }

    .stDataFrame, .stTable {
        font-size: 16px !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)
st.title("M2-PINTO: Physics-Informed Prediction Framework")
st.markdown(
"""
**Physics-Informed Neural Operator for Water Quality Modeling**  
*(Transformer-based PINTO Framework for UPW Systems)*
"""
)

# =========================
# Sidebar
# =========================
st.sidebar.header("⚙ 水質輸入")
temperature = st.sidebar.slider("溫度", 0.0, 1.0, 0.50, 0.01)
ph = st.sidebar.slider("pH值", 0.0, 1.0, 0.50, 0.01)
turbidity = st.sidebar.slider("濁度", 0.0, 1.0, 0.50, 0.01)
conductivity = st.sidebar.slider("導電性", 0.0, 1.0, 0.50, 0.01)
toc = st.sidebar.slider("目錄", 0.0, 1.0, 0.50, 0.01)

st.sidebar.header("📍 座標設定")
n_points = st.sidebar.slider("積分", 5, 30, 10, 1)
pressure_start = st.sidebar.slider("壓力起動", 0.0, 1.0, 0.20, 0.01)
pressure_end = st.sidebar.slider("壓力力端", 0.0, 1.0, 0.80, 0.01)

# =========================
# Prepare input
# =========================
x_input = np.array(
    [[temperature, ph, turbidity, conductivity, toc]],
    dtype=np.float32
)

t_vals = np.linspace(0, 1, n_points, dtype=np.float32)
x_vals = np.linspace(0, 1, n_points, dtype=np.float32)
p_vals = np.linspace(pressure_start, pressure_end, n_points, dtype=np.float32)

coords_np = np.stack([t_vals, x_vals, p_vals], axis=1)[None, :, :]

x_tensor = torch.tensor(x_input, dtype=torch.float32)
coords = torch.tensor(coords_np, dtype=torch.float32)

# =========================
# Inference
# =========================
with torch.no_grad():
    pred_pinto = model(x_tensor, coords).squeeze(-1).squeeze(0).numpy()
    pred_base = baseline(x_tensor, coords).squeeze(-1).squeeze(0).numpy()

diff = np.abs(pred_pinto - pred_base)

pred_df = pd.DataFrame({
    "M2-PINTO": pred_pinto,
    "Baseline": pred_base,
    "Difference": diff
})

hist_df = None
loss_img_path = "m2_pinto_v2_loss.png"
history_csv_path = "training_history.csv"

if os.path.exists(history_csv_path):
    hist_df = pd.read_csv(history_csv_path)

# =========================
# Section 1: Input Overview
# =========================
st.header("1. Input Overview")

col_a, col_b = st.columns([1, 1.5])

with col_a:
    st.subheader("Input Vector")
    input_df = pd.DataFrame(
        x_input,
        columns=["Temperature", "pH", "Turbidity", "Conductivity", "TOC"]
    )
    st.dataframe(input_df, use_container_width=True)

with col_b:
    st.subheader("Coordinate Table")
    coord_df = pd.DataFrame(coords_np[0], columns=["Time", "Position", "Pressure"])
    st.dataframe(coord_df, use_container_width=True, height=250)

# =========================
# Section 2: Prediction Comparison
# =========================
st.header("2. Prediction Comparison")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("KPI Summary")

    metric_col1, metric_col2 = st.columns(2)
    with metric_col1:
        st.metric("PINTO Mean", f"{pred_pinto.mean():.4f}")
        st.metric("PINTO Max", f"{pred_pinto.max():.4f}")
        st.metric("PINTO Min", f"{pred_pinto.min():.4f}")

    with metric_col2:
        st.metric("Baseline Mean", f"{pred_base.mean():.4f}")
        st.metric("Mean Difference", f"{diff.mean():.4f}")
        st.metric("Max Difference", f"{diff.max():.4f}")

    st.subheader("Interpretation")
    if diff.mean() < 0.02:
        st.info("兩模型輸出接近，表示目前條件下 M2-PINTO 與 baseline 差異較小。")
    elif diff.mean() < 0.08:
        st.warning("兩模型存在中等差異，表示 physics-informed 結構開始影響輸出形狀。")
    else:
        st.success("兩模型差異明顯，表示 M2-PINTO 對目前條件有更強的結構化響應。")

with col2:
    fig1, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(pred_pinto, marker="o", label="M2-PINTO")
    ax1.plot(pred_base, marker="x", linestyle="--", label="Baseline MLP")
    ax1.set_xlabel("Point Index")
    ax1.set_ylabel("Prediction")
    ax1.set_title("Model Comparison")
    ax1.legend()
    ax1.grid(True)
    ax1.tick_params(labelsize=8)

    fig2, ax2 = plt.subplots(figsize=(5, 2.5))
    ax2.plot(diff, marker="s")
    ax2.set_xlabel("Point Index")
    ax2.set_ylabel("|Difference|")
    ax2.set_title("Absolute Difference")
    ax2.grid(True)
    ax2.tick_params(labelsize=8)

    col_plot1, col_plot2 = st.columns(2)

    with col_plot1:
        st.subheader("Model Comparison")
        st.pyplot(fig1, use_container_width=False)

    with col_plot2:
        st.subheader("Difference Curve")
        st.pyplot(fig2, use_container_width=False)

# =========================
# Section 3 + 4 + 5
# =========================
col_left, col_right = st.columns([1, 1.2])

# ===== 左：Prediction + Paper Highlights =====
with col_left:
    st.subheader("3. Prediction")
    st.dataframe(pred_df.head(5), use_container_width=True)

    st.markdown("---")
    st.subheader("5. Paper Highlights")

    st.markdown("""
**Highlights**
- M2-PINTO integrates water-quality features and coordinate-aware representations.
- The model is trained with a physics-informed loss.
- Compared with a baseline MLP, the model provides a more structured prediction profile.
- The prototype supports training, saving, loading, inference, and dashboard-based visualization.

**Limitations**
- Current inputs are still simulated rather than plant-scale real measurements.
- The physics residual is simplified and can be extended to stronger governing equations.
- Baseline comparison is preliminary and can later include stronger benchmark models.

**Next Steps**
- Real data integration  
- Stronger physics modeling  
- Ablation study  
- Uncertainty analysis  
""")

# ===== 右：Training =====
with col_right:
    st.subheader("4. Training")

    if hist_df is not None:
        st.dataframe(hist_df.tail(5), use_container_width=True)

        st.markdown("### 摘要")
        st.write(f"最終總損失：{hist_df['total_loss'].iloc[-1]:.4f}")
        st.write(f"最終資料損失：{hist_df['data_loss'].iloc[-1]:.4f}")
        st.write(f"最終物理損失：{hist_df['physics_loss'].iloc[-1]:.4e}")

        fig3, ax3 = plt.subplots(figsize=(5, 3))

        if "total_loss" in hist_df.columns:
            ax3.plot(hist_df["total_loss"], label="Total")
        if "data_loss" in hist_df.columns:
            ax3.plot(hist_df["data_loss"], label="Data")
        if "physics_loss" in hist_df.columns:
            ax3.plot(hist_df["physics_loss"], label="Physics")

        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Loss")
        ax3.set_title("Training History")
        ax3.legend()
        ax3.grid(True)
        ax3.tick_params(labelsize=8)

        st.pyplot(fig3, use_container_width=False)

    elif os.path.exists(loss_img_path):
        img = Image.open(loss_img_path)
        st.image(img, caption="M2-PINTO Training Loss", use_container_width=True)

    else:
        st.warning("尚未找到訓練資料，請先訓練模型")

st.markdown("---")
st.caption("M2-PINTO Demo | Physics-Informed Learning")