"""
植物病虫害检测系统 — Streamlit 前端界面

提供用户友好的 Web 界面进行图片检测、批量处理和结果分析。

启动方式：
    streamlit run src/app.py --server.port 8501
"""

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import PlantDiseaseDetector
from src.utils import load_image

# 加载中文类别名映射
_ZH_MAP_PATH = ROOT / "configs" / "class_names_zh.json"
_CLASS_NAMES_ZH: dict[str, str] = {}
if _ZH_MAP_PATH.exists():
    _CLASS_NAMES_ZH = json.loads(_ZH_MAP_PATH.read_text(encoding="utf-8"))


def zh_name(en: str) -> str:
    """返回中文类别名，找不到时回退到英文。"""
    return _CLASS_NAMES_ZH.get(en, en)


def zh_name_with_en(en: str) -> str:
    """返回"中文名（英文名）"格式。"""
    zh = _CLASS_NAMES_ZH.get(en, "")
    return f"{zh}（{en}）" if zh else en

# ---------------------------------------------------------------------------
# 页面配置
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="植物病虫害智能识别系统",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 模型加载（缓存）
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="正在加载模型...")
def load_detector(model_path: str, conf: float, iou: float):
    """加载检测模型（Streamlit 缓存，仅首次加载）。"""
    return PlantDiseaseDetector(
        model_path=model_path,
        conf_threshold=conf,
        iou_threshold=iou,
        device="auto",
    )


def _find_model() -> str:
    """自动查找模型路径。"""
    import os
    model_env = os.environ.get("MODEL_PATH", "")
    if model_env:
        return model_env

    weights_dir = ROOT / "models" / "weights"
    candidates = list(weights_dir.rglob("best.pt"))
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return str(candidates[0])
    return "yolov8s.pt"


# ---------------------------------------------------------------------------
# 主界面
# ---------------------------------------------------------------------------

def main():
    # ——— 标题栏 ———
    col_title, col_logo = st.columns([5, 1])
    with col_title:
        st.title("🌱 植物病虫害智能识别系统")
        st.caption(
            "基于 YOLOv8s 深度学习模型 · PlantDoc 数据集 · 27 种植物病害检测"
        )

    st.markdown("---")

    # ——— 侧边栏 ———
    with st.sidebar:
        st.header("⚙️ 配置")

        model_path = st.text_input(
            "模型路径",
            value=_find_model(),
            help="留空则自动使用默认模型",
        )

        conf_threshold = st.slider(
            "置信度阈值 (Confidence)",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.05,
            help="提高阈值减少误检，降低阈值减少漏检",
        )

        iou_threshold = st.slider(
            "IoU 阈值 (NMS)",
            min_value=0.0,
            max_value=1.0,
            value=0.45,
            step=0.05,
            help="NMS 的 IoU 阈值，值越大保留的框越多",
        )

        st.markdown("---")

        model_choice = st.selectbox(
            "模型选择",
            ["YOLOv8s (推荐)", "YOLOv8n (快速)", "YOLOv8m (高精度)"],
            index=0,
            help="需要重新训练才能切换",
        )

        st.markdown("---")
        st.caption("💡 提示：修改配置后模型会自动重载")

    # ——— 加载模型 ———
    try:
        detector = load_detector(model_path or _find_model(), conf_threshold, iou_threshold)
    except Exception as e:
        st.error(f"❌ 模型加载失败：{e}")
        st.info("请确保模型文件存在，或先运行训练脚本生成权重")
        st.stop()

    # ——— 标签页 ———
    tab1, tab2, tab3 = st.tabs(["📷 图片检测", "📁 批量检测", "ℹ️ 关于系统"])

    # ========== Tab1：单张图片检测 ==========
    with tab1:
        st.subheader("上传图片进行检测")

        uploaded_file = st.file_uploader(
            "选择植物叶片图片",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="支持常见图片格式",
        )

        if uploaded_file is not None:
            # 显示上传的图片
            image_bytes = uploaded_file.read()
            pil_image = Image.open(io.BytesIO(image_bytes))
            image = load_image(pil_image)

            col1, col2 = st.columns(2)
            with col1:
                st.image(pil_image, caption="原图", use_container_width=True)

            # 执行检测
            with st.spinner("🔍 正在检测..."):
                t0 = time.perf_counter()
                annotated, detections = detector.detect_and_annotate(image)
                inference_ms = round((time.perf_counter() - t0) * 1000, 2)

            with col2:
                annotated_rgb = annotated[:, :, ::-1]  # BGR -> RGB
                st.image(
                    annotated_rgb,
                    caption=f"检测结果 ({len(detections)} 个目标, {inference_ms}ms)",
                    use_container_width=True,
                )

            # 检测详情
            if detections:
                st.markdown("---")
                st.subheader(f"📋 检测详情（共 {len(detections)} 个目标）")

                df_data = []
                for d in detections:
                    bbox = d["bbox"]
                    df_data.append(
                        {
                            "类别": zh_name_with_en(d["class_name"]),
                            "置信度": float(d["confidence"]),  # 保留数值供 ProgressColumn 使用
                            "x1": int(bbox[0]),
                            "y1": int(bbox[1]),
                            "x2": int(bbox[2]),
                            "y2": int(bbox[3]),
                        }
                    )

                df = pd.DataFrame(df_data)
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "置信度": st.column_config.ProgressColumn(
                            "置信度",
                            format="%.0f%%",
                            min_value=0.0,
                            max_value=1.0,
                        ),
                    },
                )

                # 下载按钮
                csv = df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "📥 下载检测结果 (CSV)",
                    csv,
                    "detection_results.csv",
                    "text/csv",
                )
            else:
                st.info("未检测到任何病虫害目标，请尝试降低置信度阈值或更换图片")

    # ========== Tab2：批量检测 ==========
    with tab2:
        st.subheader("批量上传图片进行检测")

        batch_files = st.file_uploader(
            "选择多张植物叶片图片",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
            help="可同时选择多张图片",
        )

        if batch_files:
            st.info(f"已选择 {len(batch_files)} 张图片")

            if st.button("🚀 开始批量检测", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()

                all_results = []
                total_time = 0.0

                for i, file in enumerate(batch_files):
                    status_text.text(f"正在检测：{file.name} ({i+1}/{len(batch_files)})")

                    pil_img = Image.open(io.BytesIO(file.read()))
                    img = load_image(pil_img)

                    t0 = time.perf_counter()
                    _, dets = detector.detect_and_annotate(img)
                    elapsed = round((time.perf_counter() - t0) * 1000, 2)
                    total_time += elapsed

                    for d in dets:
                        all_results.append(
                            {
                                "文件名": file.name,
                                "类别": zh_name_with_en(d["class_name"]),
                                "置信度": d["confidence"],
                                "x1": int(d["bbox"][0]),
                                "y1": int(d["bbox"][1]),
                                "x2": int(d["bbox"][2]),
                                "y2": int(d["bbox"][3]),
                            }
                        )

                    progress_bar.progress((i + 1) / len(batch_files))

                status_text.empty()
                progress_bar.empty()

                avg_ms = total_time / len(batch_files) if batch_files else 0
                st.success(
                    f"✅ 批量检测完成！共 {len(batch_files)} 张图片，"
                    f"检出 {len(all_results)} 个目标，"
                    f"平均 {avg_ms:.1f} ms/张"
                )

                if all_results:
                    df_batch = pd.DataFrame(all_results)
                    st.dataframe(df_batch, use_container_width=True, hide_index=True)

                    csv = df_batch.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        "📥 下载汇总结果 (CSV)",
                        csv,
                        "batch_results.csv",
                        "text/csv",
                    )

    # ========== Tab3：关于系统 ==========
    with tab3:
        st.subheader("📖 关于系统")

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("""
            ### 技术栈
            - **模型**：Ultralytics YOLOv8s (11.2M 参数)
            - **数据集**：PlantDoc（30 种植物病害）
            - **后端**：FastAPI + Uvicorn
            - **前端**：Streamlit
            - **推理**：PyTorch / ONNX Runtime
            """)

        with col_b:
            st.markdown("""
            ### 性能指标
            - **检测速度**：~12ms/张 (GPU)
            - **模型大小**：~22MB (PyTorch)
            - **显存占用**：~4.5GB (GPU, batch=16)
            - **mAP@0.5**：待训练后更新
            """)

        st.markdown("---")

        # 支持的类别列表
        st.subheader(f"📋 支持的病虫害类别（共 {len(detector.class_names)} 种）")

        n_cols = 3
        cols = st.columns(n_cols)
        for i, name in enumerate(detector.class_names):
            with cols[i % n_cols]:
                st.markdown(f"- {zh_name_with_en(name)}")

        st.markdown("---")

        st.subheader("📖 常见病害术语速查")
        st.markdown("""
        | 英文关键词 | 中文含义 | 说明 |
        |-----------|---------|------|
        | **Scab** | 黑星病/疮痂病 | 叶片出现黑色疮痂状斑点 |
        | **Rust** | 锈病 | 叶片出现铁锈色粉状斑块 |
        | **Blight** | 疫病/枯病 | 早疫病（Early）和晚疫病（Late）是两种不同真菌 |
        | **Powdery mildew** | 白粉病 | 叶片表面覆盖白色粉末状霉层 |
        | **Leaf spot** | 叶斑病 | 叶片出现圆形或不规则斑点 |
        | **Mold** | 霉病 | 叶片长霉层，如叶霉病 |
        | **Mosaic virus** | 花叶病毒 | 叶片出现黄绿相间的花斑 |
        | **Bacterial spot** | 细菌性斑点 | 细菌感染引起的斑点 |
        | **Spider mites** | 叶螨（红蜘蛛） | 虫害，非病害 |
        | **Black rot** | 黑腐病 | 叶片发黑腐烂 |
        """)

        st.markdown("---")

        st.markdown("""
        ### 🔧 使用指南
        1. **上传图片**：在「图片检测」标签页上传植物叶片图片
        2. **调整参数**：在左侧边栏调整置信度和 IoU 阈值
        3. **查看结果**：右侧显示标注后的检测结果和详细信息
        4. **批量处理**：在「批量检测」标签页可同时处理多张图片
        5. **导出数据**：检测结果支持 CSV 下载

        ### ⚠️ 注意事项
        - 建议使用清晰的叶片正面照片
        - 避免过度曝光或严重遮挡的图片
        - 置信度阈值默认 0.25，可根据实际场景调整
        - 本系统仅供科研和教育用途，不作为农业诊断依据
        """)


if __name__ == "__main__":
    main()
