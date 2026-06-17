# 🌱 植物病虫害图像识别系统

基于 **YOLOv8s** 深度学习模型的植物病虫害目标检测系统。使用 PlantDoc 数据集训练，支持 27 种植物病害的自动识别与定位。

## 📋 目录

- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [训练配置](#训练配置)
- [API 使用](#api-使用)
- [模型性能](#模型性能)
- [常见问题](#常见问题)

---

## 环境要求

| 组件 | 版本要求 |
|------|---------|
| Python | ≥ 3.9 |
| CUDA | ≥ 11.8（GPU 训练） |
| 显存 | ≥ 8GB（推荐）或 ≥ 4GB（降 batch） |
| PyTorch | ≥ 2.0 |

---

## 快速开始

### 1. 克隆项目

```bash
# 方式一：Git 克隆
git clone https://github.com/Jablem/plant-disease-detection.git
cd plant-disease-detection

# 方式二：直接下载 ZIP（无需安装 Git）
# 访问 https://github.com/Jablem/plant-disease-detection
# 点击绿色 "Code" 按钮 → "Download ZIP" → 解压即用
```

### 2. 安装依赖

```bash
make install
# 或手动安装：
pip install -r requirements.txt
```

### 3. 下载数据集

> ⚠️ **注意**：仓库中**不包含**数据集文件（1.3GB+），需要通过脚本下载。

```bash
make download
# 或手动：
python scripts/download_dataset.py          # 自动（推荐 Roboflow API）
python scripts/download_dataset.py --method manual  # GitHub 手动下载 + 格式转换
```

### 4. 验证数据集

```bash
make validate
```

### 5. 训练模型

```bash
make train              # YOLOv8s, epoch=150, batch=16
make train-small        # YOLOv8n, batch=32, 快速测试
```

### 6. 评估模型

```bash
make evaluate
```

### 7. 启动服务

```bash
# 终端 1：启动后端 API
make api

# 终端 2：启动前端界面
make app
```

然后访问 http://localhost:8501 使用 Web 界面。

---

## 项目结构

```
plant-disease-detection/
├── configs/
│   └── data.yaml              # 数据集配置
├── scripts/
│   ├── download_dataset.py    # 数据集下载
│   ├── validate_dataset.py    # 数据集验证
│   ├── train.py               # 模型训练
│   ├── evaluate.py            # 模型评估
│   └── export.py              # 模型导出
├── src/
│   ├── __init__.py
│   ├── detector.py            # 核心检测器
│   ├── utils.py               # 工具函数
│   ├── api.py                 # FastAPI 后端
│   └── app.py                 # Streamlit 前端
├── tests/
│   ├── test_detector.py       # 检测器测试
│   └── test_api.py            # API 测试
├── data/plantdoc/             # 数据集
├── models/weights/            # 训练权重
├── outputs/                   # 输出（图表、报告、预测）
├── requirements.txt
├── Makefile
└── README.md
```

---

## 训练配置

所有训练超参数在 `scripts/train.py` 的 `TRAIN_CONFIG` 字典中配置：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model` | `yolov8s.pt` | 预训练模型 |
| `epochs` | 150 | 训练轮数 |
| `batch` | 16 | 批大小（8GB 推荐 16） |
| `imgsz` | 640 | 输入图片尺寸 |
| `optimizer` | `AdamW` | 优化器 |
| `lr0` | 0.001 | 初始学习率 |
| `lrf` | 0.01 | 最终学习率因子 |
| `patience` | 30 | 早停耐心值 |
| `amp` | `True` | 混合精度训练 |

**调优建议**：
- 显存不足：降低 `batch`（8→4）或 `imgsz`（640→416）
- 过拟合：增加 `mixup`、`mosaic`、降低 `epochs`
- 欠拟合：增加 `epochs`、降低 `lr0`

---

## API 使用

### 健康检查

```bash
curl http://localhost:8000/
```

### 图片检测

```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@leaf.jpg" \
  -F "conf_threshold=0.3"
```

### 获取类别列表

```bash
curl http://localhost:8000/classes
```

### Python 调用示例

```python
import requests
import base64

with open("leaf.jpg", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

resp = requests.post(
    "http://localhost:8000/detect/json",
    json={"image_base64": b64, "conf_threshold": 0.3}
)
print(resp.json())
```

---

## 模型性能

| 指标 | YOLOv8n | YOLOv8s | YOLOv8m |
|------|---------|---------|---------|
| 参数量 | 3.2M | 11.2M | 25.9M |
| 模型大小 | ~6MB | ~22MB | ~52MB |
| 显存占用 | ~3GB | ~4.5GB | ~7GB |
| 推理速度 (GPU) | ~6ms | ~12ms | ~20ms |
| mAP@0.5 | 待训练 | 待训练 | 待训练 |

---

## 常见问题

**Q: 下载数据集失败？**
A: 确保有网络连接。如果 Roboflow API 不可用，使用 `make download MANUAL=1` 从 GitHub 下载并转换。

**Q: 训练时显存不足（OOM）？**
A: 降低 `batch_size`（`python scripts/train.py --batch 8`）或降低输入尺寸（`--imgsz 416`）。

**Q: 模型找不到类别名称？**
A: 确保 `configs/data.yaml` 中的类别名称与实际数据集一致。Roboflow 下载的数据集会自带 `data.yaml`。

**Q: 如何使用 TensorRT 加速？**
A: 先导出 ONNX → TensorRT：`python scripts/export.py --format engine`。

**Q: CPU 可以运行吗？**
A: 可以，但推理速度会慢 10-50 倍。使用 `device="cpu"` 参数。

---

## 许可证

本项目仅供教育科研用途。PlantDoc 数据集版权归原作者所有。

---

🤖 由 Claude Code 根据实施计划自动构建
