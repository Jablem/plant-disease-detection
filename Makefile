# 植物病虫害图像识别系统 — Makefile
# 用法：make <target>

.PHONY: install download validate train evaluate export api app test clean

# ─── 环境安装 ──────────────────────────────────
install:
	pip install -r requirements.txt

# ─── 数据集 ────────────────────────────────────
download:
	python scripts/download_dataset.py

download-hf:
	python scripts/download_dataset.py --method hf

download-manual:
	python scripts/download_dataset.py --method manual

validate:
	python scripts/validate_dataset.py

# ─── 训练 ──────────────────────────────────────
train:
	python scripts/train.py

train-small:
	python scripts/train.py --model yolov8n.pt --batch 32 --epochs 100

train-large:
	python scripts/train.py --model yolov8m.pt --batch 8 --epochs 200

# ─── 评估 ──────────────────────────────────────
evaluate:
	python scripts/evaluate.py

evaluate-full:
	python scripts/evaluate.py --save-predictions --speed-test

# ─── 导出 ──────────────────────────────────────
export:
	python scripts/export.py --format onnx

export-all:
	python scripts/export.py --format onnx engine tflite

# ─── 服务 ──────────────────────────────────────
api:
	uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

app:
	streamlit run src/app.py --server.port 8501

# ─── 测试 ──────────────────────────────────────
test:
	python -m pytest tests/ -v

test-detector:
	python -m pytest tests/test_detector.py -v

test-api:
	python -m pytest tests/test_api.py -v

# ─── 清理 ──────────────────────────────────────
clean:
	rm -rf models/weights/plantdoc_yolov8s/runs
	rm -rf outputs/predictions/*
	rm -rf outputs/reports/*
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

# ─── 帮助 ──────────────────────────────────────
help:
	@echo "植物病虫害识别系统 — 可用命令："
	@echo ""
	@echo "  环境准备："
	@echo "    make install       安装 Python 依赖"
	@echo ""
	@echo "  数据集："
	@echo "    make download      下载 PlantDoc 数据集"
	@echo "    make validate      验证数据集完整性"
	@echo ""
	@echo "  训练："
	@echo "    make train         默认配置训练 (YOLOv8s)"
	@echo "    make train-small   轻量训练 (YOLOv8n)"
	@echo "    make train-large   高精度训练 (YOLOv8m)"
	@echo ""
	@echo "  评估与导出："
	@echo "    make evaluate      评估模型性能"
	@echo "    make evaluate-full 完整评估（含预测图片和速度测试）"
	@echo "    make export        导出 ONNX 格式"
	@echo "    make export-all    导出所有格式"
	@echo ""
	@echo "  服务："
	@echo "    make api           启动 FastAPI 后端 (端口 8000)"
	@echo "    make app           启动 Streamlit 前端 (端口 8501)"
	@echo ""
	@echo "  测试："
	@echo "    make test          运行所有测试"
	@echo "    make test-detector 仅运行检测器测试"
	@echo "    make test-api      仅运行 API 测试"
	@echo ""
	@echo "  其他："
	@echo "    make clean         清理临时文件"
