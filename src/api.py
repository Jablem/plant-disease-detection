"""
植物病虫害检测系统 — FastAPI 后端服务

提供 RESTful API 供前端或外部系统调用。

启动方式：
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

环境变量：
    MODEL_PATH — 模型权重路径（默认自动查找 best.pt）
    DEFAULT_CONF — 默认置信度阈值（默认 0.25）
"""

import base64
import io
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import PlantDiseaseDetector
from src.utils import format_detection_result, load_image

# ---------------------------------------------------------------------------
# 全局模型实例（通过 lifespan 事件初始化）
# ---------------------------------------------------------------------------
_detector: PlantDiseaseDetector | None = None


def _find_default_model() -> str:
    """自动查找默认模型路径。"""
    model_env = os.environ.get("MODEL_PATH", "")
    if model_env:
        return model_env

    # 搜索 best.pt
    weights_dir = ROOT / "models" / "weights"
    candidates = list(weights_dir.rglob("best.pt"))
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return str(candidates[0])

    # 兜底：使用 ultralytics 自动下载的 yolov8s.pt
    from ultralytics import YOLO
    return "yolov8s.pt"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时加载模型，关闭时释放资源。"""
    global _detector
    model_path = _find_default_model()
    default_conf = float(os.environ.get("DEFAULT_CONF", "0.25"))

    print(f"🚀 加载模型：{model_path}")
    _detector = PlantDiseaseDetector(
        model_path=model_path,
        conf_threshold=default_conf,
        iou_threshold=0.45,
        device="auto",
    )
    print(f"✅ 模型已加载，{len(_detector.class_names)} 个类别")
    yield
    # 关闭清理（无需显式操作）
    _detector = None
    print("👋 模型已释放")


# ——— FastAPI 应用 ———
app = FastAPI(
    title="植物病虫害识别系统 API",
    description="基于 YOLOv8s 的植物病虫害目标检测服务",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境建议限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================================================================
# 端点
# ======================================================================

@app.get("/")
async def health_check():
    """健康检查 / 模型信息。"""
    if _detector is None:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "message": "模型未加载"},
        )

    return {
        "status": "ok",
        "service": "植物病虫害识别系统",
        "model_info": _detector.get_model_info(),
    }


@app.get("/classes")
async def get_classes():
    """获取所有支持的病虫害类别列表。"""
    if _detector is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    return {
        "class_count": len(_detector.class_names),
        "classes": _detector.class_names,
    }


@app.post("/detect")
async def detect_image(
    file: UploadFile = File(..., description="图片文件（jpg/png）"),
    conf_threshold: float = Query(
        None, ge=0.0, le=1.0, description="置信度阈值（不传则使用默认值）"
    ),
):
    """上传图片进行病虫害检测。

    返回检测结果 JSON，包含检测框、类别、置信度，以及标注后的 Base64 图片。
    """
    if _detector is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    # 校验文件类型
    allowed_types = {"image/jpeg", "image/png", "image/bmp", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型：{file.content_type}，请上传 jpg/png/bmp/webp",
        )

    # 读取图片
    try:
        contents = await file.read()
        image = load_image(contents)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"图片读取失败：{e}")

    # 临时调整阈值
    original_conf = _detector.conf_threshold
    if conf_threshold is not None:
        _detector.conf_threshold = conf_threshold

    try:
        t0 = time.perf_counter()
        annotated, detections = _detector.detect_and_annotate(image)
        inference_ms = round((time.perf_counter() - t0) * 1000, 2)
    finally:
        _detector.conf_threshold = original_conf

    # 标注图片编码为 Base64
    _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    result_image_b64 = base64.b64encode(buffer).decode("utf-8")

    result = format_detection_result(detections)
    result["inference_time_ms"] = inference_ms
    result["result_image_base64"] = f"data:image/jpeg;base64,{result_image_b64}"

    return result


@app.post("/detect/json")
async def detect_json(request: dict):
    """通过 JSON 发送 Base64 编码的图片进行检测。

    请求格式：
        {
            "image_base64": "iVBORw0KGgo...",    # Base64 编码的图片（可选 data: 前缀）
            "conf_threshold": 0.3                  # 可选
        }
    """
    if _detector is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    b64_string = request.get("image_base64", "")
    if not b64_string:
        raise HTTPException(status_code=400, detail="缺少 image_base64 字段")

    # 去掉 data:image/xxx;base64, 前缀
    if "," in b64_string and b64_string.startswith("data:"):
        b64_string = b64_string.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(b64_string)
        image = load_image(img_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Base64 解码失败：{e}")

    # 临时调整阈值
    original_conf = _detector.conf_threshold
    conf_threshold = request.get("conf_threshold")
    if conf_threshold is not None:
        _detector.conf_threshold = float(conf_threshold)

    try:
        t0 = time.perf_counter()
        annotated, detections = _detector.detect_and_annotate(image)
        inference_ms = round((time.perf_counter() - t0) * 1000, 2)
    finally:
        _detector.conf_threshold = original_conf

    # 标注图片编码
    _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    result_image_b64 = base64.b64encode(buffer).decode("utf-8")

    result = format_detection_result(detections)
    result["inference_time_ms"] = inference_ms
    result["result_image_base64"] = f"data:image/jpeg;base64,{result_image_b64}"

    return result


# ======================================================================
# 错误处理
# ======================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """全局异常处理，捕获未预期的内部错误。"""
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "内部服务器错误",
            "detail": str(exc),
        },
    )


# ——— 直接运行入口 ———
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
