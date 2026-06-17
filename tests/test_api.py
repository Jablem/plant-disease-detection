"""
植物病虫害检测系统 — API 集成测试

使用 FastAPI TestClient 测试各个端点。
需要先有可用的模型权重文件，否则使用 yolov8s.pt（COCO 预训练）。
"""

import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 设置环境变量，避免测试时使用不存在的自定义模型
import os
os.environ.setdefault("MODEL_PATH", "yolov8s.pt")

from src.api import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def test_image_bytes() -> bytes:
    """生成一张简单的测试图片（JPEG 字节）。"""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[:] = [100, 180, 70]  # 绿色背景

    success, buffer = cv2.imencode(".jpg", img)
    assert success
    return buffer.tobytes()


@pytest.fixture
def test_image_base64(test_image_bytes) -> str:
    """生成 Base64 编码的测试图片。"""
    return base64.b64encode(test_image_bytes).decode("utf-8")


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------


class TestHealthCheck:
    """测试健康检查和根路径。"""

    def test_root_returns_200(self):
        """测试 GET / 返回 200。"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "model_info" in data

    def test_root_has_service_name(self):
        """测试健康检查包含服务名。"""
        response = client.get("/")
        assert "植物病虫害识别系统" in response.json()["service"]


class TestClasses:
    """测试类别列表端点。"""

    def test_get_classes(self):
        """测试 GET /classes 返回类别列表。"""
        response = client.get("/classes")
        assert response.status_code == 200
        data = response.json()
        assert "classes" in data
        assert "class_count" in data
        assert isinstance(data["classes"], list)


class TestDetectUpload:
    """测试上传图片检测端点。"""

    def test_detect_with_image(self, test_image_bytes):
        """测试 POST /detect 上传有效图片。"""
        files = {"file": ("test.jpg", test_image_bytes, "image/jpeg")}
        response = client.post("/detect", files=files)
        assert response.status_code == 200

        data = response.json()
        assert data["success"] is True
        assert "detection_count" in data
        assert "detections" in data
        assert "inference_time_ms" in data
        assert "result_image_base64" in data

    def test_detect_with_confidence(self, test_image_bytes):
        """测试 POST /detect 带置信度参数。"""
        files = {"file": ("test.jpg", test_image_bytes, "image/jpeg")}
        params = {"conf_threshold": 0.5}
        response = client.post("/detect", files=files, params=params)
        assert response.status_code == 200

    def test_detect_without_file(self):
        """测试不传文件返回 422。"""
        response = client.post("/detect")
        assert response.status_code == 422

    def test_detect_invalid_file_type(self):
        """测试上传不支持的文件类型。"""
        files = {"file": ("test.txt", b"not an image", "text/plain")}
        response = client.post("/detect", files=files)
        assert response.status_code == 400


class TestDetectJSON:
    """测试 Base64 JSON 检测端点。"""

    def test_detect_json_valid(self, test_image_base64):
        """测试 POST /detect/json 发送有效 Base64 图片。"""
        payload = {"image_base64": test_image_base64}
        response = client.post("/detect/json", json=payload)
        assert response.status_code == 200

        data = response.json()
        assert data["success"] is True

    def test_detect_json_with_prefix(self, test_image_base64):
        """测试带 data: 前缀的 Base64。"""
        payload = {
            "image_base64": f"data:image/jpeg;base64,{test_image_base64}"
        }
        response = client.post("/detect/json", json=payload)
        assert response.status_code == 200

    def test_detect_json_no_image(self):
        """测试缺少 image_base64 字段。"""
        response = client.post("/detect/json", json={})
        assert response.status_code == 400

    def test_detect_json_invalid_base64(self):
        """测试无效的 Base64 字符串。"""
        response = client.post(
            "/detect/json",
            json={"image_base64": "!!!not-valid-base64!!!"},
        )
        # 解码失败应返回 400（或 500，取决于异常层级）
        assert response.status_code in (400, 500)

    def test_detect_json_with_confidence(self, test_image_base64):
        """测试带置信度参数的 JSON 检测。"""
        payload = {
            "image_base64": test_image_base64,
            "conf_threshold": 0.3,
        }
        response = client.post("/detect/json", json=payload)
        assert response.status_code == 200


# 直接运行入口
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
