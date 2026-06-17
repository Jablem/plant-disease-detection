"""
植物病虫害检测器单元测试

测试 PlantDiseaseDetector 的核心功能：加载、检测、标注、信息获取、边界情况。
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import PlantDiseaseDetector


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def dummy_image() -> np.ndarray:
    """生成一张 640×480 的绿色渐变色测试图片。"""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = [100, 180, 70]  # 模拟叶片绿色背景
    # 添加一个深色区域模拟病斑
    img[150:300, 200:400] = [40, 70, 30]
    return img


@pytest.fixture
def detector():
    """加载 YOLOv8s 预训练模型用于测试。

    注意：这是 COCO 预训练模型，不是 PlantDoc 微调后的模型。
    仅用于测试框架逻辑，不测试病虫害检测精度。
    """
    try:
        det = PlantDiseaseDetector(
            "yolov8s.pt",  # Ultralytics 自动下载 COCO 预训练
            conf_threshold=0.25,
            iou_threshold=0.45,
            device="auto",
        )
        return det
    except Exception as e:
        pytest.skip(f"模型加载失败，跳过测试：{e}")


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------


class TestModelLoading:
    """测试模型加载相关功能。"""

    def test_load_yolov8s(self, detector):
        """测试模型加载成功。"""
        assert detector is not None
        assert hasattr(detector, "_model")

    def test_nonexistent_model(self):
        """测试加载不存在的模型应抛异常。"""
        with pytest.raises(FileNotFoundError):
            PlantDiseaseDetector("nonexistent_model.pt")

    def test_unsupported_format(self):
        """测试不支持的格式应抛异常。"""
        # 创建一个假的 .bin 文件
        fake = Path(ROOT / "models" / "weights" / "fake.bin")
        fake.parent.mkdir(parents=True, exist_ok=True)
        fake.write_text("not a model")

        try:
            with pytest.raises(ValueError, match="不支持的模型格式"):
                PlantDiseaseDetector(str(fake))
        finally:
            fake.unlink()


class TestDetect:
    """测试检测功能。"""

    def test_detect_returns_list(self, detector, dummy_image):
        """测试 detect() 返回列表。"""
        results = detector.detect(dummy_image)
        assert isinstance(results, list)

    def test_detection_structure(self, detector, dummy_image):
        """测试每个检测结果包含必要字段。"""
        results = detector.detect(dummy_image)
        for d in results:
            assert "class_name" in d
            assert "class_id" in d
            assert "confidence" in d
            assert "bbox" in d
            assert len(d["bbox"]) == 4
            assert 0 <= d["confidence"] <= 1

    def test_detect_and_annotate(self, detector, dummy_image):
        """测试标注后图片尺寸不变。"""
        annotated, detections = detector.detect_and_annotate(dummy_image)
        assert annotated.shape == dummy_image.shape

    def test_empty_image(self, detector):
        """测试极小图片（之前可能造成崩溃）。"""
        tiny = np.zeros((10, 10, 3), dtype=np.uint8)
        results = detector.detect(tiny)
        # 不应崩溃，返回空列表
        assert isinstance(results, list)

    def test_single_channel(self, detector):
        """测试灰度图输入。"""
        gray = np.zeros((480, 640), dtype=np.uint8)
        gray[100:200, 300:400] = 128
        # 三通道化
        gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        results = detector.detect(gray3)
        assert isinstance(results, list)

    def test_confidence_threshold(self, detector, dummy_image):
        """测试不同置信度阈值。"""
        original = detector.conf_threshold

        detector.conf_threshold = 0.99
        results_high = detector.detect(dummy_image)

        detector.conf_threshold = 0.01
        results_low = detector.detect(dummy_image)

        detector.conf_threshold = original  # 恢复

        # 高阈值结果不应多于低阈值
        assert len(results_high) <= len(results_low)


class TestModelInfo:
    """测试模型信息获取。"""

    def test_get_model_info_structure(self, detector):
        """测试 get_model_info 返回必要字段。"""
        info = detector.get_model_info()
        assert "model_path" in info
        assert "format" in info
        assert "device" in info

    def test_class_names_property(self, detector):
        """测试 class_names 属性。"""
        names = detector.class_names
        assert isinstance(names, list)
        assert len(names) > 0


class TestBatchDetect:
    """测试批量检测。"""

    def test_detect_batch(self, detector, dummy_image):
        """测试批量检测返回正确结构。"""
        batch = [dummy_image, dummy_image]
        results = detector.detect_batch(batch)

        assert isinstance(results, list)
        assert len(results) == 2
        for r in results:
            assert isinstance(r, list)


# ---------------------------------------------------------------------------
# 独立测试（不依赖预训练模型）
# ---------------------------------------------------------------------------
# 直接运行入口
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
