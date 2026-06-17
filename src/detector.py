"""
植物病虫害检测系统 — 核心检测器模块

封装 YOLOv8 推理逻辑，支持 PyTorch (.pt) 和 ONNX (.onnx) 两种后端。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Ultralytics YOLO 仅在 PyTorch 模式下使用
try:
    from ultralytics import YOLO
    _HAS_ULTRALYTICS = True
except ImportError:
    _HAS_ULTRALYTICS = False

# ONNX Runtime 为可选依赖
try:
    import onnxruntime as ort
    _HAS_ONNXRUNTIME = True
except ImportError:
    _HAS_ONNXRUNTIME = False


class PlantDiseaseDetector:
    """植物病虫害目标检测器。

    支持两种推理后端：
    - PyTorch (.pt)：通过 Ultralytics YOLO 直接加载，功能完整
    - ONNX  (.onnx)：通过 ONNX Runtime 推理，速度更快但功能受限

    使用示例
    --------
    >>> detector = PlantDiseaseDetector("models/weights/best.pt")
    >>> results = detector.detect(image_array)
    """

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str = "auto",
    ):
        """初始化检测器。

        参数
        ----
        model_path : 模型权重路径（.pt 或 .onnx）
        conf_threshold : 置信度阈值，低于此值的检测将被过滤
        iou_threshold : NMS IoU 阈值
        device : 推理设备，'auto' 表示自动选择最佳设备
        """
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device

        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在：{self.model_path}")

        self._model_type = self.model_path.suffix.lower()  # .pt 或 .onnx
        self._model = None
        self._class_names: list[str] = []
        self._model_info: dict = {}

        self._load_model()

    # ------------------------------------------------------------------
    # 内部方法：模型加载
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """根据模型后缀加载对应的推理后端。"""
        if self._model_type == ".pt":
            self._load_pt_model()
        elif self._model_type == ".onnx":
            self._load_onnx_model()
        else:
            raise ValueError(f"不支持的模型格式：{self._model_type}，请使用 .pt 或 .onnx")

    def _load_pt_model(self) -> None:
        """加载 PyTorch 模型（Ultralytics YOLO）。"""
        if not _HAS_ULTRALYTICS:
            raise ImportError("需要安装 ultralytics：pip install ultralytics")

        import torch

        # 确定设备
        if self.device == "auto":
            device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            device_str = self.device

        self._model = YOLO(str(self.model_path))
        self._model.to(device_str)

        # 获取类别名称
        if hasattr(self._model, "names"):
            self._class_names = list(self._model.names.values())
        elif hasattr(self._model, "model") and hasattr(self._model.model, "names"):
            self._class_names = list(self._model.model.names.values())

        # 收集模型信息
        self._model_info = self._collect_pt_info(device_str)

    def _load_onnx_model(self) -> None:
        """加载 ONNX 模型（ONNX Runtime）。"""
        if not _HAS_ONNXRUNTIME:
            raise ImportError("需要安装 onnxruntime：pip install onnxruntime")

        # ONNX 模型的 providers 配置
        providers = ort.get_available_providers()
        self._model = ort.InferenceSession(
            str(self.model_path),
            providers=providers,
        )

        # 从模型输入输出获取元信息
        input_info = self._model.get_inputs()[0]
        self._input_shape = input_info.shape  # [1, 3, H, W]
        self._input_name = input_info.name

        self._model_info = {
            "format": "ONNX",
            "input_shape": str(self._input_shape),
            "providers": providers,
            "file_size_mb": round(self.model_path.stat().st_size / (1024 * 1024), 2),
        }

        # ONNX 模型不直接存储类别名称，需从外部配置加载
        self._class_names = []
        self._try_load_class_names()

    def _try_load_class_names(self) -> None:
        """尝试从 data.yaml 或同目录 classes.txt 加载类别名称。"""
        # 方案 A：同目录下的 classes.txt（每行一个类别名）
        classes_file = self.model_path.parent / "classes.txt"
        if classes_file.exists():
            self._class_names = classes_file.read_text(encoding="utf-8").strip().splitlines()
            return

        # 方案 B：同目录下的 data.yaml
        data_yaml = self.model_path.parent / "data.yaml"
        if data_yaml.exists():
            import yaml
            with open(data_yaml, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            self._class_names = cfg.get("names", [])
            return

        # 无配置时生成默认名
        if not self._class_names:
            self._class_names = [f"class_{i}" for i in range(30)]

    def _collect_pt_info(self, device_str: str) -> dict:
        """收集 PyTorch 模型的元信息。"""
        info: dict = {
            "format": "PyTorch",
            "device": device_str,
            "file_size_mb": round(self.model_path.stat().st_size / (1024 * 1024), 2),
        }

        # 获取参数量（安全加载，仅允许张量）
        try:
            import torch
            checkpoint = torch.load(
                str(self.model_path), map_location="cpu", weights_only=True
            )
            if "model" in checkpoint:
                state = checkpoint["model"]
                if hasattr(state, "state_dict"):
                    state = state.state_dict()
                params = sum(v.numel() for v in state.values())
                info["parameters_m"] = round(params / 1e6, 2)
        except Exception:
            # weights_only=True 可能因复杂对象而失败，非关键信息可忽略
            pass

        return info

    # ------------------------------------------------------------------
    # 公共方法：检测
    # ------------------------------------------------------------------

    def detect(self, image: np.ndarray) -> list[dict]:
        """对单张图片执行病虫害检测。

        参数
        ----
        image : BGR 格式的 numpy 图片数组，shape=(H, W, 3)

        返回
        ----
        list[dict] : 检测结果列表，每项包含：
            - class_name  : 类别名称
            - class_id    : 类别索引
            - confidence  : 置信度
            - bbox        : [x1, y1, x2, y2] 像素坐标
        """
        if self._model_type == ".pt":
            return self._detect_pt(image)
        return self._detect_onnx(image)

    def _detect_pt(self, image: np.ndarray) -> list[dict]:
        """PyTorch 推理。"""
        results = self._model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )
        return self._parse_results(results)

    def _detect_onnx(self, image: np.ndarray) -> list[dict]:
        """ONNX Runtime 推理（含前后处理）。"""
        import torch

        # ——— 前处理：与 YOLOv8 训练时一致 ———
        imgsz = self._input_shape[2]  # 模型期望尺寸，通常 640
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 等比缩放 + 填充
        h0, w0 = img_rgb.shape[:2]
        scale = min(imgsz / h0, imgsz / w0)
        new_h, new_w = int(h0 * scale), int(w0 * scale)
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 填充到 imgsz×imgsz
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        dy, dx = (imgsz - new_h) // 2, (imgsz - new_w) // 2
        canvas[dy : dy + new_h, dx : dx + new_w] = resized

        # HWC -> CHW, normalize to [0, 1]
        tensor = canvas.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))  # CHW
        tensor = np.expand_dims(tensor, axis=0)   # BCHW

        # ——— 推理 ———
        outputs = self._model.run(None, {self._input_name: tensor})[0]  # (1, 84, 8400)

        # ——— 后处理：NMS ———
        dets = self._postprocess_onnx(outputs[0], imgsz, scale, dx, dy, w0, h0)
        return dets

    def _postprocess_onnx(
        self,
        pred: np.ndarray,
        imgsz: int,
        scale: float,
        dx: int,
        dy: int,
        orig_w: int,
        orig_h: int,
    ) -> list[dict]:
        """ONNX 输出的后处理。

        pred: shape (84, 8400)
        - 前 4 行：cx, cy, w, h（归一化到 imgsz）
        - 后 80 行：各类别置信度
        """
        num_classes = len(self._class_names) or 30
        pred = np.transpose(pred, (1, 0))  # (8400, 84)

        # 提取最大值
        boxes = pred[:, :4]
        scores = pred[:, 4 : 4 + num_classes]
        max_scores = scores.max(axis=1)
        class_ids = scores.argmax(axis=1)

        # 置信度过滤
        mask = max_scores > self.conf_threshold
        boxes, max_scores, class_ids = boxes[mask], max_scores[mask], class_ids[mask]

        if len(boxes) == 0:
            return []

        # cxcywh -> xyxy（相对于 imgsz）
        cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = cx - bw / 2
        y1 = cy - bh / 2
        x2 = cx + bw / 2
        y2 = cy + bh / 2

        # 映射回原图坐标
        x1 = np.clip((x1 - dx) / scale, 0, orig_w)
        y1 = np.clip((y1 - dy) / scale, 0, orig_h)
        x2 = np.clip((x2 - dx) / scale, 0, orig_w)
        y2 = np.clip((y2 - dy) / scale, 0, orig_h)

        # NMS
        indices = self._nms(x1, y1, x2, y2, max_scores)

        detections = []
        for i in reversed(indices):  # 降序
            if len(i) == 0:
                continue
            for idx in i:
                cls_id = int(class_ids[idx])
                detections.append({
                    "class_name": (
                        self._class_names[cls_id]
                        if cls_id < len(self._class_names)
                        else f"class_{cls_id}"
                    ),
                    "class_id": cls_id,
                    "confidence": float(max_scores[idx]),
                    "bbox": [
                        float(x1[idx]),
                        float(y1[idx]),
                        float(x2[idx]),
                        float(y2[idx]),
                    ],
                })

        return detections

    @staticmethod
    def _nms(x1, y1, x2, y2, scores, iou_threshold=0.45):
        """简单的 NMS 实现。"""
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append([i])

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou_vals = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)

            inds = np.where(iou_vals <= iou_threshold)[0]
            order = order[inds + 1]

        return keep

    def _parse_results(self, results) -> list[dict]:
        """解析 Ultralytics Results 对象为统一检测格式。"""
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                detections.append({
                    "class_name": (
                        self._class_names[cls_id]
                        if cls_id < len(self._class_names)
                        else f"class_{cls_id}"
                    ),
                    "class_id": cls_id,
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist(),
                })
        return detections

    # ------------------------------------------------------------------
    # 批量检测
    # ------------------------------------------------------------------

    def detect_batch(self, images: list[np.ndarray]) -> list[list[dict]]:
        """对多张图片执行批量检测。

        参数
        ----
        images : 图片列表（BGR numpy 数组）

        返回
        ----
        list[list[dict]] : 每张图片的检测结果列表
        """
        return [self.detect(img) for img in images]

    # ------------------------------------------------------------------
    # 检测并标注
    # ------------------------------------------------------------------

    def detect_and_annotate(self, image: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """检测并返回标注后的图片。

        参数
        ----
        image : 输入图片（BGR）

        返回
        ----
        tuple : (标注图片, 检测结果列表)
        """
        from .utils import draw_detections

        t0 = time.perf_counter()
        detections = self.detect(image)
        t1 = time.perf_counter()

        inference_ms = round((t1 - t0) * 1000, 2)
        print(f"🔍 推理耗时：{inference_ms} ms，检出 {len(detections)} 个目标")

        annotated = draw_detections(image, detections, self._class_names)
        return annotated, detections

    # ------------------------------------------------------------------
    # 模型信息
    # ------------------------------------------------------------------

    def get_model_info(self) -> dict:
        """返回当前加载模型的信息摘要。

        返回
        ----
        dict : 包含模型路径、格式、设备、类别数、文件大小等
        """
        return {
            "model_path": str(self.model_path),
            **self._model_info,
            "num_classes": len(self._class_names) if self._class_names else None,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
        }

    @property
    def class_names(self) -> list[str]:
        """获取类别名称列表（只读属性）。"""
        return self._class_names
