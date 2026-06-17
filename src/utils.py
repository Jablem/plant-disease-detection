"""
植物病虫害检测系统 — 工具函数模块

提供图片加载、检测结果绘制、格式转换、IoU 计算等通用工具。
"""

import json
from pathlib import Path
from typing import Union, Optional

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# 预定义 30 种颜色的调色板（用于不同类别检测框的绘制）
# ---------------------------------------------------------------------------
_PALETTE = np.array([
    [255, 128, 0], [255, 153, 51], [255, 178, 102], [230, 230, 0],
    [255, 153, 255], [153, 204, 255], [255, 102, 255], [255, 51, 255],
    [102, 178, 255], [51, 153, 255], [255, 153, 153], [255, 102, 102],
    [255, 51, 51], [153, 255, 153], [102, 255, 102], [51, 255, 51],
    [255, 230, 153], [255, 204, 102], [255, 179, 51], [153, 153, 255],
    [102, 102, 255], [51, 51, 255], [255, 153, 204], [255, 51, 153],
    [204, 153, 255], [179, 102, 255], [153, 51, 255], [153, 255, 204],
    [102, 255, 179], [51, 255, 153],
], dtype=np.uint8)


def load_image(source: Union[str, bytes, np.ndarray, Image.Image]) -> np.ndarray:
    """统一加载图片为 BGR numpy 数组。

    参数
    ----
    source : 支持四种格式
        - 文件路径字符串
        - 原始字节数据（bytes）
        - numpy 数组（RGB 或 BGR）
        - PIL Image 对象

    返回
    ----
    np.ndarray : BGR 格式的图片，shape=(H, W, 3)，dtype=uint8
    """
    if isinstance(source, str):
        # 文件路径 -> BGR
        img = cv2.imread(source)
        if img is None:
            raise FileNotFoundError(f"无法读取图片文件：{source}")
        return img

    if isinstance(source, bytes):
        # 字节数据 -> BGR
        np_arr = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("无法从字节数据解码图片")
        return img

    if isinstance(source, Image.Image):
        # PIL Image -> BGR
        img = np.array(source.convert("RGB"))
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    if isinstance(source, np.ndarray):
        # numpy 数组 — 假定已经是 BGR，若为 RGB 则转换
        if source.ndim == 3 and source.shape[2] == 3:
            return source
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        raise ValueError(f"不支持的 numpy 数组形状：{source.shape}")

    raise TypeError(f"不支持的输入类型：{type(source)}")


def draw_detections(
    image: np.ndarray,
    detections: list[dict],
    class_names: Optional[list[str]] = None,
) -> np.ndarray:
    """在图片上绘制检测框、类别名称和置信度。

    参数
    ----
    image : 输入图片（BGR numpy 数组）
    detections : 检测结果列表，每项格式为：
        {
            "class_name": str,
            "class_id": int,
            "confidence": float,
            "bbox": [x1, y1, x2, y2],   # 像素坐标
        }
    class_names : 类别名称列表（可选），用于通过 class_id 查找名称

    返回
    ----
    np.ndarray : 标注后的图片（BGR）
    """
    result = image.copy()
    h, w = result.shape[:2]

    for det in detections:
        # 解析检测信息
        class_id = det.get("class_id", 0)
        class_name = det.get("class_name", "")
        confidence = det.get("confidence", 0.0)
        bbox = det["bbox"]

        # 选择颜色
        color = _PALETTE[class_id % len(_PALETTE)].tolist()

        # 绘制边界框
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness=2)

        # 绘制标签
        label = f"{class_name}: {confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        label_y = max(y1 - 4, th + 4)

        # 标签背景
        cv2.rectangle(
            result,
            (x1, label_y - th - 4),
            (x1 + tw + 4, label_y + 2),
            color,
            thickness=-1,
        )
        # 标签文字（白色）
        cv2.putText(
            result,
            label,
            (x1 + 2, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return result


def format_detection_result(detections: list[dict]) -> dict:
    """将检测结果格式化为 API 返回的标准 JSON 结构。

    参数
    ----
    detections : 原始检测列表

    返回
    ----
    dict : 标准化的检测结果摘要
    """
    import time
    summary = {
        "success": True,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "detection_count": len(detections),
        "detections": [
            {
                "class_name": d["class_name"],
                "class_id": d["class_id"],
                "confidence": round(float(d["confidence"]), 4),
                "bbox": {
                    "x1": int(d["bbox"][0]),
                    "y1": int(d["bbox"][1]),
                    "x2": int(d["bbox"][2]),
                    "y2": int(d["bbox"][3]),
                },
            }
            for d in detections
        ],
    }
    return summary


def calculate_iou(box1: list[float], box2: list[float]) -> float:
    """计算两个边界框的 IoU（交并比）。

    参数
    ----
    box1, box2 : 格式 [x1, y1, x2, y2]

    返回
    ----
    float : IoU 值 [0, 1]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def save_report(report_data: dict, output_path: Union[str, Path]) -> None:
    """将评估报告保存为 JSON 文件。

    参数
    ----
    report_data : 报告数据字典
    output_path : 保存路径
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 将非基本类型转为可序列化形式
    def _convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (Path,)):
            return str(obj)
        return obj

    serializable = json.loads(
        json.dumps(report_data, default=_convert, ensure_ascii=False)
    )
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)

    print(f"✅ 报告已保存到：{output_path}")
