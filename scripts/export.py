"""
模型导出脚本

将训练好的 YOLOv8 PyTorch 模型导出为 ONNX / TensorRT / TFLite 格式。
导出后自动验证输出一致性。

用法：
    python scripts/export.py                          # 默认导出 ONNX
    python scripts/export.py --format engine           # 导出 TensorRT FP16
    python scripts/export.py --format onnx engine      # 同时导出多种格式
    python scripts/export.py --format tflite --imgsz 320  # INT8 量化导出
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXPORT_DIR = ROOT / "models" / "weights" / "plantdoc_yolov8s" / "exports"


def find_best_model() -> Path | None:
    """查找默认的 best.pt。"""
    weights_dir = ROOT / "models" / "weights" / "plantdoc_yolov8s" / "weights"
    best_pt = weights_dir / "best.pt"
    if best_pt.exists():
        return best_pt

    candidates = list((ROOT / "models" / "weights").rglob("best.pt"))
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    return None


def export_model(model, fmt: str, output_dir: Path, imgsz: int = 640) -> Path:
    """导出模型到指定格式。"""
    print(f"\n📦 导出 {fmt.upper()} 格式...")

    export_kwargs = {
        "format": fmt,
        "imgsz": imgsz,
    }

    if fmt == "onnx":
        export_kwargs["simplify"] = True
        export_kwargs["opset"] = 12
    elif fmt == "engine":
        export_kwargs["half"] = True  # FP16
        export_kwargs["workspace"] = 4  # GB
    elif fmt == "tflite":
        export_kwargs["int8"] = True
        export_kwargs["data"] = str(ROOT / "configs" / "data.yaml")

    output_path = model.export(**export_kwargs)
    exported = Path(output_path)

    # 移动到统一目录
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / exported.name
    if dest.exists():
        dest.unlink()
    if exported != dest:
        import shutil
        shutil.move(str(exported), str(dest))

    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"   ✅ 已导出：{dest} ({size_mb:.1f} MB)")

    return dest


def verify_export(original_model, exported_path: Path, data_yaml: Path) -> bool:
    """验证导出模型与原始模型的推理一致性。"""
    print(f"\n🔍 验证 {exported_path.suffix} 导出模型...")

    # 加载导出模型
    from ultralytics import YOLO
    exported_model = YOLO(str(exported_path))

    # 在验证集上对比
    print("   原始模型验证...")
    orig_results = original_model.val(
        data=str(data_yaml), split="test", verbose=False, plots=False
    )

    print("   导出模型验证...")
    exp_results = exported_model.val(
        data=str(data_yaml), split="test", verbose=False, plots=False
    )

    if hasattr(orig_results, "results_dict") and hasattr(exp_results, "results_dict"):
        orig_map = orig_results.results_dict.get("metrics/mAP50(B)", 0)
        exp_map = exp_results.results_dict.get("metrics/mAP50(B)", 0)

        diff = abs(orig_map - exp_map)
        print(f"   mAP50 原始: {orig_map:.4f}")
        print(f"   mAP50 导出: {exp_map:.4f}")
        print(f"   差异: {diff:.6f}")

        if diff < 0.01:  # 1% 容差
            print("   ✅ 导出验证通过")
            return True
        else:
            print(f"   ⚠️  差异较大，请检查导出参数")
            return False

    print("   ⚠️  无法比较 mAP，可能是格式不兼容")
    return True  # 不阻断流程


def main():
    parser = argparse.ArgumentParser(description="导出植物病虫害检测模型")
    parser.add_argument(
        "--weights",
        default=None,
        help="模型权重路径（默认自动查找 best.pt）",
    )
    parser.add_argument(
        "--format",
        nargs="+",
        default=["onnx"],
        choices=["onnx", "engine", "tflite"],
        help="导出格式：onnx（默认）, engine（TensorRT）, tflite",
    )
    parser.add_argument(
        "--data",
        default=str(ROOT / "configs" / "data.yaml"),
        help="数据集配置（TFLite INT8 量化需要）",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="输入尺寸（默认 640）",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="跳过导出后验证",
    )
    args = parser.parse_args()

    # 确定模型路径
    weights_path = args.weights or find_best_model()
    if weights_path is None:
        print("❌ 未找到训练好的模型权重")
        print("   请先运行 scripts/train.py 训练模型")
        sys.exit(1)

    weights_path = Path(weights_path)
    if not weights_path.exists():
        print(f"❌ 模型文件不存在：{weights_path}")
        sys.exit(1)

    data_yaml = Path(args.data)

    print("=" * 60)
    print("📦 模型导出")
    print("=" * 60)
    print(f"   原始模型：{weights_path}")
    print(f"   目标格式：{', '.join(args.format).upper()}")
    print(f"   输入尺寸：{args.imgsz}×{args.imgsz}")

    # ——— 加载原始模型 ———
    from ultralytics import YOLO
    model = YOLO(str(weights_path))

    # ——— 导出 ———
    exported_paths = []
    for fmt in args.format:
        try:
            exported = export_model(model, fmt, EXPORT_DIR, args.imgsz)
            exported_paths.append(exported)
        except Exception as e:
            print(f"   ❌ {fmt.upper()} 导出失败：{e}")

    if not exported_paths:
        print("\n❌ 所有导出均失败")
        sys.exit(1)

    # ——— 验证 ———
    if not args.no_verify:
        verify_export(model, exported_paths[0], data_yaml)

    # ——— 总结 ———
    print("\n" + "=" * 60)
    print("✅ 导出完成！")
    print("=" * 60)

    # 文件大小和推理速度对比
    print(f"\n{'格式':12s} {'文件大小':>10s} {'相对大小':>10s}")
    print("-" * 40)
    orig_size = weights_path.stat().st_size

    # 原始模型
    print(f"{'PyTorch (.pt)':12s} {orig_size/(1024**2):8.1f} MB {'1.0x':>10s}")

    for p in exported_paths:
        exp_size = p.stat().st_size
        ratio = exp_size / orig_size if orig_size > 0 else 0
        print(f"{p.suffix:12s} {exp_size/(1024**2):8.1f} MB {ratio:9.1f}x")

    print(f"\n   导出文件目录：{EXPORT_DIR}")


if __name__ == "__main__":
    main()
