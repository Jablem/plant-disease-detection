"""
模型评估脚本

对训练好的 YOLOv8 模型进行全面评估：
- mAP@0.5 / mAP@0.5:0.95 / Precision / Recall
- 各类别 AP
- 混淆矩阵、PR 曲线、F1 曲线
- 推理速度测试

用法：
    python scripts/evaluate.py                                      # 默认评估 best.pt
    python scripts/evaluate.py --weights models/weights/.../best.pt # 指定权重
    python scripts/evaluate.py --save-predictions                    # 保存预测结果图片
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import save_report

OUTPUT_DIR = ROOT / "outputs" / "reports"
PRED_DIR = ROOT / "outputs" / "predictions"


def find_best_model() -> Path | None:
    """查找默认的 best.pt。"""
    weights_dir = ROOT / "models" / "weights" / "plantdoc_yolov8s" / "weights"
    best_pt = weights_dir / "best.pt"
    if best_pt.exists():
        return best_pt

    # 搜索 models/weights 下的所有 best.pt
    candidates = list((ROOT / "models" / "weights").rglob("best.pt"))
    if candidates:
        # 返回最新的
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    return None


def plot_class_ap(per_class: dict, class_names: list[str], output_path: Path) -> None:
    """绘制各类别 AP 的柱状图。"""
    if not per_class:
        return

    # 按 AP 降序排列
    sorted_items = sorted(per_class.items(), key=lambda x: x[1], reverse=True)
    classes, aps = zip(*sorted_items)
    labels = [class_names[int(c)] if int(c) < len(class_names) else f"class_{c}" for c in classes]

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(aps)))
    bars = ax.barh(range(len(aps)), aps, color=colors, edgecolor="gray", linewidth=0.3)

    # 标注数值
    for bar, ap in zip(bars, aps):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{ap:.3f}",
            va="center",
            fontsize=8,
        )

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("AP@0.5", fontsize=12)
    ax.set_title("各类别平均精度 (AP@0.5)", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.invert_yaxis()
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 类别 AP 图已保存到：{output_path}")


def plot_metrics_curves(results, output_dir: Path) -> None:
    """
    从训练结果中提取并保存评估曲线。
    results 是 ultralytics 的 Results 对象或 None。
    如果无法提取，则尝试从训练输出目录读取已有图表。
    """
    # Ultralytics 训练时已自动生成混淆矩阵、PR/F1 曲线等
    # 这些图表保存在训练输出目录下，尝试链接或复制
    weights_dir = ROOT / "models" / "weights" / "plantdoc_yolov8s"
    source_plots = list(weights_dir.rglob("*.png")) + list(weights_dir.rglob("*.jpg"))

    for plot_path in source_plots:
        if plot_path.name in ["confusion_matrix.png", "PR_curve.png", "F1_curve.png", "results.png"]:
            dest = output_dir / plot_path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(str(plot_path), str(dest))
            print(f"📊 {plot_path.name} 已复制到：{dest}")


def speed_test(model, data_yaml: Path, num_runs: int = 100) -> dict:
    """在测试集上测量推理速度。"""
    print(f"\n⚡ 推理速度测试（{num_runs} 次取平均）...")

    times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        model.val(data=str(data_yaml), split="test", verbose=False, plots=False)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    avg_ms = np.mean(times)
    std_ms = np.std(times)

    return {
        "avg_ms": round(avg_ms, 2),
        "std_ms": round(std_ms, 2),
        "fps": round(1000 / avg_ms, 1) if avg_ms > 0 else 0,
        "num_runs": num_runs,
    }


def main():
    parser = argparse.ArgumentParser(description="评估植物病虫害检测模型")
    parser.add_argument(
        "--weights",
        default=None,
        help="模型权重路径（默认自动查找 best.pt）",
    )
    parser.add_argument(
        "--data",
        default=str(ROOT / "configs" / "data.yaml"),
        help="数据集配置文件",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="将测试集预测结果保存为图片",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="置信度阈值",
    )
    parser.add_argument(
        "--speed-test",
        action="store_true",
        help="执行推理速度基准测试",
    )
    args = parser.parse_args()

    # 确定模型路径
    weights_path = args.weights or find_best_model()
    if weights_path is None:
        print("❌ 未找到训练好的模型权重")
        print("   请先运行 scripts/train.py 训练模型")
        print("   或通过 --weights 参数指定权重路径")
        sys.exit(1)

    weights_path = Path(weights_path)
    if not weights_path.exists():
        print(f"❌ 模型文件不存在：{weights_path}")
        sys.exit(1)

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        print(f"❌ 数据配置文件不存在：{data_yaml}")
        sys.exit(1)

    print("=" * 60)
    print("📊 植物病虫害检测模型评估")
    print("=" * 60)
    print(f"   模型：{weights_path}")
    print(f"   数据：{data_yaml}")

    # ——— 加载模型 ———
    from ultralytics import YOLO

    model = YOLO(str(weights_path))

    # ——— 验证集评估 ———
    print("\n" + "-" * 40)
    print("📈 验证集评估")
    print("-" * 40)

    results = model.val(data=str(data_yaml), split="test", plots=True)

    # 提取关键指标
    metrics = {
        "model": str(weights_path),
        "dataset": str(data_yaml),
    }

    if hasattr(results, "results_dict"):
        rd = results.results_dict
        for key, label in [
            ("metrics/mAP50(B)", "mAP50"),
            ("metrics/mAP50-95(B)", "mAP50-95"),
            ("metrics/precision(B)", "precision"),
            ("metrics/recall(B)", "recall"),
        ]:
            if key in rd:
                metrics[label] = round(float(rd[key]), 4)
                print(f"   {label:15s}: {metrics[label]:.4f}")

    # 各类别 AP
    per_class_ap: dict[str, float] = {}
    if hasattr(results, "ap_class_index"):
        for cls_id, ap50 in zip(results.ap_class_index, results.box.ap50):
            per_class_ap[int(cls_id)] = round(float(ap50), 4)

    # 找出最差的 5 个类别
    if per_class_ap:
        import yaml
        with open(data_yaml, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        class_names = cfg.get("names", [])

        # 绘制各类别 AP
        plot_class_ap(per_class_ap, class_names, OUTPUT_DIR / "class_ap.png")

        print("\n" + "-" * 40)
        print("⚠️  AP@0.5 最低的 5 个类别（重点关注）")
        print("-" * 40)
        worst5 = sorted(per_class_ap.items(), key=lambda x: x[1])[:5]
        for cls_id, ap in worst5:
            name = class_names[int(cls_id)] if int(cls_id) < len(class_names) else f"class_{cls_id}"
            print(f"   {name:40s} AP={ap:.4f}")

    # ——— 速度测试 ———
    if args.speed_test:
        speed = speed_test(model, data_yaml)
        metrics["speed"] = speed
        print(f"\n   推理速度：{speed['avg_ms']:.2f} ± {speed['std_ms']:.2f} ms")
        print(f"   FPS：{speed['fps']}")

    # ——— 保存评估图表 ———
    plot_metrics_curves(results, OUTPUT_DIR)

    # ——— 保存预测结果 ———
    if args.save_predictions:
        print(f"\n📸 保存测试集预测结果到 {PRED_DIR}...")
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        model.predict(
            source=str(Path(cfg["path"]) / cfg.get("test", "test/images")),
            conf=args.conf,
            save=True,
            save_txt=True,
            project=str(PRED_DIR),
            name="test_predictions",
            exist_ok=True,
        )
        print(f"   预测结果已保存到 {PRED_DIR / 'test_predictions'}")

    # ——— 保存指标 JSON ———
    metrics["per_class_ap"] = per_class_ap
    metrics_path = OUTPUT_DIR / "metrics.json"
    save_report(metrics, metrics_path)

    print("\n" + "=" * 60)
    print("✅ 评估完成！")
    print(f"   评估报告：{OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
