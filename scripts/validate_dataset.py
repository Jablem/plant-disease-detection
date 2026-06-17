"""
PlantDoc 数据集验证脚本

功能：
1. 检查图片/标注文件配对
2. 验证标注格式正确性
3. 统计类别分布并生成柱状图
4. 输出验证报告

用法：
    python scripts/validate_dataset.py
    python scripts/validate_dataset.py --config configs/data.yaml
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")  # 非交互后端，适配无 GUI 环境
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUTPUT_DIR = ROOT / "outputs" / "reports"


def load_config(config_path: Path) -> dict:
    """加载 YAML 数据集配置。"""
    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 解析相对路径
    data_root = Path(cfg.get("path", "data/plantdoc"))
    if not data_root.is_absolute():
        data_root = ROOT / data_root

    return {
        "root": data_root,
        "train": data_root / cfg["train"],
        "val": data_root / cfg["valid"],
        "test": data_root / cfg.get("test", "valid/images"),
        "nc": cfg["nc"],
        "names": cfg["names"],
    }


def validate_labels(
    lbl_path: Path, nc: int
) -> tuple[list[int], list[str]]:
    """验证单个标注文件，返回（class_ids, issues列表）。"""
    class_ids: list[int] = []
    issues: list[str] = []

    if not lbl_path.exists():
        return class_ids, [f"标注文件缺失"]

    lines = lbl_path.read_text(encoding="utf-8").strip().splitlines()

    if len(lines) == 0:
        return class_ids, ["标注文件为空（图片可能无目标，也可能是漏标）"]

    for line_no, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) != 5:
            issues.append(f"第{line_no}行格式错误：应为5个字段，实为{len(parts)}个")
            continue

        try:
            cls_id = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError as e:
            issues.append(f"第{line_no}行解析失败：{e}")
            continue

        # 检查 class_id 范围
        if cls_id < 0 or cls_id >= nc:
            issues.append(f"第{line_no}行 class_id={cls_id} 超出范围 [0, {nc})")
            continue

        # 检查坐标是否在 [0, 1] 范围内
        if not (0 <= cx <= 1 and 0 <= cy <= 1):
            issues.append(f"第{line_no}行中心点({cx:.3f},{cy:.3f})超出 [0,1]")
        if not (0 <= bw <= 1 and 0 <= bh <= 1):
            issues.append(f"第{line_no}行宽高({bw:.3f},{bh:.3f})超出 [0,1]")
        if bw <= 0 or bh <= 0:
            issues.append(f"第{line_no}行宽高需大于0：({bw:.3f},{bh:.3f})")

        class_ids.append(cls_id)

    return class_ids, issues


def check_image(img_path: Path) -> list[str]:
    """验证图片是否可以正常读取。"""
    issues: list[str] = []
    if not img_path.exists():
        return [f"图片文件缺失"]

    img = cv2.imread(str(img_path))
    if img is None:
        issues.append("图片损坏或无法解码")
    elif img.size == 0:
        issues.append("图片尺寸为0")
    return issues


def plot_class_distribution(
    counter: Counter, class_names: list[str], output_path: Path
) -> None:
    """绘制类别分布柱状图。"""
    # 按 class_id 排序
    sorted_items = sorted(counter.items())

    if not sorted_items:
        print("⚠️  无类别数据，跳过绘图")
        return

    ids, counts = zip(*sorted_items)
    labels = [class_names[i] if i < len(class_names) else f"class_{i}" for i in ids]

    fig, ax = plt.subplots(figsize=(14, 6))
    colors = plt.cm.Set3(np.linspace(0, 1, len(ids)))
    bars = ax.bar(range(len(ids)), counts, color=colors, edgecolor="gray", linewidth=0.5)

    # 在柱顶标注数量
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            str(count),
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90 if count > max(counts) * 0.8 else 0,
        )

    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("标注框数量", fontsize=12)
    ax.set_title("PlantDoc 各类别标注框分布", fontsize=14, fontweight="bold")
    ax.set_xlabel("类别", fontsize=12)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 类别分布图已保存到：{output_path}")


def main():
    parser = argparse.ArgumentParser(description="验证 PlantDoc 数据集")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "data.yaml"),
        help="数据集配置文件路径",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"❌ 配置文件不存在：{config_path}")
        sys.exit(1)

    print("=" * 60)
    print("🔍 PlantDoc 数据集验证")
    print("=" * 60)

    cfg = load_config(config_path)
    print(f"   数据集根目录：{cfg['root']}")
    print(f"   类别数量：{cfg['nc']}\n")

    all_issues: dict[str, list[str]] = {}  # 按 [subset] → [问题列表]
    global_counter = Counter()  # 全局类别统计
    subset_stats: dict[str, dict] = {}

    for subset_name, img_dir in [
        ("train", cfg["train"]),
        ("val", cfg["val"]),
        ("test", cfg["test"]),
    ]:
        if not img_dir.exists():
            print(f"⚠️  {subset_name} 目录不存在：{img_dir}")
            continue

        lbl_dir = img_dir.parent / "labels"
        images = sorted(
            list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.jpeg")) + list(img_dir.glob("*.png"))
        )
        labels = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        subset_issues: list[str] = []
        subset_counter = Counter()
        valid_count = 0

        # 检查配对的图片和标注
        img_stems = {p.stem for p in images}
        lbl_stems = {p.stem for p in labels}

        # 有图片无标注
        for stem in img_stems - lbl_stems:
            subset_issues.append(f"{stem}：有图片无标注文件")
        # 有标注无图片
        for stem in lbl_stems - img_stems:
            subset_issues.append(f"{stem}：有标注文件无图片")

        # 逐文件验证
        for img_path in images:
            img_issues = check_image(img_path)
            if img_issues:
                subset_issues.append(f"{img_path.name}：{'; '.join(img_issues)}")
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            cls_ids, lbl_issues = validate_labels(lbl_path, cfg["nc"])
            subset_issues.extend([f"{img_path.name}：{iss}" for iss in lbl_issues])

            if not lbl_issues or all("标注文件为空" not in i for i in lbl_issues):
                valid_count += 1

            subset_counter.update(cls_ids)
            global_counter.update(cls_ids)

        subset_stats[subset_name] = {
            "images": len(images),
            "labels": len(labels),
            "valid": valid_count,
            "boxes": sum(subset_counter.values()),
        }

        if subset_issues:
            all_issues[subset_name] = subset_issues

    # ——— 输出统计 ———
    print("\n" + "-" * 40)
    print("📋 数据集统计")
    print("-" * 40)
    for name, stats in subset_stats.items():
        print(
            f"   {name:6s}: "
            f"{stats['images']:4d} 张图片, "
            f"{stats['labels']:4d} 个标注, "
            f"{stats['valid']:4d} 有效, "
            f"{stats['boxes']:5d} 个标注框"
        )
    total_images = sum(s["images"] for s in subset_stats.values())
    total_boxes = sum(s["boxes"] for s in subset_stats.values())
    print(f"   {'合计':6s}: {total_images:4d} 张图片, {total_boxes:5d} 个标注框")

    # ——— 类别分布 ———
    print("\n" + "-" * 40)
    print("📊 各类别标注框数量（前 10）")
    print("-" * 40)
    for (cls_id, count) in global_counter.most_common(10):
        name = cfg["names"][cls_id] if cls_id < len(cfg["names"]) else f"class_{cls_id}"
        print(f"   {cls_id:3d} {name:40s} {count:5d}")

    # 检查不平衡
    if global_counter:
        counts = list(global_counter.values())
        most, least = max(counts), min(counts)
        if most > 0:
            ratio = most / least if least > 0 else float("inf")
            print(f"\n⚠️  类别不平衡：最多 {most}，最少 {least}，比例 {ratio:.1f}:1")

    # ——— 绘制分布图 ———
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_class_distribution(
        global_counter,
        cfg["names"],
        OUTPUT_DIR / "class_distribution.png",
    )

    # ——— 输出问题报告 ———
    total_issues = sum(len(v) for v in all_issues.values())
    if total_issues > 0:
        print(f"\n{'='*60}")
        print(f"⚠️  共发现 {total_issues} 个问题：")
        print(f"{'='*60}")
        for subset, issues in all_issues.items():
            print(f"\n  [{subset}] ({len(issues)} 个)")
            for issue in issues[:20]:  # 最多显示 20 条
                print(f"    • {issue}")
            if len(issues) > 20:
                print(f"    ... 还有 {len(issues) - 20} 个问题未显示")
    else:
        print(f"\n{'='*60}")
        print("✅ 数据集验证通过，未发现问题！")
        print(f"{'='*60}")

    print(f"\n📝 详细报告请查看 outputs/reports/ 目录")


if __name__ == "__main__":
    main()
