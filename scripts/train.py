"""
YOLOv8 训练脚本

在 PlantDoc 数据集上训练植物病虫害检测模型。
自动检测 GPU 可用性，支持混合精度（AMP）和早停。

用法：
    python scripts/train.py                         # 默认配置
    python scripts/train.py --model yolov8n.pt       # 轻量模型
    python scripts/train.py --batch 8 --epochs 200   # 自定义参数
"""

import argparse
import os
import sys
import time
from pathlib import Path

# 将项目根目录加入 sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml

# ---------------------------------------------------------------------------
# 默认训练配置（所有超参数集中在此，便于修改）
# ---------------------------------------------------------------------------
TRAIN_CONFIG = {
    # 模型
    "model": "yolov8s.pt",  # 预训练模型，Ultralytics 自动下载

    # 数据
    "data": str(ROOT / "configs" / "data.yaml"),

    # 训练超参数
    "epochs": 150,
    "batch": 16,  # 8GB 显存推荐 16
    "imgsz": 640,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "warmup_epochs": 3,
    "patience": 30,  # 早停耐心值

    # 数据增强
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 15.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 10.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.1,

    # 显存优化
    "amp": True,  # 混合精度训练
    "cache": "disk",  # 磁盘缓存（首次较慢，后续训练快）

    # 输出
    "project": str(ROOT / "models" / "weights"),
    "name": "plantdoc_yolov8s",
    "plots": True,
    "save_period": 10,
    "device": "auto",
}


def check_gpu() -> dict:
    """检查 GPU 可用性和显存大小。"""
    import torch

    info = {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "devices": [],
    }

    if info["cuda_available"]:
        for i in range(info["device_count"]):
            props = torch.cuda.get_device_properties(i)
            mem_gb = props.total_memory / (1024**3)
            info["devices"].append(
                {"index": i, "name": props.name, "memory_gb": round(mem_gb, 1)}
            )
    return info


def adjust_batch_for_memory(config: dict, gpu_info: dict) -> dict:
    """根据可用显存自动调整 batch_size。"""
    if not gpu_info["cuda_available"]:
        print("⚙️  未检测到 GPU，将使用 CPU 训练（速度较慢）")
        config["device"] = "cpu"
        # CPU 训练时建议更小的 batch
        config["batch"] = min(config["batch"], 4)
        return config

    # 以 batch=16 @ 640x640 ≈ 4.5GB 为基准估算
    device = gpu_info["devices"][0]
    mem_gb = device["memory_gb"]
    original_batch = config["batch"]

    if mem_gb < 4:
        config["batch"] = 4
        print(f"⚠️  显存仅 {mem_gb:.1f}GB，batch_size 自动降至 {config['batch']}")
    elif mem_gb < 6:
        config["batch"] = min(original_batch, 8)
        print(f"⚠️  显存 {mem_gb:.1f}GB，batch_size 自动设为 {config['batch']}")
    elif mem_gb < 8:
        config["batch"] = min(original_batch, 12)
        print(f"💡 显存 {mem_gb:.1f}GB，batch_size 设为 {config['batch']}")
    else:
        print(f"✅ 显存 {mem_gb:.1f}GB，batch_size 保持 {config['batch']}")

    return config


def print_config(config: dict) -> None:
    """格式化打印训练配置。"""
    print("\n" + "=" * 60)
    print("⚙️  训练配置")
    print("=" * 60)

    groups = [
        ("模型", ["model", "device", "imgsz"]),
        ("数据", ["data", "cache"]),
        ("训练", ["epochs", "batch", "optimizer", "lr0", "lrf", "warmup_epochs", "patience"]),
        ("增强", ["hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "flipud", "fliplr", "mosaic", "mixup"]),
        ("优化", ["amp"]),
        ("输出", ["project", "name", "plots", "save_period"]),
    ]

    for group_name, keys in groups:
        print(f"\n  [{group_name}]")
        for key in keys:
            if key in config:
                print(f"    {key:20s} = {config[key]}")


def main():
    parser = argparse.ArgumentParser(description="训练植物病虫害检测模型")
    # 允许通过命令行覆盖默认配置
    parser.add_argument("--model", default=None, help="预训练模型（如 yolov8s.pt）")
    parser.add_argument("--data", default=None, help="数据集配置 yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--optimizer", default=None)
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--lrf", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--no-amp", action="store_true", help="禁用混合精度")
    parser.add_argument("--resume", action="store_true", help="从上次中断处继续训练")
    args = parser.parse_args()

    # 合并配置
    config = TRAIN_CONFIG.copy()
    cli_overrides = {k: v for k, v in vars(args).items() if v is not None}
    # no-amp 特殊处理
    if args.no_amp:
        config["amp"] = False
    cli_overrides.pop("no_amp", None)
    cli_overrides.pop("resume", None)
    config.update(cli_overrides)

    # 数据配置验证
    data_yaml = Path(config["data"])
    if not data_yaml.exists():
        print(f"❌ 数据配置文件不存在：{data_yaml}")
        print("   请先运行 scripts/download_dataset.py 下载数据集")
        sys.exit(1)

    # ——— GPU 检查 ———
    print("🔍 检查硬件环境...")
    gpu_info = check_gpu()
    if gpu_info["cuda_available"]:
        print(f"   GPU: {gpu_info['devices'][0]['name']} ({gpu_info['devices'][0]['memory_gb']:.1f} GB)")
    else:
        print("   GPU: 不可用，将使用 CPU")
    print(f"   PyTorch CUDA: {'✅' if gpu_info['cuda_available'] else '❌'}")

    config = adjust_batch_for_memory(config, gpu_info)
    print_config(config)

    # ——— 训练 ———
    print("\n" + "=" * 60)
    print("🚀 开始训练...")
    print("=" * 60)

    from ultralytics import YOLO

    # 加载预训练模型
    model = YOLO(config["model"])

    # 训练参数
    train_args = {
        "data": config["data"],
        "epochs": config["epochs"],
        "batch": config["batch"],
        "imgsz": config["imgsz"],
        "optimizer": config["optimizer"],
        "lr0": config["lr0"],
        "lrf": config["lrf"],
        "warmup_epochs": config["warmup_epochs"],
        "patience": config["patience"],
        # 数据增强
        "hsv_h": config["hsv_h"],
        "hsv_s": config["hsv_s"],
        "hsv_v": config["hsv_v"],
        "degrees": config["degrees"],
        "translate": config["translate"],
        "scale": config["scale"],
        "shear": config["shear"],
        "flipud": config["flipud"],
        "fliplr": config["fliplr"],
        "mosaic": config["mosaic"],
        "mixup": config["mixup"],
        # 显存优化
        "amp": config["amp"],
        "cache": config["cache"],
        # 输出
        "project": config["project"],
        "name": config["name"],
        "plots": config["plots"],
        "save_period": config["save_period"],
        "device": config["device"],
        "verbose": True,
    }

    if args.resume:
        # 查找最新的权重
        last_pt = Path(config["project"]) / config["name"] / "weights" / "last.pt"
        if last_pt.exists():
            print(f"📂 从 {last_pt} 恢复训练")
            model = YOLO(str(last_pt))
        else:
            print("⚠️  未找到 last.pt，从头开始训练")

    t0 = time.time()
    results = model.train(**train_args)
    elapsed = time.time() - t0

    # ——— 训练总结 ———
    print("\n" + "=" * 60)
    print("🎉 训练完成！")
    print("=" * 60)
    print(f"   总耗时：{elapsed / 3600:.1f} 小时")
    print(f"   权重路径：{Path(config['project']) / config['name']}")

    # 保存训练配置
    config_save_path = (
        Path(config["project"]) / config["name"] / "train_config.yaml"
    )
    config_save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_save_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, default_flow_style=False)
    print(f"   配置文件已保存到：{config_save_path}")

    # 打印最佳结果
    if hasattr(results, "results_dict"):
        metrics = results.results_dict
        for key in ["metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"]:
            if key in metrics:
                print(f"   {key.split('/')[-1]}: {metrics[key]:.4f}")

    print("\n下一步：运行 python scripts/evaluate.py 进行全面评估")


if __name__ == "__main__":
    main()
