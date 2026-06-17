"""
PlantDoc 数据集下载脚本

方案 A（优先）：从 Hugging Face 下载（国内 hf-mirror.com 镜像，速度快）
方案 B：通过 Roboflow API 下载（已标注为 YOLO 格式）
方案 C：从 GitHub 手动下载 Pascal VOC XML 格式并转换为 YOLO 格式

用法：
    python scripts/download_dataset.py                    # 默认：自动选择最优方案
    python scripts/download_dataset.py --method hf        # 强制 Hugging Face
    python scripts/download_dataset.py --method roboflow  # 强制 Roboflow
    python scripts/download_dataset.py --method manual    # 强制 GitHub + 转换
"""
# 为国内用户：默认优先使用 Hugging Face 国内镜像 hf-mirror.com 下载

import argparse
import os
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

# Python 3.12+ 默认已禁用实体解析，无需额外配置
_SAFE_XML_PARSER = ET.XMLParser()
from pathlib import Path
from urllib.request import urlretrieve

# 将项目根目录加入 sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data" / "plantdoc"
CONFIG_FILE = ROOT / "configs" / "data.yaml"


# ======================================================================
# 方案 A：Roboflow API 下载
# ======================================================================

def download_via_roboflow(api_key: str | None = None) -> bool:
    """通过 Roboflow API 下载 PlantDoc 数据集（YOLO 格式）。"""
    try:
        from roboflow import Roboflow
    except ImportError:
        print("❌ 请先安装 roboflow：pip install roboflow")
        return False

    if api_key is None:
        api_key = os.environ.get("ROBOFLOW_API_KEY", "")

    if not api_key:
        print("⚠️  未设置 ROBOFLOW_API_KEY 环境变量，将使用匿名访问")
        print("   如需私密下载，请访问 https://roboflow.com/ 获取 API Key")
        print("   然后设置：export ROBOFLOW_API_KEY=your_key_here\n")

    print("📥 通过 Roboflow API 下载 PlantDoc 数据集（YOLOv8 格式）...")
    print("   项目：joseph-nelson/plantdoc 版本：1\n")

    try:
        rf = Roboflow(api_key=api_key) if api_key else Roboflow()
        project = rf.workspace("joseph-nelson").project("plantdoc")
        dataset = project.version(1).download("yolov8")

        # Roboflow 下载到当前目录下的子文件夹，移动到目标位置
        download_path = Path(dataset.location)
        print(f"   数据已下载到：{download_path}")

        # 移动到 data/plantdoc/
        if download_path != DATA_DIR:
            if DATA_DIR.exists():
                print(f"   清理旧数据集：{DATA_DIR}")
                shutil.rmtree(str(DATA_DIR))
            shutil.move(str(download_path), str(DATA_DIR))
            print(f"   数据已移动到：{DATA_DIR}")

        return True

    except Exception as e:
        print(f"❌ Roboflow 下载失败：{e}")
        return False


# ======================================================================
# 方案 B：从 GitHub 手动下载 + VOC → YOLO 转换
# ======================================================================

GITHUB_REPO = "https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset"
GITHUB_ARCHIVE = f"{GITHUB_REPO}/archive/refs/heads/main.zip"

# PlantDoc 类别映射（VOC XML 的 object/name → class_id）
PLANTDOC_CLASSES = [
    "Apple Scab Leaf",
    "Apple leaf",
    "Apple rust leaf",
    "Bell_pepper leaf spot",
    "Bell_pepper leaf",
    "Blueberry leaf",
    "Cherry leaf",
    "Corn Gray leaf spot",
    "Corn leaf blight",
    "Corn rust leaf",
    "Peach leaf",
    "Potato leaf early blight",
    "Potato leaf late blight",
    "Potato leaf",
    "Raspberry leaf",
    "Soyabean leaf",
    "Soybean leaf",
    "Squash Powdery mildew leaf",
    "Strawberry leaf",
    "Tomato Early blight leaf",
    "Tomato Septoria leaf spot",
    "Tomato leaf bacterial spot",
    "Tomato leaf late blight",
    "Tomato leaf mosaic virus",
    "Tomato leaf yellow virus",
    "Tomato leaf",
    "Tomato mold leaf",
    "Tomato two spotted spider mites leaf",
    "grape leaf black rot",
    "grape leaf",
]

NAME_TO_ID = {name: i for i, name in enumerate(PLANTDOC_CLASSES)}


def download_via_github() -> Path | None:
    """从 GitHub 下载原始 PlantDoc 数据集并解压。"""
    print("📥 从 GitHub 下载 PlantDoc 原始数据集...")
    print(f"   仓库：{GITHUB_REPO}")

    tmp_zip = DATA_DIR / "plantdoc-main.zip"
    tmp_zip.parent.mkdir(parents=True, exist_ok=True)

    try:
        print("   正在下载（约 800MB，请耐心等待）...")
        urlretrieve(GITHUB_ARCHIVE, str(tmp_zip))
        print("   下载完成，正在解压...")

        with zipfile.ZipFile(str(tmp_zip), "r") as zf:
            zf.extractall(str(DATA_DIR))

        # 删除下载的 zip
        tmp_zip.unlink()

        extracted_dir = DATA_DIR / "PlantDoc-Object-Detection-Dataset-main"
        if extracted_dir.exists():
            print(f"   数据已解压到：{extracted_dir}")
            return extracted_dir

        print(f"   警告：未找到预期的解压目录 {extracted_dir}")
        return None

    except Exception as e:
        print(f"❌ GitHub 下载失败：{e}")
        return None


def voc_to_yolo(xml_path: Path, img_w: int, img_h: int) -> list[tuple[int, float, float, float, float]]:
    """将单张图片的 VOC XML 标注转换为 YOLO txt 格式的标注列表。

    返回：[(class_id, x_center, y_center, width, height), ...]
    所有坐标归一化到 [0, 1]。
    """
    tree = ET.parse(str(xml_path), parser=_SAFE_XML_PARSER)
    root = tree.getroot()

    annotations = []
    for obj in root.findall("object"):
        name = obj.find("name")
        if name is None:
            continue
        class_name = name.text.strip()

        # 查找类别 ID
        if class_name not in NAME_TO_ID:
            continue  # 跳过未知类别
        class_id = NAME_TO_ID[class_name]

        # 边界框
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)

        # 转换为 YOLO 格式（中心点 + 宽高，归一化）
        x_center = ((xmin + xmax) / 2) / img_w
        y_center = ((ymin + ymax) / 2) / img_h
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h

        annotations.append((class_id, x_center, y_center, width, height))

    return annotations


def convert_dataset(extracted_dir: Path) -> bool:
    """将 VOC XML 格式的 PlantDoc 数据集转换为 YOLO txt 格式。

    转换策略：
    - 读取 train.txt / val.txt / test.txt（如果存在）获取划分
    - 否则按 70/15/15 比例随机划分
    """
    print("\n🔄 转换 VOC XML → YOLO txt 格式...")

    # 查找所有图片
    all_images = list(extracted_dir.rglob("*.jpg")) + list(extracted_dir.rglob("*.png"))
    all_images = sorted(all_images)

    if not all_images:
        print("❌ 未找到任何图片文件")
        return False

    print(f"   共找到 {len(all_images)} 张图片")

    # 检查是否有已存在的划分文件
    splits = _read_splits(extracted_dir, all_images)

    # 创建 YOLO 目录结构
    for subset, images in splits.items():
        img_dir = DATA_DIR / subset / "images"
        lbl_dir = DATA_DIR / subset / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in images:
            # 复制图片
            dest_img = img_dir / img_path.name
            shutil.copy2(str(img_path), str(dest_img))

            # 转换标注
            xml_path = img_path.with_suffix(".xml")
            if not xml_path.exists():
                # 尝试在 annotations 目录查找
                xml_path = extracted_dir / "annotations" / xml_path.name

            if xml_path.exists():
                # 获取图片尺寸
                import cv2
                img = cv2.imread(str(dest_img))
                if img is not None:
                    h, w = img.shape[:2]
                    anns = voc_to_yolo(xml_path, w, h)

                    # 写入 YOLO 标注文件
                    lbl_file = lbl_dir / img_path.with_suffix(".txt").name
                    with open(lbl_file, "w", encoding="utf-8") as f:
                        for cls_id, cx, cy, bw, bh in anns:
                            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

        print(f"   ✅ {subset}: {len(images)} 张图片已转换")

    # 更新 data.yaml 中的类别
    _update_data_yaml()

    print("\n✅ 数据集转换完成！")
    return True


def _read_splits(extracted_dir: Path, all_images: list[Path]) -> dict[str, list[Path]]:
    """读取或生成数据集划分。"""
    splits: dict[str, list[Path]] = {"train": [], "valid": [], "test": []}

    # 尝试读取已有的划分文件
    train_file = extracted_dir / "trainval.txt"
    test_file = extracted_dir / "test.txt"

    if train_file.exists():
        print("   📋 使用已有的 trainval.txt / test.txt 划分")
        train_names = set(
            train_file.read_text(encoding="utf-8").strip().splitlines()
        )
        test_names = set(
            test_file.read_text(encoding="utf-8").strip().splitlines()
            if test_file.exists() else ""
        )
        for img in all_images:
            name_without_ext = img.stem
            if name_without_ext in test_names:
                splits["test"].append(img)
            else:
                splits["train"].append(img)
    else:
        print("   🎲 按 70/15/15 比例随机划分")
        from sklearn.model_selection import train_test_split
        import random
        random.seed(42)

        train, rest = train_test_split(
            all_images, test_size=0.30, random_state=42
        )
        valid, test = train_test_split(rest, test_size=0.50, random_state=42)

        splits["train"] = list(train)
        splits["valid"] = list(valid)
        splits["test"] = list(test)

    return splits


def _update_data_yaml() -> None:
    """更新 data.yaml，确保类别与转换用的类别一致。"""
    import yaml

    cfg = {
        "path": str(DATA_DIR),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(PLANTDOC_CLASSES),
        "names": PLANTDOC_CLASSES,
    }

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, default_flow_style=False)

    print(f"   📝 data.yaml 已更新（{len(PLANTDOC_CLASSES)} 类）")


# ======================================================================
# 数据集验证
# ======================================================================

def verify_dataset() -> bool:
    """快速验证下载/转换后的数据集目录结构。"""
    print("\n🔍 验证数据集结构...")

    issues = []

    for subset in ["train", "valid", "test"]:
        img_dir = DATA_DIR / subset / "images"
        lbl_dir = DATA_DIR / subset / "labels"

        if not img_dir.exists():
            issues.append(f"  ❌ {subset}/images/ 目录不存在")
            continue
        if not lbl_dir.exists():
            issues.append(f"  ❌ {subset}/labels/ 目录不存在")
            continue

        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        labels = list(lbl_dir.glob("*.txt"))

        # 统计标注框
        total_boxes = 0
        for lbl in labels:
            total_boxes += len(lbl.read_text(encoding="utf-8").strip().splitlines())

        print(
            f"   📁 {subset}: "
            f"{len(images)} 张图片, "
            f"{len(labels)} 个标注文件, "
            f"{total_boxes} 个标注框"
        )

        if len(images) == 0:
            issues.append(f"  ⚠️  {subset}/images/ 中没有图片")
        if len(labels) == 0:
            issues.append(f"  ⚠️  {subset}/labels/ 中没有标注文件")
        if len(images) != len(labels):
            issues.append(
                f"  ⚠️  {subset}: 图片({len(images)})与标注({len(labels)})数量不匹配"
            )

    if issues:
        print("\n⚠️  发现问题：")
        for issue in issues:
            print(issue)
        return False

    print("\n✅ 数据集验证通过！")
    return True


# ======================================================================
# 方案 C：Hugging Face 国内镜像下载（推荐国内用户）
# ======================================================================

HF_DATASET_NAME = "agyaatcoder/PlantDoc"
HF_MIRROR = "https://hf-mirror.com"

# PlantDoc 类别名 → class_id 的映射
HF_CATEGORY_TO_ID = {name: i for i, name in enumerate(PLANTDOC_CLASSES)}


def download_via_huggingface(use_mirror: bool = True) -> bool:
    """通过 Hugging Face（国内镜像）下载 PlantDoc 数据集并转换为 YOLO 格式。

    参数：
        use_mirror: 是否使用 hf-mirror.com 国内镜像（默认 True）

    返回：
        True 表示下载成功
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("❌ 请先安装 datasets 库：pip install datasets")
        return False

    if use_mirror:
        # 设置 Hugging Face 国内镜像（国内下载满速）
        os.environ["HF_ENDPOINT"] = HF_MIRROR
        print(f"🌐 使用 Hugging Face 国内镜像：{HF_MIRROR}")
    else:
        # 还原默认
        os.environ.pop("HF_ENDPOINT", None)

    print(f"\n📥 从 Hugging Face 下载 PlantDoc 数据集...")
    print(f"   数据集：{HF_DATASET_NAME}")
    print(f"   镜像站：{HF_MIRROR if use_mirror else '官方（huggingface.co）'}")
    print(f"   预计下载 ~992MB，请耐心等待...\n")

    try:
        # 下载数据集（HF 上的 PlantDoc 有 train + test 两个 split）
        dataset = load_dataset(HF_DATASET_NAME, trust_remote_code=True)
    except Exception as e:
        print(f"❌ Hugging Face 下载失败：{e}")
        print(f"   尝试切换镜像：设置 HF_ENDPOINT={HF_MIRROR}")
        return False

    print(f"✅ 下载完成！共 {len(dataset['train'])} 训练样本 + {len(dataset['test'])} 测试样本")

    # 转换为 YOLO 格式
    success = _convert_hf_dataset(dataset)
    return success


def _convert_hf_dataset(dataset) -> bool:
    """将 Hugging Face 数据集（COCO 格式 bbox）转换为 YOLO txt 格式。

    HF 数据集结构：
    - image_id: 图片 ID
    - image: PIL 图片
    - width, height: 图片尺寸
    - objects: {id, area, bbox: [xmin, ymin, w, h] (绝对像素), category: str}

    划分策略：
    - HF 只有 train/test 两个 split，从 train 中再切 15% 做 valid
    """
    print("\n🔄 转换 COCO bbox → YOLO txt 格式...")

    import random
    from sklearn.model_selection import train_test_split

    random.seed(42)

    # 清空目标目录
    for subset in ["train", "valid", "test"]:
        for subdir in ["images", "labels"]:
            dir_path = DATA_DIR / subset / subdir
            if dir_path.exists():
                shutil.rmtree(str(dir_path))
            dir_path.mkdir(parents=True, exist_ok=True)

    # ── 处理 test split（保持不变）──
    test_indices = list(range(len(dataset["test"])))
    _write_split(dataset["test"], test_indices, "test")

    # ── train → train + valid（85/15 划分）──
    all_train_indices = list(range(len(dataset["train"])))
    train_idx, valid_idx = train_test_split(
        all_train_indices, test_size=0.15, random_state=42
    )

    _write_split(dataset["train"], train_idx, "train")
    _write_split(dataset["train"], valid_idx, "valid")

    # 更新 data.yaml
    _update_data_yaml()

    print("\n✅ YOLO 格式转换完成！")
    return True


def _write_split(hf_split, indices: list[int], subset: str) -> None:
    """将 Hugging Face 数据集的指定索引写入 YOLO 目录结构。

    对每张图片：
    1. 保存 JPEG 图片到 {subset}/images/
    2. 将 COCO bbox 转为 YOLO txt 写入 {subset}/labels/

    COCO bbox: [x_min, y_min, width, height]（绝对像素）
    YOLO bbox: [class_id, x_center, y_center, width, height]（归一化）
    """
    img_dir = DATA_DIR / subset / "images"
    lbl_dir = DATA_DIR / subset / "labels"

    # 跟踪类别统计
    class_counts = {}
    skipped = 0

    for idx in indices:
        sample = hf_split[idx]
        image_id = sample["image_id"]

        # 保存图片
        img_path = img_dir / f"{image_id}.jpg"
        sample["image"].save(str(img_path), quality=95)

        img_w = sample["width"]
        img_h = sample["height"]

        # 转换 bbox
        objects = sample["objects"]
        yolo_lines = []

        for i in range(len(objects["id"])):
            category = objects["category"][i]
            bbox = objects["bbox"][i]  # [xmin, ymin, w, h] 绝对像素

            if category not in HF_CATEGORY_TO_ID:
                skipped += 1
                continue

            class_id = HF_CATEGORY_TO_ID[category]
            class_counts[category] = class_counts.get(category, 0) + 1

            xmin, ymin, bw, bh = bbox

            # COCO → YOLO 归一化
            x_center = (xmin + bw / 2.0) / img_w
            y_center = (ymin + bh / 2.0) / img_h
            width = bw / img_w
            height = bh / img_h

            # 边界裁剪（防止浮点误差导致超出 [0,1]）
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            width = max(0.0, min(1.0, width))
            height = max(0.0, min(1.0, height))

            yolo_lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

        # 写入 YOLO 标注文件
        lbl_path = lbl_dir / f"{image_id}.txt"
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines))

    # 统计输出
    total_boxes = sum(class_counts.values())
    print(
        f"   ✅ {subset}: {len(indices)} 张图片, "
        f"{total_boxes} 个标注框"
    )
    if skipped:
        print(f"      ⚠️ 跳过 {skipped} 个未知类别标注")


# ======================================================================
# 主入口
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="下载 PlantDoc 数据集")
    parser.add_argument(
        "--method",
        choices=["auto", "huggingface", "hf", "roboflow", "manual"],
        default="auto",
        help="下载方式：auto（自动选择最优）, hf（HuggingFace 国内镜像）, roboflow（API）, manual（GitHub+转换）",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Roboflow API Key（也可通过环境变量 ROBOFLOW_API_KEY 设置）",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="HuggingFace 模式不使用国内镜像（使用 huggingface.co 官方）",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("🌱 PlantDoc 数据集下载工具")
    print("=" * 60)

    success = False

    # 方案 0（优先）：Hugging Face 国内镜像
    if args.method in ("auto", "huggingface", "hf"):
        success = download_via_huggingface(use_mirror=not args.no_mirror)

    # 方案 A：Roboflow API
    if not success and args.method in ("auto", "roboflow"):
        print("\n⚠️  Hugging Face 下载未成功，尝试方案 B：Roboflow API")
        api_key = args.api_key or os.environ.get("ROBOFLOW_API_KEY")
        success = download_via_roboflow(api_key)

    # 方案 B：GitHub + VOC→YOLO 转换
    if not success and args.method in ("auto", "manual"):
        print("\n⚠️  Roboflow 下载未成功，尝试方案 C：GitHub + VOC→YOLO 转换")
        extracted = download_via_github()
        if extracted is not None:
            success = convert_dataset(extracted)

    if not success:
        print("\n❌ 所有下载方案均失败。")
        print("   请手动下载数据集并放置到 data/plantdoc/ 目录下。")
        print(f"   参考：{GITHUB_REPO}")
        sys.exit(1)

    # 验证
    verify_dataset()

    print("\n" + "=" * 60)
    print("🎉 数据集准备完成！运行 python scripts/validate_dataset.py 进行详细校验。")
    print("=" * 60)


if __name__ == "__main__":
    main()
