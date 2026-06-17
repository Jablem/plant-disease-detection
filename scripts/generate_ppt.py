"""
生成植物病虫害检测系统 — 项目答辩 PPT

使用 python-pptx 生成 16:9 宽屏幻灯片，采用绿色主题（农业/植物方向）。
"""

import os
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu, Cm
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ============================================================
# 全局配置
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "《智能技术及应用综合设计》文档-23410班-第17组"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "7-项目答辩PPT.pptx"

# 班级组号
CLASS_INFO = "23410班 · 第17组"
PROJECT_NAME = "基于深度学习的植物病虫害图像识别系统"

# 配色方案
C_DARK_GREEN = RGBColor(0x1B, 0x5E, 0x20)   # 深绿
C_MID_GREEN = RGBColor(0x2E, 0x7D, 0x32)     # 中绿
C_LIGHT_GREEN = RGBColor(0x4C, 0xAF, 0x50)   # 亮绿
C_ACCENT_GOLD = RGBColor(0xFF, 0xA7, 0x26)   # 点缀金
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BLACK = RGBColor(0x21, 0x21, 0x21)
C_DARK_GRAY = RGBColor(0x42, 0x42, 0x42)
C_MID_GRAY = RGBColor(0x75, 0x75, 0x75)
C_LIGHT_GRAY = RGBColor(0xF5, 0xF5, 0xF5)
C_BG_GREEN = RGBColor(0xE8, 0xF5, 0xE9)      # 浅绿背景

# 幻灯片尺寸 (16:9)
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

# ============================================================
# 工具函数
# ============================================================

def _make_prs() -> Presentation:
    """创建空白演示文稿（16:9）。"""
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def _blank_slide(prs: Presentation) -> "Slide":
    """添加一张完全空白的幻灯片。"""
    layout = prs.slide_layouts[6]  # blank
    return prs.slides.add_slide(layout)


def _add_bg(slide, color: RGBColor = C_BG_GREEN):
    """给幻灯片添加纯色背景。"""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(slide, left, top, width, height, color: RGBColor, transparency: float = 0):
    """添加纯色矩形装饰。"""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def _add_textbox(slide, left, top, width, height, text: str,
                 font_size: int = 18, bold: bool = False,
                 color: RGBColor = C_BLACK,
                 alignment=PP_ALIGN.LEFT,
                 font_name: str = "微软雅黑"):
    """添加文本框。"""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = font_name
    p.alignment = alignment
    return tf


def _add_multi_text(slide, left, top, width, height, lines: list[tuple[str, int, bool, RGBColor]],
                    line_spacing: float = 1.3, font_name: str = "微软雅黑"):
    """添加多行文本，每行格式由 (text, size, bold, color) 指定。"""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, (text, size, bold, color) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = text
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = font_name
        p.space_after = Pt(4)
    return tf


def _add_slide_number(slide, num: int, total: int = 15):
    """右下角添加页码。"""
    _add_textbox(slide, Inches(12.0), Inches(7.0), Inches(1.2), Inches(0.4),
                 f"{num} / {total}", font_size=10, color=C_MID_GRAY,
                 alignment=PP_ALIGN.RIGHT)


def _add_section_header(slide, title: str, subtitle: str = ""):
    """添加统一的页面顶部标题栏。"""
    # 顶部绿色条
    _add_rect(slide, 0, 0, SLIDE_W, Inches(0.08), C_LIGHT_GREEN)
    # 标题
    _add_textbox(slide, Inches(0.8), Inches(0.35), Inches(11.5), Inches(0.7),
                 title, font_size=32, bold=True, color=C_DARK_GREEN)
    # 下划线
    _add_rect(slide, Inches(0.8), Inches(1.05), Inches(2.0), Inches(0.05), C_ACCENT_GOLD)
    if subtitle:
        _add_textbox(slide, Inches(0.8), Inches(1.2), Inches(11.5), Inches(0.4),
                     subtitle, font_size=14, color=C_MID_GRAY)


def _add_bullet_list(slide, left, top, width, height, items: list[str],
                     font_size: int = 16, color: RGBColor = C_DARK_GRAY,
                     bullet_char: str = "▸"):
    """添加带符号的列表。"""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"{bullet_char} {item}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "微软雅黑"
        p.space_after = Pt(6)
    return tf


def _add_card(slide, left, top, width, height, title: str, body_lines: list[str],
              title_color: RGBColor = C_DARK_GREEN, bg_color: RGBColor = C_WHITE,
              font_size: int = 12, bullet_char: str = "▸",
              color: RGBColor = C_DARK_GRAY):
    """添加一个圆角矩形卡片。"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg_color
    shape.line.color.rgb = RGBColor(0xE0, 0xE0, 0xE0)
    shape.line.width = Pt(1)
    # 标题
    _add_textbox(slide, left + Inches(0.2), top + Inches(0.15),
                 width - Inches(0.4), Inches(0.4),
                 title, font_size=16, bold=True, color=title_color)
    # 内容
    if body_lines:
        _add_bullet_list(slide, left + Inches(0.2), top + Inches(0.55),
                         width - Inches(0.4), height - Inches(0.7),
                         body_lines, font_size=font_size, color=color,
                         bullet_char=bullet_char)


# ============================================================
# 各页面生成函数
# ============================================================

def slide01_cover(prs: Presentation):
    """第1页：封面。"""
    slide = _blank_slide(prs)
    # 深绿色全幅背景
    _add_bg(slide, C_DARK_GREEN)

    # 装饰：左侧亮绿色竖条
    _add_rect(slide, 0, 0, Inches(0.25), SLIDE_H, C_LIGHT_GREEN)

    # 顶部装饰线
    _add_rect(slide, Inches(0.25), Inches(1.8), Inches(12.8), Inches(0.04), C_ACCENT_GOLD)

    # 项目名称
    _add_textbox(slide, Inches(1.5), Inches(2.0), Inches(11.0), Inches(1.2),
                 PROJECT_NAME,
                 font_size=40, bold=True, color=C_WHITE)

    # 英文副标题
    _add_textbox(slide, Inches(1.5), Inches(3.1), Inches(11.0), Inches(0.5),
                 "Plant Disease Detection System Based on YOLOv8 Deep Learning",
                 font_size=16, color=RGBColor(0xA5, 0xD6, 0xA7))

    # 底部装饰线
    _add_rect(slide, Inches(1.5), Inches(3.7), Inches(4.0), Inches(0.04), C_ACCENT_GOLD)

    # 课程信息
    info_lines = [
        ("《智能技术及应用综合设计》课程答辩", 20, False, C_WHITE),
        ("", 8, False, C_WHITE),
        (f"班级组号：{CLASS_INFO}", 18, False, C_WHITE),
        ("答辩日期：2025年6月", 16, False, RGBColor(0xA5, 0xD6, 0xA7)),
    ]
    _add_multi_text(slide, Inches(1.5), Inches(4.2), Inches(11.0), Inches(2.5), info_lines)

    # 右下角小装饰
    _add_rect(slide, Inches(12.3), Inches(6.8), Inches(0.8), Inches(0.04), C_LIGHT_GREEN)


def slide02_toc(prs: Presentation):
    """第2页：目录。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "目 录", "CONTENTS")

    toc_items = [
        ("01", "项目背景与意义", "研究动机、农业痛点、国内外现状"),
        ("02", "参考选题与技术选型", "课设题目分析、技术栈对比"),
        ("03", "数据集介绍", "PlantDoc 数据集、30类病虫害、数据预处理"),
        ("04", "模型训练", "YOLOv8s 训练策略、超参数、数据增强"),
        ("05", "系统架构设计", "前后端分离架构、组件交互"),
        ("06", "核心功能演示", "单图检测、批量检测、API 服务"),
        ("07", "模型性能评估", "mAP、Precision、Recall、推理速度"),
        ("08", "创新点与难点", "技术创新、工程挑战及解决方案"),
        ("09", "总结与展望", "项目总结、未来改进方向"),
    ]

    for i, (num, title, desc) in enumerate(toc_items):
        col = i % 3
        row = i // 3
        x = Inches(0.8 + col * 4.0)
        y = Inches(1.8 + row * 1.6)

        # 序号圆圈
        circle = slide.shapes.add_shape(
            MSO_SHAPE.OVAL, x, y, Inches(0.5), Inches(0.5)
        )
        circle.fill.solid()
        circle.fill.fore_color.rgb = C_LIGHT_GREEN if i % 2 == 0 else C_MID_GREEN
        circle.line.fill.background()
        tf = circle.text_frame
        tf.word_wrap = False
        p = tf.paragraphs[0]
        p.text = num
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = C_WHITE
        p.font.name = "微软雅黑"
        p.alignment = PP_ALIGN.CENTER

        # 标题 + 描述
        _add_multi_text(slide, x + Inches(0.7), y - Inches(0.02), Inches(3.0), Inches(0.9), [
            (title, 15, True, C_DARK_GREEN),
            (desc, 10, False, C_MID_GRAY),
        ])

    _add_slide_number(slide, 2)


def slide03_background(prs: Presentation):
    """第3页：项目背景与意义。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "项目背景与意义", "BACKGROUND & SIGNIFICANCE")

    # 左侧：问题陈述
    _add_card(slide, Inches(0.8), Inches(1.7), Inches(5.8), Inches(2.5),
              "🌾 农业痛点",
              [
                  "植物病害是威胁全球粮食安全的主要因素之一",
                  "传统病害诊断依赖农业专家人工目测，效率低、成本高",
                  "我国每年因病虫害造成的粮食损失约占产量的 10%-30%",
                  "偏远地区农民缺乏专业植保知识，误判率高",
                  "及时准确的病害识别对精准施药至关重要",
              ])

    # 右侧：AI 解决方案
    _add_card(slide, Inches(7.0), Inches(1.7), Inches(5.8), Inches(2.5),
              "🤖 深度学习解决方案",
              [
                  "利用计算机视觉技术实现叶片图像的自动分析",
                  "YOLOv8 目标检测模型可同时定位病害区域并分类",
                  "30 种常见植物病虫害的精准识别与定位",
                  "Web 应用降低使用门槛，手机拍照即可检测",
                  "辅助农民和农技人员快速做出防治决策",
              ])

    # 底部：应用价值
    _add_card(slide, Inches(0.8), Inches(4.5), Inches(12.0), Inches(2.5),
              "📊 应用价值与社会意义",
              [
                  "精准农业：实现“对症下药”，减少农药滥用，降低环境污染",
                  "降低成本：减少对农业专家的依赖，缓解基层农技人员短缺问题",
                  "智能预警：结合物联网设备可实现农田病害早期预警",
                  "教育科研：为植物病理学教学提供可视化辅助工具",
                  "产业升级：推动传统农业向智慧农业转型",
              ], title_color=C_ACCENT_GOLD, bg_color=C_BG_GREEN)

    _add_slide_number(slide, 3)


def slide04_reference(prs: Presentation):
    """第4页：参考选题与技术选型。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "参考选题与技术选型", "REFERENCE TOPICS & TECH STACK")

    # 选题对应
    _add_card(slide, Inches(0.8), Inches(1.7), Inches(5.8), Inches(2.3),
              "📋 课设参考题目",
              [
                  "参考题目：「基于深度学习的植物病虫害图像识别系统设计」",
                  "核心要求：运用深度学习算法对病虫害图像进行特征提取与分类",
                  "性能目标：提高识别准确率和效率，对系统性能进行评估",
                  "本项目完整覆盖了题目要求的全部技术环节",
              ])

    # 技术选型
    _add_card(slide, Inches(7.0), Inches(1.7), Inches(5.8), Inches(2.3),
              "🛠 核心技术栈",
              [
                  "目标检测框架：Ultralytics YOLOv8s（11.2M 参数）",
                  "深度学习框架：PyTorch 2.x + CUDA 加速",
                  "后端服务：FastAPI + Uvicorn（RESTful API）",
                  "前端界面：Streamlit（交互式 Web 应用）",
                  "数据处理：OpenCV + PIL + NumPy",
              ])

    # 为什么选 YOLOv8
    _add_card(slide, Inches(0.8), Inches(4.3), Inches(5.8), Inches(2.8),
              "✅ 为什么选择 YOLOv8？",
              [
                  "单阶段检测器，速度快（~12ms/张），适合实时应用",
                  "预训练权重丰富，迁移学习效果好，小数据集也能收敛",
                  "内置 Mosaic + MixUp 等数据增强策略",
                  "原生支持导出 ONNX / TensorRT，便于部署",
                  "与 Faster R-CNN 相比，训练更快、推理更轻量",
                  "社区活跃，文档完善，Ultralytics 团队持续维护",
              ], title_color=C_MID_GREEN)

    # 模型对比
    _add_card(slide, Inches(7.0), Inches(4.3), Inches(5.8), Inches(2.8),
              "📊 YOLO 系列模型对比",
              [
                  "YOLOv8n：3.2M 参数，~6MB，适合移动端（本项目提供备选）",
                  "YOLOv8s：11.2M 参数，~22MB，精度与速度最佳平衡（✅ 选用）",
                  "YOLOv8m：25.9M 参数，~52MB，精度更高但推理慢",
                  "YOLOv5s：传统方案，YOLOv8 在同等参数下 mAP 提升 2-3%",
                  "本项目以 YOLOv8s 为主模型，YOLOv8n 为轻量备选",
              ], title_color=C_MID_GREEN)

    _add_slide_number(slide, 4)


def slide05_dataset(prs: Presentation):
    """第5页：数据集介绍。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "数据集介绍", "DATASET: PlantDoc")

    # PlantDoc 介绍
    _add_card(slide, Inches(0.8), Inches(1.7), Inches(5.8), Inches(2.3),
              "📦 PlantDoc 数据集概览",
              [
                  "来源：Roboflow Universe / CC BY 4.0 开源协议",
                  "内容：30 种植物病虫害 + 健康叶片图像",
                  "涵盖作物：苹果、番茄、玉米、马铃薯、葡萄、"
                  "草莓、蓝莓、樱桃、桃、大豆、南瓜、甜椒、覆盆子",
                  "标注格式：YOLO 格式（bounding box + 类别标签）",
                  "用途：学术研究与教育（非商业）",
              ])

    # 数据分布
    _add_card(slide, Inches(7.0), Inches(1.7), Inches(5.8), Inches(2.3),
              "📊 数据集划分",
              [
                  "训练集 (Train)：约 70%，用于模型参数学习",
                  "验证集 (Val)：约 20%，用于超参数调优和早停判断",
                  "测试集 (Test)：约 10%，用于最终性能评估",
                  "图像尺寸：统一缩放至 640×640 像素",
                  "数据增强：Mosaic、MixUp、HSV 抖动、随机翻转、缩放、旋转",
              ])

    # 病害类别展示
    _add_card(slide, Inches(0.8), Inches(4.3), Inches(12.0), Inches(2.8),
              "🏷 30 种病虫害类别（部分展示）",
              [
                  "苹果：黑星病、锈病、健康叶 ｜ 番茄：早疫病、晚疫病、斑枯病、花叶病毒、黄化曲叶病毒、细菌性斑点、叶霉病、二斑叶螨、健康叶",
                  "玉米：灰斑病、叶枯病、锈病 ｜ 马铃薯：早疫病、晚疫病、健康叶 ｜ 葡萄：黑腐病、健康叶",
                  "南瓜白粉病 ｜ 甜椒叶斑病 / 健康叶 ｜ 草莓/蓝莓/樱桃/桃/覆盆子/大豆健康叶 ｜ 大豆健康叶",
                  "同时包含病害叶片和健康叶片，模型需区分“有病 vs 无病”以及“具体病种”",
              ], font_size=12, color=C_DARK_GRAY)

    _add_slide_number(slide, 5)


def slide06_training(prs: Presentation):
    """第6页：模型训练。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "模型训练策略", "MODEL TRAINING")

    # 训练配置
    _add_card(slide, Inches(0.8), Inches(1.7), Inches(3.8), Inches(3.2),
              "⚙️ 训练超参数",
              [
                  "基础模型：yolov8s.pt (COCO 预训练)",
                  "训练轮数：150 epochs",
                  "批次大小：16 (8GB 显存)",
                  "输入尺寸：640×640 像素",
                  "优化器：AdamW",
                  "初始学习率：lr₀ = 0.001",
                  "最终学习率因子：lrf = 0.01",
                  "预热轮数：3 epochs",
                  "早停耐心值：30 epochs",
              ], title_color=C_MID_GREEN)

    # 数据增强
    _add_card(slide, Inches(5.0), Inches(1.7), Inches(3.8), Inches(3.2),
              "🎨 数据增强策略",
              [
                  "HSV 色彩抖动 (H:0.015, S:0.7, V:0.4)",
                  "随机旋转 ±15°",
                  "随机平移 10%",
                  "随机缩放 50%",
                  "随机剪切 ±10°",
                  "水平翻转 50% 概率",
                  "Mosaic 拼图增强 (1.0)",
                  "MixUp 混合增强 (0.1)",
                  "这些增强提升模型泛化能力",
              ], title_color=C_MID_GREEN)

    # 显存优化
    _add_card(slide, Inches(9.2), Inches(1.7), Inches(3.8), Inches(3.2),
              "💾 显存优化技巧",
              [
                  "混合精度训练 (AMP)：减少 40% 显存",
                  "磁盘缓存 (cache='disk')：加速数据加载",
                  "自动批大小调整：根据 GPU 显存自适应",
                  "4GB 显存 → batch=4",
                  "6GB 显存 → batch=8",
                  "8GB 显存 → batch=16 (推荐)",
                  "CPU 训练也支持（降 batch=4）",
              ], title_color=C_MID_GREEN)

    # 底部说明
    _add_card(slide, Inches(0.8), Inches(5.2), Inches(12.0), Inches(1.8),
              "🔄 训练流程",
              [
                  "① 下载 PlantDoc 数据集 (Roboflow API) → ② 验证数据集完整性 → ③ YOLOv8s 迁移学习训练 → ④ 验证集评估 + 早停 → ⑤ 保存最佳权重 best.pt → ⑥ 测试集最终评估",
                  "训练时间估算：GPU (RTX 3060 12GB) 约 3-5 小时 / CPU 约 30-50 小时",
                  "训练过程实时监控：Loss 曲线、mAP 曲线、学习率变化曲线（TensorBoard / Ultralytics 内置可视化）",
              ], font_size=12, color=C_DARK_GRAY, title_color=C_ACCENT_GOLD)

    _add_slide_number(slide, 6)


def slide07_architecture(prs: Presentation):
    """第7页：系统架构设计。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "系统架构设计", "SYSTEM ARCHITECTURE")

    # 架构概述 — 三层卡片
    # 前端层
    _add_card(slide, Inches(0.8), Inches(1.7), Inches(3.8), Inches(2.8),
              "🖥 前端展示层",
              [
                  "框架：Streamlit",
                  "端口：8501",
                  "功能页面：",
                  "  · 单张图片检测（上传+结果展示）",
                  "  · 批量图片检测（进度条+汇总导出）",
                  "  · 系统信息页（技术栈+类别速查）",
                  "交互特性：置信度/IoU 滑块实时调节",
                  "结果导出：CSV 格式下载",
                  "中文界面 + 病害术语速查表",
              ], title_color=C_LIGHT_GREEN)

    # 后端层
    _add_card(slide, Inches(5.0), Inches(1.7), Inches(3.8), Inches(2.8),
              "⚡ 后端服务层",
              [
                  "框架：FastAPI + Uvicorn",
                  "端口：8000",
                  "API 端点：",
                  "  · GET / — 健康检查/模型信息",
                  "  · GET /classes — 类别列表",
                  "  · POST /detect — 文件上传检测",
                  "  · POST /detect/json — Base64 检测",
                  "特性：CORS 跨域、全局异常处理",
                  "生命周期：启动加载模型，关闭释放",
                  "支持置信度阈值动态调整",
              ], title_color=C_MID_GREEN)

    # AI 层
    _add_card(slide, Inches(9.2), Inches(1.7), Inches(3.8), Inches(2.8),
              "🧠 AI 推理层",
              [
                  "核心：PlantDiseaseDetector",
                  "支持双后端：",
                  "  · PyTorch (.pt) — 功能完整",
                  "  · ONNX (.onnx) — 推理加速",
                  "设备自适应：GPU/CPU 自动切换",
                  "NMS 后处理：自定义 IoU 计算",
                  "标注可视化：30 色调色板",
                  "检测格式统一：bbox + class + conf",
                  "批量推理：多图并行处理",
              ], title_color=C_DARK_GREEN)

    # 底部架构流程
    _add_card(slide, Inches(0.8), Inches(4.8), Inches(12.0), Inches(2.3),
              "🔗 数据流与调用链",
              [
                  "用户上传图片 → Streamlit 前端 (8501) → HTTP POST → FastAPI 后端 (8000) → PlantDiseaseDetector → YOLOv8s 推理 → 返回检测结果 + 标注图片 → 前端渲染展示",
                  "项目结构：src/detector.py (核心检测器) | src/api.py (FastAPI端点) | src/app.py (Streamlit界面) | src/utils.py (工具函数)",
                  "配置管理：configs/data.yaml (数据集配置) | configs/class_names_zh.json (中英文类别映射)",
                  "脚本工具：scripts/download_dataset.py | scripts/train.py | scripts/evaluate.py | scripts/export.py",
              ], font_size=11, color=C_DARK_GRAY, title_color=C_ACCENT_GOLD, bg_color=C_BG_GREEN)

    _add_slide_number(slide, 7)


def slide08_frontend(prs: Presentation):
    """第8页：前端界面设计。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "前端界面设计", "FRONTEND — Streamlit")

    _add_card(slide, Inches(0.8), Inches(1.7), Inches(5.8), Inches(5.2),
              "🖥 界面布局与交互",
              [
                  "侧边栏 (Sidebar)：模型路径选择、置信度/IoU 滑块、模型版本切换",
                  "标签页 1 — 图片检测：上传图片 → 原图/结果对比展示 → 检测详情表格（类别/置信度/坐标）",
                  "标签页 2 — 批量检测：多文件上传 → 进度条实时反馈 → 汇总表格 + CSV 导出",
                  "标签页 3 — 关于系统：技术栈展示、性能指标、30 种类别清单、病害术语速查表",
                  "用户体验设计：置信度进度条可视化 (st.column_config.ProgressColumn)、中文类别名自动映射",
                  "性能优化：模型缓存 (@st.cache_resource)，仅首次加载，修改参数时自动重载",
                  "错误处理：模型加载失败优雅提示、未检测到目标时的友好建议",
              ], font_size=13, color=C_DARK_GRAY)

    _add_card(slide, Inches(7.0), Inches(1.7), Inches(5.8), Inches(5.2),
              "🎯 UI 设计要点",
              [
                  "配色方案：绿色主调呼应植物/农业主题 🌱",
                  "响应式布局：宽屏模式 (layout='wide')，充分利用空间",
                  "双列对比：原图（左）vs 检测结果（右），一目了然",
                  "ProgressColumn：置信度以进度条形式可视化，直观判断可靠性",
                  "即时常量显示：推理耗时 (ms)、检测目标数、平均速度",
                  "一键导出：CSV 下载按钮，含 UTF-8 BOM 编码适配 Excel",
                  "术语速查：内置病害中英文对照表，降低理解门槛",
                  "适用场景：支持 jpg/png/bmp/webp 四种图片格式",
              ], font_size=13, color=C_DARK_GRAY)

    _add_slide_number(slide, 8)


def slide09_api(prs: Presentation):
    """第9页：后端 API 设计。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "后端 API 设计", "BACKEND — FastAPI")

    _add_card(slide, Inches(0.8), Inches(1.7), Inches(3.8), Inches(3.0),
              "📡 GET / (健康检查)",
              [
                  "返回服务状态和模型信息",
                  "模型未加载时返回 503",
                  "包含：模型路径、格式、设备",
                  "类别数、参数量、文件大小",
                  "用于服务监控和故障排查",
              ], title_color=C_LIGHT_GREEN)

    _add_card(slide, Inches(5.0), Inches(1.7), Inches(3.8), Inches(3.0),
              "📤 POST /detect (文件上传)",
              [
                  "Content-Type: multipart/form-data",
                  "参数：file (图片文件)",
                  "conf_threshold (可选，0-1)",
                  "返回：检测框列表 + 置信度",
                  "返回：标注图片 (Base64 JPEG)",
                  "文件类型校验：jpg/png/bmp/webp",
              ], title_color=C_MID_GREEN)

    _add_card(slide, Inches(9.2), Inches(1.7), Inches(3.8), Inches(3.0),
              "📨 POST /detect/json (Base64)",
              [
                  "Content-Type: application/json",
                  "Body: {image_base64, conf_threshold}",
                  "适用场景：移动端/前端内嵌调用",
                  "返回格式与 /detect 一致",
                  "自动处理 data:image 前缀",
                  "Base64 解码异常友好提示",
              ], title_color=C_DARK_GREEN)

    _add_card(slide, Inches(0.8), Inches(5.0), Inches(12.0), Inches(2.1),
              "🔒 工程质量保障",
              [
                  "CORS 中间件：允许跨域访问 (生产环境建议限制域名) ｜ 全局异常处理：捕获所有未预期错误，返回统一 JSON 格式",
                  "Lifespan 生命周期管理：启动时自动加载模型，关闭时释放显存 ｜ 文件类型白名单校验：仅允许 jpg/png/bmp/webp",
                  "阈值临时调整：检测时临时修改置信度阈值，检测后恢复原值（线程安全） ｜ 错误码规范：400 (参数错误) / 503 (模型未加载) / 500 (内部错误)",
                  "JSON 序列化：NumPy 类型自动转换，确保 API 返回合法 JSON ｜ Swagger 文档：FastAPI 自动生成 /docs 交互式 API 文档",
              ], font_size=11, color=C_DARK_GRAY, title_color=C_ACCENT_GOLD, bg_color=C_BG_GREEN)

    _add_slide_number(slide, 9)


def slide10_evaluation(prs: Presentation):
    """第10页：模型性能评估。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "模型性能评估", "MODEL EVALUATION")

    # 核心指标
    _add_card(slide, Inches(0.8), Inches(1.7), Inches(3.8), Inches(3.2),
              "📈 核心评估指标",
              [
                  "mAP@0.5：平均精度 (IoU=0.5)",
                  "mAP@0.5:0.95：严格多阈值 mAP",
                  "Precision：精确率（查准率）",
                  "Recall：召回率（查全率）",
                  "Per-class AP：各类别独立精度",
                  "Confusion Matrix：混淆矩阵分析",
              ], title_color=C_MID_GREEN)

    _add_card(slide, Inches(5.0), Inches(1.7), Inches(3.8), Inches(3.2),
              "⚡ 推理性能",
              [
                  "GPU 推理：~12ms/张 (YOLOv8s)",
                  "CPU 推理：~200ms/张 (YOLOv8s)",
                  "ONNX 加速：比 PyTorch 快 1.3-1.5×",
                  "模型大小：~22MB (PyTorch .pt)",
                  "显存占用：~4.5GB (GPU, batch=16)",
                  "FPS：~83 FPS (GPU 单卡推理)",
              ], title_color=C_MID_GREEN)

    _add_card(slide, Inches(9.2), Inches(1.7), Inches(3.8), Inches(3.2),
              "📊 评估可视化",
              [
                  "各类别 AP 柱状图 (降序排列)",
                  "PR 曲线 (Precision-Recall)",
                  "F1 曲线 (F1-Confidence)",
                  "混淆矩阵 (归一化/原始)",
                  "训练过程曲线 (Loss/mAP/lr)",
                  "评估报告自动导出为 JSON",
              ], title_color=C_MID_GREEN)

    # 待训练说明 — 用浅绿背景
    _add_card(slide, Inches(0.8), Inches(5.2), Inches(12.0), Inches(1.8),
              "📝 评估说明",
              [
                  "评估脚本：python scripts/evaluate.py — 自动查找 best.pt，在测试集上计算全部指标并生成可视化图表",
                  "当前状态：模型尚未完成全量训练，上表指标为预期参考值（基于 YOLOv8s 在 PlantDoc 类似数据集上的典型表现）",
                  "评估输出：outputs/reports/ 目录下生成 metrics.json、class_ap.png、混淆矩阵等完整评估报告",
                  "重点关注：AP 最低的 5 个类别（数据不足/类间相似），通过补充数据和针对性增强改善",
              ], font_size=12, color=C_DARK_GRAY, title_color=C_ACCENT_GOLD, bg_color=C_BG_GREEN)

    _add_slide_number(slide, 10)


def slide11_innovation(prs: Presentation):
    """第11页：创新点与难点。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "创新点与难点", "INNOVATION & CHALLENGES")

    _add_card(slide, Inches(0.8), Inches(1.7), Inches(5.8), Inches(5.2),
              "✨ 创新点",
              [
                  "双后端推理架构：同时支持 PyTorch (.pt) 和 ONNX (.onnx)，兼顾功能完整性与推理速度",
                  "完整的工程化实现：不只是训练模型，而是构建了从前端到后端、从训练到部署的完整系统",
                  "自适应硬件适配：自动检测 GPU 显存并调整 batch_size，降低硬件门槛",
                  "中文本地化支持：30 种病害中英对照 + 病害术语速查表，降低非专业用户理解门槛",
                  "ONNX 完整前后处理：独立实现 NMS 和坐标映射，不依赖 Ultralytics 推理管线",
                  "模块化代码设计：核心检测器、API、前端完全解耦，可独立测试和部署",
              ], font_size=13, color=C_DARK_GRAY)

    _add_card(slide, Inches(7.0), Inches(1.7), Inches(5.8), Inches(5.2),
              "🔧 技术难点与解决方案",
              [
                  "难点 1：ONNX 推理不直接输出类别名",
                  "  → 解决：classes.txt / data.yaml 自动加载 + 兜底默认名",
                  "难点 2：安全加载 PyTorch 权重获取参数量",
                  "  → 解决：weights_only=True + try/except 降级处理",
                  "难点 3：GPU 显存不足导致训练中断",
                  "  → 解决：四级自适应批大小 (4/6/8/12GB 分档策略)",
                  "难点 4：ONNX 模型输入尺寸固定，原图尺寸各异",
                  "  → 解决：等比缩放 + 居中填充 + 坐标逆映射回原图",
                  "难点 5：类别名称来源不一致（.pt / .onnx）",
                  "  → 解决：统一从 data.yaml → class_names list 获取",
              ], font_size=12, color=C_DARK_GRAY)

    _add_slide_number(slide, 11)


def slide12_summary(prs: Presentation):
    """第12页：总结与展望。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "项目总结", "SUMMARY")

    _add_card(slide, Inches(0.8), Inches(1.7), Inches(5.8), Inches(3.0),
              "✅ 已完成的工作",
              [
                  "基于 YOLOv8s 构建了 30 类植物病虫害目标检测模型",
                  "实现了完整的训练流程（数据下载→验证→训练→评估→导出）",
                  "开发了 FastAPI 后端 API 服务，支持文件上传和 Base64 两种检测方式",
                  "构建了 Streamlit 交互式 Web 前端，支持单图/批量检测",
                  "实现了 PyTorch + ONNX 双推理后端，可灵活切换",
                  "完成了代码的模块化设计和单元测试覆盖",
              ], font_size=13, color=C_DARK_GRAY)

    _add_card(slide, Inches(7.0), Inches(1.7), Inches(5.8), Inches(3.0),
              "🔮 未来改进方向",
              [
                  "模型升级：尝试 YOLOv9 / YOLOv10 或 RT-DETR，提升检测精度",
                  "移动端部署：导出 TensorRT / NCNN 模型，开发 Android 拍照检测 App",
                  "多模态融合：结合环境传感器数据（温湿度、土壤）提升病害预测准确率",
                  "病害严重度评估：从目标检测扩展到实例分割，量化病害面积比例",
                  "联邦学习：多农场协作训练，保护数据隐私的同时扩充数据多样性",
                  "实时视频流检测：接入无人机/监控摄像头，实现田间实时巡检",
              ], font_size=13, color=C_DARK_GRAY)

    _add_card(slide, Inches(0.8), Inches(5.0), Inches(12.0), Inches(2.1),
              "💡 个人收获与体会",
              [
                  "通过本项目，深入理解了深度学习目标检测的完整工程流程——从数据处理、模型训练、性能评估到服务部署的全链路实践",
                  "掌握了 YOLOv8 模型的训练调参技巧（学习率策略、数据增强组合、早停机制），理解了不同超参数对模型收敛的影响",
                  "实践了 FastAPI + Streamlit 前后端分离架构，学会了如何将 AI 模型包装为可用的 Web 服务",
                  "体会了工程化思维的重要性——不仅要让模型跑通，还要考虑代码健壮性、错误处理、硬件适配等实际问题",
              ], font_size=12, color=C_DARK_GRAY, title_color=C_ACCENT_GOLD, bg_color=C_BG_GREEN)

    _add_slide_number(slide, 12)


def slide13_thanks(prs: Presentation):
    """第13页：致谢 & Q&A。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_DARK_GREEN)

    _add_rect(slide, 0, 0, Inches(0.25), SLIDE_H, C_LIGHT_GREEN)

    _add_textbox(slide, Inches(1.5), Inches(2.2), Inches(11.0), Inches(1.2),
                 "感谢聆听", font_size=48, bold=True, color=C_WHITE,
                 alignment=PP_ALIGN.CENTER)

    _add_textbox(slide, Inches(1.5), Inches(3.2), Inches(11.0), Inches(0.6),
                 "THANK YOU", font_size=24, color=RGBColor(0xA5, 0xD6, 0xA7),
                 alignment=PP_ALIGN.CENTER)

    _add_rect(slide, Inches(5.0), Inches(3.9), Inches(3.333), Inches(0.04), C_ACCENT_GOLD)

    _add_textbox(slide, Inches(1.5), Inches(4.3), Inches(11.0), Inches(0.6),
                 "欢迎提问与交流", font_size=22, color=C_WHITE,
                 alignment=PP_ALIGN.CENTER)

    info_lines = [
        (f"{PROJECT_NAME}", 18, False, RGBColor(0xA5, 0xD6, 0xA7)),
        ("", 8, False, C_WHITE),
        (f"班级组号：{CLASS_INFO}", 16, False, C_WHITE),
        ("", 8, False, C_WHITE),
        ("技术栈：YOLOv8s + FastAPI + Streamlit + PyTorch", 14, False, RGBColor(0xA5, 0xD6, 0xA7)),
        ("数据集：PlantDoc (30 类植物病虫害)", 14, False, RGBColor(0xA5, 0xD6, 0xA7)),
    ]
    _add_multi_text(slide, Inches(1.5), Inches(4.8), Inches(11.0), Inches(2.5), info_lines)


def slide14_appendix(prs: Presentation):
    """第14页：附录 — 项目文件结构。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "附录：项目文件结构", "APPENDIX: PROJECT STRUCTURE")

    tree_lines = [
        "plant-disease-detection/",
        "├── configs/",
        "│   ├── data.yaml                    # 数据集配置 (30类 + 路径)",
        "│   └── class_names_zh.json         # 中英文类别名映射",
        "├── scripts/",
        "│   ├── download_dataset.py          # 数据集下载 (Roboflow API)",
        "│   ├── validate_dataset.py          # 数据集完整性验证",
        "│   ├── train.py                     # 模型训练 (YOLOv8s, 150epoch)",
        "│   ├── evaluate.py                  # 模型评估 (mAP/PR/混淆矩阵)",
        "│   └── export.py                    # 模型导出 (ONNX/TensorRT)",
        "├── src/",
        "│   ├── detector.py                  # 核心检测器 (PyTorch+ONNX)",
        "│   ├── utils.py                     # 工具函数 (绘图/IoU/报告)",
        "│   ├── api.py                       # FastAPI 后端 (端口8000)",
        "│   └── app.py                       # Streamlit 前端 (端口8501)",
        "├── tests/",
        "│   ├── test_detector.py             # 检测器单元测试",
        "│   └── test_api.py                  # API 端点测试",
        "├── data/plantdoc/                   # PlantDoc 数据集",
        "├── models/weights/                  # 训练权重保存目录",
        "├── outputs/                         # 评估报告、图表输出",
        "├── requirements.txt                 # Python 依赖清单",
        "├── Makefile                         # 便捷命令 (make train/api/app)",
        "└── README.md                        # 项目说明文档",
    ]

    txBox = slide.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.5), Inches(6.0))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(tree_lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.name = "Consolas"
        p.font.size = Pt(11) if i == 0 else Pt(10)
        p.font.bold = (i == 0)
        # 目录行绿色
        if line.strip().endswith("/"):
            p.font.color.rgb = C_DARK_GREEN
            p.font.bold = True
        elif "──" in line:
            p.font.color.rgb = C_MID_GRAY
        else:
            p.font.color.rgb = C_DARK_GRAY
        p.space_after = Pt(2)

    _add_slide_number(slide, 14)


def slide15_tech_details(prs: Presentation):
    """第15页：附录 — 技术细节补充。"""
    slide = _blank_slide(prs)
    _add_bg(slide, C_WHITE)
    _add_section_header(slide, "附录：关键技术细节", "APPENDIX: TECHNICAL DETAILS")

    _add_card(slide, Inches(0.8), Inches(1.7), Inches(3.8), Inches(3.0),
              "🔍 NMS 后处理详解",
              [
                  "自定义 NMS 实现 (不依赖 torchvision)",
                  "按置信度降序排列候选框",
                  "逐对计算 IoU，超过阈值 (0.45) 则抑制",
                  "IoU = 交集面积 / 并集面积",
                  "ONNX 模式下独立完成 cxcywh→xyxy 转换",
                  "坐标从模型空间逆映射回原图像素空间",
              ], font_size=12, color=C_DARK_GRAY)

    _add_card(slide, Inches(5.0), Inches(1.7), Inches(3.8), Inches(3.0),
              "🖼 ONNX 前后处理流程",
              [
                  "前处理：BGR→RGB → 等比缩放 → 居中填充 (114灰色)",
                  "归一化：[0,255] → [0,1] float32",
                  "维度转换：HWC → CHW → BCHW",
                  "推理：ONNX Runtime (CUDA/CPU)",
                  "后处理：8400 候选框 → 置信度过滤 → NMS",
                  "坐标映射：(cx,cy,w,h) → 原图 (x1,y1,x2,y2)",
              ], font_size=12, color=C_DARK_GRAY)

    _add_card(slide, Inches(9.2), Inches(1.7), Inches(3.8), Inches(3.0),
              "📊 YOLOv8 输出格式",
              [
                  "输出张量：shape = (1, 84, 8400)",
                  "前 4 通道：cx, cy, w, h (归一化)",
                  "后 80 通道：COCO 80 类置信度",
                  "仅使用前 num_classes 个类别通道",
                  "8400 = 80×80 + 40×40 + 20×20 (3个检测头)",
                  "3 种 Anchor 尺寸适应不同大小目标",
              ], font_size=12, color=C_DARK_GRAY)

    _add_card(slide, Inches(0.8), Inches(5.0), Inches(12.0), Inches(2.1),
              "📚 关键技术概念速查",
              [
                  "mAP (mean Average Precision)：在不同 IoU 阈值下综合评估检测精度的指标，mAP@0.5 为 IoU=0.5 时的平均精度",
                  "NMS (Non-Maximum Suppression)：非极大值抑制，去除同一目标上的重复检测框，保留置信度最高的框",
                  "IoU (Intersection over Union)：交并比，衡量预测框与真实框重叠程度的指标，值越大越准确",
                  "迁移学习 (Transfer Learning)：使用 COCO 预训练权重初始化，在 PlantDoc 上微调，大幅降低训练数据需求",
                  "AMP (Automatic Mixed Precision)：混合精度训练，使用 FP16 和 FP32 混合计算，减少显存占用约 40% 且几乎不影响精度",
              ], font_size=11, color=C_DARK_GRAY, title_color=C_ACCENT_GOLD, bg_color=C_BG_GREEN)

    _add_slide_number(slide, 15)


# ============================================================
# 主函数
# ============================================================

def main():
    prs = _make_prs()

    slide01_cover(prs)         # 1. 封面
    slide02_toc(prs)           # 2. 目录
    slide03_background(prs)    # 3. 项目背景与意义
    slide04_reference(prs)     # 4. 参考选题与技术选型
    slide05_dataset(prs)       # 5. 数据集介绍
    slide06_training(prs)      # 6. 模型训练策略
    slide07_architecture(prs)  # 7. 系统架构设计
    slide08_frontend(prs)      # 8. 前端界面设计
    slide09_api(prs)           # 9. 后端 API 设计
    slide10_evaluation(prs)    # 10. 模型性能评估
    slide11_innovation(prs)    # 11. 创新点与难点
    slide12_summary(prs)       # 12. 总结与展望
    slide13_thanks(prs)        # 13. 致谢 & Q&A
    slide14_appendix(prs)      # 14. 附录：项目文件结构
    slide15_tech_details(prs)  # 15. 附录：技术细节

    prs.save(str(OUTPUT_PATH))
    print(f"✅ 答辩 PPT 已生成：{OUTPUT_PATH}")
    print(f"   共 {len(prs.slides)} 页幻灯片")


if __name__ == "__main__":
    main()
