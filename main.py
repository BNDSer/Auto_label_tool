import sys
import os
import json
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QListWidget, QFileDialog, QMessageBox,
                             QInputDialog, QSpinBox, QTreeWidget, QTreeWidgetItem, QSplitter,
                             QProgressBar, QStatusBar, QToolBar, QAction, QDockWidget, QComboBox, QGridLayout)
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont, QIcon, QCursor, QBrush
from PyQt5.QtCore import Qt, QPoint, QRect, QSize
import cv2
import threading
import shutil
import tempfile
from pathlib import Path
from PyQt5.QtCore import QTimer
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except Exception:
    ULTRALYTICS_AVAILABLE = False


class PreprocessingWindow(QMainWindow):
    """预处理窗口：图像裁切和坐标转换"""
    def __init__(self, image_dir, labels_dir, categories, parent=None):
        super().__init__(parent)
        self.image_dir = image_dir
        self.labels_dir = labels_dir
        self.categories = categories
        self.output_size = 640  # 默认输出尺寸
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("图像预处理 - 裁切与坐标转换")
        self.setGeometry(200, 200, 600, 500)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # 标题
        title = QLabel("图像裁切预处理")
        title.setFont(QFont("Arial", 16, QFont.Bold))
        layout.addWidget(title)

        # 说明
        info = QLabel(
            "功能说明：\n"
            "• 将长方形图片裁切成正方形\n"
            "• 保证标注物体尽可能在正方形中心\n"
            "• 自动转换标注坐标到新坐标系\n"
            "• 支持批量处理"
        )
        layout.addWidget(info)

        # 输出尺寸设置
        size_layout = QHBoxLayout()
        size_layout.addWidget(QLabel("输出图像尺寸:"))
        self.spin_output_size = QSpinBox()
        self.spin_output_size.setRange(32, 2048)
        self.spin_output_size.setValue(640)
        self.spin_output_size.setSuffix(" x 640")
        self.spin_output_size.valueChanged.connect(self.update_output_size)
        size_layout.addWidget(self.spin_output_size)
        size_layout.addStretch()
        layout.addLayout(size_layout)

        # 当前目录信息
        self.lbl_info = QLabel(f"图像目录: {self.image_dir}\n标签目录: {self.labels_dir}")
        self.lbl_info.setWordWrap(True)
        layout.addWidget(self.lbl_info)

        # 进度条
        layout.addWidget(QLabel("处理进度:"))
        self.progress_bar = QProgressBar()
        layout.addWidget(self.progress_bar)

        # 日志输出
        layout.addWidget(QLabel("处理日志:"))
        self.log_text = QListWidget()
        layout.addWidget(self.log_text)

        # 数据集分割区域
        layout.addWidget(QLabel("=" * 50))
        layout.addWidget(QLabel("数据集分割"))

        # 分割比例设置
        ratio_layout = QHBoxLayout()

        train_layout = QVBoxLayout()
        train_layout.addWidget(QLabel("训练集比例(%):"))
        self.spin_train_ratio = QSpinBox()
        self.spin_train_ratio.setRange(0, 100)
        self.spin_train_ratio.setValue(70)
        self.spin_train_ratio.valueChanged.connect(self.update_ratios)
        train_layout.addWidget(self.spin_train_ratio)
        ratio_layout.addLayout(train_layout)

        val_layout = QVBoxLayout()
        val_layout.addWidget(QLabel("验证集比例(%):"))
        self.spin_val_ratio = QSpinBox()
        self.spin_val_ratio.setRange(0, 100)
        self.spin_val_ratio.setValue(20)
        self.spin_val_ratio.valueChanged.connect(self.update_ratios)
        val_layout.addWidget(self.spin_val_ratio)
        ratio_layout.addLayout(val_layout)

        test_layout = QVBoxLayout()
        test_layout.addWidget(QLabel("测试集比例(%):"))
        self.spin_test_ratio = QSpinBox()
        self.spin_test_ratio.setRange(0, 100)
        self.spin_test_ratio.setValue(10)
        self.spin_test_ratio.valueChanged.connect(self.update_ratios)
        test_layout.addWidget(self.spin_test_ratio)
        ratio_layout.addLayout(test_layout)

        layout.addLayout(ratio_layout)

        # 总比例显示
        self.lbl_total_ratio = QLabel("总比例: 100%")
        self.lbl_total_ratio.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.lbl_total_ratio)

        # 按钮
        btn_layout = QHBoxLayout()
        self.btn_crop = QPushButton("开始裁切")
        self.btn_crop.clicked.connect(self.start_crop)
        self.btn_crop.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
        btn_layout.addWidget(self.btn_crop)

        self.btn_split = QPushButton("数据集分割")
        self.btn_split.clicked.connect(self.split_dataset)
        self.btn_split.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold; padding: 10px;")
        btn_layout.addWidget(self.btn_split)

        self.btn_repair = QPushButton("数据集修复")
        self.btn_repair.clicked.connect(self.repair_dataset)
        self.btn_repair.setStyleSheet("background-color: #FF9800; color: white; font-weight: bold; padding: 10px;")
        btn_layout.addWidget(self.btn_repair)

        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.close)
        btn_layout.addWidget(self.btn_close)
        layout.addLayout(btn_layout)

    def update_output_size(self):
        self.output_size = self.spin_output_size.value()

    def update_ratios(self):
        """更新比例显示，确保总和为100%"""
        train = self.spin_train_ratio.value()
        val = self.spin_val_ratio.value()
        test = self.spin_test_ratio.value()
        total = train + val + test

        self.lbl_total_ratio.setText(f"总比例: {total}%")

        if total != 100:
            self.lbl_total_ratio.setStyleSheet("font-weight: bold; color: red;")
        else:
            self.lbl_total_ratio.setStyleSheet("font-weight: bold; color: green;")

    def log(self, message):
        """添加日志"""
        self.log_text.addItem(message)
        self.log_text.scrollToBottom()

    def start_crop(self):
        """开始裁切处理"""
        if not os.path.exists(self.image_dir):
            QMessageBox.warning(self, "错误", "图像目录不存在")
            return

        if not os.path.exists(self.labels_dir):
            QMessageBox.warning(self, "错误", "标签目录不存在")
            return

        # 创建输出目录
        output_base = Path(self.image_dir).parent
        images_output = output_base / "images_cropped"
        labels_output = output_base / "labels_cropped"

        images_output.mkdir(exist_ok=True)
        labels_output.mkdir(exist_ok=True)

        self.log(f"输出目录已创建:")
        self.log(f"  图像: {images_output}")
        self.log(f"  标签: {labels_output}")

        # 获取所有图像文件（排序以确保处理顺序一致）
        image_files = sorted([f for f in os.listdir(self.image_dir)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])

        if not image_files:
            QMessageBox.warning(self, "警告", "图像目录中没有找到图像文件")
            return

        self.log(f"找到 {len(image_files)} 个图像文件")
        self.progress_bar.setMaximum(len(image_files))
        self.progress_bar.setValue(0)

        # 处理每个图像
        success_count = 0
        skip_count = 0

        for idx, img_name in enumerate(image_files):
            try:
                # 读取图像
                img_path = os.path.join(self.image_dir, img_name)
                img = cv2.imread(img_path)

                if img is None:
                    self.log(f"✗ 跳过: {img_name} (无法读取)")
                    skip_count += 1
                    continue

                h, w = img.shape[:2]

                # 读取对应的标签文件
                label_name = Path(img_name).stem + ".txt"
                label_path = os.path.join(self.labels_dir, label_name)

                if not os.path.exists(label_path):
                    self.log(f"✗ 跳过: {img_name} (无标签文件)")
                    skip_count += 1
                    continue

                # 读取标注
                annotations = []
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            category_id = int(parts[0])
                            bbox = list(map(float, parts[1:5]))

                            # 新格式：17列，关键点格式为 x1 y1 v1 x2 y2 v2 x3 y3 v3 x4 y4 v4 (三元组)
                            # 提取关键点数据（从第6列开始）
                            kp_data = list(map(float, parts[5:])) if len(parts) > 5 else []

                            # 检测格式：三元组 (x, y, v) 还是成对 (x, y)
                            if len(kp_data) % 3 == 0:
                                # 三元组格式 (x, y, v) - 新标准格式
                                # 转换为仅保留 x, y（v标志用于判断可见性）
                                keypoints = []
                                for i in range(0, len(kp_data), 3):
                                    if i + 2 < len(kp_data):
                                        x, y, v = kp_data[i], kp_data[i+1], kp_data[i+2]
                                        # 只保留 x, y 坐标（用于后续处理）
                                        # 如果 v=0（不可见），坐标设为 0
                                        if v > 0:
                                            keypoints.extend([x, y])
                                        else:
                                            keypoints.extend([0.0, 0.0])
                            elif len(kp_data) % 2 == 0:
                                # 成对格式 (x, y) - 旧格式，保持兼容
                                keypoints = kp_data
                            else:
                                # 格式错误，跳过
                                self.log(f"  ⚠ 警告: {img_name} 关键点格式错误，跳过该标注")
                                continue

                            annotations.append({
                                'category_id': category_id,
                                'bbox': bbox,
                                'keypoints': keypoints  # 现在是 [x1, y1, x2, y2, ...] 格式
                            })

                            # 【调试】输出第一张图片的标注信息
                            if idx == 0:
                                self.log(f"  标注{len(annotations)-1}: 类别{category_id}, {len(keypoints)//2}个关键点")

                if not annotations:
                    self.log(f"✗ 跳过: {img_name} (无有效标注)")
                    skip_count += 1
                    continue

                # 计算包含所有关键点的最小边界框和几何中心
                epsilon = 1e-6
                all_keypoints = []
                for ann in annotations:
                    keypoints = ann['keypoints']
                    for i in range(0, len(keypoints), 2):
                        if i + 1 < len(keypoints):
                            x, y = keypoints[i], keypoints[i+1]
                            if x > epsilon and y > epsilon:
                                all_keypoints.append((x * w, y * h))

                if not all_keypoints:
                    # 如果没有可见关键点，使用原图最大正方形（居中）
                    crop_size = min(w, h)
                    crop_x = (w - crop_size) // 2
                    crop_y = (h - crop_size) // 2
                    rect_w = rect_h = crop_size
                    pad_left = pad_right = pad_top = pad_bottom = 0
                else:
                    # 计算包含所有关键点的边界框
                    min_x = min(p[0] for p in all_keypoints)
                    max_x = max(p[0] for p in all_keypoints)
                    min_y = min(p[1] for p in all_keypoints)
                    max_y = max(p[1] for p in all_keypoints)

                    # 计算所有物体中心的平均几何中心
                    center_x = (min_x + max_x) / 2
                    center_y = (min_y + max_y) / 2

                    # 策略：优先尝试使用最大正方形
                    max_square_size = min(w, h)

                    # 尝试以几何中心为中心放置正方形
                    candidate_x = center_x - max_square_size / 2
                    candidate_y = center_y - max_square_size / 2

                    # 调整到图像边界内
                    candidate_x = max(0, min(candidate_x, w - max_square_size))
                    candidate_y = max(0, min(candidate_y, h - max_square_size))

                    # 检查所有关键点是否在正方形内
                    can_use_square = True
                    for px, py in all_keypoints:
                        if px < candidate_x or px > candidate_x + max_square_size or \
                           py < candidate_y or py > candidate_y + max_square_size:
                            can_use_square = False
                            break

                    if can_use_square:
                        # 可以使用正方形，不需要黑边
                        crop_x = int(candidate_x)
                        crop_y = int(candidate_y)
                        rect_w = rect_h = max_square_size
                        pad_left = pad_right = pad_top = pad_bottom = 0
                        self.log(f"  裁切正方形: {rect_w}×{rect_h}")
                    else:
                        # 不能使用正方形，需要保留长方形区域 + 黑边
                        if w >= h:
                            # 横向长方形，使用全高，宽度可能需要扩展
                            rect_h = h
                            rect_w = h  # 先尝试正方形

                            # 计算裁切位置（居中于关键点中心）
                            crop_x = int(center_x - rect_w / 2)
                            crop_y = 0

                            # 调整x到边界内
                            if crop_x < 0:
                                crop_x = 0
                            elif crop_x + rect_w > w:
                                crop_x = w - rect_w

                            # 检查是否需要扩展宽度以包含所有关键点
                            if min_x < crop_x:
                                # 需要向左扩展
                                extend_left = int(crop_x - min_x)
                                crop_x = int(min_x)
                                rect_w += extend_left
                            if max_x > crop_x + rect_w:
                                # 需要向右扩展
                                extend_right = int(max_x - (crop_x + rect_w))
                                rect_w += extend_right

                            # 计算左右黑边使其成为正方形
                            final_square_size = max(rect_w, rect_h)
                            pad_left = pad_right = (final_square_size - rect_w) // 2
                            pad_top = pad_bottom = (final_square_size - rect_h) // 2

                            self.log(f"  裁切长方形: {rect_w}×{rect_h}, 黑边: 左{pad_left} 右{pad_right}")
                        else:
                            # 纵向长方形，使用全宽，高度可能需要扩展
                            rect_w = w
                            rect_h = w  # 先尝试正方形

                            # 计算裁切位置（居中于关键点中心）
                            crop_x = 0
                            crop_y = int(center_y - rect_h / 2)

                            # 调整y到边界内
                            if crop_y < 0:
                                crop_y = 0
                            elif crop_y + rect_h > h:
                                crop_y = h - rect_h

                            # 检查是否需要扩展高度以包含所有关键点
                            if min_y < crop_y:
                                # 需要向上扩展
                                extend_top = int(crop_y - min_y)
                                crop_y = int(min_y)
                                rect_h += extend_top
                            if max_y > crop_y + rect_h:
                                # 需要向下扩展
                                extend_bottom = int(max_y - (crop_y + rect_h))
                                rect_h += extend_bottom

                            # 计算上下黑边使其成为正方形
                            final_square_size = max(rect_w, rect_h)
                            pad_left = pad_right = (final_square_size - rect_w) // 2
                            pad_top = pad_bottom = (final_square_size - rect_h) // 2

                            self.log(f"  裁切长方形: {rect_w}×{rect_h}, 黑边: 上{pad_top} 下{pad_bottom}")

                # 执行裁切（从原图裁切长方形区域）
                cropped_img = img[crop_y:crop_y+rect_h, crop_x:crop_x+rect_w]

                # 添加黑边（如果需要）
                if pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0:
                    final_square_size = max(rect_w, rect_h) + pad_left + pad_right
                    # 创建黑色背景
                    padded_img = np.zeros((final_square_size, final_square_size, 3), dtype=np.uint8)

                    # 将裁切图像居中粘贴
                    paste_y = pad_top
                    paste_x = pad_left
                    padded_img[paste_y:paste_y+rect_h, paste_x:paste_x+rect_w] = cropped_img

                    img_to_resize = padded_img
                else:
                    img_to_resize = cropped_img
                    final_square_size = rect_w  # 应该等于rect_h

                # Resize到目标尺寸
                resized_img = cv2.resize(img_to_resize, (self.output_size, self.output_size))

                # 保存裁切后的图像
                output_img_path = images_output / img_name
                cv2.imwrite(str(output_img_path), resized_img)

                # 转换标注坐标并保存
                output_label_path = labels_output / label_name
                self.save_transformed_labels(annotations, crop_x, crop_y, final_square_size,
                                           w, h, self.output_size, output_label_path,
                                           pad_left, pad_top)

                success_count += 1
                self.log(f"✓ 成功: {img_name}")
                self.progress_bar.setValue(idx + 1)

            except Exception as e:
                self.log(f"✗ 错误: {img_name} - {str(e)}")
                skip_count += 1

        # 完成提示
        self.log("=" * 50)
        self.log(f"处理完成!")
        self.log(f"成功: {success_count} 个")
        self.log(f"跳过: {skip_count} 个")
        self.log(f"总计: {len(image_files)} 个")

        QMessageBox.information(self, "完成",
                               f"裁切处理完成!\n\n"
                               f"成功: {success_count} 个\n"
                               f"跳过: {skip_count} 个\n"
                               f"输出目录:\n"
                               f"  {images_output}\n"
                               f"  {labels_output}")

    def repair_dataset(self):
        """修复数据集：删除没有对应标签的图片和没有对应图片的标签"""
        # 确定数据源（优先使用裁切后的数据）
        output_base = Path(self.image_dir).parent
        images_dir = output_base / "images_cropped"
        labels_dir = output_base / "labels_cropped"

        if not images_dir.exists() or not labels_dir.exists():
            # 如果没有裁切数据，使用原始数据
            images_dir = Path(self.image_dir)
            labels_dir = Path(self.labels_dir)
            self.log("使用原始数据（未找到裁切数据）")

        if not images_dir.exists() or not labels_dir.exists():
            QMessageBox.warning(self, "错误", "未找到图像或标签数据")
            return

        # 确认操作
        reply = QMessageBox.question(self, "确认",
                                    "数据集修复将删除：\n"
                                    "• 没有对应标签的图片文件\n"
                                    "• 没有对应图片的标签文件\n\n"
                                    "此操作不可恢复，是否继续？",
                                    QMessageBox.Yes | QMessageBox.No,
                                    QMessageBox.No)

        if reply == QMessageBox.No:
            return

        self.log("=" * 50)
        self.log("开始数据集修复...")

        # 获取所有图像文件
        image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
        image_files = {f: images_dir / f for f in os.listdir(images_dir)
                      if Path(f).suffix.lower() in image_extensions}

        # 获取所有标签文件
        label_files = {f: labels_dir / f for f in os.listdir(labels_dir)
                      if f.lower().endswith('.txt')}

        self.log(f"找到 {len(image_files)} 个图像文件")
        self.log(f"找到 {len(label_files)} 个标签文件")

        # 找出需要删除的文件
        images_to_delete = []
        labels_to_delete = []

        # 检查没有标签的图片
        for img_name, img_path in image_files.items():
            label_name = Path(img_name).stem + ".txt"
            if label_name not in label_files:
                images_to_delete.append(img_path)

        # 检查没有图片的标签
        for label_name, label_path in label_files.items():
            img_stem = Path(label_name).stem
            # 检查是否有对应的图片文件（多种格式）
            has_image = any(
                (img_stem + ext) in image_files
                for ext in image_extensions
            )
            if not has_image:
                labels_to_delete.append(label_path)

        # 删除文件
        deleted_images = 0
        deleted_labels = 0
        errors = 0

        self.progress_bar.setMaximum(len(images_to_delete) + len(labels_to_delete))
        self.progress_bar.setValue(0)

        # 删除没有标签的图片
        for img_path in images_to_delete:
            try:
                img_path.unlink()
                self.log(f"✓ 删除图片: {img_path.name}")
                deleted_images += 1
            except Exception as e:
                self.log(f"✗ 删除失败: {img_path.name} - {str(e)}")
                errors += 1
            self.progress_bar.setValue(deleted_images + deleted_labels)

        # 删除没有图片的标签
        for label_path in labels_to_delete:
            try:
                label_path.unlink()
                self.log(f"✓ 删除标签: {label_path.name}")
                deleted_labels += 1
            except Exception as e:
                self.log(f"✗ 删除失败: {label_path.name} - {str(e)}")
                errors += 1
            self.progress_bar.setValue(deleted_images + deleted_labels)

        # 完成提示
        self.log("=" * 50)
        self.log(f"数据集修复完成!")
        self.log(f"删除图片: {deleted_images} 个")
        self.log(f"删除标签: {deleted_labels} 个")
        if errors > 0:
            self.log(f"删除失败: {errors} 个")

        QMessageBox.information(self, "完成",
                              f"数据集修复完成!\n\n"
                              f"删除图片: {deleted_images} 个\n"
                              f"删除标签: {deleted_labels} 个\n"
                              + (f"删除失败: {errors} 个\n" if errors > 0 else ""))

    def split_dataset(self):
        """分割数据集为训练集、验证集和测试集"""
        # 检查比例
        train_ratio = self.spin_train_ratio.value()
        val_ratio = self.spin_val_ratio.value()
        test_ratio = self.spin_test_ratio.value()
        total = train_ratio + val_ratio + test_ratio

        if total != 100:
            QMessageBox.warning(self, "错误", f"比例总和必须为100%，当前为{total}%")
            return

        # 确定数据源（优先使用裁切后的数据）
        output_base = Path(self.image_dir).parent
        images_source = output_base / "images_cropped"
        labels_source = output_base / "labels_cropped"

        if not images_source.exists() or not labels_source.exists():
            # 如果没有裁切数据，使用原始数据
            images_source = Path(self.image_dir)
            labels_source = Path(self.labels_dir)
            self.log("使用原始数据（未找到裁切数据）")

        if not images_source.exists() or not labels_source.exists():
            QMessageBox.warning(self, "错误", "未找到图像或标签数据")
            return

        # 获取所有图像文件
        image_files = sorted([f for f in os.listdir(images_source)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])

        if not image_files:
            QMessageBox.warning(self, "警告", "没有找到图像文件")
            return

        # 随机打乱文件列表
        import random
        random.shuffle(image_files)

        self.log(f"找到 {len(image_files)} 个图像文件")
        self.log(f"分割比例: 训练{train_ratio}% 验证{val_ratio}% 测试{test_ratio}%")

        # 计算分割点
        total_count = len(image_files)
        train_count = int(total_count * train_ratio / 100)
        val_count = int(total_count * val_ratio / 100)
        test_count = total_count - train_count - val_count

        self.log(f"文件数量: 训练{train_count} 验证{val_count} 测试{test_count}")

        # 分割文件列表
        train_files = image_files[:train_count]
        val_files = image_files[train_count:train_count + val_count]
        test_files = image_files[train_count + val_count:]

        # 找到可用的数据集序号
        dataset_num = 1
        while True:
            dataset_dir = output_base / f"Dataset_{dataset_num}"
            if not dataset_dir.exists():
                break
            dataset_num += 1

        dataset_dir = output_base / f"Dataset_{dataset_num}"
        self.log(f"创建数据集目录: {dataset_dir}")

        # 创建目录结构
        splits = []
        if train_count > 0:
            train_img_dir = dataset_dir / "train" / "images"
            train_lbl_dir = dataset_dir / "train" / "labels"
            train_img_dir.mkdir(parents=True, exist_ok=True)
            train_lbl_dir.mkdir(parents=True, exist_ok=True)
            splits.append(("train", train_files, train_img_dir, train_lbl_dir))

        if val_count > 0:
            val_img_dir = dataset_dir / "valid" / "images"
            val_lbl_dir = dataset_dir / "valid" / "labels"
            val_img_dir.mkdir(parents=True, exist_ok=True)
            val_lbl_dir.mkdir(parents=True, exist_ok=True)
            splits.append(("valid", val_files, val_img_dir, val_lbl_dir))

        if test_count > 0:
            test_img_dir = dataset_dir / "test" / "images"
            test_lbl_dir = dataset_dir / "test" / "labels"
            test_img_dir.mkdir(parents=True, exist_ok=True)
            test_lbl_dir.mkdir(parents=True, exist_ok=True)
            splits.append(("test", test_files, test_img_dir, test_lbl_dir))

        # 复制文件
        self.progress_bar.setMaximum(total_count)
        self.progress_bar.setValue(0)

        copied = 0
        for split_name, files, img_dir, lbl_dir in splits:
            self.log(f"处理 {split_name} 集...")
            for img_name in files:
                try:
                    # 复制图像
                    src_img = images_source / img_name
                    dst_img = img_dir / img_name
                    shutil.copy2(src_img, dst_img)

                    # 复制标签
                    label_name = Path(img_name).stem + ".txt"
                    src_label = labels_source / label_name
                    dst_label = lbl_dir / label_name

                    if src_label.exists():
                        shutil.copy2(src_label, dst_label)
                    else:
                        self.log(f"  ⚠ 警告: {label_name} 不存在")

                    copied += 1
                    self.progress_bar.setValue(copied)

                except Exception as e:
                    self.log(f"  ✗ 错误: {img_name} - {str(e)}")

        self.log(f"成功复制 {copied} 个文件")

        # 生成 data.yaml
        self.create_data_yaml(dataset_dir, train_count > 0, val_count > 0, test_count > 0)

        self.log("=" * 50)
        self.log(f"数据集分割完成!")
        self.log(f"数据集目录: {dataset_dir}")

        QMessageBox.information(self, "完成",
                              f"数据集分割完成!\n\n"
                              f"训练集: {train_count} 个\n"
                              f"验证集: {val_count} 个\n"
                              f"测试集: {test_count} 个\n\n"
                              f"数据集目录:\n{dataset_dir}")

    def create_data_yaml(self, dataset_dir, _has_train, _has_val, has_test):
        """创建 data.yaml 配置文件（关键点模型）

        通过扫描标签文件来确定实际的类别数量和关键点数量，
        而不是依赖传入的 categories 参数。
        """
        yaml_path = dataset_dir / "data.yaml"

        # 扫描所有标签文件以确定实际的类别信息
        category_info = {}  # {category_id: {"max_kp_count": N, "file_count": M}}

        # 扫描 train/val/test 的标签文件
        for split in ["train", "valid", "test"]:
            labels_dir = dataset_dir / split / "labels"
            if not labels_dir.exists():
                continue

            for label_file in labels_dir.glob("*.txt"):
                try:
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) < 5:
                                continue

                            category_id = int(parts[0])

                            # 计算该标签的关键点数量
                            # 格式：class_id + bbox(4) + keypoints(N*3)
                            # 每个关键点3个值：x, y, visibility
                            kp_count = (len(parts) - 5) // 3

                            if category_id not in category_info:
                                category_info[category_id] = {
                                    "max_kp_count": kp_count,
                                    "file_count": 1
                                }
                            else:
                                # 记录最大关键点数量
                                category_info[category_id]["max_kp_count"] = max(
                                    category_info[category_id]["max_kp_count"],
                                    kp_count
                                )
                                category_info[category_id]["file_count"] += 1
                except Exception as e:
                    self.log(f"  ⚠ 警告: 扫描 {label_file.name} 时出错: {e}")
                    continue

        if not category_info:
            self.log("  ⚠ 警告: 未找到任何有效的标签文件，使用默认配置")
            nc = 1
            names = ["class 0"]
            nk = 4
        else:
            # 按类别ID排序
            sorted_ids = sorted(category_info.keys())

            # 确定最大类别ID
            max_id = max(sorted_ids)

            # 检查是否是RM模式（16个类别且以B1开头）
            is_rm_mode = (
                len(self.categories) == 16 and
                len(self.categories) > 0 and
                self.categories[0]["name"] == "B1"
            )

            if is_rm_mode:
                # RM模式：使用代码中定义的顺序（与已标注数据一致）
                # 顺序：0:B1, 1:B2, 2:B3, 3:B4, 4:BG, 5:BO, 6:BD, 7:BB, 8:R1, 9:R2, 10:R3, 11:R4, 12:RG, 13:RO, 14:RD, 15:RB
                rm_names = [
                    "B1", "B2", "B3", "B4", "BG",      # 0-4: 蓝队英雄和哨兵
                    "BO", "BD", "BB",                   # 5-7: 蓝队前哨、无人机、基地
                    "R1", "R2", "R3", "R4", "RG",      # 8-12: 红队英雄和哨兵
                    "RO", "RD", "RB"                    # 13-15: 红队前哨、无人机、基地
                ]
                # 创建完整的名称列表（按类别ID索引）
                names_dict = {i: rm_names[i] for i in range(16)}
                self.log("  检测到RM模式，使用标准RM类别顺序")
                self.log("  RM类别顺序: 0:B1, 1:B2, 2:B3, 3:B4, 4:BG, 5:BO, 6:BD, 7:BB, 8:R1, 9:R2, 10:R3, 11:R4, 12:RG, 13:RO, 14:RD, 15:RB")
            else:
                # 非RM模式：使用用户自定义的类别名称
                names_dict = {}
                for cid in range(len(self.categories)):
                    names_dict[cid] = self.categories[cid]["name"]

            # 对于没有在categories中定义的类别ID，使用默认名称
            for cid in range(max_id + 1):
                if cid not in names_dict:
                    names_dict[cid] = f"class_{cid}"

            nc = max_id + 1

            # 创建按类别ID索引的名称列表
            names = [names_dict[cid] for cid in range(nc)]

            # 统计关键点数量（使用所有类别的最大值）
            nk = max(info["max_kp_count"] for info in category_info.values())

            # 输出扫描结果
            self.log(f"扫描结果:")
            self.log(f"  总类别数: {nc}")
            self.log(f"  关键点数量: {nk}")
            for cid in sorted_ids:
                info = category_info[cid]
                category_name = names_dict.get(cid, f"class_{cid}")
                self.log(f"  类别 {cid} ({category_name}): {info['file_count']} 个文件, {info['max_kp_count']} 个关键点")

        # 使用绝对路径
        train_path = (dataset_dir / "train" / "images").resolve()
        val_path = (dataset_dir / "valid" / "images").resolve()
        test_path = (dataset_dir / "test" / "images").resolve() if has_test else None

        # 构建 YAML 内容（兼容 YOLO v12 和 YOLO v8）
        # 检查是否是RM模式，添加类别索引说明
        if len(names) == 16 and names[0] == "B1":
            category_index_info = """
# RM模式类别索引说明（重要：与已标注数据的索引一致）:
# 0:B1(蓝1)  1:B2(蓝2)  2:B3(蓝3)  3:B4(蓝4)  4:BG(蓝哨)
# 5:BO(蓝前哨)  6:BD(蓝无人机)  7:BB(蓝基地)
# 8:R1(红1)  9:R2(红2)  10:R3(红3)  11:R4(红4)  12:RG(红哨)
# 13:RO(红前哨)  14:RD(红无人机)  15:RB(红基地)
"""
        else:
            category_index_info = "\n"

        yaml_content = f"""# YOLO 数据集配置文件（关键点/姿态估计模型）
# 兼容 YOLO v12 和 YOLO v8
# 自动生成于数据集分割（通过扫描标签文件确定类别和关键点数量）
{category_index_info}
# 数据集路径（绝对路径）
train: {train_path}
val: {val_path}
{f"test: {test_path}" if test_path else "# test: test/images  # 测试集（未设置）"}

# 类别数量
nc: {nc}

# 类别名称
names: {names}

# 关键点配置（用于姿态估计模型）
# 格式: [关键点数量, 每个关键点的维度（x,y,confidence）]
kpt_shape: [{nk}, 3]

# 其他说明
# - 本数据集用于关键点检测/姿态估计任务
# - 训练时使用: yolo pose train data={yaml_path} model=yolov8n-pose.pt epochs=100
# - 或 YOLO v12: yolo pose train data={yaml_path} model=yolo12n-pose.pt epochs=100
"""

        # 写入文件
        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)

        self.log(f"✓ 已创建配置文件: {yaml_path}")
        self.log(f"  类别数量: {nc}")
        self.log(f"  关键点数量: {nk}")

    def save_transformed_labels(self, annotations, crop_x, crop_y, final_square_size,
                               orig_w, orig_h, _output_size, output_path,
                               pad_left=0, pad_top=0):
        """
        转换并保存标注坐标到标准YOLOv8格式（17列）

        输出格式：
        - 第1列：类别ID (class_id)
        - 第2-5列：边界框 (x_center, y_center, width, height)，归一化到[0,1]
        - 第6-17列：4个关键点，每个3个值 (x, y, visibility)
          - x: 关键点x坐标（归一化）
          - y: 关键点y坐标（归一化）
          - visibility: 可见性标志 (2=可见, 1=遮挡, 0=不可见)

        总计：1 + 4 + (4×3) = 17列

        处理流程：
        1. 从原图裁切出长方形区域（包含所有关键点）
        2. 如果长方形不是正方形，添加黑边使其成为正方形
        3. 将正方形缩放到 output_size × output_size（如640×640）
        4. 坐标转换：

        步骤1：原像素坐标 -> 裁切后像素坐标
            cropped_pixel_x = orig_pixel_x - crop_x
            cropped_pixel_y = orig_pixel_y - crop_y

        步骤2：裁切后像素坐标 -> 带黑边的像素坐标
            padded_pixel_x = cropped_pixel_x + pad_left
            padded_pixel_y = cropped_pixel_y + pad_top

        步骤3：带黑边的像素坐标 -> 归一化坐标
            norm_x = padded_pixel_x / final_square_size
            norm_y = padded_pixel_y / final_square_size

        注意：因为最终输出图像是正方形（640×640），而标签坐标是归一化的，
        所以不需要再考虑缩放因子，归一化坐标在 final_square_size×final_square_size 和
        output_size×output_size 中是相同的。
        """
        with open(output_path, 'w') as f:
            for ann in annotations:
                category_id = ann['category_id']
                keypoints = ann['keypoints']

                # 转换关键点坐标
                # keypoints 格式: [x1, y1, x2, y2, ...] (没有v标志)
                transformed_kps = []
                epsilon = 1e-6  # 添加容差值，避免浮点数精度问题

                for i in range(0, len(keypoints), 2):
                    if i + 1 < len(keypoints):
                        x, y = keypoints[i], keypoints[i+1]

                        # 排除不可见点（坐标为0,0）
                        if x > epsilon and y > epsilon:
                            # 转换到新坐标系
                            orig_pixel_x = x * orig_w
                            orig_pixel_y = y * orig_h

                            # 步骤1：原像素坐标 -> 裁切后像素坐标
                            cropped_pixel_x = orig_pixel_x - crop_x
                            cropped_pixel_y = orig_pixel_y - crop_y

                            # 步骤2：裁切后像素坐标 -> 带黑边的像素坐标
                            padded_pixel_x = cropped_pixel_x + pad_left
                            padded_pixel_y = cropped_pixel_y + pad_top

                            # 步骤3：归一化到 [0, 1]
                            norm_x = padded_pixel_x / final_square_size
                            norm_y = padded_pixel_y / final_square_size

                            # 检查是否在有效区域内（添加容差）
                            if -epsilon <= norm_x <= 1 + epsilon and -epsilon <= norm_y <= 1 + epsilon:
                                # 限制在 [0, 1] 范围内
                                norm_x = max(0.0, min(1.0, norm_x))
                                norm_y = max(0.0, min(1.0, norm_y))
                                # 可见关键点：x y 2
                                transformed_kps.extend([norm_x, norm_y, 2])
                            else:
                                # 如果点在有效区域外，标记为不可见
                                transformed_kps.extend([0.0, 0.0, 0])
                        else:
                            # 不可见点
                            transformed_kps.extend([0.0, 0.0, 0])

                # 计算新的bbox（基于转换后的可见关键点）
                visible_points = []
                for i in range(0, len(transformed_kps), 3):  # 每个关键点3个值: x y v
                    if i + 2 < len(transformed_kps):
                        x, y, v = transformed_kps[i], transformed_kps[i+1], transformed_kps[i+2]
                        if v > 0 and x > epsilon and y > epsilon:  # 可见且坐标有效
                            visible_points.append((x, y))

                if visible_points:
                    xs = [p[0] for p in visible_points]
                    ys = [p[1] for p in visible_points]

                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)

                    new_x_center = (x_min + x_max) / 2
                    new_y_center = (y_min + y_max) / 2
                    new_width = x_max - x_min
                    new_height = y_max - y_min

                    # 写入标签文件 (格式: class_id x_center y_center width height x1 y1 v1 x2 y2 v2 ...)
                    # 总共 17 列: 1 + 4 + (4个关键点 × 3个值)
                    f.write(f"{category_id} {new_x_center:.6f} {new_y_center:.6f} "
                           f"{new_width:.6f} {new_height:.6f}")

                    # 写入关键点 (x y v 格式，v=2可见，v=0不可见)
                    for kp in transformed_kps:
                        if isinstance(kp, int):  # visibility 标志
                            f.write(f" {kp}")
                        else:  # 坐标值
                            f.write(f" {kp:.6f}")

                    f.write("\n")


class KeypointAnnotationTool(QMainWindow):
    def __init__(self):
        super().__init__()
        self.keypoints_list = QListWidget(self)
        self.setWindowTitle("YOLOv8 Keypoints 标注工具")
        self.setGeometry(100, 100, 1400, 800)
        
        # 初始化变量
        self.image_dir = ""
        self.labels_dir = ""
        self.image_files = []
        self.current_image_index = -1
        self.current_image = None
        self.scale_factor = 1.0
        self.original_image = None

        # AI model path
        self.model_path = ""  # 用户选择的 .pt 模型路径
        
        # 标注数据
        self.annotations = []
        self.current_annotation = None
        self.selected_point_index = -1
        self.dragging = False
        
        # 类别和关键点配置（启动时为空，导入标签后自动扩展）
        self.categories = []
        self.current_category_id = 0

        # RM模式状态
        self.rm_mode_enabled = False
        self.categories_before_rm_mode = []  # 保存进入RM模式前的categories

        self.init_ui()
        
    def init_ui(self):
        # 创建中央窗口和主布局
        self.keypoints_list = QListWidget(self)
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # 左侧面板 - 文件浏览和类别管理
        left_dock = QDockWidget("文件浏览", self)
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        
        # 文件夹选择按钮
        self.btn_open_folder = QPushButton("打开图像文件夹")
        self.btn_open_folder.clicked.connect(self.open_image_folder)
        left_layout.addWidget(self.btn_open_folder)
        
        # 标签文件夹选择按钮
        self.btn_open_labels_folder = QPushButton("选择标签文件夹")
        self.btn_open_labels_folder.clicked.connect(self.open_labels_folder)
        left_layout.addWidget(self.btn_open_labels_folder)
        
        # 当前目录显示
        self.lbl_current_labels_dir = QLabel("未选择标签目录")
        left_layout.addWidget(self.lbl_current_labels_dir)

        # ===== 新增：模型选择与 AI 自动标注按钮 =====
        self.btn_select_model = QPushButton("选择 .pt 模型")
        self.btn_select_model.clicked.connect(self.select_model)
        left_layout.addWidget(self.btn_select_model)

        self.lbl_model_path = QLabel("未选择模型")
        left_layout.addWidget(self.lbl_model_path)

        self.btn_auto_annotate = QPushButton("AI 标注全部图像")
        self.btn_auto_annotate.clicked.connect(self.auto_annotate_all)
        left_layout.addWidget(self.btn_auto_annotate)
        # ============================================
        
        # 文件列表
        self.file_list = QListWidget()
        self.file_list.currentRowChanged.connect(self.load_image)
        left_layout.addWidget(QLabel("图像文件:"))
        left_layout.addWidget(self.file_list)
        
        # 标签操作按钮
        self.btn_load_labels = QPushButton("导入标签文件")
        self.btn_load_labels.clicked.connect(self.load_labels_for_current_image)
        left_layout.addWidget(self.btn_load_labels)

        self.btn_save_labels = QPushButton("保存标签文件")
        self.btn_save_labels.clicked.connect(self.save_annotations)
        left_layout.addWidget(self.btn_save_labels)

        # 【新增】扫描标签文件夹统计类别数量
        self.btn_scan_labels = QPushButton("扫描标签文件统计类别")
        self.btn_scan_labels.clicked.connect(self.scan_labels_for_categories)
        left_layout.addWidget(self.btn_scan_labels)
        
        # 类别选择
        left_layout.addWidget(QLabel("物体类别:"))
        self.category_combo = QComboBox()
        self.update_category_combo()
        self.category_combo.currentIndexChanged.connect(self.category_changed)
        left_layout.addWidget(self.category_combo)
        
        # 关键点列表
        left_layout.addWidget(QLabel("关键点列表:"))
        self.keypoints_list = QListWidget()
        left_layout.addWidget(self.keypoints_list)
        
        # 标注目标列表（支持多目标切换）
        left_layout.addWidget(QLabel("标注目标列表:"))
        self.annotation_list = QListWidget()
        self.annotation_list.currentRowChanged.connect(self.switch_annotation)
        left_layout.addWidget(self.annotation_list)
        
        # 删除无目标图片按钮
        self.btn_delete_no_target = QPushButton("删除无目标图片")
        self.btn_delete_no_target.clicked.connect(self.delete_images_without_targets)
        left_layout.addWidget(self.btn_delete_no_target)
        
        left_dock.setWidget(left_widget)
        self.addDockWidget(Qt.LeftDockWidgetArea, left_dock)
        
        # 中央图像显示区域
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setStyleSheet("border: 1px solid gray;")
        self.image_label.mousePressEvent = self.image_mouse_press
        self.image_label.mouseMoveEvent = self.image_mouse_move
        self.image_label.mouseReleaseEvent = self.image_mouse_release
        main_layout.addWidget(self.image_label)
        
        # 右侧面板 - 标注操作
        right_dock = QDockWidget("标注操作", self)
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        
        # 标注控制按钮
        self.btn_new_annotation = QPushButton("新建标注")
        self.btn_new_annotation.clicked.connect(self.start_new_annotation)
        right_layout.addWidget(self.btn_new_annotation)

        self.btn_save_annotations = QPushButton("保存标注")
        self.btn_save_annotations.clicked.connect(self.save_annotations)
        right_layout.addWidget(self.btn_save_annotations)

        # 【新增问题4】图片导航按钮（带自动保存功能）
        nav_layout = QHBoxLayout()
        self.btn_prev_image = QPushButton("← 上一张")
        self.btn_prev_image.clicked.connect(self.prev_image)
        nav_layout.addWidget(self.btn_prev_image)

        self.btn_next_image = QPushButton("下一张 →")
        self.btn_next_image.clicked.connect(self.next_image)
        nav_layout.addWidget(self.btn_next_image)
        right_layout.addLayout(nav_layout)

        self.btn_undo = QPushButton("撤销上一点")
        self.btn_undo.clicked.connect(self.undo_last_point_with_save)
        right_layout.addWidget(self.btn_undo)

        self.btn_clear = QPushButton("清除当前标注")
        self.btn_clear.clicked.connect(self.clear_current_annotation_with_save)
        right_layout.addWidget(self.btn_clear)

        self.btn_clear_all = QPushButton("删除所有标注")
        self.btn_clear_all.setStyleSheet("background-color: #ffcccc;")
        self.btn_clear_all.clicked.connect(self.clear_all_annotations_with_save)
        right_layout.addWidget(self.btn_clear_all)
        
        # 类别管理按钮
        right_layout.addWidget(QLabel("类别管理:"))
        self.category_list = QListWidget()
        self.category_list.setMaximumHeight(100)
        right_layout.addWidget(self.category_list)

        self.btn_add_category = QPushButton("添加新类别")
        self.btn_add_category.clicked.connect(self.add_new_category)
        right_layout.addWidget(self.btn_add_category)

        self.btn_edit_category = QPushButton("编辑当前类别")
        self.btn_edit_category.clicked.connect(self.edit_current_category)
        right_layout.addWidget(self.btn_edit_category)

        # RM模式按钮
        right_layout.addWidget(QLabel("---"))
        rm_layout = QHBoxLayout()
        self.btn_rm_mode = QPushButton("RM Mode")
        self.btn_rm_mode.setCheckable(True)
        self.btn_rm_mode.clicked.connect(self.toggle_rm_mode)
        rm_layout.addWidget(self.btn_rm_mode)

        self.btn_rm_info = QPushButton("Info")
        self.btn_rm_info.clicked.connect(self.show_rm_info)
        rm_layout.addWidget(self.btn_rm_info)
        right_layout.addLayout(rm_layout)

        # RM模式类别选择网格（2行8列）
        self.rm_category_grid_widget = QWidget()
        rm_grid_layout = QGridLayout()
        rm_grid_layout.setSpacing(2)
        self.rm_category_grid_widget.setLayout(rm_grid_layout)

        # 定义RM类别：前8个是蓝队，后8个是红队
        # 顺序：1,2,3,4,G,O,D,B
        rm_categories = [
            ("B1", 0, "blue"), ("B2", 1, "blue"), ("B3", 2, "blue"), ("B4", 3, "blue"),
            ("BG", 4, "blue"), ("BO", 5, "blue"), ("BD", 6, "blue"), ("BB", 7, "blue"),
            ("R1", 8, "red"), ("R2", 9, "red"), ("R3", 10, "red"), ("R4", 11, "red"),
            ("RG", 12, "red"), ("RO", 13, "red"), ("RD", 14, "red"), ("RB", 15, "red"),
        ]

        self.rm_category_buttons = []  # 保存按钮引用

        for idx, (name, cat_id, team) in enumerate(rm_categories):
            btn = QPushButton(name)
            btn.setFixedSize(35, 35)  # 固定大小
            btn.setCheckable(True)

            # 设置样式
            if team == "blue":
                btn.setStyleSheet("""
                    QPushButton {
                        background-color: #2196F3;
                        color: white;
                        border: 2px solid #1976D2;
                        border-radius: 4px;
                        font-weight: bold;
                        font-size: 11px;
                    }
                    QPushButton:checked {
                        background-color: #1565C0;
                        border: 2px solid #0D47A1;
                    }
                    QPushButton:hover {
                        background-color: #1E88E5;
                    }
                """)
            else:  # red
                btn.setStyleSheet("""
                    QPushButton {
                        background-color: #F44336;
                        color: white;
                        border: 2px solid #D32F2F;
                        border-radius: 4px;
                        font-weight: bold;
                        font-size: 11px;
                    }
                    QPushButton:checked {
                        background-color: #C62828;
                        border: 2px solid #B71C1C;
                    }
                    QPushButton:hover {
                        background-color: #E53935;
                    }
                """)

            # 计算行列（2行8列）
            row = idx // 8
            col = idx % 8

            rm_grid_layout.addWidget(btn, row, col)
            self.rm_category_buttons.append(btn)

            # 绑定点击事件
            btn.clicked.connect(lambda checked, c=cat_id, b=btn: self.on_rm_category_button_clicked(c, b))

        # 初始隐藏
        self.rm_category_grid_widget.setVisible(False)
        right_layout.addWidget(self.rm_category_grid_widget)

        # 预处理功能按钮
        right_layout.addWidget(QLabel("---"))
        self.btn_preprocessing = QPushButton("进入预处理")
        self.btn_preprocessing.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.btn_preprocessing.clicked.connect(self.open_preprocessing_window)
        right_layout.addWidget(self.btn_preprocessing)

        # 类别统计标签
        right_layout.addWidget(QLabel("---"))
        right_layout.addWidget(QLabel("类别统计:"))
        self.category_stats_label = QLabel("暂无标注")
        self.category_stats_label.setWordWrap(True)
        self.category_stats_label.setMinimumHeight(150)  # 设置最小高度
        self.category_stats_label.setAlignment(Qt.AlignTop)  # 文字顶部对齐
        self.category_stats_label.setStyleSheet("""
            QLabel {
                background-color: #f5f5f5;
                border: 1px solid #ddd;
                border-radius: 4px;
                padding: 8px;
                font-family: monospace;
                font-size: 11px;
            }
        """)
        right_layout.addWidget(self.category_stats_label)

        # 添加弹性空间，将统计推到底部
        right_layout.addStretch()

        right_dock.setWidget(right_widget)
        self.addDockWidget(Qt.RightDockWidgetArea, right_dock)
        
        # 状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")
        
        # 工具栏
        toolbar = QToolBar()
        self.addToolBar(toolbar)
        
        # 添加快捷键说明
        self.status_bar.showMessage("快捷键: S-保存 | N-新建标注 | U-撤销 | C-清除 | ←/→-切换图像")
    
    def open_labels_folder(self):
        """手动选择标签文件夹"""
        folder_path = QFileDialog.getExistingDirectory(self, "选择标签文件夹")
        if folder_path:
            self.labels_dir = folder_path
            self.lbl_current_labels_dir.setText(f"标签目录: {os.path.basename(folder_path)}")
            self.status_bar.showMessage(f"已选择标签目录: {folder_path}")
            # 更新统计信息
            self.update_category_stats()
    
    def get_labels_dir(self):
        """获取标签目录路径（优先使用手动选择的目录，否则自动创建与images同级的labels目录）"""
        if self.labels_dir:
            return self.labels_dir
        elif self.image_dir:
            # 如果没有手动选择标签目录，自动创建与images同级的labels目录
            # 支持多种命名模式：images, Images, image等
            image_dir_path = Path(self.image_dir)

            # 尝试替换images相关的目录名为labels
            labels_dir = None
            dir_name = image_dir_path.name

            # 检查是否包含images关键词（不区分大小写）
            if 'images' in dir_name.lower():
                # 将images部分替换为labels，保留其他部分
                labels_name = dir_name.lower().replace('images', 'labels')
                # 尝试保持原始大小写风格
                if dir_name[0].isupper():
                    labels_name = labels_name.capitalize()
                labels_dir = image_dir_path.parent / labels_name
            else:
                # 如果目录名不包含images，在同父目录下创建labels文件夹
                labels_dir = image_dir_path.parent / "labels"

            # 确保labels目录存在
            labels_dir = str(labels_dir)
            if not os.path.exists(labels_dir):
                os.makedirs(labels_dir)
                print(f"[DEBUG] 已自动创建labels目录: {labels_dir}")

            return labels_dir
        else:
            return ""
    
    def get_label_path(self, image_name):
        """根据图像文件名获取对应的标签文件路径"""
        if not image_name:
            return ""
        
        base_name = os.path.splitext(image_name)[0]
        labels_dir = self.get_labels_dir()
        if not labels_dir:
            return ""
        
        return os.path.join(labels_dir, f"{base_name}.txt")
    
    def update_category_combo(self):
        # 更新类别下拉框
        self.category_combo.clear()
        for category in self.categories:
            self.category_combo.addItem(category["name"])

        # 更新类别列表显示（如果category_list已创建）
        if hasattr(self, 'category_list'):
            self.category_list.clear()
            for i, category in enumerate(self.categories):
                kp_count = len(category["keypoints"])
                self.category_list.addItem(f"{i}: {category['name']} ({kp_count}个关键点)")

        self.update_keypoints_list()
    
    def category_changed(self, index):
        """切换类别时：更新当前类别、关键点列表，若存在当前标注则修改其类别并同步关键点个数"""
        self.current_category_id = index
        self.update_keypoints_list()

        # 【新增】同步更新RM网格按钮的选中状态
        if self.rm_mode_enabled and hasattr(self, 'rm_category_buttons'):
            for btn_idx, btn in enumerate(self.rm_category_buttons):
                btn.setChecked(btn_idx == index)

        # 如果当前有选中的标注，修改该标注的 category_id 并调整 keypoints 数量
        if self.current_annotation is not None and 0 <= index < len(self.categories):
            self.current_annotation["category_id"] = index
            needed = len(self.categories[index]["keypoints"])
            # 补齐或截断关键点列表
            kps = self.current_annotation.get("keypoints", [])
            while len(kps) < needed:
                kps.append([0.0, 0.0, 0])
            self.current_annotation["keypoints"] = kps[:needed]
            self.update_display()
            self.status_bar.showMessage(f"当前标注类别已设为: {self.categories[index]['name']}")
    
    def update_keypoints_list(self):
        """更新关键点列表，显示标注状态（✓=已标注，✗=未标注）"""
        self.keypoints_list.clear()
        if 0 <= self.current_category_id < len(self.categories):
            current_category = self.categories[self.current_category_id]
            for i, kp_name in enumerate(current_category["keypoints"]):
                # 检查当前标注中该关键点是否已标注
                status = "✗"  # 未标注
                if self.current_annotation and i < len(self.current_annotation["keypoints"]):
                    if self.current_annotation["keypoints"][i][2] > 0:
                        status = "✓"  # 已标注
                self.keypoints_list.addItem(f"{i}: {kp_name} [{status}]")

    def update_category_stats(self):
        """更新类别统计信息 - 扫描所有标签文件"""
        if not hasattr(self, 'category_stats_label'):
            return

        # 统计每个类别的标注数量
        category_counts = {}

        # 优先扫描标签目录中的所有文件
        labels_dir = self.get_labels_dir()
        if labels_dir and os.path.exists(labels_dir):
            try:
                label_files = list(Path(labels_dir).glob("*.txt"))
                for label_file in label_files:
                    try:
                        with open(label_file, 'r') as f:
                            for line in f:
                                parts = line.strip().split()
                                if len(parts) >= 1:
                                    cat_id = int(float(parts[0]))
                                    category_counts[cat_id] = category_counts.get(cat_id, 0) + 1
                    except Exception:
                        continue
            except Exception:
                pass

        # 如果标签目录为空或不存在，则统计当前图像的标注
        if not category_counts:
            for ann in self.annotations:
                cat_id = ann.get("category_id", 0)
                category_counts[cat_id] = category_counts.get(cat_id, 0) + 1

        # 构建统计文本
        if not self.categories:
            stats_text = "暂无类别定义"
        elif not category_counts:
            stats_text = "暂无标注"
        else:
            stats_lines = []
            total = 0

            # 按类别ID排序显示
            for cat_id in sorted(category_counts.keys()):
                count = category_counts[cat_id]
                total += count

                if 0 <= cat_id < len(self.categories):
                    cat_name = self.categories[cat_id]["name"]
                else:
                    cat_name = f"class_{cat_id}"

                stats_lines.append(f"{cat_name}: {count}")

            # 添加总计和当前图像标注数
            current_count = len(self.annotations)
            stats_lines.insert(0, f"总计: {total} (当前图: {current_count})")
            stats_text = "\n".join(stats_lines)

        self.category_stats_label.setText(stats_text)

    def open_image_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "选择图像文件夹")
        if folder_path:
            self.image_dir = folder_path
            # 获取图像文件并使用自然排序（按文件名中的数字正确排序）
            import re
            def natural_key(text):
                return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', text)]
            self.image_files = sorted([f for f in os.listdir(folder_path)
                                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))],
                                     key=natural_key)
            self.file_list.clear()
            self.file_list.addItems(self.image_files)
            if self.image_files:
                self.file_list.setCurrentRow(0)
            # 更新统计信息
            self.update_category_stats()
    
    def load_image(self, index, auto_save=True):
        """加载图像，可选择是否自动保存前一张图的标注"""
        # 自动保存前一张图的标注（如果有）
        # 【修复】添加索引边界检查，避免删除图片后保存时出错
        if (auto_save and self.current_image_index >= 0 and
            self.current_image_index < len(self.image_files) and self.annotations):
            self.save_annotations()

        if 0 <= index < len(self.image_files):
            self.current_image_index = index

            # 【修复问题1】在加载新图像前清空标注，避免显示前一张图的标注
            self.annotations = []
            self.current_annotation = None
            self.refresh_annotation_list()  # 清空标注目标列表
            self.update_category_stats()  # 更新统计信息

            image_path = os.path.join(self.image_dir, self.image_files[index])

            # 使用OpenCV读取图像（支持中文路径）
            # 使用 np.fromfile + cv2.imdecode 来避免中文路径问题
            try:
                img_array = np.fromfile(image_path, dtype=np.uint8)
                self.original_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                if self.original_image is None:
                    raise ValueError("图像解码失败")
            except Exception as e:
                QMessageBox.warning(self, "错误", f"无法加载图像: {image_path}\n错误: {str(e)}")
                return

            # 转换颜色空间（OpenCV是BGR，需要转RGB）
            image_rgb = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
            height, width, channel = image_rgb.shape
            bytes_per_line = 3 * width

            # 创建QImage并显示
            qt_image = QImage(image_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)

            # 缩放图像以适应标签大小
            self.current_image = pixmap
            self.display_image()

            # 自动加载对应的标注文件（如果存在）
            self.load_annotation_file()
    
    def display_image(self):
        if self.current_image:
            # 缩放图像以适应显示区域
            scaled_pixmap = self.current_image.scaled(
                self.image_label.size(), 
                Qt.KeepAspectRatio, 
                Qt.SmoothTransformation
            )
            self.image_label.setPixmap(scaled_pixmap)
            self.scale_factor = scaled_pixmap.width() / self.current_image.width()
            self.update_display()
    
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.display_image()

    def is_point_in_polygon(self, point, polygon_points):
        """判断点是否在多边形内部（射线法）"""
        x, y = point
        n = len(polygon_points)
        inside = False

        p1x, p1y = polygon_points[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon_points[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y

        return inside

    def image_mouse_press(self, event):
        if not self.current_image:
            return

        pos = event.pos()
        pixmap = self.image_label.pixmap()
        if not pixmap:
            return

        img_x = (self.image_label.width() - pixmap.width()) / 2
        img_y = (self.image_label.height() - pixmap.height()) / 2

        x_img = (pos.x() - img_x) / self.scale_factor
        y_img = (pos.y() - img_y) / self.scale_factor

        # 检查点击位置是否超出图像范围
        is_out_of_bounds = (
            x_img < 0 or
            x_img >= self.current_image.width() or
            y_img < 0 or
            y_img >= self.current_image.height()
        )

        # 如果没有当前标注对象，自动新建一个
        if not self.current_annotation:
            if 0 <= self.current_category_id < len(self.categories):
                self.start_new_annotation()
            else:
                return

        # 优先检查：是否点击了任意对象的任意关键点（支持跨对象选择和拖动）
        for ann_idx, annotation in enumerate(self.annotations):
            keypoints = annotation["keypoints"]
            for kp_idx, (x, y, v) in enumerate(keypoints):
                if v > 0:
                    kp_x = x * self.current_image.width()
                    kp_y = y * self.current_image.height()
                    dist = ((kp_x - x_img) ** 2 + (kp_y - y_img) ** 2) ** 0.5
                    if dist < 10:  # 10像素范围内
                        # 选中该对象和关键点
                        self.switch_annotation(ann_idx)
                        self.selected_point_index = kp_idx
                        self.dragging = True
                        return

        # 其次检查：是否点击了任意对象的封闭多边形内部
        for ann_idx, annotation in enumerate(self.annotations):
            category_id = annotation["category_id"]
            if 0 <= category_id < len(self.categories):
                total_keypoints = len(self.categories[category_id]["keypoints"])

                # 收集该对象的可见关键点
                visible_points = []
                for i, kp in enumerate(annotation["keypoints"]):
                    try:
                        x = float(kp[0])
                        y = float(kp[1])
                        visible = int(kp[2]) if len(kp) > 2 else 0
                    except Exception:
                        continue
                    if visible > 0:
                        x_pix = x * self.current_image.width()
                        y_pix = y * self.current_image.height()
                        visible_points.append((x_pix, y_pix))

                # 如果所有关键点都已标注（形成封闭多边形）
                if len(visible_points) == total_keypoints and total_keypoints >= 3:
                    if self.is_point_in_polygon((x_img, y_img), visible_points):
                        # 选中该对象
                        self.switch_annotation(ann_idx)
                        return

        # 如果没有点击到已有的对象或关键点，则添加新的关键点
        if event.button() == Qt.LeftButton:
            if self.current_annotation and 0 <= self.current_category_id < len(self.categories):
                current_category = self.categories[self.current_category_id]
                total_keypoints = len(current_category["keypoints"])

                # 找到第一个未标注的关键点
                for i in range(total_keypoints):
                    if i >= len(self.current_annotation["keypoints"]) or self.current_annotation["keypoints"][i][2] == 0:
                        # 确保关键点数组足够长
                        if i >= len(self.current_annotation["keypoints"]):
                            while len(self.current_annotation["keypoints"]) <= i:
                                self.current_annotation["keypoints"].append([0, 0, 0])

                        # 标注该点（如果超出范围则归零并设为不可见）
                        if is_out_of_bounds:
                            self.current_annotation["keypoints"][i] = [0, 0, 0]
                        else:
                            # 计算归一化坐标
                            norm_x = x_img / self.current_image.width()
                            norm_y = y_img / self.current_image.height()
                            self.current_annotation["keypoints"][i] = [
                                norm_x,
                                norm_y,
                                2  # visible=2 (已标注)
                            ]
                        self.selected_point_index = i

                        # 计算已标注的关键点数量
                        annotated_count = sum(1 for kp in self.current_annotation["keypoints"] if kp[2] > 0)
                        kp_name = current_category["keypoints"][i]

                        # 显示进度信息
                        if annotated_count < total_keypoints:
                            self.status_bar.showMessage(
                                f"已标注关键点 {i} ({kp_name}): {annotated_count}/{total_keypoints}，继续点击标注下一个点"
                            )
                        else:
                            self.status_bar.showMessage(
                                f"✓ 所有 {total_keypoints} 个关键点标注完成！封闭多边形已显示"
                            )
                            # 【自动连续标注】所有关键点标注完成后，自动新建下一个标注对象
                            QTimer.singleShot(100, self.auto_continue_annotation)

                        self.update_display()
                        break  # 每次点击只标注一个点，需要用户继续点击标注下一个

    def auto_continue_annotation(self):
        """自动连续标注：创建新的标注对象"""
        # 检查是否有有效的类别
        if 0 <= self.current_category_id < len(self.categories):
            category_name = self.categories[self.current_category_id]["name"]
            kp_count = len(self.categories[self.current_category_id]["keypoints"])
            self.start_new_annotation()
            self.status_bar.showMessage(
                f"✓ 已自动新建 '{category_name}' 标注对象，需要标注 {kp_count} 个关键点"
            )
        else:
            self.status_bar.showMessage("请先选择一个类别才能继续标注")

    def image_mouse_move(self, event):
        if self.dragging and self.selected_point_index >= 0 and self.current_annotation:
            pos = event.pos()
            pixmap = self.image_label.pixmap()
            if not pixmap:
                return
            img_x = (self.image_label.width() - pixmap.width()) / 2
            img_y = (self.image_label.height() - pixmap.height()) / 2
            x_img = (pos.x() - img_x) / self.scale_factor
            y_img = (pos.y() - img_y) / self.scale_factor
            # 更新关键点坐标
            self.current_annotation["keypoints"][self.selected_point_index][0] = x_img / self.current_image.width()
            self.current_annotation["keypoints"][self.selected_point_index][1] = y_img / self.current_image.height()
            self.update_display()

    def image_mouse_release(self, event):
        self.dragging = False
        self.selected_point_index = -1
    
    def start_new_annotation(self):
        current_category_id = self.category_combo.currentIndex()
        if current_category_id < 0:
            QMessageBox.warning(self, "警告", "请先选择一个物体类别")
            return

        # 创建新标注
        self.current_annotation = {
            "category_id": current_category_id,
            "keypoints": []  # 格式: [[x1, y1, v1], [x2, y2, v2], ...]
        }

        # 初始化关键点列表（全部不可见）
        if 0 <= current_category_id < len(self.categories):
            current_category = self.categories[current_category_id]
            kp_count = len(current_category["keypoints"])
            for _ in current_category["keypoints"]:
                self.current_annotation["keypoints"].append([0, 0, 0])  # x, y, visibility

            self.annotations.append(self.current_annotation)
            self.update_display()
            self.refresh_annotation_list()
            self.update_category_stats()  # 更新统计信息

            # 显示详细的标注提示
            category_name = current_category["name"]
            self.status_bar.showMessage(
                f"新建 '{category_name}' 标注对象，需要标注 {kp_count} 个关键点。"
                f"请在图像上按顺序点击各个关键点位置。"
            )
        else:
            self.annotations.append(self.current_annotation)
            self.update_display()
            self.status_bar.showMessage("新建标注已创建，请点击图像添加关键点")
            self.refresh_annotation_list()
    
    def undo_last_point(self):
        if self.current_annotation:
            # 找到最后一个可见的点并将其设置为不可见
            for i in range(len(self.current_annotation["keypoints"]) - 1, -1, -1):
                if self.current_annotation["keypoints"][i][2] > 0:
                    self.current_annotation["keypoints"][i][2] = 0  # 设置为不可见
                    # 获取关键点名称
                    kp_name = f"{i+1}"
                    category_id = self.current_annotation.get("category_id", 0)
                    if 0 <= category_id < len(self.categories) and i < len(self.categories[category_id]["keypoints"]):
                        kp_name = self.categories[category_id]["keypoints"][i]
                    self.update_display()
                    self.status_bar.showMessage(f"已撤销关键点: {kp_name}")
                    return

            self.status_bar.showMessage("没有可撤销的关键点")
    
    def clear_current_annotation(self):
        if self.current_annotation and self.annotations:
            self.annotations.remove(self.current_annotation)
            self.current_annotation = None
            if self.annotations:
                self.current_annotation = self.annotations[-1]
            self.update_display()
            self.status_bar.showMessage("当前标注已清除")
            self.refresh_annotation_list()
            self.update_category_stats()  # 更新统计信息

    def undo_last_point_with_save(self):
        """撤销上一点并自动保存"""
        self.undo_last_point()
        self.save_annotations()

    def clear_current_annotation_with_save(self):
        """清除当前标注并自动保存"""
        self.clear_current_annotation()
        self.save_annotations()

    def clear_all_annotations_with_save(self):
        """删除当前图片的所有标注并自动保存"""
        if self.annotations:
            reply = QMessageBox.question(
                self, "确认删除",
                "确定要删除当前图片的所有标注吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self.annotations.clear()
                self.current_annotation = None
                self.update_display()
                self.refresh_annotation_list()
                self.update_category_stats()
                self.save_annotations()
                self.status_bar.showMessage("已删除所有标注并保存")
        else:
            self.status_bar.showMessage("当前没有标注")

    def update_display(self):
        if not self.current_image:
            return

        display_pixmap = self.current_image.copy()
        painter = QPainter(display_pixmap)
        painter.setRenderHint(QPainter.Antialiasing)

        for annotation in self.annotations:
            category_id = annotation["category_id"]
            keypoints = annotation["keypoints"]

            # 获取类别名称用于显示
            category_name = f"class {category_id}"
            if 0 <= category_id < len(self.categories):
                category_name = self.categories[category_id]["name"]
                total_keypoints = len(self.categories[category_id]["keypoints"])
            else:
                total_keypoints = len(keypoints)

            # 颜色配置
            colors = [QColor(0, 255, 0), QColor(255, 0, 0), QColor(0, 0, 255),
                     QColor(255, 255, 0), QColor(255, 0, 255), QColor(0, 255, 255)]
            color = colors[category_id % len(colors)]

            # 收集所有可见的关键点（包含关键点名称）
            visible_points = []
            for i, kp in enumerate(keypoints):
                try:
                    x = float(kp[0])
                    y = float(kp[1])
                    visible = int(kp[2]) if len(kp) > 2 else 0
                except Exception:
                    continue
                if visible > 0:
                    x_pix = x * display_pixmap.width()
                    y_pix = y * display_pixmap.height()
                    # 获取关键点名称
                    kp_name = f"{i+1}"
                    if 0 <= category_id < len(self.categories) and i < len(self.categories[category_id]["keypoints"]):
                        kp_name = self.categories[category_id]["keypoints"][i]
                    visible_points.append((i, x_pix, y_pix, kp_name))

            # 如果所有关键点都已标注（数量达到类别定义），画封闭多边形
            if len(visible_points) == total_keypoints and total_keypoints >= 3:
                # 画填充多边形（半透明）
                polygon_points = [QPoint(int(x), int(y)) for _, x, y, _ in visible_points]
                polygon_color = QColor(color.red(), color.green(), color.blue(), 50)  # 半透明
                painter.setBrush(QBrush(polygon_color))
                painter.setPen(Qt.NoPen)
                painter.drawPolygon(*polygon_points)

                # 画多边形边框
                pen = QPen(color, 2)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                for i in range(len(polygon_points)):
                    p1 = polygon_points[i]
                    p2 = polygon_points[(i + 1) % len(polygon_points)]
                    painter.drawLine(p1, p2)

            # 画关键点和标签
            pen = QPen(color, 2)
            painter.setPen(pen)
            for i, x_pix, y_pix, kp_name in visible_points:
                # 画关键点圆圈
                painter.drawEllipse(QPoint(int(x_pix), int(y_pix)), 5, 5)

                # 【修复问题2】画关键点名称（而不是ID）
                painter.setFont(QFont("Arial", 10, QFont.Bold))
                painter.drawText(QPoint(int(x_pix) + 8, int(y_pix) - 8), str(kp_name))

            # 显示类别和进度信息
            painter.setFont(QFont("Arial", 12, QFont.Bold))
            if visible_points:
                first_point = visible_points[0]
                progress_text = f"{category_name}: {len(visible_points)}/{total_keypoints}"
                painter.drawText(QPoint(int(first_point[1]) + 15, int(first_point[2]) - 15), progress_text)

        painter.end()
        scaled_pixmap = display_pixmap.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled_pixmap)

        # 更新关键点列表状态
        self.update_keypoints_list()
    
    def load_labels_for_current_image(self):
        """导入当前图像的标签文件（兼容读取并恢复原有类别序号）"""
        if not self.image_files or self.current_image_index < 0 or self.current_image_index >= len(self.image_files):
            QMessageBox.warning(self, "警告", "请先加载图像")
            return False

        image_name = self.image_files[self.current_image_index]
        txt_path = self.get_label_path(image_name)
        
        if not txt_path:
            QMessageBox.warning(self, "警告", "请先选择标签目录")
            return False
        
        if not os.path.exists(txt_path):
            reply = QMessageBox.question(self, "文件不存在", 
                                        f"标签文件 {txt_path} 不存在。是否创建新文件？",
                                        QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.No:
                return False
            # 创建空文件
            open(txt_path, 'w').close()
        
        try:
            self.annotations = []
            self.current_annotation = None
            
            # 获取当前图像的宽高（像素），用于判断/归一化
            if self.original_image is not None:
                img_h, img_w = self.original_image.shape[:2]
            else:
                img_w = self.current_image.width() if self.current_image else 1
                img_h = self.current_image.height() if self.current_image else 1
            
            with open(txt_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:  # 至少需要类别ID和bbox
                        continue
                        
                    # 解析YOLOv8格式
                    category_id = int(parts[0])
                    bbox = list(map(float, parts[1:5]))
                    keypoints = []
                    
                    # 解析关键点（如果有），兼容两种格式： (x y v) 或 (x y)
                    if len(parts) > 5:
                        keypoints = self.parse_keypoints_with_v(parts[5:], img_w, img_h)
                    
                    # 如果读入的是像素坐标（存在>1的坐标），则转换为归一化坐标
                    normalized_keypoints = []
                    for x, y, v in keypoints:
                        if x > 1.0 or y > 1.0:
                            nx = x / img_w
                            ny = y / img_h
                        else:
                            nx = x
                            ny = y
                        normalized_keypoints.append([nx, ny, v])
                    
                    # 如果文件中包含比现有 categories 更多的类别索引，则自动创建占位类别以保留原类别序号
                    # 在解析完 normalized_keypoints 后
                    if category_id >= len(self.categories):
                        for cid in range(len(self.categories), category_id + 1):
                            kp_count = max(1, len(normalized_keypoints))
                            placeholder_kps = [f"{i+1}" for i in range(kp_count)]
                            self.categories.append({
                                "name": f"class {cid}",
                                "keypoints": placeholder_kps
                            })
                        self.update_category_combo()
                    else:
                        needed = len(self.categories[category_id]["keypoints"])
                        if len(normalized_keypoints) > needed:
                            extra = len(normalized_keypoints) - needed
                            for _ in range(extra):
                                self.categories[category_id]["keypoints"].append(f"{needed}")
                                needed += 1
                            self.update_category_combo()

                    # 补齐关键点数以匹配类别定义
                    if 0 <= category_id < len(self.categories):
                        needed = len(self.categories[category_id]["keypoints"])
                        while len(normalized_keypoints) < needed:
                            normalized_keypoints.append([0.0, 0.0, 0])
                        # 不截断，保留所有点
                        # normalized_keypoints = normalized_keypoints[:needed]
                    
                    annotation = {
                        "category_id": category_id,
                        "bbox": bbox,
                        "keypoints": normalized_keypoints
                    }
                    self.annotations.append(annotation)
            
            if self.annotations:
                # 默认选中第一个标注
                self.current_annotation = self.annotations[0]
                self.current_category_id = self.current_annotation["category_id"]
                self.category_combo.setCurrentIndex(self.current_category_id)
                # 刷新标注列表
                self.refresh_annotation_list()
                
                self.update_display()
                self.status_bar.showMessage(f"已自动加载标注: {os.path.basename(txt_path)}")
                self.refresh_annotation_list()
                return True
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载标注文件时出错: {str(e)}")
            return False
    
    def save_annotations(self):
        """保存标注到指定的标签文件（统一 6 位小数，输出格式：17列）

        格式说明：
        - 第1列：类别ID (class_id)
        - 第2-5列：边界框 (x_center, y_center, width, height)，归一化到[0,1]
        - 第6-17列：4个关键点，每个3个值 (x, y, visibility)
          - x: 关键点x坐标（归一化）
          - y: 关键点y坐标（归一化）
          - visibility: 可见性标志 (2=可见, 1=遮挡, 0=不可见)

        总计：1 + 4 + (4×3) = 17列
        """
        if not self.image_files or self.current_image_index < 0 or self.current_image_index >= len(self.image_files):
            QMessageBox.warning(self, "警告", "没有可保存的图像")
            return False

        image_name = self.image_files[self.current_image_index]
        txt_path = self.get_label_path(image_name)

        if not txt_path:
            QMessageBox.warning(self, "警告", "请先选择标签目录")
            return False

        try:
            # 获取图像像素大小，用于将像素坐标归一化（如果检测到有像素坐标）
            if self.original_image is not None:
                img_h, img_w = self.original_image.shape[:2]
            else:
                img_w = self.current_image.width() if self.current_image else 1
                img_h = self.current_image.height() if self.current_image else 1

            with open(txt_path, 'w') as f:
                for annotation in self.annotations:
                    category_id = int(annotation.get("category_id", 0))
                    keypoints = annotation.get("keypoints", [])

                    # 确保关键点数量等于类别定义数（不足补 0）
                    if 0 <= category_id < len(self.categories):
                        needed = len(self.categories[category_id]["keypoints"])
                    else:
                        needed = len(keypoints)
                    # 复制一份避免修改原数据结构顺序/长度
                    kps = [list(k) for k in keypoints]
                    while len(kps) < needed:
                        kps.append([0.0, 0.0, 0])
                    kps = kps[:needed]

                    # 计算边界框（基于可见关键点）
                    valid_points = [kp for kp in kps if kp[2] > 0]
                    if not valid_points:
                        # 没有可见关键点则跳过该 annotation
                        continue

                    # 提取并归一化坐标（如果检测到为像素坐标）
                    xs = []
                    ys = []
                    for kp in valid_points:
                        x, y = float(kp[0]), float(kp[1])
                        if x > 1.0 or y > 1.0:
                            nx = x / img_w
                            ny = y / img_h
                        else:
                            nx = x
                            ny = y
                        xs.append(nx)
                        ys.append(ny)

                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)
                    x_center = (x_min + x_max) / 2.0
                    y_center = (y_min + y_max) / 2.0
                    width = (x_max - x_min)
                    height = (y_max - y_min)

                    # 写入类别ID和边界框（统一 6 位小数）
                    f.write(f"{category_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

                    # 按类别关键点顺序写入关键点坐标：x y v 格式（v=2可见，v=0不可见）
                    for kp in kps:
                        x, y, v = float(kp[0]), float(kp[1]), int(kp[2])
                        if x > 1.0 or y > 1.0:
                            nx = x / img_w
                            ny = y / img_h
                        else:
                            nx = x
                            ny = y
                        # 检查归一化坐标是否超出[0,1]范围（处理拖动到图像外的情况）
                        if v > 0 and (nx < 0 or nx > 1 or ny < 0 or ny > 1):
                            # 坐标超出范围，归零并设为不可见
                            f.write(f" {0.0:.6f} {0.0:.6f} 0")
                        elif v > 0:
                            # 可见关键点：x y 2
                            f.write(f" {nx:.6f} {ny:.6f} 2")
                        else:
                            # 不可见关键点：0 0 0
                            f.write(f" {0.0:.6f} {0.0:.6f} 0")

                    f.write("\n")

            self.status_bar.showMessage(f"标注已保存: {txt_path}")
            self.update_category_stats()  # 更新统计信息
            return True

        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存标注文件时出错: {str(e)}")
            return False
    
    def load_annotation_file(self):
        """自动加载标注文件（如果存在），保留原类别 id 并自动创建占位类别以兼容"""
        if not self.image_files or self.current_image_index < 0:
            return
            
        self.annotations = []
        self.current_annotation = None
        
        # 当前图像像素尺寸
        if self.original_image is not None:
            img_h, img_w = self.original_image.shape[:2]
        else:
            img_w = self.current_image.width() if self.current_image else 1
            img_h = self.current_image.height() if self.current_image else 1 
        
        image_name = self.image_files[self.current_image_index]
        txt_path = self.get_label_path(image_name)
        
        if txt_path and os.path.exists(txt_path):
            try:
                with open(txt_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:  # 至少需要类别ID和bbox
                            continue
                            
                        category_id = int(parts[0])
                        bbox = list(map(float, parts[1:5]))
                        keypoints = []
                        
                        # 解析关键点（如果有），兼容 (x y v) 和 (x y)
                        if len(parts) > 5:
                            keypoints = self.parse_keypoints_with_v(parts[5:], img_w, img_h)
                        
                        # 将像素坐标转换为归一化（如果检测到 >1）
                        normalized_keypoints = []
                        for x, y, v in keypoints:
                            if x > 1.0 or y > 1.0:
                                nx = x / img_w
                                ny = y / img_h
                            else:
                                nx = x
                                ny = y
                            normalized_keypoints.append([nx, ny, v])
                        
                        # 如果文件中包含比现有 categories 更多的类别索引，则自动创建占位类别
                        # 在解析完 normalized_keypoints 后
                        if category_id >= len(self.categories):
                            for cid in range(len(self.categories), category_id + 1):
                                kp_count = max(1, len(normalized_keypoints))
                                placeholder_kps = [f"{i+1}" for i in range(kp_count)]
                                self.categories.append({
                                    "name": f"class {cid}",
                                    "keypoints": placeholder_kps
                                })
                            self.update_category_combo()
                        else:
                            needed = len(self.categories[category_id]["keypoints"])
                            if len(normalized_keypoints) > needed:
                                extra = len(normalized_keypoints) - needed
                                for _ in range(extra):
                                    self.categories[category_id]["keypoints"].append(f"{needed}")
                                    needed += 1
                                self.update_category_combo()
                                                
                        # 补齐关键点数量
                        if 0 <= category_id < len(self.categories):
                            needed = len(self.categories[category_id]["keypoints"])
                            while len(normalized_keypoints) < needed:
                                normalized_keypoints.append([0.0, 0.0, 0])
                            # 不截断，保留所有点
                            # normalized_keypoints = normalized_keypoints[:needed]
                        
                        annotation = {
                            "category_id": category_id,
                            "bbox": bbox,
                            "keypoints": normalized_keypoints
                        }
                        self.annotations.append(annotation)
                
                if self.annotations:
                    self.current_annotation = self.annotations[-1]
                    self.current_category_id = self.current_annotation["category_id"]
                    self.category_combo.setCurrentIndex(self.current_category_id)
                
                self.update_display()
                self.status_bar.showMessage(f"已自动加载标注: {os.path.basename(txt_path)}")
                self.refresh_annotation_list()
                self.update_category_stats()  # 更新统计信息

            except Exception as e:
                self.status_bar.showMessage(f"加载标注文件时出错: {str(e)}")
    
    def add_new_category(self):
        name, ok = QInputDialog.getText(self, "添加新类别", "请输入类别名称:")
        if ok and name:
            keypoints, ok = QInputDialog.getText(self, "关键点设置", 
                                                "请输入关键点名称（用逗号分隔）:")
            if ok:
                kp_list = [kp.strip() for kp in keypoints.split(",") if kp.strip()]
                self.categories.append({
                    "name": name,
                    "keypoints": kp_list
                })
                self.update_category_combo()
                self.category_combo.setCurrentIndex(len(self.categories) - 1)
    
    def edit_current_category(self):
        current_index = self.category_combo.currentIndex()
        if 0 <= current_index < len(self.categories):
            category = self.categories[current_index]
            new_name, ok = QInputDialog.getText(self, "编辑类别", "类别名称:", 
                                               text=category["name"])
            if ok:
                current_kps = ",".join(category["keypoints"])
                new_kps, ok = QInputDialog.getText(self, "编辑关键点", "关键点名称（逗号分隔）:", 
                                                  text=current_kps)
                if ok:
                    kp_list = [kp.strip() for kp in new_kps.split(",") if kp.strip()]
                    category["name"] = new_name
                    category["keypoints"] = kp_list
                    self.update_category_combo()

    def toggle_rm_mode(self):
        """切换RM模式（RoboMaster模式）"""
        if not self.rm_mode_enabled:
            # 开启RM模式
            # 保存当前categories
            self.categories_before_rm_mode = self.categories.copy()

            # 设置RM模式的类别配置
            rm_categories = [
                {"name": "B1", "keypoints": ["1", "2", "3", "4"]},  # 蓝队1号
                {"name": "B2", "keypoints": ["1", "2", "3", "4"]},  # 蓝队2号
                {"name": "B3", "keypoints": ["1", "2", "3", "4"]},  # 蓝队3号
                {"name": "B4", "keypoints": ["1", "2", "3", "4"]},  # 蓝队4号
                {"name": "BG", "keypoints": ["1", "2", "3", "4"]},  # 蓝队哨兵
                {"name": "BO", "keypoints": ["1", "2", "3", "4"]},  # 蓝队前哨站
                {"name": "BD", "keypoints": ["1", "2", "3", "4"]},  # 蓝队无人机
                {"name": "BB", "keypoints": ["1", "2", "3", "4"]},  # 蓝队基地
                {"name": "R1", "keypoints": ["1", "2", "3", "4"]},  # 红队1号
                {"name": "R2", "keypoints": ["1", "2", "3", "4"]},  # 红队2号
                {"name": "R3", "keypoints": ["1", "2", "3", "4"]},  # 红队3号
                {"name": "R4", "keypoints": ["1", "2", "3", "4"]},  # 红队4号
                {"name": "RG", "keypoints": ["1", "2", "3", "4"]},  # 红队哨兵
                {"name": "RO", "keypoints": ["1", "2", "3", "4"]},  # 红队前哨站
                {"name": "RD", "keypoints": ["1", "2", "3", "4"]},  # 红队无人机
                {"name": "RB", "keypoints": ["1", "2", "3", "4"]},  # 红队基地
            ]

            self.categories = rm_categories
            self.rm_mode_enabled = True

            # 更新按钮样式
            self.btn_rm_mode.setText("RM Mode ✓")
            self.btn_rm_mode.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")

            # 禁用类别管理按钮（RM模式下不允许修改类别）
            self.btn_add_category.setEnabled(False)
            self.btn_edit_category.setEnabled(False)

            # 【新增】显示RM类别网格
            self.rm_category_grid_widget.setVisible(True)

            self.update_category_combo()
            self.update_category_stats()  # 更新统计信息
            self.status_bar.showMessage("RM模式已开启 - 16个RoboMaster类别已加载")
        else:
            # 关闭RM模式
            # 恢复之前的categories
            self.categories = self.categories_before_rm_mode
            self.categories_before_rm_mode = []
            self.rm_mode_enabled = False

            # 恢复按钮样式
            self.btn_rm_mode.setText("RM Mode")
            self.btn_rm_mode.setStyleSheet("")

            # 启用类别管理按钮
            self.btn_add_category.setEnabled(True)
            self.btn_edit_category.setEnabled(True)

            # 【新增】隐藏RM类别网格
            self.rm_category_grid_widget.setVisible(False)

            self.update_category_combo()
            self.update_category_stats()  # 更新统计信息
            self.status_bar.showMessage("RM模式已关闭 - 恢复自定义类别模式")

    def on_rm_category_button_clicked(self, category_id, button):
        """RM类别网格按钮点击处理"""
        # 切换到对应的类别
        if 0 <= category_id < len(self.categories):
            self.category_combo.setCurrentIndex(category_id)

            # 更新所有按钮的选中状态
            for btn in self.rm_category_buttons:
                btn.setChecked(False)
            button.setChecked(True)

            # 显示提示
            category_name = self.categories[category_id]["name"]
            self.status_bar.showMessage(f"已切换到类别: {category_name}")

    def show_rm_info(self):
        """显示RM模式类别说明"""
        info_text = """RoboMaster (RM) 模式类别说明

本模式包含16个预定义类别，涵盖RoboMaster比赛中的所有目标：

【类别索引顺序】（重要：与已标注数据的索引一致）
0:B1  1:B2  2:B3  3:B4  4:BG  5:BO  6:BD  7:BB
8:R1  9:R2  10:R3  11:R4  12:RG  13:RO  14:RD  15:RB

【编号规则】
• 第一个字母：B=蓝队，R=红队
• 第二个字符：数字或字母标识

【类别列表】

蓝色阵营（B）：
  B1(0)   B2(1)   B3(2)   B4(3)   - 蓝队1-4号机器人（英雄/步兵）
  BG(4)   - 蓝队哨兵
  BO(5)   - 蓝队前哨站
  BD(6)   - 蓝队无人机
  BB(7)   - 蓝队基地

红色阵营（R）：
  R1(8)   R2(9)   R3(10)  R4(11)  - 红队1-4号机器人（英雄/步兵）
  RG(12)  - 红队哨兵
  RO(13)  - 红队前哨站
  RD(14)  - 红队无人机
  RB(15)  - 红队基地

【关键点设置】
所有类别均配置4个关键点，标记为：1, 2, 3, 4

【标注格式】
每个目标输出17列：
  类别ID + 边界框(4列) + 关键点(12列)
  关键点格式：x y v（v=2可见，v=0不可见）

⚠️ 重要提示：
• 类别索引与已标注数据严格一致，请勿更改
• 生成数据集配置文件(data.yaml)时会自动使用此索引顺序
"""

        QMessageBox.information(self, "RM模式说明", info_text)

    def select_model(self):
        """选择已训练好的 .pt 模型（独立于手动标注）"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择模型文件(.pt/.pth)", filter="模型文件 (*.pt *.pth);;所有文件 (*)")
        if file_path:
            self.model_path = file_path
            self.lbl_model_path.setText(os.path.basename(file_path))
            self.status_bar.showMessage(f"已选择模型: {file_path}")
            if not ULTRALYTICS_AVAILABLE:
                QMessageBox.warning(self, "依赖缺失", "ultralytics 库未检测到，自动标注功能将无法运行。请 pip install ultralytics")
    
    def auto_annotate_all(self):
        """开始对当前 image_dir 中所有图片进行 AI 标注（后台线程执行）"""
        if not ULTRALYTICS_AVAILABLE:
            QMessageBox.warning(self, "错误", "ultralytics 库未安装，无法执行自动标注。")
            return
        if not self.model_path:
            QMessageBox.warning(self, "错误", "请先选择 .pt 模型")
            return
        if not self.image_dir:
            QMessageBox.warning(self, "错误", "请先选择图像文件夹")
            return

        # 获取目标标签目录并显示给用户
        target_labels_dir = self.get_labels_dir()
        image_dir_name = os.path.basename(self.image_dir)
        labels_dir_name = os.path.basename(target_labels_dir)

        confirm_msg = (
            f"即将开始AI自动标注：\n\n"
            f"图像目录：{self.image_dir}\n"
            f"标签将保存到：{target_labels_dir}\n\n"
            f"说明：\n"
            f"• 标签将与手动标注存放在相同位置\n"
            f"• 即 {image_dir_name} 同目录下的 {labels_dir_name} 文件夹\n"
            f"• 如有同名标签文件将被覆盖\n\n"
            f"是否继续？"
        )

        reply = QMessageBox.question(self, "确认AI标注", confirm_msg,
                                     QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return

        self.status_bar.showMessage(f"AI 标注进行中...（标签将保存到: {target_labels_dir}）")
        self.btn_auto_annotate.setEnabled(False)
        self.btn_select_model.setEnabled(False)
        thread = threading.Thread(target=self._auto_annotate_worker, daemon=True)
        thread.start()

    def _auto_annotate_worker(self):
        """后台 worker：调用 YOLO.predict 并移动生成的 labels 到 labels_dir"""
        success = False
        message = ""
        try:
            model = YOLO(self.model_path)

            # 获取目标标签目录（与手动标注相同路径）
            target_labels_dir = Path(self.get_labels_dir())
            target_labels_dir.mkdir(parents=True, exist_ok=True)

            print(f"[AI标注] 目标标签目录: {target_labels_dir}")

            # 使用临时目录保存 ultralytics 的预测输出
            tmp_root = tempfile.mkdtemp(prefix="auto_annot_")
            print(f"[AI标注] 临时目录: {tmp_root}")

            # 批量预测整个文件夹
            model.predict(
                source=self.image_dir,
                save=True,         # 必须为True才能保存标签文件
                save_txt=True,     # 保存 txt 标签
                save_conf=False,   # 不保存置信度（与手动标注格式一致）
                project=tmp_root,
                name="predictions",
                exist_ok=True,
                stream=False       # 批量处理模式
            )

            default_labels_dir = Path(tmp_root) / "predictions" / "labels"
            print(f"[AI标注] Ultralytics生成的标签目录: {default_labels_dir}")

            moved = 0
            if default_labels_dir.exists():
                for label_file in default_labels_dir.glob("*.txt"):
                    target_file = target_labels_dir / label_file.name

                    # 读取并转换格式为标准17列
                    converted_lines = []
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) < 5:
                                continue

                            try:
                                # 解析基本信息
                                class_id = int(float(parts[0]))
                                x_center = float(parts[1])
                                y_center = float(parts[2])
                                width = float(parts[3])
                                height = float(parts[4])

                                # 解析关键点数据（从第5列开始）
                                kp_data = []
                                if len(parts) > 5:
                                    kp_parts = parts[5:]
                                    # 检测格式：三元组 (x, y, v) 还是成对 (x, y)
                                    if len(kp_parts) % 3 == 0:
                                        # 标准三元组格式
                                        for i in range(0, len(kp_parts), 3):
                                            x = float(kp_parts[i])
                                            y = float(kp_parts[i+1]) if i+1 < len(kp_parts) else 0.0
                                            raw_v = int(float(kp_parts[i+2])) if i+2 < len(kp_parts) else 0
                                            # 【关键修复】如果坐标有效（非零），强制设置为可见(v=2)
                                            # 否则设置为不可见(v=0)
                                            v = 2 if (x > 0 or y > 0) else 0
                                            kp_data.extend([x, y, v])
                                    elif len(kp_parts) % 2 == 0:
                                        # 成对格式 (x, y)，补充visibility=2
                                        for i in range(0, len(kp_parts), 2):
                                            x = float(kp_parts[i])
                                            y = float(kp_parts[i+1]) if i+1 < len(kp_parts) else 0.0
                                            # 如果坐标为0，标记为不可见(v=0)，否则可见(v=2)
                                            v = 2 if (x > 0 or y > 0) else 0
                                            kp_data.extend([x, y, v])
                                    else:
                                        # 格式错误，跳过该标注
                                        print(f"[AI标注] 警告: 关键点格式错误，跳过")
                                        continue

                                # 计算需要的总关键点数量（补齐到4个）
                                target_kp_count = 4
                                while len(kp_data) < target_kp_count * 3:
                                    kp_data.extend([0.0, 0.0, 0])

                                # 截断到4个关键点（如果超过）
                                kp_data = kp_data[:target_kp_count * 3]

                                # 构建标准17列格式：class_id + bbox(4) + keypoints(12)
                                formatted_line = f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"

                                # 添加关键点：x y v 格式（6位小数）
                                for i in range(0, len(kp_data), 3):
                                    x = kp_data[i]
                                    y = kp_data[i+1] if i+1 < len(kp_data) else 0.0
                                    v = int(kp_data[i+2]) if i+2 < len(kp_data) else 0
                                    formatted_line += f" {x:.6f} {y:.6f} {v}"

                                converted_lines.append(formatted_line)

                            except Exception as e:
                                print(f"[AI标注] 解析标注行时出错: {e}, 行内容: {line}")
                                continue

                    # 写入转换后的标准格式文件
                    if converted_lines:
                        with open(target_file, 'w') as f:
                            for line in converted_lines:
                                f.write(line + '\n')
                        moved += 1
                        print(f"[AI标注] 已转换并保存: {label_file.name} -> {target_file}")
                    else:
                        print(f"[AI标注] 警告: {label_file.name} 没有有效标注，未保存")

            # 尝试清理临时预测目录
            try:
                shutil.rmtree(Path(tmp_root) / "predictions")
                print(f"[AI标注] 已清理临时目录")
            except Exception as e:
                print(f"[AI标注] 清理临时目录时出错: {e}")

            success = True
            message = f"AI 标注完成！已生成 {moved} 个标签文件\n存放位置: {target_labels_dir}\n（与手动标注路径相同）"
        except Exception as e:
            message = f"AI 标注失败: {str(e)}"
            print(f"[AI标注] 错误: {e}")

        # 在主线程回调更新 UI / 弹窗
        QTimer.singleShot(0, lambda: self._on_auto_done(success, message))

    def _on_auto_done(self, success, message):
        self.btn_auto_annotate.setEnabled(True)
        self.btn_select_model.setEnabled(True)
        self.status_bar.showMessage(message)
        if success:
            # 修正所有标签文件为严格六位小数
            labels_dir = Path(self.get_labels_dir())
            for txt_file in labels_dir.glob("*.txt"):
                lines = []
                with open(txt_file, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        new_parts = []
                        for idx, p in enumerate(parts):
                            try:
                                if idx == 0:
                                    # 类别ID保持整数
                                    new_parts.append(str(int(float(p))))
                                else:
                                    # 保证严格六位小数（多余截断，少于补零）
                                    float_val = float(p)
                                    formatted = f"{float_val:.6f}"
                                    # 截断多余位数
                                    if '.' in formatted:
                                        int_part, dec_part = formatted.split('.')
                                        dec_part = dec_part[:6].ljust(6, '0')
                                        formatted = f"{int_part}.{dec_part}"
                                    else:
                                        formatted = f"{formatted}.000000"
                                    new_parts.append(formatted)
                            except Exception:
                                new_parts.append(p)
                        lines.append(" ".join(new_parts))
                with open(txt_file, "w") as f:
                    for line in lines:
                        f.write(line + "\n")
            QMessageBox.information(self, "AI 标注完成", message)
            try:
                self.load_annotation_file()
            except Exception:
                pass
        else:
            QMessageBox.critical(self, "AI 标注失败", message)

    def switch_annotation(self, index):
        if 0 <= index < len(self.annotations):
            self.current_annotation = self.annotations[index]
            self.current_category_id = self.current_annotation["category_id"]
            self.category_combo.setCurrentIndex(self.current_category_id)

            # 更新关键点列表和显示
            self.update_keypoints_list()
            self.update_display()

            # 【关键修复】同步更新标注目标列表的选中状态
            if hasattr(self, 'annotation_list'):
                self.annotation_list.setCurrentRow(index)

            # 显示当前标注对象的进度
            if 0 <= self.current_category_id < len(self.categories):
                category_name = self.categories[self.current_category_id]["name"]
                total_kp = len(self.categories[self.current_category_id]["keypoints"])
                annotated_count = sum(1 for kp in self.current_annotation["keypoints"] if kp[2] > 0)
                self.status_bar.showMessage(
                    f"已切换到标注对象 {index} ({category_name}): {annotated_count}/{total_kp} 个关键点已标注"
                )
    
    def refresh_annotation_list(self):
        self.annotation_list.clear()
        for idx, ann in enumerate(self.annotations):
            cname = self.categories[ann["category_id"]]["name"] if 0 <= ann["category_id"] < len(self.categories) else f"class {ann['category_id']}"
            self.annotation_list.addItem(f"{idx}: {cname}")
        # 保持当前选中
        if self.current_annotation in self.annotations:
            self.annotation_list.setCurrentRow(self.annotations.index(self.current_annotation))

    def parse_keypoints_with_v(self, parts, img_w, img_h):
        kp_data = list(map(float, parts))
        keypoints = []
        # 优先检测三元组格式 (x, y, v) - 新的标准格式
        if len(kp_data) % 3 == 0:
            for i in range(0, len(kp_data), 3):
                x, y, v = kp_data[i], kp_data[i+1], int(kp_data[i+2])
                if x > 1.0 or y > 1.0:
                    x = x / img_w
                    y = y / img_h
                keypoints.append([x, y, v])  # 保留原始的 visibility 标志
        # 兼容旧格式 (x, y) - 没有 v 标志
        elif len(kp_data) % 2 == 0:
            for i in range(0, len(kp_data), 2):
                x, y = kp_data[i], kp_data[i+1]
                if x > 1.0 or y > 1.0:
                    x = x / img_w
                    y = y / img_h
                v = 2 if (x != 0 and y != 0) else 0
                keypoints.append([x, y, v])
        else:
            pass
        return keypoints

    def scan_labels_for_categories(self):
        """扫描标签文件夹中所有标签文件，统计并补全类别定义"""
        if not self.image_dir:
            QMessageBox.warning(self, "警告", "请先选择图像文件夹")
            return

        labels_dir = self.get_labels_dir()
        if not labels_dir or not os.path.exists(labels_dir):
            QMessageBox.warning(self, "警告", "标签目录不存在，请先选择标签目录")
            return

        # 扫描所有标签文件
        max_category_id = -1
        category_keypoints_count = {}  # 记录每个类别对应的关键点数量
        label_files = list(Path(labels_dir).glob("*.txt"))

        if not label_files:
            QMessageBox.information(self, "提示", "标签目录中没有找到任何标签文件")
            return

        # 统计类别ID和关键点数量
        for label_file in label_files:
            try:
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue

                        category_id = int(parts[0])
                        if category_id > max_category_id:
                            max_category_id = category_id

                        # 计算关键点数量（去掉前5个：class_id, x_center, y_center, w, h）
                        kp_count = (len(parts) - 5) // 2
                        if category_id not in category_keypoints_count:
                            category_keypoints_count[category_id] = kp_count
                        else:
                            # 取最大值，避免关键点数量不一致
                            category_keypoints_count[category_id] = max(category_keypoints_count[category_id], kp_count)
            except Exception:
                continue

        # 检查是否需要补全类别
        if max_category_id >= len(self.categories):
            # 需要补全类别
            added_count = 0
            for cid in range(len(self.categories), max_category_id + 1):
                kp_count = category_keypoints_count.get(cid, 17)  # 默认17个关键点
                placeholder_kps = [f"{i+1}" for i in range(kp_count)]
                self.categories.append({
                    "name": f"class_{cid}",
                    "keypoints": placeholder_kps
                })
                added_count += 1

            self.update_category_combo()

            QMessageBox.information(
                self,
                "扫描完成",
                f"发现 {max_category_id + 1} 个类别（ID: 0-{max_category_id}）\n"
                f"已自动补全 {added_count} 个类别定义\n"
                f"共扫描 {len(label_files)} 个标签文件"
            )
        else:
            QMessageBox.information(
                self,
                "扫描完成",
                f"当前类别定义已完整\n"
                f"共 {len(self.categories)} 个类别（ID: 0-{len(self.categories)-1}）\n"
                f"共扫描 {len(label_files)} 个标签文件"
            )

    def delete_images_without_targets(self):
        """删除所有未识别到目标的图片（无标签或标签文件为空），并同时删除对应的标签文件和孤立的空白标签"""
        if not self.image_dir:
            QMessageBox.warning(self, "警告", "请先选择图像文件夹")
            return

        # 确认操作
        reply = QMessageBox.question(
            self, "确认删除",
            "此操作将删除以下内容：\n"
            "• 没有标签文件的图片\n"
            "• 标签文件为空的图片\n"
            "• 同时删除对应的标签文件\n"
            "• 删除孤立的空白标签文件（无对应图片）\n\n"
            "此操作不可恢复，是否继续？",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return

        labels_dir = self.get_labels_dir()
        removed_images = 0
        removed_labels = 0
        orphan_labels_removed = 0

        # 第一步：删除无标注的图片及其标签
        for img_name in list(self.image_files):  # 用list防止遍历时修改
            label_path = self.get_label_path(img_name)
            img_path = os.path.join(self.image_dir, img_name)
            should_delete = False

            # 检查1：没有标签文件
            if not os.path.exists(label_path):
                should_delete = True
            else:
                # 检查2：标签文件存在但内容为空或无有效目标
                try:
                    with open(label_path, "r") as f:
                        lines = [line.strip() for line in f if line.strip()]
                    if not lines:
                        should_delete = True
                except Exception:
                    should_delete = True

            # 执行删除
            if should_delete:
                # 删除图片
                try:
                    os.remove(img_path)
                    removed_images += 1
                    self.image_files.remove(img_name)
                except Exception as e:
                    print(f"删除图片失败 {img_path}: {e}")

                # 删除标签文件（如果存在）
                if os.path.exists(label_path):
                    try:
                        os.remove(label_path)
                        removed_labels += 1
                    except Exception as e:
                        print(f"删除标签失败 {label_path}: {e}")

        # 第二步：删除孤立的空白标签文件（没有对应图片的标签文件）
        if labels_dir and os.path.exists(labels_dir):
            try:
                label_files = list(Path(labels_dir).glob("*.txt"))
                for label_file in label_files:
                    # 获取对应的图片文件名
                    img_name = label_file.stem
                    # 支持的图片扩展名
                    img_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
                    has_corresponding_image = False

                    for ext in img_extensions:
                        img_path = os.path.join(self.image_dir, img_name + ext)
                        if os.path.exists(img_path):
                            has_corresponding_image = True
                            break

                    # 如果没有对应的图片文件，检查标签是否为空
                    if not has_corresponding_image:
                        try:
                            with open(label_file, 'r') as f:
                                lines = [line.strip() for line in f if line.strip()]
                            if not lines:
                                # 标签为空且无对应图片，删除标签文件
                                os.remove(label_file)
                                orphan_labels_removed += 1
                                print(f"删除孤立空白标签: {label_file.name}")
                        except Exception as e:
                            print(f"处理孤立标签失败 {label_file}: {e}")
            except Exception as e:
                print(f"扫描孤立标签时出错: {e}")

        # 更新文件列表
        self.file_list.clear()
        self.file_list.addItems(self.image_files)

        # 【修复】删除图片后，更新current_image_index并重新加载
        if self.image_files:
            # 如果当前索引超出范围，调整为最后一个
            if self.current_image_index >= len(self.image_files):
                self.current_image_index = len(self.image_files) - 1

            # 重新加载当前图片（使用auto_save=False避免重复保存）
            if self.current_image_index >= 0:
                self.load_image(self.current_image_index, auto_save=False)
                self.file_list.setCurrentRow(self.current_image_index)
        else:
            # 如果没有图片了，清空显示
            self.current_image_index = -1
            self.current_image = None
            self.original_image = None
            self.annotations = []
            self.current_annotation = None
            self.image_label.setPixmap(QPixmap())

        # 更新统计信息
        self.update_category_stats()

        # 显示结果
        message = f"已删除 {removed_images} 张无目标图片"
        if removed_labels > 0:
            message += f"\n同时删除了 {removed_labels} 个对应的标签文件"
        if orphan_labels_removed > 0:
            message += f"\n同时删除了 {orphan_labels_removed} 个孤立的空白标签文件"
        self.status_bar.showMessage(message)
        QMessageBox.information(self, "删除完成", message)

    def prev_image(self):
        """上一张图片（自动保存当前标注）"""
        if not self.image_files:
            return
        if self.current_image_index > 0:
            new_index = self.current_image_index - 1
            self.load_image(new_index, auto_save=True)
            self.file_list.setCurrentRow(new_index)
            self.status_bar.showMessage(f"已切换到上一张: {self.image_files[new_index]}")
        else:
            self.status_bar.showMessage("已经是第一张图片了")

    def open_preprocessing_window(self):
        """打开预处理窗口"""
        if not self.image_dir:
            QMessageBox.warning(self, "警告", "请先选择图像文件夹")
            return

        labels_dir = self.get_labels_dir()
        if not labels_dir:
            QMessageBox.warning(self, "警告", "请先选择标签文件夹")
            return

        # 打开预处理窗口
        self.preprocessing_window = PreprocessingWindow(
            self.image_dir,
            labels_dir,
            self.categories,
            self
        )
        self.preprocessing_window.show()

    def next_image(self):
        """下一张图片（自动保存当前标注，并自动新建标注对象）"""
        if not self.image_files:
            return
        if self.current_image_index < len(self.image_files) - 1:
            new_index = self.current_image_index + 1
            self.load_image(new_index, auto_save=True)
            self.file_list.setCurrentRow(new_index)

            # 自动新建标注对象（如果已定义类别）
            current_category_id = self.category_combo.currentIndex()
            if current_category_id >= 0:
                self.start_new_annotation()
                self.status_bar.showMessage(f"已切换到下一张并创建新标注: {self.image_files[new_index]}")
            else:
                self.status_bar.showMessage(f"已切换到下一张: {self.image_files[new_index]}（请先定义类别）")
        else:
            self.status_bar.showMessage("已经是最后一张图片了")

# 运行应用程序
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = KeypointAnnotationTool()
    window.show()
    sys.exit(app.exec_())