import socket
import json
import sys
import cv2
import numpy as np
import face_recognition
import logging
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import sqlite3
import time
import dlib
from PIL import Image, ImageDraw, ImageFont
import os
import urllib.request

class FaceRecognitionServer(QThread):
    def __init__(self, host='localhost', port=5000):
        super().__init__()
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind((host, port))
        self.server.listen(5)
        self.running = True
        
        # 检查并下载模型文件
        self.model_path = 'shape_predictor_68_face_landmarks.dat'
        self.face_rec_model_path = 'dlib_face_recognition_resnet_model_v1.dat'
        
        if not os.path.exists(self.model_path):
            print("下载人脸特征点模型...")
            url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
            urllib.request.urlretrieve(url, self.model_path + '.bz2')
            os.system(f'bzip2 -d {self.model_path}.bz2')
            
        if not os.path.exists(self.face_rec_model_path):
            print("下载人脸识别模型...")
            url = "http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2"
            urllib.request.urlretrieve(url, self.face_rec_model_path + '.bz2')
            os.system(f'bzip2 -d {self.face_rec_model_path}.bz2')
            
        # 初始化dlib模型
        try:
            self.detector = dlib.get_frontal_face_detector()
            self.predictor = dlib.shape_predictor(self.model_path)
            self.face_rec = dlib.face_recognition_model_v1(self.face_rec_model_path)
            print("模型加载成功")
        except Exception as e:
            logging.error(f"模型加载失败: {e}")
            raise
        
    def run(self):
        while self.running:
            try:
                client, addr = self.server.accept()
                data = client.recv(1024).decode('utf-8')
                photo_path = json.loads(data)['path']
                
                name, confidence = self.find_person_by_photo(photo_path)
                
                response = {
                    'success': bool(name),
                    'name': name,
                    'confidence': confidence
                }
                
                client.send(json.dumps(response).encode('utf-8'))
                client.close()
            except Exception as e:
                logging.error(f"服务器错误: {e}")
                
    def stop(self):
        self.running = False
        self.server.close()
        
    def find_person_by_photo(self, photo_path: str, threshold: float = 0.6) -> tuple:
        try:
            image_data = np.fromfile(photo_path, dtype=np.uint8)
            image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            
            if image is None:
                return None, 0
                
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(image, model='hog')
            
            if not face_locations:
                return None, 0
                
            input_encoding = face_recognition.face_encodings(image, face_locations)[0]
            
            conn = sqlite3.connect('face_database.db')
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT students.student_name, sp.feature_hog_basic 
                FROM student_photos sp
                INNER JOIN students ON sp.student_id = students.id
                WHERE sp.feature_hog_basic IS NOT NULL
            """)
            
            best_match = None
            min_distance = float('inf')
            
            for name, feature_blob in cursor.fetchall():
                if feature_blob is None:
                    continue
                    
                feature = np.frombuffer(feature_blob, dtype=np.float64)
                distance = face_recognition.face_distance([feature], input_encoding)[0]
                
                if distance < threshold and distance < min_distance:
                    min_distance = distance
                    best_match = name
            
            conn.close()
            confidence = 1 - min_distance if min_distance != float('inf') else 0
            return best_match, round(confidence * 100, 2)
            
        except Exception as e:
            logging.error(f"识别失败: {e}")
            return None, 0

    def find_multiple_faces(self, photo_path: str, threshold: float = 0.6):
        try:
            image_data = np.fromfile(photo_path, dtype=np.uint8)
            image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            
            if image is None:
                return None

            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 使用dlib的人脸检测器
            detector = dlib.get_frontal_face_detector()
            predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
            face_rec = dlib.face_recognition_model_v1('dlib_face_recognition_resnet_model_v1.dat')
            
            # 多尺度检测
            all_detections = []
            scales = [1.0, 1.5, 2.0]
            
            for scale in scales:
                if scale != 1.0:
                    width = int(rgb_image.shape[1] * scale)
                    height = int(rgb_image.shape[0] * scale)
                    scaled_image = cv2.resize(rgb_image, (width, height))
                else:
                    scaled_image = rgb_image
                    
                # 使用dlib检测人脸
                dets = detector(scaled_image, 1)
                
                # 还原坐标到原始尺寸
                if scale != 1.0:
                    dets = [
                        dlib.rectangle(
                            int(d.left()/scale), 
                            int(d.top()/scale),
                            int(d.right()/scale), 
                            int(d.bottom()/scale)
                        ) for d in dets
                    ]
                
                all_detections.extend(dets)
            
            # 提取特征和匹配
            for det in all_detections:
                # 获取人脸关键点
                shape = predictor(rgb_image, det)
                
                # 提取特征
                face_descriptor = face_rec.compute_face_descriptor(rgb_image, shape, num_jitters=3)
                face_encoding = np.array(face_descriptor)
                
                # 数据库匹配
                best_match = None
                min_distance = float('inf')
                
                for name, known_encoding in self._known_faces_cache.items():
                    distance = np.linalg.norm(face_encoding - known_encoding)
                    
                    # 根据人脸大小调整阈值
                    face_size = (det.bottom() - det.top()) * (det.right() - det.left())
                    size_factor = 1 + (1000000 / max(face_size, 1))
                    adjusted_threshold = threshold * size_factor
                    
                    if distance < adjusted_threshold and distance < min_distance:
                        min_distance = distance
                        best_match = name
                
                # 绘制结果
                if best_match:
                    left = det.left()
                    top = det.top()
                    right = det.right()
                    bottom = det.bottom()
                    
                    cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
                    confidence = round((1 - min_distance) * 100, 1)
                    label = f"{best_match} ({confidence}%)"
                    
                    img_pil = Image.fromarray(image)
                    draw = ImageDraw.Draw(img_pil)
                    font = ImageFont.truetype("simhei.ttf", 20)
                    draw.text((left, top - 25), label, font=font, fill=(0, 255, 0))
                    image = np.array(img_pil)
            
            return image
            
        except Exception as e:
            logging.error(f"处理失败: {e}")
            return None

class ImagePopup(QDialog):
    def __init__(self, pixmap):
        super().__init__()
        self.initUI(pixmap)
        
    def initUI(self, pixmap):
        self.setWindowTitle('查看大图')
        self.setGeometry(100, 100, 800, 600)
        
        # Create scroll area
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        
        # Create widget to hold image
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        
        # Create image label
        self.image_label = QLabel()
        self.image_label.setPixmap(pixmap)
        self.image_label.setScaledContents(True)
        
        # Add zoom slider
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setMinimum(10)
        self.zoom_slider.setMaximum(200)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self.zoom_image)
        
        # Set initial size
        self.original_pixmap = pixmap
        self.update_image_size(100)
        
        layout.addWidget(self.image_label)
        layout.addWidget(self.zoom_slider)
        
        main_layout = QVBoxLayout(self)
        main_layout.addWidget(scroll)
        
    def zoom_image(self, value):
        self.update_image_size(value)
        
    def update_image_size(self, zoom_value):
        scaled_width = int(self.original_pixmap.width() * zoom_value / 100)
        scaled_height = int(self.original_pixmap.height() * zoom_value / 100)
        scaled_pixmap = self.original_pixmap.scaled(
            scaled_width, 
            scaled_height,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled_pixmap)

class FaceRecognitionClient(QMainWindow):
    def __init__(self):
        super().__init__()
        self.result_image = None  # Store processed image
        self._known_faces_cache = {}  # 初始化_known_faces_cache
        self.initUI()
        self.server_running = True

    def connect_to_server(self):
        """Create new socket connection"""
        try:
            client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client.settimeout(5)  # Add timeout
            client.connect(('localhost', 5000))
            return client
        except Exception as e:
            logging.error(f"连接服务器失败: {e}")
            return None
        
    def initUI(self):
        self.setWindowTitle('人脸识别系统')
        self.setGeometry(300, 300, 800, 600)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QPushButton {
                background-color: #2196F3;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 4px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QLabel {
                font-size: 14px;
                color: #333;
            }
        """)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)
        
        # 标题
        title_label = QLabel('人脸识别系统')
        title_label.setStyleSheet("""
            font-size: 24px;
            color: #1976D2;
            font-weight: bold;
            padding: 10px;
        """)
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        # 图片预览区域
        preview_group = QGroupBox('图片预览')
        preview_group.setStyleSheet("""
            QGroupBox {
                border: 2px solid #BBDEFB;
                border-radius: 6px;
                margin-top: 10px;
                font-size: 14px;
            }
            QGroupBox::title {
                color: #1976D2;
            }
        """)
        preview_layout = QVBoxLayout(preview_group)
        
        self.image_label = QLabel()
        self.image_label.setMinimumSize(400, 300)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("""
            border: 1px dashed #BBDEFB;
            background-color: white;
        """)
        preview_layout.addWidget(self.image_label)
        
        # 按钮区域
        button_layout = QHBoxLayout()
        self.select_btn = QPushButton('选择图片')
        self.select_btn.clicked.connect(self.select_file)
        self.recognize_btn = QPushButton('开始识别')
        self.recognize_btn.clicked.connect(self.recognize_face)
        self.recognize_btn.setEnabled(False)
        button_layout.addWidget(self.select_btn)
        button_layout.addWidget(self.recognize_btn)
        
        # Add save button
        self.save_btn = QPushButton('保存结果')
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_result)
        self.save_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)
        
        # Add button to layout
        button_layout.addWidget(self.save_btn)  # Add to existing button layout
        
        preview_layout.addLayout(button_layout)
        
        main_layout.addWidget(preview_group)
        
        # 结果显示区域
        result_group = QGroupBox('识别结果')
        result_group.setStyleSheet("""
            QGroupBox {
                border: 2px solid #BBDEFB;
                border-radius: 6px;
                margin-top: 10px;
                font-size: 14px;
            }
            QGroupBox::title {
                color: #1976D2;
            }
        """)
        result_layout = QVBoxLayout(result_group)
        
        self.result_label = QLabel('等待识别...')
        self.result_label.setStyleSheet("""
            padding: 20px;
            font-size: 16px;
            color: #666;
            background-color: white;
            border-radius: 4px;
        """)
        self.result_label.setAlignment(Qt.AlignCenter)
        result_layout.addWidget(self.result_label)
        
        main_layout.addWidget(result_group)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: none;
                border-radius: 4px;
                text-align: center;
                background-color: #E3F2FD;
            }
            QProgressBar::chunk {
                background-color: #2196F3;
            }
        """)
        self.progress_bar.hide()
        main_layout.addWidget(self.progress_bar)
        
        # Make image label clickable
        self.image_label.setCursor(Qt.PointingHandCursor)
        self.image_label.mousePressEvent = self.show_full_image
        
    def select_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, 
            "选择图片",
            "",
            "Images (*.jpg *.jpeg *.png)"
        )
        
        if filepath:
            self.current_filepath = filepath
            pixmap = QPixmap(filepath)
            scaled_pixmap = pixmap.scaled(
                400, 300, 
                Qt.KeepAspectRatio, 
                Qt.SmoothTransformation
            )
            self.image_label.setPixmap(scaled_pixmap)
            self.recognize_btn.setEnabled(True)
    
    def recognize_face(self):
        if not hasattr(self, 'current_filepath'):
            return
            
        try:
            self.progress_bar.show()
            self.result_image = self.find_multiple_faces(self.current_filepath)
            
            if self.result_image is not None:
                height, width = self.result_image.shape[:2]
                bytes_per_line = 3 * width
                qt_image = QImage(
                    self.result_image.data,
                    width,
                    height,
                    bytes_per_line,
                    QImage.Format_RGB888
                )
                pixmap = QPixmap.fromImage(qt_image)
                scaled_pixmap = pixmap.scaled(
                    400, 300,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                self.image_label.setPixmap(scaled_pixmap)
                self.save_btn.setEnabled(True)  # 启用保存按钮
                
        except Exception as e:
            logging.error(f"识别失败: {e}")
            QMessageBox.critical(self, "错误", str(e))
        finally:
            self.progress_bar.hide()

    def closeEvent(self, event):
        """Handle window close"""
        self.server_running = False
        event.accept()
                
    def find_multiple_faces(self, photo_path: str, threshold: float = 0.6):
        try:
            image_data = np.fromfile(photo_path, dtype=np.uint8)
            image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            
            if image is None:
                return None

            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 使用dlib的人脸检测器
            detector = dlib.get_frontal_face_detector()
            predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
            face_rec = dlib.face_recognition_model_v1('dlib_face_recognition_resnet_model_v1.dat')
            
            # 多尺度检测
            all_detections = []
            scales = [1.0, 1.5, 2.0]
            
            for scale in scales:
                if scale != 1.0:
                    width = int(rgb_image.shape[1] * scale)
                    height = int(rgb_image.shape[0] * scale)
                    scaled_image = cv2.resize(rgb_image, (width, height))
                else:
                    scaled_image = rgb_image
                    
                # 使用dlib检测人脸
                dets = detector(scaled_image, 1)
                
                # 还原坐标到原始尺寸
                if scale != 1.0:
                    dets = [
                        dlib.rectangle(
                            int(d.left()/scale), 
                            int(d.top()/scale),
                            int(d.right()/scale), 
                            int(d.bottom()/scale)
                        ) for d in dets
                    ]
                
                all_detections.extend(dets)
            
            # 提取特征和匹配
            for det in all_detections:
                # 获取人脸关键点
                shape = predictor(rgb_image, det)
                
                # 提取特征
                face_descriptor = face_rec.compute_face_descriptor(rgb_image, shape, num_jitters=3)
                face_encoding = np.array(face_descriptor)
                
                # 数据库匹配
                best_match = None
                min_distance = float('inf')
                
                # 缓存数据库查询
                if not self._known_faces_cache:
                    conn = sqlite3.connect('face_database.db')
                    cursor = conn.cursor()
                    cursor.execute("""
                        SELECT students.student_name, sp.feature_hog_basic 
                        FROM student_photos sp
                        INNER JOIN students ON sp.student_id = students.id
                        WHERE sp.feature_hog_basic IS NOT NULL
                    """)
                    
                    for name, feature_blob in cursor.fetchall():
                        if feature_blob:
                            self._known_faces_cache[name] = np.frombuffer(feature_blob, dtype=np.float64)
                    conn.close()
                
                for name, known_encoding in self._known_faces_cache.items():
                    distance = np.linalg.norm(face_encoding - known_encoding)
                    
                    # 根据人脸大小调整阈值
                    face_size = (det.bottom() - det.top()) * (det.right() - det.left())
                    size_factor = 1 + (1000000 / max(face_size, 1))
                    adjusted_threshold = threshold * size_factor
                    
                    if distance < adjusted_threshold and distance < min_distance:
                        min_distance = distance
                        best_match = name
                
                # 绘制结果
                if best_match:
                    left = det.left()
                    top = det.top()
                    right = det.right()
                    bottom = det.bottom()
                    
                    cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
                    confidence = round((1 - min_distance) * 100, 1)
                    label = f"{best_match} ({confidence}%)"
                    
                    img_pil = Image.fromarray(image)
                    draw = ImageDraw.Draw(img_pil)
                    font = ImageFont.truetype("simhei.ttf", 20)
                    draw.text((left, top - 25), label, font=font, fill=(0, 255, 0))
                    image = np.array(img_pil)
            
            return image
            
        except Exception as e:
            logging.error(f"处理失败: {e}")
            return None

    def save_result(self):
        if not hasattr(self, 'result_image') or self.result_image is None:
            QMessageBox.warning(self, "警告", "没有可保存的识别结果！")
            return
            
        try:
            initial_path = os.path.expanduser('~/Desktop')  # 默认保存到桌面
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "保存识别结果",
                initial_path,
                "JPG文件 (*.jpg);;PNG文件 (*.png)"
            )
            
            logging.info(f"选择的保存路径: {file_path}")
            
            if file_path:
                # 确保有正确的扩展名
                if not file_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                    file_path += '.jpg'
                
                # 转换颜色空间并保存
                save_image = cv2.cvtColor(self.result_image, cv2.COLOR_RGB2BGR)
                try:
                    success = cv2.imwrite(file_path, save_image)
                except Exception as e:
                    logging.error(f"保存图片失败: {e}")
                    raise Exception(f"保存图片失败: {e}")
                
                if success and os.path.exists(file_path):
                    logging.info(f"图片已成功保存到: {file_path}")
                    QMessageBox.information(self, "成功", f"图片已保存至:\n{file_path}")
                else:
                    raise Exception(f"文件未能保存到: {file_path}")
                    
        except Exception as e:
            logging.error(f"保存失败: {e}")
            QMessageBox.critical(
                self, 
                "错误", 
                f"保存失败: {str(e)}\n保存路径: {file_path}\n请检查文件权限和磁盘空间。"
            )

    def show_full_image(self, event):
        if hasattr(self, 'current_filepath'):
            # Get the current displayed image
            current_pixmap = self.image_label.pixmap()
            if current_pixmap:
                # Show popup with full image
                popup = ImagePopup(current_pixmap)
                popup.exec_()

def main():
    app = QApplication(sys.argv)
    
    # 启动服务器
    server = FaceRecognitionServer()
    server.start()
    
    # 启动客户端
    client = FaceRecognitionClient()
    client.show()
    
    app.exec_()
    server.stop()

if __name__ == '__main__':
    main()