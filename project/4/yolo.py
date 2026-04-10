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
from PIL import Image, ImageDraw, ImageFont
import os
import torch
import torchvision

# 初始化 Haar 人脸检测器
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

class FaceRecognitionServer(QThread):
    def __init__(self, host='localhost', port=5000):
        super().__init__()
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind((host, port))
        self.server.listen(5)
        self.running = True
        
        # 加载本地YOLOv5模型
        # self.model = torch.hub.load('ultralytics/yolov5', 'custom', path='yolov5s.pt')
        # self.model.eval()
        # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # self.model.to(self.device)
        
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
            
            # Haar 人脸检测
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            if len(faces) == 0:
                return None, 0

            best_match = None
            min_distance = float('inf')
            
            for (x, y, w, h) in faces:
                face_image = image[y:y+h, x:x+w]
                
                face_encoding = face_recognition.face_encodings(face_image)
                
                if face_encoding:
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
                            feature = np.frombuffer(feature_blob, dtype=np.float64)
                            distance = face_recognition.face_distance([feature], face_encoding[0])[0]
                            
                            if distance < threshold and distance < min_distance:
                                min_distance = distance
                                best_match = name
                    
                    conn.close()
                    
            confidence = 1 - min_distance if min_distance != float('inf') else 0
            return best_match, round(confidence * 100, 2)
            
        except Exception as e:
            logging.error(f"识别失败: {e}")
            return None, 0

class FaceRecognitionClient(QMainWindow):
    def __init__(self):
        super().__init__()
        
        # 初始化变量
        self.result_image = None
        
        print("开始加载YOLOv5模型...")
        # 加载 YOLOv5-Face 模型
        self.model = torch.hub.load(
            r'D:\code\pythonProject3\yolov5-face-master',  # 本地 YOLOv5-Face 仓库路径
            'custom',                                       # 指定自定义模型
            r'D:\code\pythonProject3\yolov5s-face.pt',  # 模型权重文件路径（位置参数）
            source='local'                                  # 指定从本地加载
        )
        self.model.eval()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        print("YOLOv5模型加载完成")
        
        # 初���化界面
        self.initUI()

    def connect_to_server(self):
        try:
            client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client.settimeout(5)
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
        
        title_label = QLabel('人脸识别系统')
        title_label.setStyleSheet("""
            font-size: 24px;
            color: #1976D2;
            font-weight: bold;
            padding: 10px;
        """)
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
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
        
        button_layout = QHBoxLayout()
        self.select_btn = QPushButton('选择图片')
        self.select_btn.clicked.connect(self.select_file)
        self.recognize_btn = QPushButton('开始识别')
        self.recognize_btn.clicked.connect(self.recognize_face)
        self.recognize_btn.setEnabled(False)
        button_layout.addWidget(self.select_btn)
        button_layout.addWidget(self.recognize_btn)
        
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
        
        button_layout.addWidget(self.save_btn)
        preview_layout.addLayout(button_layout)
        main_layout.addWidget(preview_group)
        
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
            logging.info(f"开始识别图片: {self.current_filepath}")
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
                self.save_btn.setEnabled(True)
                logging.info("识别完成并更新UI")
            else:
                logging.info("未检测到人脸")
                
        except Exception as e:
            logging.error(f"识别失败: {e}")
            QMessageBox.critical(self, "错误", str(e))
        finally:
            self.progress_bar.hide()

    def closeEvent(self, event):
        self.server_running = False
        event.accept()
                
    def find_multiple_faces(self, photo_path: str, threshold: float = 0.6):
        try:
            print("开始处理图片...")
            image_data = np.fromfile(photo_path, dtype=np.uint8)
            image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            
            if image is None:
                print("无法读取图片")
                return None

            print("转换颜色空间...")
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 使用YOLOv5检测人脸
            print("开始YOLOv5人脸检测...")
            results = self.model(rgb_image)
            detections = results.xyxy[0].cpu().numpy()
            
            # 过滤检测结果
            face_boxes = []
            for det in detections:
                x1, y1, x2, y2, conf, cls = det
                if conf > 0.5:  # 置信度阈值
                    face_boxes.append((int(x1), int(y1), int(x2), int(y2)))
            
            print(f"检测到 {len(face_boxes)} 个人脸")
            
            if not face_boxes:
                print("未检测到人脸")
                return image
                
            # 获取数据库中的人脸特征
            print("从数据库获取特征...")
            try:
                conn = sqlite3.connect('face_database.db')
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT students.student_name, sp.feature_hog_basic 
                    FROM student_photos sp
                    INNER JOIN students ON sp.student_id = students.id
                    WHERE sp.feature_hog_basic IS NOT NULL
                """)
                
                known_faces = {}
                for name, feature_blob in cursor.fetchall():
                    if feature_blob:
                        known_faces[name] = np.frombuffer(feature_blob, dtype=np.float64)
                conn.close()
                
                print(f"已加载 {len(known_faces)} 个已知人脸特征")
                
            except Exception as e:
                print(f"数据库操作失败: {e}")
                return None
            
            # 处理每个检测到的人脸
            print("开始处理检测到的人脸...")
            for (x1, y1, x2, y2) in face_boxes:
                try:
                    # 提取人脸区域
                    face_img = rgb_image[y1:y2, x1:x2]
                    
                    # 提取人脸特征
                    face_encodings = face_recognition.face_encodings(face_img)
                    
                    if face_encodings:
                        face_encoding = face_encodings[0]
                        
                        # 寻找最佳匹配
                        best_match = None
                        min_distance = float('inf')
                        
                        for name, known_encoding in known_faces.items():
                            distance = face_recognition.face_distance([known_encoding], face_encoding)[0]
                            if distance < threshold and distance < min_distance:
                                min_distance = distance
                                best_match = name
                        
                        # 绘制人脸框和标签
                        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # 计算置信度
                        confidence = round((1 - min_distance) * 100, 2) if best_match else 0
                        
                        # 绘制标签
                        if best_match:
                            label = f"{best_match} ({confidence}%)"
                            print(f"找到匹配: {label}")
                        else:
                            label = "未知"
                            print("未找到匹配")
                        
                        # 使用PIL绘制中文
                        img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                        draw = ImageDraw.Draw(img_pil)
                        font = ImageFont.truetype("simhei.ttf", 20)
                        draw.text((x1, y1-25), label, font=font, fill=(255, 0, 0))
                        image = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
                        
                except Exception as e:
                    print(f"处理人脸失败: {e}")
                    continue
            
            print("处理完成")
            self.result_image = image
            return image
            
        except Exception as e:
            print(f"发生错误: {e}")
            logging.error(f"处理失败: {e}")
            return None

    def save_result(self):
        if not hasattr(self, 'result_image') or self.result_image is None:
            QMessageBox.warning(self, "警告", "没有可保存的识别结果！")
            return
            
        try:
            initial_path = os.path.expanduser('~/Desktop')
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "保存识别结果",
                initial_path,
                "JPG文件 (*.jpg);;PNG文件 (*.png)"
            )
            
            logging.info(f"选择的保存路径: {file_path}")
            
            if file_path:
                if not file_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                    file_path += '.jpg'
                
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
            current_pixmap = self.image_label.pixmap()
            if (current_pixmap):
                popup = ImagePopup(current_pixmap)
                popup.exec_()

class ImagePopup(QDialog):
    def __init__(self, pixmap):
        super().__init__()
        self.initUI(pixmap)
        
    def initUI(self, pixmap):
        self.setWindowTitle('查看大图')
        self.setGeometry(100, 100, 800, 600)
        
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        
        self.image_label = QLabel()
        self.image_label.setPixmap(pixmap)
        self.image_label.setScaledContents(True)
        
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setMinimum(10)
        self.zoom_slider.setMaximum(200)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self.zoom_image)
        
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


def main():
    try:
        print("程序开始启动...")
        
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
        print("QApplication创建成功")
        
        print("开始创建客户端窗口...")
        client = FaceRecognitionClient()
        print("客户端窗口创建成功")
        
        print("开始显示窗口...")
        client.show()
        print("窗口显示命令已执行")
        
        print("开始创建服务器...")
        server = FaceRecognitionServer()
        server.start()
        print("服务器启动成功")
        
        print("开始事件循环...")
        sys.exit(app.exec_())
    except Exception as e:
        print(f"程序启动错误: {e}")

if __name__ == '__main__':
    print("开始执行main函数")
    main()