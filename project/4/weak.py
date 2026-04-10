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
from PIL import Image, ImageDraw, ImageFont  # 确保导入 PIL 模块
import os
import dlib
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
                
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 使用 face_recognition 进行人脸检测
            face_locations = face_recognition.face_locations(rgb_image, model='hog')
            
            if len(face_locations) == 0:
                return None, 0

            best_match = None
            min_distance = float('inf')

            # 提取检测到的人脸特征
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
            
            for face_encoding in face_encodings:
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
                        distance = face_recognition.face_distance([feature], face_encoding)[0]
                        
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
        self._known_faces_cache = {}  # 初始化_known_faces_cache
        # 初始化界面
        self.initUI()
        self.server_running = True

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
        
        # 设置图片标签可点击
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
            QApplication.processEvents()
            logging.info(f"开始识别图片: {self.current_filepath}")
            self.result_image = self.find_multiple_faces(self.current_filepath)
            
            if self.result_image is not None:
                # 将图像从 BGR 转换为 RGB
                rgb_image = cv2.cvtColor(self.result_image, cv2.COLOR_BGR2RGB)
                height, width = rgb_image.shape[:2]
                bytes_per_line = 3 * width
                qt_image = QImage(
                    rgb_image.data,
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
                
                self.result_label.setText("识别完成！")
            else:
                logging.info("未检测到人脸")
                QMessageBox.information(self, "提示", "未检测到人脸或识别失败。")
                
        except Exception as e:
            logging.error(f"识别失败: {e}")
            QMessageBox.critical(self, "错误", str(e))
        finally:
            self.progress_bar.hide()
            QApplication.processEvents()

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
            
            # 使用 face_recognition 进行人脸检测
            print("开始人脸检测...")
            face_locations = face_recognition.face_locations(rgb_image, model='hog')  # 使用 'hog' 模型

            print(f"检测到 {len(face_locations)} 个人脸")

            if not face_locations:
                print("未检测到人脸")
                return image  # 返回原图

            # 提取检测到的人脸特征
            face_encodings = face_recognition.face_encodings(rgb_image, face_locations)

            # 从数据库加载已知人脸特征
            print("从数据库获取特征...")
            conn = sqlite3.connect('face_database.db')
            cursor = conn.cursor()
            cursor.execute("""
                SELECT students.student_name, sp.feature_hog_basic 
                FROM student_photos sp
                INNER JOIN students ON sp.student_id = students.id
                WHERE sp.feature_hog_basic IS NOT NULL
            """)

            known_face_encodings = []
            known_face_names = []

            for name, feature_blob in cursor.fetchall():
                if feature_blob:
                    feature = np.frombuffer(feature_blob, dtype=np.float64)
                    known_face_encodings.append(feature)
                    known_face_names.append(name)
            conn.close()

            print(f"已加载 {len(known_face_encodings)} 个已知人脸特征")

            # 匹配人脸并标记
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                # 进行人脸匹配
                distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                min_distance = np.min(distances)
                best_match_index = np.argmin(distances)

                if min_distance < threshold:
                    name = known_face_names[best_match_index]
                    confidence = round((1 - min_distance) * 100, 2)
                    label = f"{name} ({confidence}%)"
                    print(f"找到匹配: {label}")
                else:
                    # 未匹配到已知人脸
                    label = "未知"
                    print("未找到匹配")

                # 绘制人脸框
                cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)

                # 使用 PIL 在图像上绘制姓名标签
                pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(pil_image)
                try:
                    font = ImageFont.truetype("C:/Windows/Fonts/simhei.ttf", 20)  # 确保字体文件路径正确
                except IOError:
                    font = ImageFont.load_default()

                # 获取文本边界框并计算尺寸
                bbox = draw.textbbox((0, 0), label, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # 创建标签背景
                label_bg = Image.new('RGB', (text_width, text_height), color=(0, 255, 0))
                draw_bg = ImageDraw.Draw(label_bg)
                draw_bg.text((0, 0), label, font=font, fill=(255, 255, 255))

                # 计算标签位置，避免超出图像边界
                label_pos_x = max(left, 0)
                label_pos_y = max(top - text_height, 0)

                # 将标签粘贴到图像上
                pil_image.paste(label_bg, (label_pos_x, label_pos_y))

                # 转回 OpenCV 格式
                image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

            print("处理完成")
            self.result_image = image
            return image

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"发生错误: {e}")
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
                "JPG文件 (*.jpg);;PNG���件 (*.png)"
            )
            
            logging.info(f"选择的保存路径: {file_path}")
            
            if file_path:
                if not file_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                    file_path += '.jpg'
                
                save_image = self.result_image
                try:
                    success = cv2.imencode('.jpg', save_image)[1].tofile(file_path)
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
        if hasattr(self, 'result_image') and self.result_image is not None:
            image = self.result_image
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width = rgb_image.shape[:2]
            bytes_per_line = 3 * width
            qt_image = QImage(
                rgb_image.data,
                width,
                height,
                bytes_per_line,
                QImage.Format_RGB888
            )
            pixmap = QPixmap.fromImage(qt_image)
            popup = ImagePopup(pixmap)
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
        
        layout.addWidget(self.image_label)
        
        main_layout = QVBoxLayout(self)
        main_layout.addWidget(scroll)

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