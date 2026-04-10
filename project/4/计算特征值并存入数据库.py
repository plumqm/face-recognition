import sys
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import sqlite3
import cv2
import numpy as np
import face_recognition
import os
from pathlib import Path
from tqdm import tqdm
import logging
from pypinyin import pinyin, Style
from typing import Dict

logging.basicConfig(level=logging.INFO)

class MultiFaceProcessor:
    def __init__(self, db_path: str = "face_database.db"):
        logging.info(f"初始化数据库连接: {db_path}")
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self.add_feature_columns()
        
    def add_feature_columns(self):
        """Add columns for different feature types if they don't exist"""
        feature_columns = [
            'feature_hog_basic',   # HOG with basic params
            'feature_hog_enhanced', # HOG with enhanced params
            'feature_cnn',         # CNN features
            'feature_hog_max'      # HOG with max params
        ]
        
        for column in feature_columns:
            try:
                self.cursor.execute(f"""
                    ALTER TABLE student_photos 
                    ADD COLUMN {column} BLOB
                """)
                self.conn.commit()
            except sqlite3.OperationalError:
                pass  # Column already exists

    def extract_features(self, image: np.ndarray) -> dict:
        """Extract features using different models"""
        features = {}
        strategies = {
            'hog_basic': {'model': 'hog', 'upsample': 1, 'jitters': 1},
            'hog_enhanced': {'model': 'hog', 'upsample': 2, 'jitters': 2},
            'cnn': {'model': 'cnn', 'upsample': 1, 'jitters': 2},
            'hog_max': {'model': 'hog', 'upsample': 3, 'jitters': 3}
        }
        
        for name, params in strategies.items():
            try:
                face_locations = face_recognition.face_locations(
                    image,
                    model=params['model'],
                    number_of_times_to_upsample=params['upsample']
                )
                
                if face_locations:
                    encodings = face_recognition.face_encodings(
                        image,
                        face_locations,
                        num_jitters=params['jitters']
                    )
                    if encodings:
                        features[name] = encodings[0]
                        
            except Exception as e:
                print(f"{name} 特征提取失败: {str(e)}")
                
        return features

    def save_features(self, photo_path: str, features: Dict[str, np.ndarray], student_id: int) -> bool:
        """Save multiple feature types to database"""
        try:
            if not features:
                print(f"没有特征需要保存: {photo_path}")
                return False
                
            # Debug print features
            print(f"\n准备保存特征:")
            print(f"照片路径: {photo_path}")
            print(f"特征类型: {list(features.keys())}")
            
            # Prepare SQL insert
            columns = ['student_id', 'photo_path']
            values = [student_id, photo_path]
            placeholders = ['?', '?']
            
            for model, feature in features.items():
                columns.append(f"feature_{model}")
                values.append(feature.tobytes())
                placeholders.append('?')
                print(f"添加特征: {model}, 维度: {feature.shape}")
                
            sql = f"""
                INSERT INTO student_photos ({', '.join(columns)})
                VALUES ({', '.join(placeholders)})
            """
            
            print(f"执行SQL: {sql}")
            print(f"参数数量: {len(values)}")
            
            # Execute and verify
            self.cursor.execute(sql, values)
            rows_affected = self.cursor.rowcount
            self.conn.commit()
            
            print(f"更新完成, 影响行数: {rows_affected}")
            return rows_affected > 0
            
        except Exception as e:
            print(f"保存特征失败: {str(e)}")
            return False

    def process_directory(self, directory: str):
        directory = Path(directory)
        image_files = list(directory.rglob("*.[jJ][pP][gG]"))
        
        success_count = 0
        fail_count = 0
        
        for photo_path in tqdm(image_files, desc="Processing images"):
            try:
                image = cv2.imdecode(
                    np.fromfile(str(photo_path), dtype=np.uint8),
                    cv2.IMREAD_COLOR
                )
                if image is None:
                    continue
                    
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                features = self.extract_features(image)
                
                if features:
                    success = self.save_features(str(photo_path), features)
                    if success:
                        logging.info(f"成功保存特征: {photo_path}")
                        logging.info(f"提取的特征类型: {list(features.keys())}")
                        success_count += 1
                    else:
                        fail_count += 1
                        logging.error(f"保存特征失败: {photo_path}")
                else:
                    fail_count += 1
                    logging.error(f"未提取到特征: {photo_path}")
                    
            except Exception as e:
                fail_count += 1
                logging.error(f"处理失败: {str(e)}")
                
        logging.info(f"\n处理完成! 成功: {success_count}, 失败: {fail_count}")

    def close(self):
        self.conn.close()

class Worker(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal()

    def __init__(self, folder_path, class_name):
        super().__init__()
        self.folder_path = folder_path
        self.class_name = class_name

    def run(self):
        conn = sqlite3.connect('face_database.db')
        cursor = conn.cursor()
        
        # Add class to database
        cursor.execute("INSERT INTO classes (class_name) VALUES (?)", (self.class_name,))
        class_id = cursor.lastrowid
        
        student_folders = os.listdir(self.folder_path)
        total_students = len(student_folders)
        
        for i, student_folder in enumerate(student_folders):
            student_path = os.path.join(self.folder_path, student_folder)
            if os.path.isdir(student_path):
                student_name = student_folder
                pinyin_name = ''.join([p[0] for p in pinyin(student_name, style=Style.NORMAL)])
                cursor.execute("INSERT INTO students (student_name, pinyin_name, class_id) VALUES (?, ?, ?)", (student_name, pinyin_name, class_id))
                student_id = cursor.lastrowid
                
                for photo_file in os.listdir(student_path):
                    photo_path = os.path.join(student_path, photo_file)
                    if os.path.isfile(photo_path) and photo_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.extract_and_save_features(photo_path, student_id, cursor)
            
            self.progress.emit(int((i + 1) / total_students * 100))
        
        conn.commit()
        conn.close()
        self.finished.emit()

    def extract_and_save_features(self, photo_path, student_id, cursor):
        processor = MultiFaceProcessor()
        image = cv2.imread(photo_path)
        if image is not None:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            features = processor.extract_features(rgb_image)
            if features:
                processor.save_features(photo_path, features, student_id)

class FaceRecognitionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle('人脸识别系统')
        self.setGeometry(100, 100, 800, 600)
        
        # Create central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Add Class Section
        class_group = QGroupBox('新增班级')
        class_layout = QHBoxLayout()
        self.class_input = QLineEdit()
        self.class_input.setPlaceholderText('输入班级名称')
        class_layout.addWidget(self.class_input)
        class_group.setLayout(class_layout)
        
        # Image Processing Section
        image_group = QGroupBox('特征提取')
        image_layout = QVBoxLayout()
        select_folder_btn = QPushButton('选择文件夹')
        select_folder_btn.clicked.connect(self.select_folder)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.progress_bar = QProgressBar()
        submit_btn = QPushButton('提交')
        submit_btn.clicked.connect(self.submit)
        image_layout.addWidget(select_folder_btn)
        image_layout.addWidget(self.image_label)
        image_layout.addWidget(self.progress_bar)
        image_layout.addWidget(submit_btn)
        image_group.setLayout(image_layout)
        
        # Class List Section
        list_group = QGroupBox('班级列表')
        list_layout = QVBoxLayout()
        self.class_list = QListWidget()
        self.update_class_list()
        list_layout.addWidget(self.class_list)
        list_group.setLayout(list_layout)
        
        # Add all sections to main layout
        layout.addWidget(class_group)
        layout.addWidget(image_group)
        layout.addWidget(list_group)
        
    def update_class_list(self):
        self.class_list.clear()
        conn = sqlite3.connect('face_database.db')
        cursor = conn.cursor()
        cursor.execute("SELECT class_name FROM classes")
        classes = cursor.fetchall()
        conn.close()
        for class_name in classes:
            self.class_list.addItem(class_name[0])
            
    def select_folder(self):
        self.folder_path = QFileDialog.getExistingDirectory(self, '选择文件夹')
        if self.folder_path:
            self.image_label.setText(f"已选择文件夹: {self.folder_path}")
            
    def submit(self):
        class_name = self.class_input.text()
        if self.folder_path and class_name:
            self.worker = Worker(self.folder_path, class_name)
            self.worker.progress.connect(self.update_progress)
            self.worker.finished.connect(self.on_finished)
            self.worker.start()
            
    def update_progress(self, value):
        self.progress_bar.setValue(value)
        
    def on_finished(self):
        QMessageBox.information(self, '成功', '特征提取完成！')
        self.progress_bar.setValue(0)
        self.update_class_list()

def main():
    app = QApplication(sys.argv)
    ex = FaceRecognitionApp()
    ex.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()