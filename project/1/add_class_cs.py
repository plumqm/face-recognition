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
from concurrent.futures import ThreadPoolExecutor, as_completed
import mmap
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from functools import partial
import sqlite3
from PyQt5.QtCore import QThread, pyqtSignal
import concurrent.futures

logging.basicConfig(level=logging.INFO)

def extract_features(image: np.ndarray, progress_callback=None) -> dict:
    """提取特征并支持进度回调"""
    features = {}
    # 简化策略,减少处理时间
    strategies = {
        'hog_basic': {'model': 'hog', 'upsample': 1, 'jitters': 1},
        'cnn': {'model': 'cnn', 'upsample': 1, 'jitters': 1}
    }
    
    total = len(strategies)
    for idx, (name, params) in enumerate(strategies.items()):
        try:
            # 分批处理图片
            face_locations = face_recognition.face_locations(
                image,
                model=params['model'],
                number_of_times_to_upsample=params['upsample']
            )
            
            if face_locations:
                face_encodings = face_recognition.face_encodings(
                    image,
                    face_locations,
                    num_jitters=params['jitters']
                )
                features[name] = face_encodings[0]
            
            # 进度回调
            if progress_callback:
                progress = int(((idx + 1) / total) * 100)
                progress_callback(progress)
                
        except Exception as e:
            logging.error(f"特征提取失败 {name}: {str(e)}")
            continue
            
    return features

class FeatureExtractor:
    def __init__(self, max_workers=4):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self._is_running = True
        
    def process_batch(self, images: Dict[str, np.ndarray], progress_callback=None):
        """批量处理图片"""
        futures = {}
        results = {}
        
        for img_path, img in images.items():
            if not self._is_running:
                break
            future = self.executor.submit(extract_features, img, progress_callback)
            futures[future] = img_path
            
        for future in as_completed(futures):
            if not self._is_running:
                break
            img_path = futures[future]
            try:
                result = future.result(timeout=30)  # 添加超时
                results[img_path] = result
            except Exception as e:
                logging.error(f"处理失败 {img_path}: {str(e)}")
                
        return results
        
    def stop(self):
        """停止处理"""
        self._is_running = False
        self.executor.shutdown(wait=False)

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
        return extract_features(image)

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

    def process_image(self, photo_path: str, student_id: int):
        try:
            image = cv2.imdecode(
                np.fromfile(str(photo_path), dtype=np.uint8),
                cv2.IMREAD_COLOR
            )
            if image is None:
                return False
                
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            features = self.extract_features(image)
            
            if features:
                success = self.save_features(str(photo_path), features, student_id)
                if success:
                    logging.info(f"成功保存特征: {photo_path}")
                    logging.info(f"提取的特征类型: {list(features.keys())}")
                    return True
                else:
                    logging.error(f"保存特征失败: {photo_path}")
                    return False
            else:
                logging.error(f"未提取到特征: {photo_path}")
                return False
                
        except Exception as e:
            logging.error(f"处理失败: {str(e)}")
            return False

    def process_directory(self, directory: str, student_id: int, progress_callback=None):
        directory = Path(directory)
        image_files = list(directory.rglob("*.[jJ][pP][gG]"))
        
        success_count = 0
        fail_count = 0
        
        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(self.process_image, photo_path, student_id) for photo_path in image_files]
            for i, future in enumerate(tqdm(as_completed(futures), total=len(futures), desc="Processing images")):
                if future.result():
                    success_count += 1
                else:
                    fail_count += 1
                if progress_callback:
                    progress_callback(int((i + 1) / len(futures) * 100))
                
        logging.info(f"\n处理完成! 成功: {success_count}, 失败: {fail_count}")

    def close(self):
        self.conn.close()

class FeatureWorker(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal()

    def __init__(self, folder_path):
        super().__init__()
        self.folder_path = folder_path

    def run(self):
        try:
            processor = MultiFaceProcessor()
            processor.process_directory(self.folder_path, None, self.progress.emit)
            processor.close()
        except Exception as e:
            logging.error(f"处理失败: {str(e)}")
        finally:
            self.finished.emit()

def add_class_to_database(folder_path: str, class_name: str, db_path: str = "face_database.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Check if class already exists
    cursor.execute("SELECT id FROM classes WHERE class_name = ?", (class_name,))
    class_row = cursor.fetchone()
    
    if class_row:
        print(f"班级 '{class_name}' 已经存在.")
        class_id = class_row[0]
    else:
        # Add class to database
        cursor.execute("INSERT INTO classes (class_name) VALUES (?)", (class_name,))
        class_id = cursor.lastrowid
    
    student_folders = os.listdir(folder_path)
    
    for student_folder in student_folders:
        student_path = os.path.join(folder_path, student_folder)
        if os.path.isdir(student_path):
            student_name = student_folder
            pinyin_name = ''.join([p[0] for p in pinyin(student_name, style=Style.NORMAL)])
            cursor.execute("INSERT INTO students (student_name, pinyin_name, class_id) VALUES (?, ?, ?)", (student_name, pinyin_name, class_id))
            student_id = cursor.lastrowid
            
            for photo_file in os.listdir(student_path):
                photo_path = os.path.join(student_path, photo_file)
                if os.path.isfile(photo_path) and photo_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image = cv2.imdecode(
                        np.fromfile(str(photo_path), dtype=np.uint8),
                        cv2.IMREAD_COLOR
                    )
                    if image is not None:
                        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        features = extract_features(rgb_image)
                        if features:
                            cursor.execute("""
                                INSERT INTO student_photos (student_id, photo_path, feature_hog_basic, feature_hog_enhanced, feature_cnn, feature_hog_max)
                                VALUES (?, ?, ?, ?, ?, ?)
                            """, (
                                student_id, photo_path,
                                features.get('hog_basic').tobytes() if 'hog_basic' in features else None,
                                features.get('hog_enhanced').tobytes() if 'hog_enhanced' in features else None,
                                features.get('cnn').tobytes() if 'cnn' in features else None,
                                features.get('hog_max').tobytes() if 'hog_max' in features else None
                            ))
    
    conn.commit()
    conn.close()

def delete_class_from_database(class_name: str, db_path: str = "face_database.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    try:
        # Check if class exists
        cursor.execute("SELECT id FROM classes WHERE class_name = ?", (class_name,))
        class_row = cursor.fetchone()
        
        if not class_row:
            return False
        
        class_id = class_row[0]
        
        # Start transaction
        cursor.execute('BEGIN TRANSACTION')
        
        # Delete related student photos
        cursor.execute("""
            DELETE FROM student_photos
            WHERE student_id IN (
                SELECT id FROM students WHERE class_id = ?
            )
        """, (class_id,))
        
        # Delete related students
        cursor.execute("DELETE FROM students WHERE class_id = ?", (class_id,))
        
        # Delete class
        cursor.execute("DELETE FROM classes WHERE id = ?", (class_id,))
        
        # Update sqlite_sequence for all affected tables
        cursor.execute("UPDATE sqlite_sequence SET seq = (SELECT COUNT(*) FROM classes) WHERE name = 'classes'")
        cursor.execute("UPDATE sqlite_sequence SET seq = (SELECT COUNT(*) FROM students) WHERE name = 'students'")
        cursor.execute("UPDATE sqlite_sequence SET seq = (SELECT COUNT(*) FROM student_photos) WHERE name = 'student_photos'")
        
        conn.commit()
        return True
        
    except Exception as e:
        conn.rollback()
        logging.error(f"删除班级失败: {e}")
        return False
    finally:
        conn.close()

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

        # Add widgets to layout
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
        delete_class_btn = QPushButton('删除选中班级')
        delete_class_btn.clicked.connect(self.delete_class)
        list_layout.addWidget(self.class_list)
        list_layout.addWidget(delete_class_btn)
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
            add_class_to_database(self.folder_path, class_name)
            self.update_class_list()
            QMessageBox.information(self, '成功', '班级添加成功！')
            
    def calculate_features(self):
        if not self.folder_path:
            QMessageBox.warning(self, '警告', '请先选择文件夹！')
            return

        # 禁用按钮
        self.calculate_features_btn.setEnabled(False)
        
        self.worker = AsyncFeatureWorker(self.folder_path)
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.finished.connect(self.on_features_complete)
        self.worker.error.connect(lambda msg: QMessageBox.critical(self, '错误', f'特征提取失败: {msg}'))
        self.worker.start()

    def on_features_complete(self):
        self.calculate_features_btn.setEnabled(True)
        QMessageBox.information(self, '完成', '特征提取完成！')
            
    def add_class(self):
        class_name = self.class_input.text()
        if self.folder_path and class_name:
            add_class_to_database(self.folder_path, class_name)
            self.update_class_list()
            QMessageBox.information(self, '成功', '班级添加成功！')
            
    def update_progress(self, value):
        self.progress_bar.setValue(value)
        
    def on_finished(self):
        QMessageBox.information(self, '成功', '操作完成！')
        self.progress_bar.setValue(0)
        self.update_class_list()
        
    def delete_class(self):
        selected_items = self.class_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, '警告', '请选择一个班级进行删除！')
            return
        
        for item in selected_items:
            class_name = item.text()
            delete_class_from_database(class_name)
        
        self.update_class_list()
        QMessageBox.information(self, '成功', '班级删除成功！')

def main():
    app = QApplication(sys.argv)
    ex = FaceRecognitionApp()
    ex.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()

class OptimizedFaceProcessor:
    def __init__(self):
        self.db_connection = self._init_database()
        self.image_cache = {}
        self.batch_size = 50
        
    def _init_database(self):
        conn = sqlite3.connect('face_database.db', check_same_thread=False)
        # 优化数据库配置
        conn.execute('PRAGMA journal_mode = WAL')  # 写入优化
        conn.execute('PRAGMA synchronous = NORMAL')  # 同步优化
        conn.execute('PRAGMA cache_size = -2000000')  # 缓存大小
        conn.execute('PRAGMA temp_store = MEMORY')  # 临时表在内存中
        return conn
        
    def preload_images(self, image_paths):
        """预加载图片到内存"""
        for path in image_paths:
            with open(path, 'rb') as f:
                # 使用内存映射加速文件读取
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                self.image_cache[path] = np.frombuffer(mm.read(), dtype=np.uint8)
                
    def process_batch(self, paths_batch):
        features_batch = []
        for path in paths_batch:
            image_data = self.image_cache.get(path)
            if image_data is not None:
                image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                features = self.extract_features(image)
                features_batch.append((path, features))
        return features_batch
        
    def batch_save_features(self, features_batch):
        """批量保存特征"""
        cursor = self.db_connection.cursor()
        cursor.execute('BEGIN TRANSACTION')
        try:
            cursor.executemany("""
                INSERT INTO student_photos (photo_path, feature_hog_basic, feature_cnn)
                VALUES (?, ?, ?)
            """, [(path, f['hog_basic'].tobytes(), f['cnn'].tobytes()) 
                  for path, f in features_batch if f])
            self.db_connection.commit()
        except Exception as e:
            self.db_connection.rollback()
            raise e

class AsyncFeatureWorker(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, folder_path):
        super().__init__()
        self.folder_path = folder_path
        self.processor = MultiFaceProcessor()
        self.is_running = True
        self.batch_size = 10  # 批处理大小

    def stop(self):
        self.is_running = False

    def process_batch(self, image_paths):
        results = []
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
            futures = []
            for path in image_paths:
                if not self.is_running:
                    break
                future = executor.submit(self._process_single_image, path)
                futures.append((future, path))

            for future, path in futures:
                try:
                    if not self.is_running:
                        break
                    result = future.result(timeout=30)  # 添加超时
                    if result:
                        results.append((path, result))
                except Exception as e:
                    logging.error(f"处理失败 {path}: {e}")

        return results

    def _process_single_image(self, image_path):
        try:
            image = cv2.imdecode(
                np.fromfile(image_path, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )
            if image is None:
                return None
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            features = extract_features(image)
            return features
        except Exception as e:
            logging.error(f"特征提取失败 {image_path}: {e}")
            return None

    def run(self):
        try:
            # 获取所有图片路径
            image_paths = []
            for root, _, files in os.walk(self.folder_path):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg')):
                        image_paths.append(os.path.join(root, file))

            total = len(image_paths)
            processed = 0

            # 分批处理
            for i in range(0, total, self.batch_size):
                if not self.is_running:
                    break
                    
                batch = image_paths[i:i + self.batch_size]
                results = self.process_batch(batch)
                
                # 批量保存结果
                for path, features in results:
                    if features:
                        self.processor.save_features(path, features, 0)
                
                processed += len(batch)
                self.progress.emit(int(processed * 100 / total))
                
                # 添加小延迟避免UI冻结
                QApplication.processEvents()
                time.sleep(0.01)

            self.finished.emit()

        except Exception as e:
            self.error.emit(str(e))
            logging.error(f"处理失败: {e}")
        finally:
            self.processor.close()
