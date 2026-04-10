import os
import sqlite3
import cv2
import numpy as np
import face_recognition
from pypinyin import pinyin, Style

def extract_features(image: np.ndarray) -> dict:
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

def create_table_if_not_exists():
    # 假设这个函数创建其他表
    pass

def add_columns_if_not_exists():
    # 假设这个函数添加列
    pass

def create_classes_table():
    conn = sqlite3.connect('face_database.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS classes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            class_name TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def add_class_to_database(folder_path, class_name):
    conn = sqlite3.connect('face_database.db')
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM classes WHERE class_name = ?", (class_name,))
    result = cursor.fetchone()
    if result is None:
        cursor.execute("INSERT INTO classes (class_name) VALUES (?)", (class_name,))
        conn.commit()
    conn.close()

# 先创建表
create_table_if_not_exists()
add_columns_if_not_exists()
create_classes_table()

# 然后调用你的函数
folder_path = os.getenv("PHOTO_DIR", "")
if not folder_path:
    raise ValueError("请先设置环境变量 PHOTO_DIR，指向班级照片目录")
class_name = "1"
add_class_to_database(folder_path, class_name)