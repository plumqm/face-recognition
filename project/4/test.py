import cv2
import numpy as np
import face_recognition
import sqlite3
import os
from pathlib import Path
import logging

def find_person_by_photo(photo_path: str, threshold: float = 0.6) -> tuple:
    """
    Returns: tuple(name: str, confidence: float) or (None, 0)
    """
    try:
        image_data = np.fromfile(photo_path, dtype=np.uint8)
        image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError(f"���法读取图片: {photo_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        face_locations = face_recognition.face_locations(image, model='hog')
        if not face_locations:
            logging.warning(f"未检测到人脸: {photo_path}")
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
        
        # 计算置信度 (1 - distance 得到0-1之间的置信度)
        confidence = 1 - min_distance if min_distance != float('inf') else 0
        return best_match, round(confidence * 100, 2)  # 转换为百分比并保留2位小数
        
    except Exception as e:
        logging.error(f"查找失败: {str(e)}")
        return None, 0

if __name__ == "__main__":
    test_photo = os.getenv("TEST_IMAGE_PATH", "")
    if not test_photo:
        raise ValueError("请先设置环境变量 TEST_IMAGE_PATH，指向待测试图片")
    
    print(f"尝试读取文件: {test_photo}")
    name, confidence = find_person_by_photo(test_photo)
    if name:
        print(f"匹配到: {name} (置信度: {confidence}%)")
    else:
        print("未找到匹配")