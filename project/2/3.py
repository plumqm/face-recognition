#测试单张图片
import face_recognition
import os
from pathlib import Path
import cv2
import numpy as np
import sqlite3
from typing import Dict, Optional, List

class FaceMatcher:
    def __init__(self, db_path: str = "face_database.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        
    def extract_test_features(self, image_path: str) -> Dict[str, np.ndarray]:
        """使用多个模型提取特征"""
        features = {}
        try:
            # 加载和预处理图片
            image = cv2.imdecode(
                np.fromfile(image_path, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 定义所有特征提取策略
            strategies = {
                'hog_basic': {'model': 'hog', 'upsample': 1, 'jitters': 1},
                'hog_enhanced': {'model': 'hog', 'upsample': 2, 'jitters': 2},
                'cnn': {'model': 'cnn', 'upsample': 1, 'jitters': 2},
                'hog_max': {'model': 'hog', 'upsample': 3, 'jitters': 3}  # 添加第四个特征
            }
            
            print("\n开始提取特征...")
            for name, params in strategies.items():
                print(f"正在使用 {name} 模型提取特征...")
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
                            print(f"{name} 特征提取成功")
                        else:
                            print(f"{name} 未能获得编码")
                    else:
                        print(f"{name} 未检测到人脸")
                        
                except Exception as e:
                    print(f"{name} 提取出错: {str(e)}")
            
            print(f"\n总共提取到 {len(features)} 个特征")
            return features
            
        except Exception as e:
            print(f"特征提取错误: {str(e)}")
            return {}

    def find_matches(self, test_features: Dict[str, np.ndarray], threshold: float = 0.6) -> List[dict]:
        """Find matches in database"""
        matches = []
        
        try:
            # Get all students with their photos and features
            self.cursor.execute("""
                SELECT s.student_name, c.class_name, sp.photo_path,
                       sp.feature_hog_basic, sp.feature_hog_enhanced,
                       sp.feature_cnn, sp.feature_hog_max
                FROM students s
                JOIN classes c ON s.class_id = c.id
                JOIN student_photos sp ON s.id = sp.student_id
            """)
            
            rows = self.cursor.fetchall()
            
            for row in rows:
                student_name, class_name, photo_path = row[0:3]
                stored_features = {
                    'hog_basic': row[3],
                    'hog_enhanced': row[4],
                    'cnn': row[5],
                    'hog_max': row[6]
                }
                
                # Compare features using each available model
                match_scores = []
                for model, test_feature in test_features.items():
                    stored_feature = stored_features[model]
                    if stored_feature and test_feature is not None:
                        # Convert stored binary feature to numpy array
                        stored_array = np.frombuffer(stored_feature, dtype=np.float64)
                        # Calculate distance
                        distance = face_recognition.face_distance([stored_array], test_feature)[0]
                        if distance < threshold:
                            match_scores.append(1 - distance)  # Convert distance to similarity
                
                # If we have any matches
                if match_scores:
                    avg_score = sum(match_scores) / len(match_scores)
                    matches.append({
                        'name': student_name,
                        'class': class_name,
                        'confidence': avg_score,
                        'photo': photo_path
                    })
            
            # Sort by confidence
            matches.sort(key=lambda x: x['confidence'], reverse=True)
            return matches
            
        except Exception as e:
            print(f"匹配错误: {str(e)}")
            return []

def main():
    test_image = os.getenv("TEST_IMAGE_PATH", "")
    if not test_image:
        raise ValueError("请先设置环境变量 TEST_IMAGE_PATH，指向待测试图片")
    
    if not os.path.exists(test_image):
        print(f"图片不存在: {test_image}")
        return
        
    matcher = FaceMatcher()
    print(f"正在处理图片: {test_image}")
    
    # Extract features
    test_features = matcher.extract_test_features(test_image)
    print(f"提取到的特征类型: {list(test_features.keys())}")
    
    if test_features:
        print("\n开始匹配...")
        matches = matcher.find_matches(test_features, threshold=0.6)
        
        if matches:
            print("\n找到以下匹配结果:")
            for idx, match in enumerate(matches[:3], 1):
                print(f"\n匹配 #{idx}")
                print(f"姓名: {match['name']}")
                print(f"班级: {match['class']}")
                print(f"置信度: {match['confidence']:.2%}")
                print(f"参考照片: {match['photo']}")
        else:
            print("未找到匹配结果")
    else:
        print("无法提取图片特征")

if __name__ == "__main__":
    main()