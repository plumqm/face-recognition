# 测试单张照片
import face_recognition
import os
from pathlib import Path
import cv2
import numpy as np
import sqlite3
from typing import Optional

class FaceProcessor:
    def __init__(self, db_path: str = "face_database.db"):
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()

    def encode_single_photo(self, photo_path: str) -> Optional[np.ndarray]:
        try:
            # Load and clean path
            path = Path(photo_path)
            clean_path = str(path).replace("\\ ", "\\").strip()
            
            # Read image
            image = cv2.imdecode(
                np.fromfile(clean_path, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )
            
            if image is None:
                return None
                
            # Image preprocessing
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Try different detection strategies
            detection_strategies = [
                # Strategy 1: Default HOG
                {
                    "model": "hog",
                    "upsample": 1,
                    "jitters": 1
                },
                # Strategy 2: HOG with more upsampling
                {
                    "model": "hog", 
                    "upsample": 2,
                    "jitters": 2
                },
                # Strategy 3: CNN model (more accurate but slower)
                {
                    "model": "cnn",
                    "upsample": 1,
                    "jitters": 2
                },
                # Strategy 4: HOG with maximum parameters
                {
                    "model": "hog",
                    "upsample": 3,
                    "jitters": 3
                }
            ]
            
            for strategy in detection_strategies:
                print(f"尝试策略: {strategy}")
                
                # Detect faces
                face_locations = face_recognition.face_locations(
                    image,
                    model=strategy["model"],
                    number_of_times_to_upsample=strategy["upsample"]
                )
                
                if face_locations:
                    # Extract features
                    face_encodings = face_recognition.face_encodings(
                        image, 
                        face_locations,
                        num_jitters=strategy["jitters"]
                    )
                    
                    if face_encodings:
                        print(f"使用策略成功: {strategy}")
                        return face_encodings[0]
                        
            # Log failed cases
            with open("failed_detections.log", "a", encoding="utf-8") as f:
                f.write(f"{clean_path}\n")
                
            return None
                
        except Exception as e:
            print(f"处理照片出错: {str(e)}")
            return None

    def save_feature_to_db(self, photo_path: str, feature: np.ndarray) -> bool:
        try:
            feature_bytes = feature.tobytes()
            self.cursor.execute("""
                UPDATE student_photos 
                SET feature_vector = ?
                WHERE photo_path = ?
            """, (feature_bytes, str(photo_path)))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"保存特征向量失败: {str(e)}")
            return False

    def process_directory(self, directory: str):
        directory = Path(directory)
        image_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
        
        success_count = 0
        fail_count = 0
        total_count = 0
        
        for photo_path in directory.rglob('*'):
            if photo_path.suffix in image_extensions:
                total_count += 1
                print(f"\n处理照片: {photo_path}")
                
                encoding = self.encode_single_photo(str(photo_path))
                if encoding is not None:
                    if self.save_feature_to_db(str(photo_path), encoding):
                        success_count += 1
                        print(f"成功提取并保存特征向量")
                    else:
                        fail_count += 1
                        print(f"特征提取成功但保存失败")
                else:
                    fail_count += 1
                    print(f"未能提取特征向量")
        
        print("\n处理统计:")
        print(f"总照片数: {total_count}")
        print(f"成功数量: {success_count}")
        print(f"失败数量: {fail_count}")
        print(f"成功率: {(success_count/total_count)*100:.2f}%")

    def close(self):
        self.conn.close()

def main():
    photos_dir = os.getenv("PHOTO_DIR", "")
    if not photos_dir:
        raise ValueError("请先设置环境变量 PHOTO_DIR，指向待处理照片目录")
    processor = FaceProcessor()
    try:
        print("开始处理照片...")
        processor.process_directory(photos_dir)
        print("\n处理完成！")
    finally:
        processor.close()

#---------------------------------------------------------------------------------
class MultiFeatureProcessor:
    def __init__(self, db_path: str = "face_database.db"):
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

    def save_features(self, photo_path: str, features: dict) -> bool:
        """Save multiple feature types to database"""
        try:
            # Prepare SQL update
            columns = []
            values = []
            for model, feature in features.items():
                if feature is not None:
                    columns.append(f"feature_{model} = ?")
                    values.append(feature.tobytes())
            
            if not columns:
                return False
                
            # Build and execute update query
            sql = f"""
                UPDATE student_photos 
                SET {', '.join(columns)}
                WHERE photo_path = ?
            """
            values.append(str(photo_path))
            
            self.cursor.execute(sql, values)
            self.conn.commit()
            return True
            
        except Exception as e:
            print(f"保存特征失败: {str(e)}")
            return False

    def extract_features(self, image: np.ndarray) -> dict:
        """Extract features using different models"""
        features = {}
        strategies = {
            'hog_basic': {'model': 'hog', 'upsample': 1, 'jitters': 1},
            'hog_enhanced': {'model': 'hog', 'upsample': 2, 'jitters': 2},
            'cnn': {'model': 'cnn', 'upsample': 1, 'jitters': 2},
            'hog_max': {'model': 'hog', 'upsample': 3, 'jitters': 3}  # Added missing strategy
        }
        
        for name, params in strategies.items():
            try:
                print(f"正在提取 {name} 特征...")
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
                        
            except Exception as e:
                print(f"{name} 特征提取失败: {str(e)}")
                
        print(f"共提取 {len(features)} 个特征")
        return features

    def process_directory(self, directory: str):
        directory = Path(directory)
        image_files = list(directory.rglob("*.[jJ][pP][gG]"))
        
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
                        print(f"成功保存特征: {photo_path}")
                        print(f"提取的特征类型: {list(features.keys())}")
                else:
                    print(f"未提取到特征: {photo_path}")
                    
            except Exception as e:
                print(f"处理失败: {str(e)}")

    def close(self):
        self.conn.close()
#---------------------------------------------------------------------------------

if __name__ == "__main__":
    main()