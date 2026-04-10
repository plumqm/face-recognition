import face_recognition
import os
from pathlib import Path
import cv2
import numpy as np
import sqlite3
from typing import Optional, Dict
from tqdm import tqdm
import logging
logging.basicConfig(level=logging.INFO)

class MultiFaceProcessor:
    def __init__(self, db_path: str = "face_database.db"):
        logging.info(f"初始化数据库连接: {db_path}")
        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()
        self._verify_database()
        self.add_feature_columns()
        
    def _verify_database(self):
        """验证数据库表结构"""
        logging.info("验证数据库表结构...")
        self.cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='student_photos'
        """)
        if not self.cursor.fetchone():
            raise Exception("student_photos表不存在!")

    def add_feature_columns(self):
        """Add feature columns if not exist"""
        columns = [
            'feature_hog_basic BLOB',
            'feature_hog_enhanced BLOB',
            'feature_cnn BLOB',
            'feature_hog_max BLOB'
        ]
        
        for column in columns:
            try:
                self.cursor.execute(f"ALTER TABLE student_photos ADD COLUMN {column}")
            except sqlite3.OperationalError:
                pass  # Column exists
        self.conn.commit()

    def extract_features(self, image_path: str) -> Dict[str, np.ndarray]:
        features = {}
        try:
            # Load image
            image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                return features
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Different strategies
            strategies = {
                'hog_basic': {'model': 'hog', 'upsample': 1, 'jitters': 1},
                'hog_enhanced': {'model': 'hog', 'upsample': 2, 'jitters': 2},
                'cnn': {'model': 'cnn', 'upsample': 1, 'jitters': 2},
                'hog_max': {'model': 'hog', 'upsample': 3, 'jitters': 3}
            }
            
            for name, params in strategies.items():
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
                        
            return features
            
        except Exception as e:
            print(f"特征提取错误: {str(e)}")
            return features

    def save_features(self, photo_path: str, features: Dict[str, np.ndarray]) -> bool:
        try:
            if not features:
                print(f"没有特征需要保存: {photo_path}")
                return False
                
            # Debug print features
            print(f"\n准备保存特征:")
            print(f"照片路径: {photo_path}")
            print(f"特征类型: {list(features.keys())}")
            
            # Prepare SQL update
            columns = []
            values = []
            for model, feature in features.items():
                columns.append(f"feature_{model} = ?")
                values.append(feature.tobytes())
                print(f"添加特征: {model}, 维度: {feature.shape}")
                
            sql = f"""
                UPDATE student_photos 
                SET {', '.join(columns)}
                WHERE photo_path = ?
            """
            values.append(str(photo_path))
            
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
        photos = list(Path(directory).rglob("*.[jJ][pP][gG]"))
        logging.info(f"找到{len(photos)}张照片")
        
        success_count = 0
        fail_count = 0
        
        for photo_path in tqdm(photos):
            logging.info(f"\n处理照片: {photo_path}")
            
            # 验证照片是否在数据库中
            self.cursor.execute("""
                SELECT COUNT(*) FROM student_photos 
                WHERE photo_path = ?
            """, (str(photo_path),))
            
            if self.cursor.fetchone()[0] == 0:
                logging.warning(f"照片不在数据库中: {photo_path}")
                continue
                
            features = self.extract_features(str(photo_path))
            logging.info(f"提取到特征: {list(features.keys()) if features else '无'}")
            
            if features and self.save_features(str(photo_path), features):
                success_count += 1
                logging.info(f"成功保存特征: {photo_path}")
            else:
                fail_count += 1
                logging.error(f"保存特征失败: {photo_path}")
                
        logging.info(f"\n处理完成! 成功: {success_count}, 失败: {fail_count}")

    def close(self):
        self.conn.close()

def main():
    try:
        logging.info("程序开始执行...")
        photos_dir = os.getenv("PHOTO_DIR", "")
        if not photos_dir:
            raise ValueError("请先设置环境变量 PHOTO_DIR，指向待处理照片目录")
        
        if not os.path.exists(photos_dir):
            raise Exception(f"目录不存在: {photos_dir}")
            
        processor = MultiFaceProcessor()
        processor.process_directory(photos_dir)
        
    except Exception as e:
        logging.error(f"程序执行出错: {str(e)}")
    finally:
        processor.close()
        logging.info("程序执行结束")

if __name__ == "__main__":
    main()