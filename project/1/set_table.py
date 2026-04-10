# 建表
import os
import sqlite3
from pathlib import Path

class FaceDatabase:
    def __init__(self, database_dir, db_file="face_database.db"):
        """
        初始化人脸数据库
        :param database_dir: 数据库目录路径
        :param db_file: SQLite 数据库文件名
        """
        self.database_dir = Path(database_dir)
        self.db_file = Path(db_file)

        # 如果数据库文件已存在，删除它，确保重新创建
        if self.db_file.exists():
            self.db_file.unlink()

        self.conn = sqlite3.connect(self.db_file)
        self.create_table()

    def create_table(self):
        """
        创建数据库表
        """
        cursor = self.conn.cursor()

        # 创建 students 表
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT NOT NULL,
            pinyin_name TEXT NOT NULL,
            class_id INTEGER NOT NULL,
            FOREIGN KEY (class_id) REFERENCES classes(id)
        )
        """)

        # 创建 student_photos 表
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS student_photos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            photo_path TEXT NOT NULL,
            feature_vector BLOB,
            face_cognition TEXT,  -- 新增的空列
            FOREIGN KEY (student_id) REFERENCES students(id)
        )
        """)

        # 创建 classes 表
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS classes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            class_name TEXT NOT NULL UNIQUE
        )
        """)

        self.conn.commit()

    def process_students(self):
        """
        处理所有学生的图片并将其特征存储到数据库
        """
        print("开始处理学生数据...")
        class_id = self.get_or_create_class("软工班")  # 假设班级名称是“软工班”

        for student_dir in self.database_dir.iterdir():
            if student_dir.is_dir() and not student_dir.name.startswith('.'):
                student_name = student_dir.name
                pinyin_name = self.convert_to_pinyin(student_name)  # 转为拼音

                print(f"正在处理学生: {student_name}")

                student_id = self.insert_student(student_name, pinyin_name, class_id)

                # 处理该学生文件夹中的所有照片
                photo_paths = list(student_dir.glob('*.JPG'))
                if len(photo_paths) == 3:
                    for photo_path in photo_paths:
                        print(f"处理照片: {photo_path.name}")
                        # 这里只插入照片路径及空的 face_cognition 列
                        self.insert_student_photo(student_id, str(photo_path))
                else:
                    print(f"警告: {student_name} 的照片不足3张，跳过")

    def convert_to_pinyin(self, student_name):
        """
        将学生姓名转换为拼音
        """
        from pypinyin import pinyin, Style
        pinyin_name = ''.join([item[0] for item in pinyin(student_name, style=Style.NORMAL)])
        return pinyin_name

    def insert_student(self, student_name, pinyin_name, class_id):
        """
        插入学生数据
        """
        cursor = self.conn.cursor()
        cursor.execute("INSERT INTO students (student_name, pinyin_name, class_id) VALUES (?, ?, ?)",
                       (student_name, pinyin_name, class_id))
        self.conn.commit()
        return cursor.lastrowid

    def insert_student_photo(self, student_id, photo_path):
        """
        插入学生照片路径，并为空列 face_cognition 插入空值
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO student_photos (student_id, photo_path, face_cognition) VALUES (?, ?, ?)",
            (student_id, photo_path, None))  # face_cognition 列为空
        self.conn.commit()

    def get_or_create_class(self, class_name):
        """
        获取或创建班级并返回其 ID
        """
        cursor = self.conn.cursor()
        cursor.execute("SELECT id FROM classes WHERE class_name = ?", (class_name,))
        result = cursor.fetchone()
        if result:
            return result[0]
        cursor.execute("INSERT INTO classes (class_name) VALUES (?)", (class_name,))
        self.conn.commit()
        return cursor.lastrowid

    def close(self):
        """
        关闭数据库连接
        """
        self.conn.close()


def main():
    database_dir = os.getenv("PHOTO_DIR", "")
    if not database_dir:
        raise ValueError("请先设置环境变量 PHOTO_DIR，指向班级照片根目录")
    db_file = "face_database.db"

    # 确保数据库目录存在
    os.makedirs(database_dir, exist_ok=True)

    # 初始化数据库对象
    db = FaceDatabase(database_dir, db_file)

    # 处理学生数据并保存到数据库
    db.process_students()

    # 关闭数据库连接
    db.close()


if __name__ == "__main__":
    main()
