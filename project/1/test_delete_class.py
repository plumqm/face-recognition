import sqlite3

def delete_class_from_database(class_name: str, db_path: str = "face_database.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Check if class exists
    cursor.execute("SELECT id FROM classes WHERE class_name = ?", (class_name,))
    class_row = cursor.fetchone()
    
    if not class_row:
        print(f"班级 '{class_name}' 不存在.")
        conn.close()
        return
    
    class_id = class_row[0]
    
    # Delete related student photos
    cursor.execute("""
        DELETE FROM student_photos
        WHERE student_id IN (
            SELECT id FROM students WHERE class_id = ?
        )
    """, (class_id,))
    
    # Delete related students
    cursor.execute("""
        DELETE FROM students WHERE class_id = ?
    """, (class_id,))
    
    # Delete class
    cursor.execute("DELETE FROM classes WHERE id = ?", (class_id,))
    
    # Update sqlite_sequence for classes and students
    cursor.execute("UPDATE sqlite_sequence SET seq = (SELECT MAX(id) FROM classes) WHERE name = 'classes'")
    cursor.execute("UPDATE sqlite_sequence SET seq = (SELECT MAX(id) FROM students) WHERE name = 'students'")
    
    conn.commit()
    conn.close()
    print(f"班级 '{class_name}' 及其相关学生和照片已删除.")

# Example usage
class_name = "1"
delete_class_from_database(class_name)