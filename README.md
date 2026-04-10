# 人脸识别系统 (Face Recognition System)

[English Version Below](#english-version)

欢迎查看本项目！本项目提供了一套基于Python的人脸识别系统代码，支持人脸录入、特征提取、签到考勤等功能。
出于隐私保护，本开源仓库**不包含**任何真实的人脸照片数据和预训练模型。你可以非常方便地使用你自己的照片来运行和测试代码。

## 🚀 如何开始 (Getting Started)

### 1. 克隆/Fork 仓库
你可以 Fork 这个仓库到你的 GitHub，或者直接将其 Clone 到本地：
`ash
git clone https://github.com/plumqm/face-recognition.git
cd face-recognition
`

### 2. 安装依赖
运行本项目需要一些基础的机器视觉和机器学习库，请确保你已经安装了所需环境（推荐使用虚拟环境）：
`ash
pip install opencv-python face_recognition dlib PyQt5 numpy
`

### 3. 如何使用你自己的照片运行代码
为了方便大家直接调用而不需要去满篇找代码修改真实路径，本项目已将照片读取路径**提取为环境变量**。你**不需要**修改任何源代码，只需在运行代码前设置以下环境变量即可：

* PHOTO_DIR：存放所有人脸照片的目录路径（通常用于批量录入、训练库或比对）。
* TEST_IMAGE_PATH：单张测试照片的具体路径（用于运行单张测试脚本）。

#### 平台设置示例

**Windows (PowerShell):**
`powershell
# 设置环境变量
$env:PHOTO_DIR="D:\your\custom\photos\dir"
$env:TEST_IMAGE_PATH="D:\your\custom\test.jpg"

# 运行你的目标脚本，例如：
python project/1/set_table.py
`

**Windows (CMD):**
`cmd
set PHOTO_DIR=D:\your\custom\photos\dir
set TEST_IMAGE_PATH=D:\your\custom\test.jpg
python project/1/set_table.py
`

**Linux / macOS:**
`ash
export PHOTO_DIR="/path/to/your/photos"
export TEST_IMAGE_PATH="/path/to/your/test.jpg"
python project/1/set_table.py
`

### 4. 项目结构简介
* project/1, project/2, project/3, project/4 等目录包含了项目的不同阶段和不同变体的代码。
* 核心代码通常包含：数据库初始化 (set_table.py)、特征提取 (计算特征值并存入数据库.py)、前台界面测试等。具体可进入项目子文件查看。

---
<br>

<a name="english-version"></a>
# English Version

Welcome to this project! This repository provides a Python-based face recognition system, supporting functionalities such as face enrollment, feature extraction, and attendance tracking.
For privacy reasons, this open-source repository **does not contain** any real face photo data or specific pre-trained bulks. You can easily plug in your own photos to run and test the code.

## 🚀 Getting Started

### 1. Clone / Fork the Repository
You can Fork this repository to your own GitHub account or simply clone it to your local machine:
`ash
git clone https://github.com/plumqm/face-recognition.git
cd face-recognition
`

### 2. Install Dependencies
This project requires foundational computer vision libraries. Please ensure your environment is set up (virtual environments are recommended):
`ash
pip install opencv-python face_recognition dlib PyQt5 numpy
`

### 3. How to Run the Code with Your Own Photos
To make it entirely plug-and-play without the need to modify source code to change hardcoded paths, this project uses **Environment Variables** for I/O paths. You **do not** need to modify the Python files.

Simply set the following environment variables before running the scripts:
* PHOTO_DIR: The directory containing the face photos (used for bulk enrollment/training).
* TEST_IMAGE_PATH: The exact file path to a single test photo (used generally for single-image test scripts).

#### Examples by Platform

**Windows (PowerShell):**
`powershell
# Set Environment Variables
$env:PHOTO_DIR="C:\path\to\your\photos\dir"
$env:TEST_IMAGE_PATH="C:\path\to\your\test.jpg"

# Run your target script, e.g.:
python project/1/set_table.py
`

**Windows (CMD):**
`cmd
set PHOTO_DIR=C:\path\to\your\photos\dir
set TEST_IMAGE_PATH=C:\path\to\your\test.jpg
python project/1/set_table.py
`

**Linux / macOS:**
`ash
export PHOTO_DIR="/path/to/your/photos"
export TEST_IMAGE_PATH="/path/to/your/test.jpg"
python project/1/set_table.py
`

### 4. Project Structure Overview
* Directories like project/1, project/2, project/3, and project/4 contain scripts from different stages and variants of the system.
* Key scripts typically involve database initialization (set_table.py), feature extraction to database (计算特征值并存入数据库.py), and UI tests. Feel free to explore specific subfolders based on your requirements.
