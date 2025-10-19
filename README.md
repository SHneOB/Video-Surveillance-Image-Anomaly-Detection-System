# 视频图像质量异常检测系统

基于YOLO深度学习模型的视频图像质量异常检测软件，采用PyQt5构建用户界面，可以对视频或实时摄像头画面中的图像质量问题进行自动检测、分类和记录。

## 界面预览

![主界面](assets/main.png)

## 功能特点

- 支持25种不同类型的图像质量异常检测
- 支持本地视频文件分析和实时摄像头检测
- 检测结果实时可视化展示
- 异常时间点智能聚类和跳转
- 自动生成检测报告和带标记的视频文件

## 系统要求

### 硬件要求

| 类别 | 基本要求 | 推荐配置 |
| ---- | -------- | -------- |
| 处理器 | Intel Core i5 或同等性能的AMD处理器 | Intel Core i7/i9 或AMD Ryzen 7/9 系列处理器 |
| 内存 | 4GB | 16GB及以上 |
| 存储空间 | 5GB硬盘空间 | 5GB及以上的SSD存储 |
| 输入设备 | 可用的网络摄像头或USB摄像头 | 可用的网络摄像头或USB摄像头 |
| 显卡 | 支持基本图形处理 | 支持CUDA的NVIDIA GPU (推荐GTX 1060 6GB或更高) |

### 软件要求

| 类别 | 名称 | 要求 |
| ---- | ---- | ---- |
| 操作系统 | Windows | Windows 10/11 (推荐) |
|  | 其他平台 | 理论上支持macOS和Linux，但可能需要少量调整 |
| Python环境 | Python | 3.7-3.11 |
| 核心依赖库 | GUI | PyQt5, PyQt5-WebEngine |
|  | 视频处理 | OpenCV (cv2) |
|  | 深度学习 | PyTorch, Ultralytics YOLO |
|  | 数据处理 | Numpy, Pillow (PIL) |
|  | 可视化 | TensorBoard |
| GPU加速(可选) | CUDA环境 | 与PyTorch版本兼容的CUDA和cuDNN |
|  |  | 推荐CUDA 11.x版本和对应的cuDNN |

## 安装依赖

1. 创建虚拟环境(推荐)
```
conda create -n video_detect python=3.8
conda activate video_detect
```

2. 安装依赖包
```
pip install -r requirements.txt
```

3. 对于GPU加速，请确保安装了与PyTorch版本兼容的CUDA工具包

## 使用方法

1. 运行程序
```
python aaa_main.py
```

2. 在界面中点击"上传视频"或"使用摄像头"选择输入源

3. 点击"开始/暂停检测"按钮开始分析

4. 检测结果将实时显示在界面上，并自动保存到result文件夹

## 可检测的异常类型

- 模糊问题：高斯模糊、镜头模糊、运动模糊
- 颜色失真：颜色扩散、颜色偏移、颜色量化、颜色饱和度异常
- 压缩问题：JPEG2000压缩失真、JPEG压缩失真
- 噪声问题：白噪声、颜色分量中的白噪声、脉冲噪声、乘性噪声等
- 亮度问题：过亮、过暗、均值偏移
- 空间失真：抖动、非偏心区块、像素化、量化、颜色块
- 锐度和对比度问题：过度锐化、对比度异常

## 项目结构

- `aaa_main.py`: 程序入口
- `system.py`: 核心功能实现
- `ui/`: 用户界面相关文件
- `weights/`: 模型权重文件
- `classes-cn.txt`: 异常类型定义文件
- `result/`: 检测结果保存目录
- `requirements.txt`: 依赖包列表

## 开发环境

- Python 3.8
- PyQt5 5.15.9
- PyTorch 2.6.0
- Ultralytics YOLO v8
- OpenCV 4.9.0

## 许可说明

本软件仅供学习和研究使用，未经授权不得用于商业目的。 