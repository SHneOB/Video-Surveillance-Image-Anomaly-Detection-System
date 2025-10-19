from PyQt5.QtCore import QUrl, QSize, QFileInfo,Qt, QElapsedTimer
from PyQt5.QtWidgets import QWidget, QMessageBox, QTableWidgetItem, QHeaderView, QTableWidget, \
    QFileDialog, QTreeWidgetItem, QAbstractItemView, QApplication, QFileIconProvider,QGraphicsView,QGraphicsScene
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5 import QtGui,QtWidgets
from PyQt5.QtGui import QImage, QPixmap
from ui.mainwindow import Ui_Form
from PyQt5.QtCore import Qt, QTimer
from ultralytics import YOLO
from collections import defaultdict
from tensorboard import program
from datetime import datetime
import torch
import os
import shutil
import cv2
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 添加在OpenCV图像上绘制中文的函数
def cv2_put_chinese_text(img, text, position, textColor=(0, 255, 0), textSize=30):
    """
    在OpenCV图像上绘制中文
    :param img: OpenCV图像
    :param text: 要绘制的文本
    :param position: 文本位置 (x, y)
    :param textColor: 文本颜色
    :param textSize: 文本大小
    :return: 绘制好文本的图像
    """
    if (isinstance(img, np.ndarray)):  # 判断是否OpenCV图片类型
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    # 创建画笔
    draw = ImageDraw.Draw(img)
    # 设置字体，使用系统字体
    fontStyle = ImageFont.truetype("simhei.ttf", textSize, encoding="utf-8")
    # 绘制文本
    draw.text(position, text, textColor, font=fontStyle)
    # 转换回OpenCV格式
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

class System:
    def __init__(self, db_config: dict = None):
        super().__init__()
        # YOLO模型路径配置
        self.model_path = "weights\yolov12n.pt"  # 替换为实际模型路径
        self.model = YOLO(self.model_path).to('cuda' if torch.cuda.is_available() else 'cpu')  # 初始化YOLO模型+gpu加速
        
        # 从classes.txt读取类别名称
        self.class_names = self.load_class_names("classes-cn.txt")
        if not self.class_names:  # 如果无法读取，则使用模型默认类别
            self.class_names = self.model.names
            print("使用模型默认类别名称")
        
        # 分类统计字典
        self.class_counts = {}  # 存储每个类别的帧数统计
        #进度条标记相关
        self.problem_markers = {}  # 存储问题帧位置{frame: class_name}
        self.problem_markers_camera = {}  # 存储问题帧位置{时间: class_name}
        # Init mainwindow
        self.mw_widget = QWidget()

        self.mw_ui = Ui_Form()#获取窗口ui
        self.mw_ui.setupUi(self.mw_widget)#将ui加载到widget中
        self.frame_count = 0 #帧计数
        self.total_frames = 0 #总帧数
        self.fps = 0  # 视频帧率
        self.file_name = "" #视频路径
        self.cap_left = None #视频对象
        self.detect_Done = False #一轮检测是否结束
        self.__mainwindow_init()#调用main window初始化
        
        # 左侧视频显示区域
        self.left_video_scene = QGraphicsScene() #视频帧对象
        self.mw_ui.left_video_display.setScene(self.left_video_scene)
        
        # 定时器用于更新左侧视频帧
        self.timer_left = QTimer()
        self.timer_left.timeout.connect(self.update_frame)#绑定->更新帧的方法
        self.updateRate=100 #帧间刷新间隔 默认1000ms
        #高精度计时器
        self.elapsed_timer = QElapsedTimer()
        
        #视频暂停/开始标志
        self.isPause=True #初始时 视频暂停
        
        self.class_times = defaultdict(list)  # 记录每个异常类别的时间点
        
    # 从classes.txt加载类别名称的函数
    def load_class_names(self, file_path):
        try:
            class_names = {}
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
                current_category = None
                class_id = 0
                
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    if not line.startswith('#'):
                        # 这是一个主类别
                        current_category = line
                        class_names[class_id] = current_category
                        class_id += 1
                    elif line.startswith('# ') and current_category:
                        # 这是一个子类别，提取编号和名称
                        parts = line[2:].strip().split(' ', 1)
                        if len(parts) >= 2:
                            sub_id = parts[0].strip()
                            sub_name = parts[1].strip()
                            # 格式化为：主类别-子类别名称
                            class_names[class_id] = f"{current_category}-{sub_name}"
                            class_id += 1
            
            # 添加一个"Normal"类别在索引0位置
            normal_class = {0: "Normal"}
            # 重新调整所有其他类别的索引（+1）
            adjusted_class_names = {k+1: v for k, v in class_names.items()}
            # 合并
            adjusted_class_names.update(normal_class)
            
            print(f"成功从{file_path}加载了{len(adjusted_class_names)}个类别名称")
            return adjusted_class_names
        except Exception as e:
            print(f"加载类别名称时出错: {e}")
            return None
        
    def init(self):
        self.class_counts = {}  # 存储每个类别的帧数统计   
        self.frame_count = 0 #帧计数
        self.class_times = defaultdict(list)  # 记录每个异常类别的时间点
        self.mw_ui.anomaly_table.clear() #时间列清空
        self.detect_Done = False #检测结束标志归False
        self.timer_left.timeout.disconnect()  # 计时器断开旧连接
        self.mw_ui.progressBar.setValue(0) #进度条归0
        self.mw_ui.progressBar.setStyleSheet("")
        self.problem_markers.clear()  # 清除旧标记
        self.problem_markers_camera.clear()  # 清除摄像头的旧标记
        
        # 清理并释放之前的视频写入器
        if hasattr(self, 'writer') and self.writer:
            self.writer.release()
            delattr(self, 'writer')
        
    #显示窗口
    def show(self):
        self.mw_widget.show()
            
    #主窗口初始化
    def __mainwindow_init(self):
        #self.mw_widget.resize(800, 600) #设置尺寸
        #绑定按钮
        self.mw_ui.button_uploadVideo.clicked.connect(self.uploadVideo) #上传视频
        self.mw_ui.button_getCamera.clicked.connect(self.uploadCamera) #使用摄像头
        self.mw_ui.button_detect.clicked.connect(self.pause_video)      #检测按钮
        self.mw_ui.button_quit.clicked.connect(self.mw_widget.close)    # 关闭窗口按钮
        
    # 暂停/开始 视频的方法
    def pause_video(self):
        if(self.isPause is False): #播放态->暂停态
            self.timer_left.stop()
            self.mw_ui.video_info_label.setText("⚠️检测暂停")
            self.mw_ui.output_display.append("检测被暂停....")
            self.isPause = not self.isPause #状态变更
        else: #暂停态->播放态
            if self.cap_left and self.cap_left.isOpened():
                self.timer_left.start(self.updateRate)
                self.mw_ui.video_info_label.setText("🌀正在检测.....")
                self.mw_ui.output_display.append("检测开始了!")
                self.isPause = not self.isPause #状态变更
            else:
                self.mw_ui.video_info_label.setText("没有上传视频或视频无法打开,不可开始检测")
                print("没有上传视频或视频无法打开,不可开始检测")
            
    #上传视频
    def uploadVideo(self):
        # 打开文件对话框选择视频文件
        self.file_name, _ = QFileDialog.getOpenFileName(self.mw_widget, "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mov)")
        print(self.file_name)
        if self.file_name:
            if self.cap_left:
                self.cap_left.release()  # 释放之前的视频捕获对象
            self.cap_left = cv2.VideoCapture(self.file_name)  # 创建新的视频捕获对象
            if self.cap_left.isOpened():
                #初始化
                self.init()
                self.timer_left.timeout.connect(self.update_frame)#绑定->更新帧的方法
                # 获取视频属性
                if self.cap_left and self.cap_left.isOpened():
                    self.fps = int(self.cap_left.get(cv2.CAP_PROP_FPS))
                    self.total_frames = int(self.cap_left.get(cv2.CAP_PROP_FRAME_COUNT))
                    self.updateRate = int(1000 / self.fps)  # 计算多少ms一帧
                    print("帧刷新间隔(ms)", self.updateRate)
                    
                    # 创建保存文件夹
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") #获取时间戳,目前没用到
                    video_name = os.path.basename(self.file_name).split('.')[0]  # 提取视频文件名（不带扩展名）
                    self.output_folder = f"./result/video_analysis_{video_name}"
                    os.makedirs(self.output_folder, exist_ok=True)
                    
                    # 设置视频保存路径
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    width = int(self.cap_left.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(self.cap_left.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    self.writer = cv2.VideoWriter(f"{self.output_folder}/processed_{video_name}.mp4", 
                                                fourcc, self.fps, (width, height))
                    
                # 更新第一帧进行展示
                self.update_frame()
        #显示视频的基本属性
        if self.cap_left and self.cap_left.isOpened():
            # 获取视频属性
            fps = int(self.cap_left.get(cv2.CAP_PROP_FPS))
            width = int(self.cap_left.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap_left.get(cv2.CAP_PROP_FRAME_HEIGHT))
            #设置进度条基本属性
            self.mw_ui.progressBar.setRange(0,self.total_frames)  # 设置范围为总帧数
            self.mw_ui.progressBar.setValue(self.total_frames)  # 进度拉满 方便显示标记
            # 输出视频信息
            print(f"视频信息:\n帧率: {fps} FPS\n总帧数: {self.total_frames}\n分辨率: {width}x{height}\n")
            output_info = (
                f"视频信息:\n"
                f"帧率: {fps} FPS\n"
                f"总帧数: {self.total_frames}\n"
                f"分辨率: {width}x{height}"
            )
            self.mw_ui.output_display.append(output_info)#输出信息
            self.mw_ui.output_display.append(f"分析结果将保存至: {self.output_folder}")
        else:
            print("没有上传视频或视频无法打开")
            
    # 更新左侧视频帧的方法
    def update_frame(self):
        if self.cap_left and self.cap_left.isOpened():
            ret, frame_bgr = self.cap_left.read()  # 读取一帧
            self.frame_count = self.frame_count + 1;#帧计数 第count帧
            print("视频更新帧:", self.frame_count)
            if ret: #有帧则继续，无帧则停止定时器
                # 将帧从BGR转换为RGB
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                detected_frame,class_name = self.frame_detection(frame_rgb)
                # YOLO对帧检测，获取检测后的帧与异常信息:
                if(self.detect_Done is False): #没检测完才更新进度条和分类统计
                    if class_name != "Normal":
                        self.mw_ui.output_display.append(f"第{self.frame_count}帧检出{class_name}")#输出信息
                    # 显示时间点表格
                    self.display_time_points_table()
                    
                    # 保存处理后的帧到输出视频文件
                    if hasattr(self, 'writer') and self.writer:
                        # 将检测后的RGB帧转回BGR格式用于保存
                        detected_frame_bgr = cv2.cvtColor(detected_frame, cv2.COLOR_RGB2BGR)
                        self.writer.write(detected_frame_bgr)
                        
                # 更新左侧视频框中的帧
                h, w, _ = detected_frame.shape #只取高度和宽度，其它参数不重要
                q_img = QImage(detected_frame.data, w, h, w * 3, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(q_img)
                self.left_video_scene.clear()
                self.left_video_scene.addPixmap(pixmap)
                #设置尺寸
                self.mw_ui.left_video_display.setScene(self.left_video_scene)
                self.mw_ui.left_video_display.fitInView(self.left_video_scene.sceneRect(), Qt.KeepAspectRatio)
            else:
                self.pause_video() #没有更多帧 则暂停播放
                self.detect_Done = True #一轮检测结束
                
                # 保存CSV文件并释放视频写入器
                if hasattr(self, 'writer') and self.writer:
                    self.writer.release()
                    self.save_video_anomaly_csv()
                    self.mw_ui.output_display.append("视频分析完成，结果已保存")
                    
                print("检测完毕，暂停")
                
    #单帧检测方法
    def frame_detection(self,frame_rgb):
        print("视频检测帧:",self.frame_count)
        # 执行YOLO检测
        results = self.model.predict(
            source=frame_rgb,
            project='runs/detect',
            verbose=False,   # 关闭冗余输出
            save=False       # 禁用自动保存
        )
        
        # 解析分类结果
        if results and results[0].probs:
            top1_idx = results[0].probs.top1        # 获取最高概率类别索引
            confidence = results[0].probs.top1conf  # 获取置信度
            class_name = self.class_names[top1_idx]
            # 记录非Normal类的时间点
            if class_name != "Normal":
                total_seconds = self.frame_count / self.fps
                minutes = int(total_seconds // 60)
                seconds = int(total_seconds % 60)
                self.class_times[class_name].append(
                    (self.frame_count, f"{minutes:02d}:{seconds:02d}")
                )
                # 记录问题帧（新增）
                self.problem_markers[self.frame_count] = class_name
                
            # 在左上角绘制分类结果
            text = f"{class_name} {confidence:.2f}"
            # 使用支持中文的函数替代cv2.putText
            frame_rgb = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)  # 转换为BGR格式用于绘制
            frame_rgb = cv2_put_chinese_text(frame_rgb, text, (20, 40), (0, 255, 0), 30)
            frame_rgb = cv2.cvtColor(frame_rgb, cv2.COLOR_BGR2RGB)  # 转换回RGB格式
        self.update_progressbar()  # 更新进度条样式
        return frame_rgb ,class_name
    
    #读取摄像头或者网络摄像头
    def uploadCamera(self):
        if self.cap_left:# 释放之前的视频捕获对象
            self.cap_left.release()
        self.cap_left = cv2.VideoCapture(0)  #打开摄像头(0:本机摄像头,1~n:外接摄像头)
        if self.cap_left.isOpened():
            #初始化
            self.init()
            #进度条初始化
            self.mw_ui.progressBar.setRange(0,100)
            self.mw_ui.progressBar.setValue(100)  # 进度拉满 方便显示标记
            self.timer_left.timeout.connect(self.update_frame_camera)#绑定->更新帧的方法
            fps = int(self.cap_left.get(cv2.CAP_PROP_FPS))
            
            # 生成带时间戳的视频文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 格式：年月日_时分秒
            
            # 创建一个以时间戳命名的文件夹
            self.output_folder = f"./result/detection_{timestamp}"
            os.makedirs(self.output_folder, exist_ok=True)
            
            # 创建CSV文件并写入表头
            self.csv_path = f"{self.output_folder}/anomalies_live.csv"
            with open(self.csv_path, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["异常类型", "时间点", "时间戳"])
            
            #视频保存设置
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 推荐编码格式
            output_path = f"{self.output_folder}/video_{timestamp}.mp4"  # 添加时间戳到文件名
            width = int(self.cap_left.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap_left.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            self.updateRate = int(1000/fps) #希望以摄像头帧数进行播放
            self.elapsed_timer.restart()  # 重置计时器并立即重新开始
            self.pause_video()#开始更新帧
            print("摄像头已打开,检测中")
            print(f"录制视频保存至: {output_path}")
            print(f"异常记录保存至: {self.csv_path}")
            print("刷新率(frame/ms):",self.updateRate)
            
            # 显示录制信息到界面
            self.mw_ui.output_display.append(f"开始录制视频: {timestamp}")
            self.mw_ui.output_display.append(f"保存路径: {output_path}")
            self.mw_ui.output_display.append(f"异常记录CSV: {self.csv_path}")
        else:
            print("摄像头无法读取")
            
    # 更新左侧视频帧的方法_camera
    def update_frame_camera(self):
        if self.cap_left and self.cap_left.isOpened():
            ret, frame_bgr = self.cap_left.read()  # 读取一帧
            self.frame_count = self.frame_count + 1;#帧计数 第count帧
            print("camera更新帧:", self.frame_count,"时间:",self.elapsed_timer.elapsed())
            if ret: #有帧则继续，无帧则停止定时器
                # 将帧从BGR转换为RGB
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                detected_frame, class_name = self.frame_detection_camera(frame_rgb)
                
                # 将检测后的RGB帧转回BGR格式用于保存
                detected_frame_bgr = cv2.cvtColor(detected_frame, cv2.COLOR_RGB2BGR)
                # 保存检测后的帧而不是原始帧
                self.writer.write(detected_frame_bgr)
                
                # 更新左侧视频框中的帧
                h, w, _ = detected_frame.shape #只取高度和宽度，其它参数不重要
                q_img = QImage(detected_frame.data, w, h, w * 3, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(q_img)
                self.left_video_scene.clear()
                self.left_video_scene.addPixmap(pixmap)
                #设置尺寸
                self.mw_ui.left_video_display.setScene(self.left_video_scene)
                self.mw_ui.left_video_display.fitInView(self.left_video_scene.sceneRect(), Qt.KeepAspectRatio)
            else:
                self.pause_video() #没有更多帧 则暂停播放
                self.detect_Done = True #一轮检测结束
                self.mw_ui.output_display.append("检测完毕，CSV文件已保存")
                print("检测完毕，暂停")
                
    #单帧检测方法--camera
    def frame_detection_camera(self,frame_rgb):
        print("检测帧:",self.frame_count)
        # 执行YOLO检测
        results = self.model.predict(
            source=frame_rgb,
            project='runs/detect',
            verbose=False,   # 关闭冗余输出
            save=False       # 禁用自动保存
        )
        
        # 解析分类结果
        if results and results[0].probs:
            top1_idx = results[0].probs.top1        # 获取最高概率类别索引
            confidence = results[0].probs.top1conf  # 获取置信度
            class_name = self.class_names[top1_idx]
            # 记录非Normal类的时间点
            if class_name != "Normal":
                # 记录问题帧(隔一定时间后才记录)
                nowTime = self.elapsed_timer.elapsed()  # 现在时间
                self.mw_ui.output_display.append(f"第{nowTime}ms检出{class_name}")#输出信息
                # 转换为时分秒格式
                total_seconds = nowTime / 1000
                minutes = int(total_seconds // 60)
                seconds = int(total_seconds % 60)
                time_str = f"{minutes:02d}:{seconds:02d}"
                # 按类别存储时间点（列表）
                if class_name not in self.class_times:
                    self.class_times[class_name] = []
                self.class_times[class_name].append(time_str)
                # 如果字典为空，直接记录 (进度条标记)
                if not self.problem_markers_camera:
                    self.problem_markers_camera[nowTime] = class_name
                    # 实时写入CSV
                    self.write_anomaly_to_csv(class_name, time_str, nowTime)
                else:
                    # 不为空时，获取上次记录的时间（最大的键）
                    lastTime = max(self.problem_markers_camera)
                    # 间隔大于1秒才能记录下一个异常点
                    if nowTime - lastTime > 1000:
                        self.problem_markers_camera[nowTime] = class_name
                        # 实时写入CSV
                        self.write_anomaly_to_csv(class_name, time_str, nowTime)
                self.display_camera_time_table() #显示时间列表
            # 在左上角绘制分类结果
            text = f"{class_name} {confidence:.2f}"
            # 使用支持中文的函数替代cv2.putText
            frame_rgb = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)  # 转换为BGR格式用于绘制
            frame_rgb = cv2_put_chinese_text(frame_rgb, text, (20, 40), (0, 255, 0), 30)
            frame_rgb = cv2.cvtColor(frame_rgb, cv2.COLOR_BGR2RGB)  # 转换回RGB格式
        self.update_progressbar_camera()#更新进度条
        return frame_rgb ,class_name
        
        
    #时间点聚类处理
    def process_anomaly_times(self):
        processed = {}
        for cls, times in self.class_times.items():
            if cls == "Normal" or not times:
                continue
                
            # 按时间排序并聚类
            frames = sorted([t[0] for t in times])
            clusters = []
            current_cluster = [frames[0]]
            
            for frame in frames[1:]:
                if frame - current_cluster[-1] <= 1 * self.fps:  # 1秒内的视为同一簇
                    current_cluster.append(frame)
                else:
                    clusters.append(current_cluster)
                    current_cluster = [frame]
            clusters.append(current_cluster)
            
            # 提取每个簇的代表时间点
            representative_times = []
            for cluster in clusters:
                mid_frame = cluster[len(cluster)//2]
                total_seconds = mid_frame / self.fps
                minutes = int(total_seconds // 60)
                seconds = int(total_seconds % 60)
                representative_times.append((mid_frame, f"{minutes:02d}:{seconds:02d}"))
                
            processed[cls] = representative_times
            
        return processed
    
    #显示时间点表格
    def display_time_points_table(self):
        processed = self.process_anomaly_times()
        
        # 配置表格
        table = self.mw_ui.anomaly_table 
        table.clear()
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["异常类型", "时间点"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        
        # 填充数据
        table.setRowCount(len(processed))
        for row, (cls, times) in enumerate(processed.items()):
            # 异常类型列
            cls_item = QTableWidgetItem(cls)
            table.setItem(row, 0, cls_item)
            
            # 可点击的时间点列
            time_links = [
                f'<a href="{frame}" style="color: blue; cursor: pointer;">{time_str}</a>'
                for frame, time_str in times
            ]
            label = QtWidgets.QLabel(", ".join(time_links))
            label.setOpenExternalLinks(False)
            label.linkActivated.connect(self.jump_to_time)
            table.setCellWidget(row, 1, label)
            
    #跳转功能
    def jump_to_time(self, frame_str):
        target_frame = int(frame_str)
        if self.cap_left and self.cap_left.isOpened():
            self.cap_left.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            self.frame_count = target_frame - 1  # 补偿下一帧读取的增量
            self.update_frame()  # 立即显示目标帧
            
    # 进度条样式更新方法(帧->类型)
    def update_progressbar(self):
        if not self.problem_markers:
            return
        # 生成CSS渐变标记（修正版）
        gradient_stops = []
        sorted_frames = sorted(self.problem_markers.keys())
        for frame in sorted_frames:
            position = frame / self.total_frames  # 转换为0-1的比例值
            # 每个问题点前后1%区域设为红色（使用浮点数比例）
            gradient_stops.append(f"stop:{max(0, position-0.01):.4f} #4CAF50")
            gradient_stops.append(f"stop:{position:.4f} #FF5722")
            gradient_stops.append(f"stop:{min(1, position+0.01):.4f} #4CAF50")
        style_sheet = f"""
            QProgressBar::chunk {{
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    {', '.join(gradient_stops)}
                );
            }}
        """
        self.mw_ui.progressBar.setStyleSheet(style_sheet)
        
    # 新增进度条样式更新方法(时间->类型)
    def update_progressbar_camera(self):
        if not self.problem_markers_camera:
            return
        # 生成CSS渐变标记（修正版）
        gradient_stops = []
        sorted_times = sorted(self.problem_markers_camera.keys())
        for time in sorted_times:
            position = time / self.elapsed_timer.elapsed()  # 转换为0-1的比例值
            # 每个问题点前后n%区域设为红色（使用浮点数比例）
            gradient_stops.append(f"stop:{max(0, position-0.010):.4f} #4CAF50")
            gradient_stops.append(f"stop:{position:.4f} #FF5722")
            gradient_stops.append(f"stop:{min(1, position+0.010):.4f} #4CAF50")
        style_sheet = f"""
            QProgressBar::chunk {{
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    {', '.join(gradient_stops)}
                );
            }}
        """
        self.mw_ui.progressBar.setStyleSheet(style_sheet)

    def process_camera_times(self):
        processed = defaultdict(list)
        # 按类别合并连续时间点
        for cls, times in self.class_times.items():
            if not times:
                continue
                
            # 合并连续时间点（5秒内视为同一事件）
            event_start = times[0]
            for i in range(1, len(times)):
                prev_time = self.time_to_seconds(times[i-1])
                curr_time = self.time_to_seconds(times[i])
                if curr_time - prev_time > 5:  # 间隔超过5秒视为新事件
                    processed[cls].append(f"{event_start}-{times[i-1]}")
                    event_start = times[i]
            processed[cls].append(f"{event_start}-{times[-1]}")
        return processed

    def time_to_seconds(self, time_str):
        # 将"MM:SS"转换为总秒数
        m, s = map(int, time_str.split(':'))
        return m * 60 + s
    
    def display_camera_time_table(self):
        processed = self.process_camera_times()
        # 配置表格
        table = self.mw_ui.anomaly_table 
        table.clear()
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["异常类型", "出现时段"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        
        # 过滤空数据并计算实际行数
        valid_entries = [(cls, time_ranges) for cls, time_ranges in processed.items() if time_ranges]
        
        # 设置表格行数为有效条目数量
        table.setRowCount(len(valid_entries))
        
        # 填充数据
        for row, (cls, time_ranges) in enumerate(valid_entries):
            # 异常类型列
            cls_item = QTableWidgetItem(cls)
            table.setItem(row, 0, cls_item)
            
            # 时间范围列（使用逗号分隔多个时间段）
            time_item = QTableWidgetItem(", ".join(time_ranges))
            table.setItem(row, 1, time_item)

    # 新增方法: 保存视频异常记录到CSV文件
    def save_video_anomaly_csv(self):
        if hasattr(self, 'output_folder'):
            # 获取处理后的异常时间数据
            processed = self.process_anomaly_times()
            
            # 创建CSV文件
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_path = f"{self.output_folder}/anomalies_{timestamp}.csv"
            
            with open(csv_path, 'w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["异常类型", "帧序号", "时间点"])
                
                for cls, times in processed.items():
                    for frame, time_str in times:
                        writer.writerow([cls, frame, time_str])
            
            print(f"视频异常检测记录已保存至: {csv_path}")
            self.mw_ui.output_display.append(f"异常检测记录已保存至: {csv_path}")

    # 新增方法: 实时写入异常到CSV
    def write_anomaly_to_csv(self, class_name, time_str, timestamp_ms):
        if hasattr(self, 'csv_path'):
            try:
                with open(self.csv_path, 'a', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow([class_name, time_str, timestamp_ms])
                print(f"已写入异常记录: {class_name} 在 {time_str}")
                self.mw_ui.output_display.append(f"检测到异常: {class_name} 在 {time_str}")
            except Exception as e:
                print(f"写入CSV出错: {e}")
                self.mw_ui.output_display.append(f"CSV写入错误: {e}")