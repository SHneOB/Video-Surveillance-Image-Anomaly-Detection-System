from PyQt5.QtWidgets import QApplication
from PyQt5 import QtCore
from system import System
import sys

import qdarkstyle

# 读取自定义的 .qss 文件  
def load_custom_stylesheet(qss_filepath):  
    with open(qss_filepath, 'r', encoding='utf-8') as file:  
        return file.read()  
#如果当前为主程序
if __name__ == '__main__':

    # 设置高DPI缩放
    #QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling)
    
    app = QApplication(sys.argv)
    
    system = System()
    system.mw_widget.showMaximized()
    sys.exit(app.exec_())