深度学习框架Yolov模型训练处理飞机检测数据集 通过训练出的权重如何建立基于深度学习的飞机检测系统
@[toc]

美国军用飞机检测数据集 t34种经典型号，涵盖A10、B1、B2、B52到F22、F35等，适合目标检测、军事航空研究等。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b5a5e9cc8ea34b7bb00d3de592f316d8.png)


特点：
- 丰富类型：34种飞机类型，满足多样研究需求。
- 高质量图像：清晰细节，适配主流目标检测框架。
- 标注友好：共计4725张图片，VOC和YOLO格式标注
-
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8d3787a6cf01482ca70e403f0cec7eb7.png)
 

```bash
配套yaml文件：
- # train and val data as train: D:/software/code/work_code/Military_Aircraft_Detection/data/MAD/images/train val: D:/software/code/work_code/Military_Aircraft_Detection/data/MAD/images/test # number of classes nc: 34 # class names names: ["A10", "B1", "B2","B52","Be200","C130","C17","C5","E2", "EF2000", "F117", "F14", "F15", "F16", "F18", "F22", "F35", "F4", "J20", "JAS39", "MQ9", "Mig31", "Mirage2000", "RQ4", "Rafale", "SR71", "Su57", "Tu160", "Tu95", "U2", "US2", "V22", "XB70", "YF23"] # # train and val data as # train: D:/software/code/work_code/Traffic_Signal_Detection/data/DST/images/train # val: D:/software/code/work_code/Traffic_Signal_Detection/data/DST/images/val # # number of classes # nc: 3 # # class names # names: ['bicycle', 'motorcycle', 'person']
```

-    直接导入即可训练。


### 准备工作

1. **安装依赖**：确保你的环境中已经安装了PyTorch、YOLOv5或其他目标检测框架。以YOLOv5为例：

    ```bash
    git clone https://github.com/ultralytics/yolov5  # 克隆YOLOv5仓库
    cd yolov5
    pip install -r requirements.txt  # 安装依赖
    ```

2. **组织数据集**：根据yaml配置文件信息，需要按照以下目录结构组织数据集：
   
   ```
   Military_Aircraft_Detection/
   ├── data/
   │   ├── MAD/
   │   │   ├── images/
   │   │   │   ├── train/
   │   │   │   ├── test/
   │   │   ├── labels/
   │   │   │   ├── train/
   │   │   │   ├── test/
   ```

3. **调整yaml文件路径**：根据自己的实际数据存储位置，修改yaml文件中的路径（例如`train: D:/software/code/work_code/Military_Aircraft_Detection/data/MAD/images/train`）。

### 训练模型

1. **下载预训练模型**可以从YOLOv5的GitHub页面下载一个预训练模型作为起点。

2. **启动训练**：

    使用下面的命令启动训练过程。确保正确指向你的.yaml配置文件路径。

    ```bash
    python train.py --img 640 --batch 16 --epochs 50 --data path/to/your/military_aircraft.yaml --weights yolov5s.pt
    ```

    这里，`--img`指定输入图像大小，`--batch`是批处理大小，`--epochs`是你想要训练的轮数，`--data`指向你的数据集配置文件，`--weights`可以是预训练权重或随机初始化。

### 推理代码

完成训练后，或者如果只是想测试现有的模型，使用如下命令来进行推理：

```python
from pathlib import Path
import torch

# 加载模型
model = torch.hub.load('ultralytics/yolov5', 'custom', path='path/to/best_weights.pt')  # 替换为你的最佳权重路径

# 图像路径
img_path = 'path/to/test_image.jpg'

# 推理
results = model(img_path)

# 结果展示
results.print()  # 输出结果到控制台
results.show()  # 显示检测结果
```



### 一、环境准备

首先确保安装了必要的Python包：

```bash
pip install ultralytics opencv-python matplotlib numpy flask pyqt5
```

### 二、加载训练好的模型

数据集和配置文件已经准备好了同学，马模。接下来，我们需要加载训练好的模型来进行推理。

```python
from ultralytics import YOLO

# 加载训练好的YOLOv8模型
model = YOLO('path/to/your/best_weights.pt')  # 替换为你的最佳权重路径
```

### 三、构建推理模块
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/afc249e0a0544d7ebd5d1f4993e7afc0.png)

#### 单张图片推理

下面是如何对单张图片进行推理并显示结果：

```python
import cv2

def detect_and_show(image_path):
    # 使用模型进行预测
    results = model.predict(source=image_path, conf=0.25)
    
    for result in results:
        # 将结果绘制成图像
        im_array = result.plot()  # 绘制边界框和标签
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)  # 转换颜色空间以便于显示
        cv2.imshow("Detection Result", im)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# 测试一张图片
detect_and_show('path/to/test_image.jpg')
```

#### 批量图片推理并保存结果

如果你想批量处理图片并将结果保存下来：

```python
# 批量处理指定文件夹下的图片，并保存结果
model.predict(
    source='path/to/images/folder',
    save=True,
    project='runs/detect/predictions',  # 结果保存路径
    name='batch_results',
    conf=0.25
)
```

### 四、构建用户界面

构建一个简单的图形用户界面（GUI），让用户能够轻松上传图片或视频进行检测。这里以PyQt5为例：

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QPushButton, QFileDialog
from PyQt5.QtGui import QPixmap
import cv2
from PyQt5.QtCore import Qt
from PIL import Image
import io

class MilitaryAircraftDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("Military Aircraft Detection System")
        self.setGeometry(100, 100, 800, 600)

        layout = QVBoxLayout()
        
        self.image_label = QLabel(self)
        layout.addWidget(self.image_label)

        self.upload_button = QPushButton("Upload Image", self)
        self.upload_button.clicked.connect(self.upload_image)
        layout.addWidget(self.upload_button)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def upload_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "",
                                                    "Images (*.png *.xpm *.jpg)", options=options)
        if file_name:
            self.detect_and_display(file_name)

    def detect_and_display(self, image_path):
        results = model.predict(source=image_path, conf=0.25)
        for result in results:
            im_array = result.plot()
            im = cv2.cvtColor(im_array, cv2.COLOR_RGB2RGB)
            height, width, channel = im.shape
            bytes_per_line = 3 * width
            q_img = QPixmap.fromImage(QImage(im.data, width, height, bytes_per_line, QImage.Format_RGB888))
            self.image_label.setPixmap(q_img.scaled(self.image_label.size(), aspectRatioMode=Qt.KeepAspectRatio))

if __name__ == '__main__':
    app = QApplication(sys.argv)
    mainWin = MilitaryAircraftDetectionApp()
    mainWin.show()
    sys.exit(app.exec_())
```

### 五、Web应用部署（

系统作为Web服务提供给用户，可以使用Flask框架来快速搭建一个API接口。

```python
from flask import Flask, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import io
import base64

app = Flask(__name__)
model = YOLO('path/to/your/best_weights.pt')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    img_bytes = file.read()
    img = Image.open(io.BytesIO(img_bytes))
    
    results = model.predict(source=img, conf=0.25)
    for result in results:
        im_array = result.plot()
        im = Image.fromarray(cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB))
        
        img_byte_arr = io.BytesIO()
        im.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()
        
        return jsonify({"status": "success", "result": base64.b64encode(img_byte_arr).decode('utf-8')}), 200

if __name__ == '__main__':
    app.run(debug=True)
```


