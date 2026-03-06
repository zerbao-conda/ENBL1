COVID-19 Radiography Classification (ENBL1)
本项目是一个基于 PyTorch 框架开发的深度学习图像分类项目，旨在通过番茄病虫害图片自动识别5种病害类别。

📌 项目功能
自定义 CNN 模型：使用model/cnn.py中定义的simplecnn结构。
自动化训练流程：包含数据增强、标签映射、损失计算及模型评估。
最佳模型保存：训练过程中自动监控测试集准确率，并保存表现最好的权重文件 
硬件加速：支持 CUDA GPU 加速训练。

📂 目录结构
Plaintext
PyTorch_NN/
├── dataset/                    # 数据集目录
│   └── COVID_19_Radiography_Dataset/
│       ├── train/              # 训练集
│       ├── test/               # 测试集
│       └── val/                # 验证集
├── model/
│   └── cnn.py                  # SimpleCNN 模型定义
├── model_pth/
│   └── best.pth                # 训练好的最优模型权重
├── train.py                    # 训练与评估脚本
└── test.py                     # 模型结构验证脚本
🚀 快速开始
1. 环境准备
确保你的环境中安装了以下依赖：
pip install torch torchvision tqdm
2. 数据集配置
请确保数据集路径正确。如果路径报错，请检查train.py中的root参数。
3. 训练模型
运行训练脚本开始训练：
默认参数：Batch Size: 32，Epochs: 10，Learning Rate: 0.001。
训练完成后，模型将保存在model_pth/best.pth
4. 验证模型
你可以使用test.py快速验证模型是否能处理输入张量：
📊 实验结果
模型在测试集上会输出 Test Loss 和 Accuracy。
注意：如果遇到FileNotFoundError，请检查 Windows 下的路径反斜杠转义问题。
