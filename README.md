# 手写行为识别项目

基于计算机视觉的手写行为识别系统，通过摄像头捕获用户手写行为并生成手写轨迹，使用 CNN/SVM/ANN 等方法进行分类识别。

## 项目结构

| 目录 | 说明 |
|------|------|
| `HandwriteClassify_finger_detect/` | 使用 Faster RCNN 检测手指的代码（需预训练 VGG16 模型） |
| `HandwriteClassify_skin_optical_optskin_based/` | 基于肤色法、光流法、光流+肤色法生成手写轨迹，及 SVM/CNN/ANN 分类代码 |
| `HandwriteRecognize_WithUI/` | 使用摄像头实时拍摄手写行为并输出预测结果（含 UI 界面） |
| `handwrite_skin/` | 基于肤色法提取的手写轨迹图像数据集（755 张） |
| `handwrite_optical/` | 基于光流法提取的手写轨迹图像数据集（755 张） |
| `handwrite_optskin/` | 基于光流+肤色法的手写轨迹图像数据集（2253 张） |

## 数据集类别

共 22 个类别：`0-9`、`A-Z`（部分）、`西`、`北`、`大`、`学`

## 环境依赖

```bash
pip install -r requirements.txt
```

## 注意事项

- Faster RCNN 检测部分需要预训练的 VGG16 模型（文件较大，未包含在仓库中）
- 完整手写行为数据集共 755 个视频（约 4GB），仓库中仅包含样例
