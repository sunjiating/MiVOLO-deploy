## 实现思路

### 1. 顶层目标

- 构建 **YOLOv8 检测 + MiVOLO 年龄/性别识别** 的级联流水线，覆盖 PyTorch 推理 → ONNX 导出 → TensorRT 引擎 → C++ 部署，同时保留 Python 版本方便验证。
- 确保所有脚本、引擎、源码、示例 JSON 等交付物集中在 `/workspace/zz_custom`，实现“一次配置，处处复现”。
- 通过脚本化手段记录每个环节，方便后续调试或 CI 集成。

### 2. 结构化方案

1. **模型理解与 PyTorch 参考**  
   - 阅读 `zz_minolov2_infer.py`、`modeling_mivolo.py`、`mivolo/data/misc.py`，确认 MiVOLO 需要 face+body（6 通道）输入，输出 `[gender_logits(2), age_norm]`。  
   - 使用 `AutoModelForImageClassification`、`AutoImageProcessor` 作为 PyTorch 基线，保证数值正确。

2. **导出脚本**  
   - `scripts/export_to_onnx.py`：将 HuggingFace safetensors 导出为 concat-input ONNX；自带 `fold` 替换补丁。  
   - `scripts/export_yolo_onnx.py`：封装 Ultralytics YOLO 导出，支持 `--imgsz/--opset/--simplify`。

3. **TensorRT 引擎**  
   - `trtexec` 生成 MiVOLO(6×384×384) 与 YOLO(3×640×640) 的 FP16 引擎。  
   - 运行时需设置 `LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib`。

4. **C++ 推理工程** (`zz_custom/cpp`)  
   - `preprocess.cpp`：letterbox + 归一化，与 Python 一致。  
   - `postprocess.cpp`：logits → 年龄/性别。  
   - `trt_runner.*`：TensorRT 10 封装（支持自定义 Tensor 名称、自动 FP32↔FP16 转换）。  
   - `yolo_detector_trt.*`：YOLO 预处理、解码、NMS、像素坐标恢复。  
   - `main.cpp`：YOLO 检测→人脸/人体匹配→MiVOLO 推理→控制台输出 & JSON 保存。

5. **Python 级联与校验**  
   - `zz_minolov2_cascade.py`：复用 `demo.py` 流程，便于快速验证。  
   - `scripts/validate_cpp_vs_pytorch.py`：读取 C++ JSON，再用 PyTorch MiVOLO 对同一批裁剪推理，对比年龄/性别。


## 过程中的问题 & 解决方式（含尝试与原理）

> 以下条目按时间顺序列出，务求详尽记录每个问题、尝试和最终解决方案。

1. **`aten::col2im` / `F.fold` 无法导出**  
   - **现象**：`torch.onnx.export` 报 “Exporting the operator 'aten::col2im' ... not supported”。  
   - **尝试**：  
     1. 提升 opset=18：仍不支持。  
     2. 注册自定义 symbolic 生成 `Col2Im`：导出成功，但 TensorRT parser 报 “Unsupported operator Col2Im”。  
   - **方案**：完全替换 `fold` 实现：  
     - `[B, C*k*k, L] → [B*C, k*k, h_out, w_out]`，用 one-hot kernel 做 `conv_transpose2d`。  
     - `output_padding` 根据 `expected_h/w` 计算，多余部分裁剪或补零。  
   - **结果**：仅使用标准算子，TensorRT/ONNX 均兼容，PyTorch vs ONNX 误差 < 1e-5。

2. **`fold` 替代后尺寸偏差 1 像素**  
   - **现象**：stride > 1 时输出大小与期望差 1 像素，导致 PyTorch/ONNX 比较失败。  
   - **尝试**：裁剪或穷举 padding，效果不佳。  
   - **方案**：推导 `expected_h/w` 与实际 `conv_transpose2d` 输出，按 stride 调整 `output_padding`，否则再执行末尾裁剪/补零。  
   - **效果**：任意 kernel/stride（2/3）配置均可对齐。

3. **ONNX `ScatterND` 重复索引警告**  
   - **现象**：`onnxruntime` 提示 “ScatterND with repeated indices is undefined”。  
   - **原因**：MiVOLO 中 `rel_logits_1d` padded tensor 需要累加。  
   - **方案**：提供 `scripts/patch_scatternd.py`，可将 `reduction='none'` 改为 `reduction='add'`，确保所有 runtime 行为一致（按需执行）。

4. **TensorRT 10 API 变化**  
   - **问题**：旧代码使用 `getBindingIndex` + `enqueueV2`，在 10.12 被废弃。  
   - **方案**：`TrtRunner` 采用新接口：`setInputShape` → `setTensorAddress` → `enqueueV3`，并缓存 tensor 名称（MiVOLO `concat_input/logits`、YOLO `images/output0`），计算 workspace 大小并自动 FP16 ↔ FP32 转换。

5. **YOLO TensorRT 构建报错**  
   - **现象**：`trtexec` 报 “Static model does not take explicit shapes” 或找不到 `libnvinfer_plugin.so.10`。  
   - **方案**：  
     - 移除 `--explicitBatch`，保持静态输入。  
     - 设置 `LD_LIBRARY_PATH`，确保可以加载插件。  
     - 构建耗时约 5 分钟，生成 ~134MB FP16 plan，平均推理 4.4ms。

6. **Python/C++ 裁剪不一致导致年龄误差**  
   - **现象**：若 Python 与 C++ YOLO 检测框不同，MiVOLO 输出差 ~1.4 岁。  
   - **方案**：  
     - C++ `preprocess.cpp` 完全仿照 `mivolo.data.misc.prepare_classification_images`。  
     - `validate_cpp_vs_pytorch.py` 读取 C++ JSON 中的裁剪框，PyTorch MiVOLO 在相同 ROI 上计算 → 仅剩 ~0.08 岁的 FP16 误差，性别一致。

7. **YOLO→MiVOLO 样本匹配**  
   - **问题**：如何将 face/person 匹配为样本。  
   - **方案**：  
     - C++：实现 `assign_faces`（基于 IoU + face 覆盖度）和 `build_samples`，与 Python 版逻辑一致。  
     - Python：重用 `PersonAndFaceResult.associate_faces_with_persons()` 和 `collect_crops()`，保证采样策略一致。


## 方向是否有调整

- 关键调整仅在 `fold` 替换和验证脚本：  
  - 原计划复用 PyTorch `fold` + 自定义 symbolic，但 TensorRT 不支持 → 改为组合算子实现。  
  - 初版验证脚本重新跑 YOLO，导致和 C++ 输出不一致 → 改为读取 JSON、使用同一裁剪进行对比。  
- 其余步骤（模型导出、TensorRT 构建、C++ 工程化）沿既定方向推进，无需改动。


## 最终实现总结

- `/workspace/zz_custom` 目录内容：  
  - **模型与引擎**：`mivolo_fp32.onnx/mivolo_fp16.plan`、`yolov8_person_face.onnx/yolov8_person_face_fp16.plan`。  
  - **脚本**：`export_to_onnx.py`、`export_yolo_onnx.py`、`compare_pytorch_onnx.py`、`validate_cpp_vs_pytorch.py`、`patch_scatternd.py`。  
  - **C++ 源码**：`preprocess`、`postprocess`、`trt_runner`、`yolo_detector_trt`、`main`。  
  - **Python Demo**：`zz_minolov2_cascade.py`。  
  - **文档**：本 `readme.md`。
- 整体流程：  
  1. 阅读 README → 准备环境 → 导出 ONNX → 生成 TensorRT 引擎；  
  2. 编译 `mivolo_trt` → 运行级联 → 输出 JSON/图片；  
  3. 如需验证，运行 Python 脚本比对 PyTorch vs TensorRT；  
  4. 所有步骤均提供命令示例，易于复现。


## 使用手册

### 0. 级联检测（Python）

- 适用于快速验证或无 TensorRT 场景。  
- 运行示例：

```bash
python3 zz_custom/zz_minolov2_cascade.py \
    --input /workspace/MCDNOHA_SP001.jpg \
    --detector-weights /workspace/models/yolov8x_person_face.pt \
    --model-path /workspace/models/models--iitolstykh--mivolo_v2/snapshots/00f6ed75cf0ad92d65248426477b14e205bcb4d1 \
    --with-persons \
    --draw \
    --output /workspace/zz_custom/output
```

### 1. 准备环境

- Python 3.10、PyTorch 2.5+、Transformers、OpenCV（Python/C++）、TensorRT 10.12（`/usr/local/tensorrt/TensorRT-10.12.0.36`）、CUDA 12。  
- C++ 依赖：`cmake >= 3.18`、`g++ 11`、`pkg-config`。  
- `pip install -r requirements.txt`（如未安装）。

### 2. 导出 MiVOLO ONNX

```bash
python3 zz_custom/scripts/export_to_onnx.py \
    --model-path /workspace/models/models--iitolstykh--mivolo_v2/snapshots/00f6ed75cf0ad92d65248426477b14e205bcb4d1 \
    --precision fp32 \
    --output /workspace/zz_custom/mivolo_fp32.onnx
```

> 可选：`--precision fp16`、`--static-batch`、`--batch-size`。

### 3. 导出 YOLO ONNX

```bash
LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib:$LD_LIBRARY_PATH \
python3 zz_custom/scripts/export_yolo_onnx.py \
    --weights /workspace/models/yolov8x_person_face.pt \
    --output /workspace/zz_custom/yolov8_person_face.onnx \
    --imgsz 640 \
    --simplify \
    --dynamic
```

### 4. 生成 TensorRT Engine

MiVOLO：

```bash
LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib:$LD_LIBRARY_PATH \
/usr/local/tensorrt/TensorRT-10.12.0.36/bin/trtexec \
    --onnx=/workspace/zz_custom/mivolo_fp32.onnx \
    --saveEngine=/workspace/zz_custom/mivolo_fp16.plan \
    --fp16 \
    --minShapes=concat_input:1x6x384x384 \
    --optShapes=concat_input:4x6x384x384 \
    --maxShapes=concat_input:8x6x384x384
```

YOLO：

```bash
LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib:$LD_LIBRARY_PATH \
/usr/local/tensorrt/TensorRT-10.12.0.36/bin/trtexec \
    --onnx=/workspace/zz_custom/yolov8_person_face.onnx \
    --saveEngine=/workspace/zz_custom/yolov8_person_face_fp16.plan \
    --fp16 \
    --minShapes=images:1x3x640x640 \
    --optShapes=images:4x3x640x640 \
    --maxShapes=images:8x3x640x640
```

### 5. 编译 C++ 工程

```bash
cmake -S zz_custom/cpp -B zz_custom/cpp/build
cmake --build zz_custom/cpp/build -j
```

输出：`zz_custom/cpp/build/mivolo_trt`。

### 6. 运行 C++ 级联

```bash
LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib:$LD_LIBRARY_PATH \
./zz_custom/cpp/build/mivolo_trt \
    --yolo-engine /workspace/zz_custom/yolov8_person_face_fp16.plan \
    --mivolo-engine /workspace/zz_custom/mivolo_fp16.plan \
    --input /workspace/MCDNOHA_SP001.jpg \
    --json-dir /workspace/zz_custom/cascade_outputs \
    --batch-size 4
```

- `--batch-size` 控制每轮同时处理的图像数量（默认 1）。程序会按批次读取目录中的图片，依次输出每张图的检测结果并写入 JSON。
- 控制台输出每个检测的 bbox/年龄/性别，并在 `json-dir` 保存结果（用于验证或下游系统）。

#### 6.1 性能测试（Benchmark）

```bash
LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib:$LD_LIBRARY_PATH \
./zz_custom/cpp/build/mivolo_trt \
    --yolo-engine /workspace/zz_custom/yolov8_person_face_fp16.plan \
    --mivolo-engine /workspace/zz_custom/mivolo_fp16.plan \
    --input /workspace/MCDNOHA_SP001.jpg \
    --benchmark \
    --iterations 200 \
    --warmup 20 \
    --batch-size 8
```

- `--benchmark`：在同一批数据上重复推理，统计平均/ P90 延迟、FPS、预处理/后处理时间以及 YOLO/MiVOLO 推理耗时。  
- `--iterations` / `--warmup`：控制测量次数与预热次数；`--batch-size` 可模拟多帧吞吐，结果会换算为 ms/帧。

普通推理：main.cpp 里先把真实图片 push 到 batch_images，只有在 batch_images.size() == batch_size 时才提交一次；文件读完后若仍有不足批长的图片，会直接以“实际数量”调用 process_batch。因此当设置 --batch-size=4 但只提供 2 张图片时，程序不会补复制，最后一次推理就是 batch=2。
性能测试 (--benchmark)：std::vector<cv::Mat> batch_images(opts.batch_size, image); 这里刻意复制同一张图 batch_size 次，以便模拟满 batch 的稳定吞吐。也就是说 benchmark 模式下无论输入多少，都会复制到设定的 batch size。

### 7. 精度验证

1. **PyTorch vs ONNX**（MiVOLO 数值比对）：

```bash
python3 zz_custom/scripts/compare_pytorch_onnx.py
```

2. **PyTorch YOLO+MiVOLO vs C++**（需先运行 C++ 生成 JSON）：

```bash
python3 zz_custom/scripts/validate_cpp_vs_pytorch.py \
    --cpp-json /workspace/zz_custom/cascade_outputs/MCDNOHA_SP001.json \
    --image /workspace/MCDNOHA_SP001.jpg
```

输出会列出每个检测的年龄差异与性别对比，验证 TensorRT 与 PyTorch 是否一致。

### 8. 其他工具

- `patch_scatternd.py`：如需将 ONNX 中所有 ScatterND 的 `reduction` 设为 `add`，执行：

```bash
python3 zz_custom/scripts/patch_scatternd.py --onnx /workspace/zz_custom/mivolo_fp32.onnx
```

- 可根据需要扩展更多脚本（如批量导出、批量验证）。
