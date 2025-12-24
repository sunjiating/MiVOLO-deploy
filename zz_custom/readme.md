## 使用手册

### 1. 准备环境

- Python 3.10、PyTorch 2.5+、Transformers、OpenCV（Python/C++）、TensorRT 10.12、CUDA 12。  
- C++ 依赖：`cmake >= 3.18`、`g++ 11`、`pkg-config`。

### 2. 数据列表格式

`mivolo_trt` 支持从文本列表批量读取样本（空行、`#` 注释自动忽略），每行格式：

```
/path/to/img.jpg face_x1 face_y1 face_x2 face_y2 body_x1 body_y1 body_x2 body_y2
```

推理时若最后一批不足 `--batch`，不会复制补齐，而是按剩余真实数量执行。

### 3. 导出 ONNX

除了minolov2模型用zz_custom/scripts/export_to_onnx.py脚本
其余模型全用zz_custom/scripts/export_mivolo_onnx.py脚本

```bash
python3 zz_custom/scripts/export_to_onnx.py \
    --model-path /workspace/models/models--iitolstykh--mivolo_v2/snapshots/00f6ed75cf0ad92d65248426477b14e205bcb4d1 \
    --precision fp32 \
    --output /workspace/zz_custom/mivolo_fp32.onnx
```

可选 `--precision fp16`、`--static-batch` 等参数。

### 4. 生成 TensorRT Engine

```bash
LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib:$LD_LIBRARY_PATH \
/usr/local/tensorrt/TensorRT-10.12.0.36/bin/trtexec \
    --onnx=/workspace/zz_custom/model_imdb_age_gender_4.22.onnx \
    --saveEngine=/workspace/zz_custom/model_imdb_age_gender_4.22.plan \
    --fp16 \
    --minShapes=concat_input:1x3x224x224 \
    --optShapes=concat_input:4x3x224x224 \
    --maxShapes=concat_input:8x3x224x224
```

### 5. 编译 C++ 程序

```bash
cmake -S zz_custom/cpp -B zz_custom/cpp/build
cmake --build zz_custom/cpp/build -j
```

产出 `mivolo_trt`（推理）与 `mivolo_benchmark`（性能测试）。

### 6. 运行 C++ 推理

单样本（可选 `--batch N`，不足 N 时仍只会推理实际数量）：

```bash
LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib:$LD_LIBRARY_PATH \
./zz_custom/cpp/build/mivolo_trt \
    --engine /workspace/zz_custom/mivolo_v2.plan \
    --image /workspace/MCDNOHA_SP001.jpg \
    --face 625 46 686 121 \
    --body 534 16 790 559 \
    --output /workspace/zz_custom/cpp_prediction.json
```
mivolo_v2模型也可仅输入--face, --without-persons但年龄可能会偏差

```bash
LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib:$LD_LIBRARY_PATH \
./zz_custom/cpp/build/mivolo_trt \
    --engine /workspace/zz_custom/model_imdb_age_gender_4.22.plan \
    --image /workspace/MCDNOHA_SP001.jpg \
    --face 625 46 686 121 \
    --min-age 1 --max-age 95 --avg-age 48.0 \
    --output /workspace/zz_custom/cpp_prediction.json
```
model_imdb_age_gender_4.22模型仅输入--face

模型设置
mivolo_v2 --min-age 0 --max-age 122 --avg-age 61.0(默认值。可--without-persons)
model_utk_age_gender_4.23_97.69 --min-age 21 --max-age 60 --avg-age 40.5
model_imdb_cross_person_4.22_99.46 --min-age 1 --max-age 95 --avg-age 48.0(可--without-persons)
model_only_age_imdb_4.29  --min-age 1 --max-age 95 --avg-age 48.0 --only-age
model_imdb_age_gender_4.22 --min-age 1 --max-age 95 --avg-age 48.0
- 常用开关  
  - `--with-persons / --without-persons`：控制是否使用人体分支；当 engine 只有 3 通道（face-only/v1），该参数会被忽略。  
  - `--disable-faces`：仅使用人体特征；与 `--without-persons` 互斥，当 engine 只有 3 通道时会报错。  
  - `--min-age / --max-age / --avg-age`：自定义年龄反归一化参数，v2 默认即 0/122/61，v1 为21/60/40.5。  
  - `--only-age`：强制只输出年龄；通常用于只有 age regression 的 v1/v2 变体。  
  - `--gender-labels male female`：自定义性别标签文案。  
- 程序会自动从 TensorRT engine 中读取输入通道数和图像尺寸，因此 v1(face-only, 3ch/224) 与 v2(face+person, 6ch/384) 无需额外配置。若样本缺少人脸/人体框，可直接传入任意值或在列表中留空（见下节），C++ 端会自动用归一化后的零填充对应分支。

多 Batch（文本列表）示例：

```bash
LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib:$LD_LIBRARY_PATH \
./zz_custom/cpp/build/mivolo_trt \
    --engine /workspace/zz_custom/mivolo_fp16.plan \
    --list /workspace/samples.txt \
    --batch 8 \
    --output /workspace/zz_custom/batch_results.json
```

`samples.txt` 示例：

```
# image_path             face_box(x1 y1 x2 y2)   body_box(x1 y1 x2 y2)
/workspace/MCDNOHA_SP001.jpg  625 46 686 121   534 16 790 559
/workspace/images/sample2.jpg 210 35 280 120   150 20 320 480
/workspace/images/v1_face_only.jpg 180 50 250 150   # face-only 行只需 4 个数字
```

如果列表总量不是 8 的倍数，最后一批会以真实样本数量（无复制）完成推理。若模型/参数未启用人体分支，也可以只保留人脸四个坐标，C++ 端会自动把缺失分支置零。

### 7. Benchmark

```bash
LD_LIBRARY_PATH=/usr/local/tensorrt/TensorRT-10.12.0.36/lib:$LD_LIBRARY_PATH \
./zz_custom/cpp/build/mivolo_benchmark \
    --engine /workspace/zz_custom/mivolo_v2.plan \
    --image /workspace/MCDNOHA_SP001.jpg \
    --face 625 46 686 121 \
    --body 534 16 790 559 \
    --batch 4 --warmup 10 --iters 100 \
    --without-persons --disable-faces    # 例如测试仅人体输入
```

Benchmark 模式会将同一张图复制成 `batch` 份，确保每轮都以满批尺寸运行，用于评估稳定吞吐；输出包含 P90 延迟、FPS、平均前处理/模型/后处理耗时。

### 8. 精度验证

- ONNX vs PyTorch：`python3 zz_custom/scripts/compare_pytorch_onnx.py`  
- C++ vs PyTorch：`python3 zz_custom/scripts/validate_cpp_vs_pytorch.py`

### 9. 其他工具

- `patch_scatternd.py`：`python3 zz_custom/scripts/patch_scatternd.py --onnx /workspace/zz_custom/mivolo_fp32.onnx`

### 10. C++ API 接口使用

C++ 推理库提供了完整的 API 接口，可直接集成到其他项目中。

#### 10.1 核心类与接口

**TrtRunner** - TensorRT 推理引擎封装

```cpp
#include "trt_runner.h"

// 初始化推理引擎
TrtRunner runner("/path/to/engine.plan");

// 获取模型输入输出信息
int channels = runner.channel_count();      // 输入通道数（3 或 6）
int height = runner.input_height();         // 输入高度（如 224 或 384）
int width = runner.input_width();          // 输入宽度（如 224 或 384）
int output_features = runner.output_features(); // 输出特征数（1 或 3）

// 执行推理（输入为 flatten 的 float 向量，shape: [batch, C, H, W]）
std::vector<float> input = /* ... */;
int batch_size = 1;
std::vector<float> logits = runner.infer(input, batch_size);
```

**预处理 API** (`preprocess.h`)

```cpp
#include "preprocess.h"

// 配置预处理参数
ImageProcessorConfig proc_cfg;
proc_cfg.input_height = 384;
proc_cfg.input_width = 384;
proc_cfg.mean = {0.485f, 0.456f, 0.406f};
proc_cfg.std = {0.229f, 0.224f, 0.225f};

// 方式1：从样本条目预处理（推荐）
SampleEntry entry;
entry.image_path = "/path/to/image.jpg";
entry.face_box = {625, 46, 686, 121};
entry.body_box = {534, 16, 790, 559};

BranchUsage usage;
usage.with_persons_model = true;  // 根据 engine 通道数判断
usage.use_face_crops = true;
usage.use_person_crops = true;

std::vector<float> tensor = preprocess_sample(entry, proc_cfg, usage);

// 方式2：直接从图像和边界框预处理
cv::Mat image = cv::imread("/path/to/image.jpg");
BoundingBox face_box = {625, 46, 686, 121};
BoundingBox body_box = {534, 16, 790, 559};
std::vector<float> tensor = preprocess_sample_from_image(
    image, face_box, body_box, proc_cfg, usage);

// 方式3：处理单个裁剪区域
std::vector<float> face_tensor = preprocess_crop(image, face_box, proc_cfg);
std::vector<float> body_tensor = preprocess_crop(image, body_box, proc_cfg);

// 方式4：堆叠人脸和人体特征（用于 6 通道模型）
std::vector<float> stacked = stack_face_body(face_tensor, body_tensor);
```

**后处理 API** (`postprocess.h`)

```cpp
#include "postprocess.h"

// 配置后处理参数
PostprocessConfig post_cfg;
post_cfg.min_age = 0.0f;
post_cfg.max_age = 122.0f;
post_cfg.avg_age = 61.0f;
post_cfg.only_age = false;
post_cfg.gender_labels = {"male", "female"};

// 将模型输出的 logits 转换为预测结果
std::vector<float> logits = runner.infer(input, batch_size);
PredictionResult result = postprocess_logits(logits, post_cfg);

// 访问结果
float age = result.age;                    // 预测年龄
std::string gender = result.gender_label;  // 性别标签（"male" 或 "female"）
float gender_prob = result.gender_probability; // 性别概率 [0, 1]
bool has_gender = result.has_gender;       // 是否包含性别信息
```

**数据集加载 API** (`dataset.h`)

```cpp
#include "dataset.h"

// 从文本文件加载样本列表
std::vector<SampleEntry> entries = load_sample_list("/path/to/samples.txt");
```

#### 10.2 完整使用示例

```cpp
#include "trt_runner.h"
#include "preprocess.h"
#include "postprocess.h"
#include "dataset.h"
#include <opencv2/imgcodecs.hpp>

int main() {
    // 1. 初始化推理引擎
    TrtRunner runner("/workspace/zz_custom/mivolo_v2.plan");
    
    // 2. 配置预处理参数（从 engine 获取输入尺寸）
    ImageProcessorConfig proc_cfg;
    proc_cfg.input_height = runner.input_height();
    proc_cfg.input_width = runner.input_width();
    
    // 3. 配置分支使用（根据 engine 通道数判断）
    BranchUsage usage;
    usage.with_persons_model = (runner.channel_count() == 6);
    usage.use_face_crops = true;
    usage.use_person_crops = usage.with_persons_model;
    
    // 4. 加载图像和边界框
    cv::Mat image = cv::imread("/workspace/MCDNOHA_SP001.jpg");
    BoundingBox face_box = {625, 46, 686, 121};
    BoundingBox body_box = {534, 16, 790, 559};
    
    // 5. 预处理
    std::vector<float> input = preprocess_sample_from_image(
        image, face_box, body_box, proc_cfg, usage);
    
    // 6. 推理
    std::vector<float> logits = runner.infer(input, 1);
    
    // 7. 后处理
    PostprocessConfig post_cfg;
    post_cfg.min_age = 0.0f;
    post_cfg.max_age = 122.0f;
    post_cfg.avg_age = 61.0f;
    
    PredictionResult result = postprocess_logits(logits, post_cfg);
    
    // 8. 输出结果
    std::cout << "Age: " << result.age << std::endl;
    if (result.has_gender) {
        std::cout << "Gender: " << result.gender_label 
                  << " (" << result.gender_probability * 100 << "%)" << std::endl;
    }
    
    return 0;
}
```

#### 10.3 批量推理示例

```cpp
// 加载样本列表
std::vector<SampleEntry> entries = load_sample_list("samples.txt");

// 批量处理
int batch_size = 4;
for (size_t i = 0; i < entries.size(); i += batch_size) {
    size_t current_batch = std::min(static_cast<size_t>(batch_size), 
                                    entries.size() - i);
    
    // 构建批量输入
    std::vector<float> batched_input;
    for (size_t j = 0; j < current_batch; ++j) {
        auto tensor = preprocess_sample(entries[i + j], proc_cfg, usage);
        batched_input.insert(batched_input.end(), tensor.begin(), tensor.end());
    }
    
    // 批量推理
    std::vector<float> logits = runner.infer(batched_input, current_batch);
    
    // 解析每个样本的结果
    size_t stride = logits.size() / current_batch;
    for (size_t j = 0; j < current_batch; ++j) {
        std::vector<float> sample_logits(
            logits.begin() + j * stride, 
            logits.begin() + (j + 1) * stride);
        PredictionResult result = postprocess_logits(sample_logits, post_cfg);
        // 处理结果...
    }
}
```

#### 10.4 类型定义

```cpp
// 边界框
struct BoundingBox {
    int x1, y1, x2, y2;
    bool is_valid() const;  // 检查边界框是否有效
};

// 样本条目
struct SampleEntry {
    std::string image_path;
    BoundingBox face_box;
    BoundingBox body_box;
};

// 分支使用配置
struct BranchUsage {
    bool with_persons_model;  // 模型是否支持人体（根据通道数判断）
    bool use_face_crops;      // 是否使用人脸裁剪
    bool use_person_crops;    // 是否使用人体裁剪
};

// 预测结果
struct PredictionResult {
    float age;                // 预测年龄
    float gender_probability; // 性别概率 [0, 1]
    int gender_index;         // 性别索引（0=male, 1=female, -1=无性别）
    bool has_gender;          // 是否包含性别信息
    std::string gender_label; // 性别标签字符串
};
```

#### 10.5 编译与链接

在 CMakeLists.txt 中添加：

```cmake
# 包含头文件目录
include_directories(${CMAKE_SOURCE_DIR}/include)

# 链接库
target_link_libraries(your_target
    ${TensorRT_LIBRARIES}
    ${CUDA_LIBRARIES}
    opencv_core
    opencv_imgproc
    opencv_imgcodecs
)
```

## 实现思路

1. **分析原始 PyTorch 推理脚本与模型结构**  
   - 阅读 `zz_minolov2_infer.py`、HuggingFace `modeling_mivolo.py` 与 `mivolo/data/misc.py`，明确模型需要 6 通道输入（人脸+人身）、输出为 `[gender_logits, age_norm]`。  
   - 复用官方 `AutoModelForImageClassification` 和 `AutoImageProcessor` 进行参考推理，作为日后精度对比基线。

2. **Safetensors → ONNX**  
   - 编写 `zz_custom/scripts/export_to_onnx.py`，以 concat 后的单输入形式导出，方便下游推理。  
   - 通过脚本参数（opset、precision、batch 等）兼容不同导出需求。

3. **ONNX → TensorRT**  
   - 使用 `/usr/local/tensorrt/TensorRT-10.12.0.36/bin/trtexec` 生成 FP16 engine，设置动态 batch profile。  
   - 该 engine 作为 C++ 推理的核心载荷。

4. **C++ 推理工程**  
   - 在 `zz_custom/cpp` 中实现三部分：  
     - `preprocess`: 复现 Python letterbox/归一化逻辑；  
     - `postprocess`: logits→年龄/性别；  
     - `trt_runner`: 封装 TensorRT runtime、内存管理与 enqueueV3。  
   - 通过 CMake + OpenCV + TensorRT 编译即可得到可执行程序 `mivolo_trt`。

## 过程中的问题 & 解决方式（含尝试与原理）

1. **`aten::col2im` / `fold` 导出失败**  
   - **现象**：`torch.onnx.export` 直接报错 `Exporting the operator 'aten::col2im'... not supported`。  
   - **尝试**：  
     - 升级 opset=18 仍然不支持；  
     - 在脚本里注册自定义 symbolic（`register_custom_op_symbolic`）可生成 ONNX `Col2Im` 节点，但 TensorRT 解析时报 `checkCol2Im` 错误，因为其 parser 根本不了解该 op。  
   - **最终方案**：完全避开 `col2im/fold`，按照其数学定义实现：  
     1) 先把 `[B, C*k*k, L]` reshape 成 `[B*C, k*k, h_out, w_out]`；  
     2) 用常量权重（one-hot kernel）做 `conv_transpose2d`，把每个 patch 投射回空间；  
     3) 再对 `k*k` 个通道求和还原原始 feature map。  
     - 该方法只依赖标准 `ConvTranspose`，TensorRT/ONNX 均原生支持，从根源上规避 `Col2Im`。

2. **替代 `fold` 后出现行列错位**  
   - **现象**：在 stride>1 的配置下，conv_transpose 的输出比目标大/小 1 像素，PyTorch/ONNX 精度验收失败。  
   - **尝试**：  
     - 直接裁剪为目标大小（简单但会丢失尾部 patch）；  
     - 调整 padding，但步长组合较多，难以穷举。  
   - **最终方案**：根据 `fold` 公式计算 `expected_h/w`，再推导出多余的 `extra_h/w`，用 `output_padding` 精确补偿；若仍有差异，则对末尾像素进行裁剪/补零，使其与 `output_size` 完全一致。这样在所有 kernel/stride=2/3 的组合下都和官方 `fold` 对齐。

3. **ScatterND “重复索引” 警告**  
   - **现象**：OnnxRuntime 跑对齐脚本时刷屏警告，怀疑后续某些 runtime 可能默认拒绝。  
   - **尝试**：  
     - 分析生成的 ONNX，ScatterND 都来自 `rel_logits_1d` 的 padding 逻辑；  
     - 查文档发现 reduction='none' 在重复 index 时行为未定义。  
   - **最终方案**：提供 `patch_scatternd.py` 脚本，可在导出后将 attribute 改为 `add`。原理是 TensorRT/ORT 都支持 `reduction=add`，并且此算子本身就是做偏移累加，与算法含义一致。默认版本没改以避免额外算子，但如部署平台更严格可随时运行补丁脚本。

4. **TensorRT 10 API 变动造成崩溃**  
   - **问题**：老版本写法通过 `getBindingIndex()`+`enqueueV2()` 提交任务，但 10.x 之后相关接口标记弃用甚至移除。  
   - **尝试**：  
     - 先是用老写法编译，运行时直接崩溃（方法不存在）；  
     - 尝试混合新旧 API 结果更混乱。  
   - **最终方案**：完全遵循 10.x 的 “tensor 名称绑定” 模式：  
     1) 通过 `ICudaEngine::getTensorDataType/getTensorShape` 拿到张量信息；  
     2) 每次推理前用 `IExecutionContext::setInputShape` 设定 batch 维；  
     3) 用 `setTensorAddress` 绑定 GPU buffer；  
     4) 统一调用 `enqueueV3(stream)` 执行。  
     - 这样既兼容动态 batch，又避免未来版本继续失效。

5. **类型精度对齐**  
   - **难点**：engine 多为 FP16，但 Python baseline 是 FP32，直接比对会有 1e-2 等级误差。  
   - **尝试**：  
     - 在 C++ 中检测 `DataType`，若为 FP16 则手动转换 float→half（`__float2half`）后再复制，输出同理；  
     - 增加 `compare_pytorch_onnx.py` 和 `validate_cpp_vs_pytorch.py` 两段脚本做数值回归。  
   - **结果**：ONNX 对比最大绝对误差约 2.8e-5，C++ 年龄差 ~0.003 岁，性别概率一致，满足业务需求。

## 方向是否有调整

- 初期尝试保留原有 `fold` 运算，注册 `aten::col2im` symbolic；但因 TensorRT 缺少该算子且实现复杂，遂调整为直接替换 `fold` 的实现方式。  
- 其余 pipeline（ONNX→TensorRT→C++）沿着既定计划推进，无需大幅转向。

## 最终实现总结

- 交付内容全部集中在 `/workspace/zz_custom`：  
  - `mivolo_fp32.onnx` / `mivolo_fp16.plan`：导出的模型与 TensorRT engine；  
  - `scripts/`：导出、对比、patch、验证等全部脚本；  
  - `cpp/`：可编译的 C++ 推理工程；  
  - `cpp_prediction.json`：示例运行结果；  
  - `readme.md`：即本文档。  
- 通过脚本化方式一次性复现整条链路，可直接用于批量部署或集成 CI。
