#pragma once
#include <NvInfer.h>
#include <vector>
#include <string>

namespace mivolo {

/**
 * @brief Col2ImPlugin - TensorRT 自定义插件，实现列到图像（Col2Im）操作
 * 
 * 该插件将展开的列格式数据（通常来自卷积的 im2col 操作）重新组装回图像格式。
 * Col2Im 是 Im2Col 的逆操作，常用于转置卷积（deconvolution）或上采样操作。
 * 
 * 输入格式: [batch, channels_col, height_col]
 *   - channels_col = channels_im * kernel_h * kernel_w
 *   - height_col = output_h * output_w (滑动窗口的数量)
 * 
 * 输出格式: [batch, channels_im, height_im, width_im]
 * 
 * 支持的参数:
 *   - outputSize: 输出图像的高度和宽度 [height, width]
 *   - kernelSize: 卷积核大小 [kernel_h, kernel_w]
 *   - dilations: 膨胀率 [dilation_h, dilation_w]
 *   - pads: 填充大小 [pad_h, pad_w]
 *   - strides: 步长 [stride_h, stride_w]
 */
class Col2ImPlugin : public nvinfer1::IPluginV2DynamicExt {
public:
    // 禁止默认构造函数，必须通过参数构造
    Col2ImPlugin() = delete;
    
    /**
     * @brief 构造函数 - 从参数创建插件实例
     * @param outputSize 输出图像尺寸 [height, width]
     * @param kernelSize 卷积核尺寸 [kernel_h, kernel_w]
     * @param dilations 膨胀率 [dilation_h, dilation_w]
     * @param pads 填充大小 [pad_h, pad_w]
     * @param strides 步长 [stride_h, stride_w]
     */
    Col2ImPlugin(const std::vector<int>& outputSize, const std::vector<int>& kernelSize, 
                 const std::vector<int>& dilations, const std::vector<int>& pads, const std::vector<int>& strides);
    
    /**
     * @brief 构造函数 - 从序列化数据反序列化插件实例
     * @param data 序列化数据的指针
     * @param length 序列化数据的长度（字节）
     */
    Col2ImPlugin(const void* data, size_t length);

    // ========== IPluginV2DynamicExt 接口方法 ==========
    
    /**
     * @brief 克隆插件实例
     * @return 新的插件实例指针，调用者负责释放
     */
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;
    
    /**
     * @brief 计算输出张量的维度表达式（支持动态形状）
     * @param outputIndex 输出索引（本插件只有一个输出，应为0）
     * @param inputs 输入维度表达式数组
     * @param nbInputs 输入数量（应为1）
     * @param exprBuilder 表达式构建器，用于构建动态维度表达式
     * @return 输出维度表达式
     */
    nvinfer1::DimsExprs getOutputDimensions(int32_t outputIndex, const nvinfer1::DimsExprs* inputs, int32_t nbInputs, nvinfer1::IExprBuilder& exprBuilder) noexcept override;
    
    /**
     * @brief 检查指定位置是否支持给定的数据类型和格式组合
     * @param pos 张量位置索引（0=输入, 1=输出）
     * @param inOut 输入输出张量描述数组
     * @param nbInputs 输入数量
     * @param nbOutputs 输出数量
     * @return 如果支持该格式组合返回 true，否则返回 false
     */
    bool supportsFormatCombination(int32_t pos, const nvinfer1::PluginTensorDesc* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override;
    
    /**
     * @brief 配置插件（在构建时调用）
     * @param in 输入动态张量描述数组
     * @param nbInputs 输入数量
     * @param out 输出动态张量描述数组
     * @param nbOutputs 输出数量
     */
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* in, int32_t nbInputs, const nvinfer1::DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept override;
    
    /**
     * @brief 获取工作空间大小（本插件不需要额外工作空间）
     * @param inputs 输入张量描述数组
     * @param nbInputs 输入数量
     * @param outputs 输出张量描述数组
     * @param nbOutputs 输出数量
     * @return 工作空间大小（字节），本插件返回 0
     */
    size_t getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs, int32_t nbInputs, const nvinfer1::PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept override;
    
    /**
     * @brief 执行插件计算（在推理时调用）
     * @param inputDesc 输入张量描述数组
     * @param outputDesc 输出张量描述数组
     * @param inputs 输入数据指针数组
     * @param outputs 输出数据指针数组
     * @param workspace 工作空间指针（本插件未使用）
     * @param stream CUDA 流，用于异步执行
     * @return 0 表示成功，非0表示错误
     */
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc, const nvinfer1::PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;

    // ========== IPluginV2Ext 接口方法 ==========
    
    /**
     * @brief 获取输出数据类型
     * @param index 输出索引（本插件只有一个输出，应为0）
     * @param inputTypes 输入数据类型数组
     * @param nbInputs 输入数量
     * @return 输出数据类型（与输入相同）
     */
    nvinfer1::DataType getOutputDataType(int32_t index, const nvinfer1::DataType* inputTypes, int32_t nbInputs) const noexcept override;

    // ========== IPluginV2 接口方法 ==========
    
    /**
     * @brief 获取插件类型名称
     * @return 插件类型字符串 "MivoloCol2Im"
     */
    const char* getPluginType() const noexcept override;
    
    /**
     * @brief 获取插件版本号
     * @return 版本字符串 "1"
     */
    const char* getPluginVersion() const noexcept override;
    
    /**
     * @brief 获取输出数量
     * @return 输出数量（本插件为1）
     */
    int32_t getNbOutputs() const noexcept override;
    
    /**
     * @brief 初始化插件（在构建时调用）
     * @return 0 表示成功
     */
    int32_t initialize() noexcept override;
    
    /**
     * @brief 终止插件（释放资源）
     */
    void terminate() noexcept override;
    
    /**
     * @brief 获取序列化数据大小
     * @return 序列化所需的字节数
     */
    size_t getSerializationSize() const noexcept override;
    
    /**
     * @brief 序列化插件参数到缓冲区
     * @param buffer 目标缓冲区指针
     */
    void serialize(void* buffer) const noexcept override;
    
    /**
     * @brief 销毁插件实例（释放内存）
     */
    void destroy() noexcept override;
    
    /**
     * @brief 设置插件命名空间
     * @param pluginNamespace 命名空间字符串
     */
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    
    /**
     * @brief 获取插件命名空间
     * @return 命名空间字符串
     */
    const char* getPluginNamespace() const noexcept override;

private:
    std::string mNamespace;              // 插件命名空间
    std::vector<int> mOutputSize;        // 输出图像尺寸 [height, width]
    std::vector<int> mKernelSize;        // 卷积核尺寸 [kernel_h, kernel_w]
    std::vector<int> mDilations;         // 膨胀率 [dilation_h, dilation_w]
    std::vector<int> mPads;              // 填充大小 [pad_h, pad_w]
    std::vector<int> mStrides;           // 步长 [stride_h, stride_w]
};

/**
 * @brief Col2ImPluginCreator - 插件创建器类
 * 
 * 负责从 ONNX 模型或序列化数据创建 Col2ImPlugin 实例。
 * TensorRT 引擎构建器通过此创建器来实例化插件。
 */
class Col2ImPluginCreator : public nvinfer1::IPluginCreator {
public:
    /**
     * @brief 构造函数 - 初始化插件字段集合
     */
    Col2ImPluginCreator();
    
    /**
     * @brief 获取插件名称
     * @return 插件名称字符串 "MivoloCol2Im"
     */
    const char* getPluginName() const noexcept override;
    
    /**
     * @brief 获取插件版本号
     * @return 版本字符串 "1"
     */
    const char* getPluginVersion() const noexcept override;
    
    /**
     * @brief 获取插件字段集合（用于 ONNX 解析）
     * @return 插件字段集合指针
     */
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override;
    
    /**
     * @brief 从字段集合创建插件实例（从 ONNX 模型创建）
     * @param name 插件名称
     * @param fc 插件字段集合，包含插件的配置参数
     * @return 插件实例指针，调用者负责释放
     */
    nvinfer1::IPluginV2* createPlugin(const char* name, const nvinfer1::PluginFieldCollection* fc) noexcept override;
    
    /**
     * @brief 从序列化数据创建插件实例（从引擎文件加载）
     * @param name 插件名称
     * @param serialData 序列化数据指针
     * @param serialLength 序列化数据长度（字节）
     * @return 插件实例指针，调用者负责释放
     */
    nvinfer1::IPluginV2* deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept override;
    
    /**
     * @brief 设置插件命名空间
     * @param pluginNamespace 命名空间字符串
     */
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    
    /**
     * @brief 获取插件命名空间
     * @return 命名空间字符串
     */
    const char* getPluginNamespace() const noexcept override;

private:
    static nvinfer1::PluginFieldCollection mFC;              // 静态字段集合，定义插件参数
    static std::vector<nvinfer1::PluginField> mPluginAttributes;  // 静态属性列表
    std::string mNamespace;                                 // 创建器命名空间
};

} // namespace mivolo

