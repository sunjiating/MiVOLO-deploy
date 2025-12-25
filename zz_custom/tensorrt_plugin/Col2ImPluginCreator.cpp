#include "Col2ImPlugin.h"
#include <vector>
#include <iostream>
#include <cstring>

using namespace nvinfer1;
using namespace mivolo;

// ========== 静态成员初始化 ==========

/**
 * @brief 静态插件字段集合
 * 
 * 用于定义插件从 ONNX 模型解析时需要读取的参数字段。
 */
PluginFieldCollection Col2ImPluginCreator::mFC{};

/**
 * @brief 静态插件属性列表
 * 
 * 存储插件的所有可配置参数定义。
 */
std::vector<PluginField> Col2ImPluginCreator::mPluginAttributes;

// ========== Col2ImPluginCreator 实现 ==========

/**
 * @brief 构造函数 - 初始化插件字段集合
 * 
 * 定义插件从 ONNX 模型解析时需要读取的所有参数字段。
 * 这些字段名称必须与 ONNX 模型中自定义节点的属性名称一致。
 */
Col2ImPluginCreator::Col2ImPluginCreator() {
    // 注册所有插件参数字段
    // 参数说明：
    //   - 第一个参数：字段名称（必须与 ONNX 节点属性名称一致）
    //   - 第二个参数：数据指针（在 createPlugin 时从 ONNX 解析器获取）
    //   - 第三个参数：字段类型（kINT32 表示整数数组）
    //   - 第四个参数：数组长度（1 表示单个值，实际长度在解析时确定）
    mPluginAttributes.emplace_back(PluginField("output_size", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("kernel_size", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("dilations", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("pads", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("strides", nullptr, PluginFieldType::kINT32, 1));

    // 设置字段集合
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

/**
 * @brief 获取插件名称
 * 
 * 返回的字符串必须与 Col2ImPlugin::getPluginType() 返回的字符串一致。
 */
const char* Col2ImPluginCreator::getPluginName() const noexcept { return "MivoloCol2Im"; }

/**
 * @brief 获取插件版本号
 */
const char* Col2ImPluginCreator::getPluginVersion() const noexcept { return "1"; }

/**
 * @brief 获取插件字段集合
 * 
 * 返回插件参数字段定义，供 ONNX 解析器使用。
 */
const PluginFieldCollection* Col2ImPluginCreator::getFieldNames() noexcept { return &mFC; }

/**
 * @brief 从字段集合创建插件实例（从 ONNX 模型创建）
 * 
 * 当 TensorRT 解析包含此插件的 ONNX 模型时，会调用此方法。
 * 从 PluginFieldCollection 中提取参数，创建插件实例。
 * 
 * @param name 插件名称（通常由 TensorRT 传入）
 * @param fc 插件字段集合，包含从 ONNX 节点属性解析出的参数
 * @return 插件实例指针，调用者负责释放
 */
IPluginV2* Col2ImPluginCreator::createPlugin(const char* name, const PluginFieldCollection* fc) noexcept {
    // 初始化参数向量
    std::vector<int> outputSize, kernelSize, dilations, pads, strides;
    const PluginField* fields = fc->fields;

    // 遍历所有字段，提取参数值
    for (int i = 0; i < fc->nbFields; ++i) {
        const char* attrName = fields[i].name;      // 字段名称
        const void* data = fields[i].data;          // 数据指针
        int length = fields[i].length;              // 数组长度
        
        // 检查数据有效性（ONNX 解析器可能提供空数据）
        if (data && length > 0) {
            // 将数据转换为 int 数组
            const int* d = static_cast<const int*>(data);
            std::vector<int> val(d, d + length);

            // 根据字段名称匹配并赋值
            if (!strcmp(attrName, "output_size")) {
                outputSize = val;
            } else if (!strcmp(attrName, "kernel_size")) {
                kernelSize = val;
            } else if (!strcmp(attrName, "dilations")) {
                dilations = val;
            } else if (!strcmp(attrName, "pads")) {
                pads = val;
            } else if (!strcmp(attrName, "strides")) {
                strides = val;
            }
        }
    }

    // 使用提取的参数创建插件实例
    auto* plugin = new Col2ImPlugin(outputSize, kernelSize, dilations, pads, strides);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

/**
 * @brief 从序列化数据创建插件实例（从引擎文件加载）
 * 
 * 当从保存的 TensorRT 引擎文件加载插件时，会调用此方法。
 * 序列化数据由 Col2ImPlugin::serialize() 方法生成。
 * 
 * @param name 插件名称（通常由 TensorRT 传入）
 * @param serialData 序列化数据指针
 * @param serialLength 序列化数据长度（字节）
 * @return 插件实例指针，调用者负责释放
 */
IPluginV2* Col2ImPluginCreator::deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept {
    // 使用反序列化构造函数创建插件实例
    auto* plugin = new Col2ImPlugin(serialData, serialLength);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

/**
 * @brief 设置插件命名空间
 */
void Col2ImPluginCreator::setPluginNamespace(const char* pluginNamespace) noexcept { mNamespace = pluginNamespace; }

/**
 * @brief 获取插件命名空间
 */
const char* Col2ImPluginCreator::getPluginNamespace() const noexcept { return mNamespace.c_str(); }

/**
 * @brief 注册插件创建器
 * 
 * 这个宏将插件创建器注册到 TensorRT 的插件注册表中。
 * TensorRT 在解析 ONNX 模型或加载引擎时，会通过注册表查找对应的插件创建器。
 */
REGISTER_TENSORRT_PLUGIN(Col2ImPluginCreator);

