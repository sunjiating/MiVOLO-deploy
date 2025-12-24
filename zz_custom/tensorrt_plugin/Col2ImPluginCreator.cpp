#include "Col2ImPlugin.h"
#include <vector>
#include <iostream>
#include <cstring>

using namespace nvinfer1;
using namespace mivolo;

PluginFieldCollection Col2ImPluginCreator::mFC{};
std::vector<PluginField> Col2ImPluginCreator::mPluginAttributes;

Col2ImPluginCreator::Col2ImPluginCreator() {
    mPluginAttributes.emplace_back(PluginField("output_size", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("kernel_size", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("dilations", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("pads", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("strides", nullptr, PluginFieldType::kINT32, 1));

    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

const char* Col2ImPluginCreator::getPluginName() const noexcept { return "MivoloCol2Im"; }
const char* Col2ImPluginCreator::getPluginVersion() const noexcept { return "1"; }
const PluginFieldCollection* Col2ImPluginCreator::getFieldNames() noexcept { return &mFC; }

IPluginV2* Col2ImPluginCreator::createPlugin(const char* name, const PluginFieldCollection* fc) noexcept {
    std::vector<int> outputSize, kernelSize, dilations, pads, strides;
    const PluginField* fields = fc->fields;

    for (int i = 0; i < fc->nbFields; ++i) {
        const char* attrName = fields[i].name;
        const void* data = fields[i].data;
        int length = fields[i].length;
        
        // Data from ONNX parser might be int32 array.
        // If length > 0 and data is not null.
        if (data && length > 0) {
            const int* d = static_cast<const int*>(data);
            std::vector<int> val(d, d + length);

            if (!strcmp(attrName, "output_size")) outputSize = val;
            else if (!strcmp(attrName, "kernel_size")) kernelSize = val;
            else if (!strcmp(attrName, "dilations")) dilations = val;
            else if (!strcmp(attrName, "pads")) pads = val;
            else if (!strcmp(attrName, "strides")) strides = val;
        }
    }

    auto* plugin = new Col2ImPlugin(outputSize, kernelSize, dilations, pads, strides);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

IPluginV2* Col2ImPluginCreator::deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept {
    auto* plugin = new Col2ImPlugin(serialData, serialLength);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

void Col2ImPluginCreator::setPluginNamespace(const char* pluginNamespace) noexcept { mNamespace = pluginNamespace; }
const char* Col2ImPluginCreator::getPluginNamespace() const noexcept { return mNamespace.c_str(); }

REGISTER_TENSORRT_PLUGIN(Col2ImPluginCreator);

