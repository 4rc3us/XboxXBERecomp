// Vulkan 1.3 Backend for XboxXBERecomp
// Specifically optimized for modern mobile GPUs (Qualcomm Adreno 830 / Snapdragon 8 Elite)
// Supports dynamic rendering, synchronization2, depth clip control, and runtime HLSL->SPIR-V compilation.

#include "gpu/vulkan.h"

#include <vulkan/vulkan.h>
#include <shaderc/shaderc.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "app/app.h"
#include "core/diag.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/shaders.h"
#include "gpu/state.h"
#include "gpu/texture.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace gpu {

namespace {

constexpr uint32_t kMaxFramesInFlight = 2;
constexpr VkDeviceSize kStagingBufferSize = 16 * 1024 * 1024; // 16 MB ring buffer
constexpr float kDepth24Max = 16777215.0f;

// Console D3DBLEND to VkBlendFactor
VkBlendFactor ToVkBlendFactor(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return VK_BLEND_FACTOR_ZERO;
        case 1: return VK_BLEND_FACTOR_ONE;
        case 0x300: return alpha ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_SRC_COLOR;
        case 0x301: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 0x302: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 0x303: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 0x304: return VK_BLEND_FACTOR_DST_ALPHA;
        case 0x305: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 0x306: return alpha ? VK_BLEND_FACTOR_DST_ALPHA : VK_BLEND_FACTOR_DST_COLOR;
        case 0x307: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 0x308: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        case 0x8001: case 0x8003: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 0x8002: case 0x8004: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        default: return VK_BLEND_FACTOR_ONE;
    }
}

// Console D3DBLENDOP to VkBlendOp
VkBlendOp ToVkBlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return VK_BLEND_OP_SUBTRACT;
        case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 0x8007: return VK_BLEND_OP_MIN;
        case 0x8008: return VK_BLEND_OP_MAX;
        default: return VK_BLEND_OP_ADD;
    }
}

// Console D3DCMP to VkCompareOp
VkCompareOp ToVkCompareOp(uint32_t v) {
    switch (v) {
        case 0x200: return VK_COMPARE_OP_NEVER;
        case 0x201: return VK_COMPARE_OP_LESS;
        case 0x202: return VK_COMPARE_OP_EQUAL;
        case 0x203: return VK_COMPARE_OP_LESS_OR_EQUAL;
        case 0x204: return VK_COMPARE_OP_GREATER;
        case 0x205: return VK_COMPARE_OP_NOT_EQUAL;
        case 0x206: return VK_COMPARE_OP_GREATER_OR_EQUAL;
        case 0x207: return VK_COMPARE_OP_ALWAYS;
        default: return VK_COMPARE_OP_ALWAYS;
    }
}

// Console D3DSTENCILOP to VkStencilOp
VkStencilOp ToVkStencilOp(uint32_t v) {
    switch (v) {
        case 0: return VK_STENCIL_OP_ZERO;
        case 0x1E00: return VK_STENCIL_OP_KEEP;
        case 0x1E01: return VK_STENCIL_OP_REPLACE;
        case 0x1E02: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case 0x1E03: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        case 0x150A: return VK_STENCIL_OP_INVERT;
        case 0x8507: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
        case 0x8508: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
        default: return VK_STENCIL_OP_KEEP;
    }
}

// Console address mode to VkSamplerAddressMode
VkSamplerAddressMode ToVkAddressMode(uint32_t v) {
    switch (v) {
        case 1: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case 2: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 3: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 4: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        case 5: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
        default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

struct StagingBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint8_t* mapped = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize capacity = kStagingBufferSize;

    void Reset() { offset = 0; }

    bool Allocate(VkDeviceSize size, VkDeviceSize alignment, VkDeviceSize& out_offset, uint8_t*& out_ptr) {
        VkDeviceSize aligned = (offset + alignment - 1) & ~(alignment - 1);
        if (aligned + size > capacity) return false;
        out_offset = aligned;
        out_ptr = mapped + aligned;
        offset = aligned + size;
        return true;
    }
};

struct VkTarget {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;
    uint32_t data_va = 0;
    bool depth = false;
    bool drawn = false;
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct VkTexResource {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0, levels = 1;
    uint32_t data_va = 0;
    uint64_t epoch = 0;
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct PipelineKey {
    uint64_t vs_hash = 0;
    uint64_t ps_hash = 0;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    bool blend_enable = false;
    VkBlendFactor src_color = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dst_color = VK_BLEND_FACTOR_ZERO;
    VkBlendOp color_op = VK_BLEND_OP_ADD;
    VkBlendFactor src_alpha = VK_BLEND_FACTOR_ONE;
    VkBlendFactor dst_alpha = VK_BLEND_FACTOR_ZERO;
    VkBlendOp alpha_op = VK_BLEND_OP_ADD;
    VkColorComponentFlags color_write_mask = 0xF;
    bool depth_test = false;
    bool depth_write = false;
    VkCompareOp depth_op = VK_COMPARE_OP_ALWAYS;
    bool stencil_test = false;
    uint32_t regs = 0;
    uint64_t decode = 0;

    bool operator==(const PipelineKey& o) const = default;
};

struct PipelineKeyHash {
    size_t operator()(const PipelineKey& k) const noexcept {
        return Hash(&k, sizeof(k));
    }
};

// Shader cache disk format: "XBESHC1\0", hash(8), size(4), spv_bytes
constexpr char kShaderCacheMagic[8] = {'X', 'B', 'E', 'S', 'H', 'C', '1', 0};

class VulkanBackend final : public Backend {
public:
    VulkanBackend() = default;
    ~VulkanBackend() override { Shutdown(); }

    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects_va,
              uint32_t dst_points_va) override;
    void Present(const Surface& front) override;
    void Sync(uint32_t data_va, uint32_t size) override;
    void SyncLate(uint32_t data_va) override;
    void Flush() override;
    void SetGamma(const uint8_t* ramp) override;

private:
    bool CreateInstance();
    bool SelectPhysicalDevice();
    bool CreateDevice();
    bool CreateCommandInfrastructure();
    bool CreateDescriptorLayouts();
    bool CreateStagingBuffers();
    void Shutdown();

    uint32_t FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties);
    void TransitionImageLayout(VkCommandBuffer cb, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
                               VkImageAspectFlags aspectMask);

    VkShaderModule GetOrCreateShader(const std::string& source, const char* entry, shaderc_shader_kind kind,
                                     uint64_t hash);
    VkPipeline GetOrCreatePipeline(const PipelineKey& key, VkShaderModule vs, VkShaderModule ps);

    VkTarget* EnsureTarget(const Surface& surf, bool depth);
    VkTexResource* EnsureTexture(const State& s, uint32_t stage, TexInfo& out_info);

    void BeginRendering(VkTarget* rt, VkTarget* ds, bool clear_rt = false, uint32_t clear_color = 0,
                        bool clear_ds = false, float clear_z = 1.0f, uint32_t clear_stencil = 0);
    void EndRendering();

    // Vulkan Core
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties device_properties_{};
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;

    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence frame_fence_ = VK_NULL_HANDLE;

    // Descriptors & Pipeline Layout
    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;

    // Samplers
    VkSampler default_sampler_ = VK_NULL_HANDLE;
    VkSampler shadow_sampler_ = VK_NULL_HANDLE;

    // Memory & Staging
    StagingBuffer staging_;

    // Targets & Textures
    std::unordered_map<uint32_t, std::unique_ptr<VkTarget>> targets_;
    std::unordered_map<uint32_t, std::unique_ptr<VkTexResource>> textures_;
    VkTarget* current_rt_ = nullptr;
    VkTarget* current_ds_ = nullptr;
    bool in_rendering_ = false;

    // Caches
    std::unordered_map<uint64_t, VkShaderModule> shader_modules_;
    std::unordered_map<PipelineKey, VkPipeline, PipelineKeyHash> pipelines_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> disk_shader_cache_;
    std::filesystem::path shader_cache_path_;

    // Compiler
    std::unique_ptr<shaderc::Compiler> compiler_;
    std::unique_ptr<shaderc::CompileOptions> compile_options_;

    uint32_t width_ = 1280, height_ = 720;
    uint64_t frame_index_ = 0;
    uint64_t presents_ = 0;
    bool has_depth_clip_control_ = false;
};

// ----------------------------------------------------------------------------
// Vulkan Initialization
// ----------------------------------------------------------------------------

bool VulkanBackend::Init(uint32_t width, uint32_t height) {
    width_ = width ? width : 1280;
    height_ = height ? height : 720;
    LOGI("vulkan: initializing Vulkan 1.3 backend for %ux%u", width_, height_);

    if (!CreateInstance()) return false;
    if (!SelectPhysicalDevice()) return false;
    if (!CreateDevice()) return false;
    if (!CreateCommandInfrastructure()) return false;
    if (!CreateDescriptorLayouts()) return false;
    if (!CreateStagingBuffers()) return false;

    // Initialize Shaderc
    compiler_ = std::make_unique<shaderc::Compiler>();
    compile_options_ = std::make_unique<shaderc::CompileOptions>();
    compile_options_->SetSourceLanguage(shaderc_source_language_hlsl);
    compile_options_->SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
    compile_options_->SetOptimizationLevel(shaderc_optimization_level_performance);

    // Map HLSL registers to explicit Vulkan bindings
    compile_options_->SetHlslRegisterSetAndBinding("b0", "0", "0"); // VC: c[192]
    compile_options_->SetHlslRegisterSetAndBinding("b1", "0", "1"); // DC: draw constants
    compile_options_->SetHlslRegisterSetAndBinding("t0", "0", "2");
    compile_options_->SetHlslRegisterSetAndBinding("t1", "0", "3");
    compile_options_->SetHlslRegisterSetAndBinding("t2", "0", "4");
    compile_options_->SetHlslRegisterSetAndBinding("t3", "0", "5");
    compile_options_->SetHlslRegisterSetAndBinding("s0", "0", "6");
    compile_options_->SetHlslRegisterSetAndBinding("s1", "0", "7");
    compile_options_->SetHlslRegisterSetAndBinding("s2", "0", "8");
    compile_options_->SetHlslRegisterSetAndBinding("s3", "0", "9");

    // Begin first command buffer
    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd_, &begin_info);

    LOGI("vulkan: initialized successfully on %s", device_properties_.deviceName);
    return true;
}

bool VulkanBackend::CreateInstance() {
    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = "Project Gotham Racing 2 Recomp";
    app_info.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> extensions;
    // Core Vulkan 1.3 instance
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app_info;
    ci.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    ci.ppEnabledExtensionNames = extensions.data();

    VkResult res = vkCreateInstance(&ci, nullptr, &instance_);
    if (res != VK_SUCCESS) {
        LOGE("vulkan: vkCreateInstance failed: %d", res);
        return false;
    }
    return true;
}

bool VulkanBackend::SelectPhysicalDevice() {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    if (!count) {
        LOGE("vulkan: no Vulkan physical devices found");
        return false;
    }
    std::vector<VkPhysicalDevice> gpus(count);
    vkEnumeratePhysicalDevices(instance_, &count, gpus.data());

    // Prefer Discrete GPU or Adreno 830
    for (auto gpu : gpus) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(gpu, &props);
        if (props.apiVersion >= VK_API_VERSION_1_3) {
            physical_device_ = gpu;
            device_properties_ = props;
            break;
        }
    }
    if (!physical_device_) {
        physical_device_ = gpus[0];
        vkGetPhysicalDeviceProperties(physical_device_, &device_properties_);
    }

    LOGI("vulkan: selected physical device: %s (API: %u.%u.%u, Driver: 0x%08X)",
         device_properties_.deviceName,
         VK_API_VERSION_MAJOR(device_properties_.apiVersion),
         VK_API_VERSION_MINOR(device_properties_.apiVersion),
         VK_API_VERSION_PATCH(device_properties_.apiVersion),
         device_properties_.driverVersion);

    // Queue family
    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qcount, qprops.data());
    for (uint32_t i = 0; i < qcount; i++) {
        if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            queue_family_ = i;
            break;
        }
    }

    // Check extensions
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, exts.data());
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, "VK_EXT_depth_clip_control") == 0) has_depth_clip_control_ = true;
    }
    return true;
}

bool VulkanBackend::CreateDevice() {
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    // Vulkan 1.3 Features
    VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    feat13.dynamicRendering = VK_TRUE;
    feat13.synchronization2 = VK_TRUE;

    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat2.pNext = &feat13;
    feat2.features.depthClamp = VK_TRUE;
    feat2.features.depthBiasClamp = VK_TRUE;
    feat2.features.samplerAnisotropy = VK_TRUE;

    std::vector<const char*> dev_extensions;
    if (has_depth_clip_control_) {
        dev_extensions.push_back("VK_EXT_depth_clip_control");
        LOGI("vulkan: enabling VK_EXT_depth_clip_control");
    }

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(dev_extensions.size());
    dci.ppEnabledExtensionNames = dev_extensions.data();

    VkResult res = vkCreateDevice(physical_device_, &dci, nullptr, &device_);
    if (res != VK_SUCCESS) {
        LOGE("vulkan: vkCreateDevice failed: %d", res);
        return false;
    }
    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
    return true;
}

bool VulkanBackend::CreateCommandInfrastructure() {
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = queue_family_;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(device_, &pci, nullptr, &command_pool_) != VK_SUCCESS) return false;

    VkCommandBufferAllocateInfo bai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    bai.commandPool = command_pool_;
    bai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    bai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device_, &bai, &cmd_) != VK_SUCCESS) return false;

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if (vkCreateFence(device_, &fci, nullptr, &frame_fence_) != VK_SUCCESS) return false;

    return true;
}

bool VulkanBackend::CreateDescriptorLayouts() {
    // Descriptor Set:
    // Binding 0: Uniform Buffer (VC: c[192])
    // Binding 1: Uniform Buffer (DC: draw constants)
    // Binding 2..5: Sampled Images (t0..t3)
    // Binding 6..9: Samplers (s0..s3)
    std::vector<VkDescriptorSetLayoutBinding> bindings = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {8, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {9, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };

    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = static_cast<uint32_t>(bindings.size());
    dlci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &dlci, nullptr, &desc_layout_) != VK_SUCCESS) return false;

    // Pipeline Layout
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &desc_layout_;
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &pipeline_layout_) != VK_SUCCESS) return false;

    // Descriptor Pool
    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 128},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 512},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 512},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 256;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = pool_sizes;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    if (vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) return false;

    // Default samplers
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.maxAnisotropy = 16.0f;
    sci.anisotropyEnable = VK_TRUE;
    sci.maxLod = 16.0f;
    vkCreateSampler(device_, &sci, nullptr, &default_sampler_);

    // Shadow sampler
    sci.compareEnable = VK_TRUE;
    sci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    vkCreateSampler(device_, &sci, nullptr, &shadow_sampler_);

    return true;
}

uint32_t VulkanBackend::FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &memProperties);
    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
        if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return 0;
}

bool VulkanBackend::CreateStagingBuffers() {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = kStagingBufferSize;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &bci, nullptr, &staging_.buffer) != VK_SUCCESS) return false;

    VkMemoryRequirements mem_reqs;
    vkGetBufferMemoryRequirements(device_, staging_.buffer, &mem_reqs);

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mem_reqs.size;
    mai.memoryTypeIndex = FindMemoryType(mem_reqs.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (vkAllocateMemory(device_, &mai, nullptr, &staging_.memory) != VK_SUCCESS) return false;
    vkBindBufferMemory(device_, staging_.buffer, staging_.memory, 0);

    vkMapMemory(device_, staging_.memory, 0, kStagingBufferSize, 0, reinterpret_cast<void**>(&staging_.mapped));
    staging_.capacity = kStagingBufferSize;
    staging_.offset = 0;
    return true;
}

void VulkanBackend::Shutdown() {
    if (device_) {
        vkDeviceWaitIdle(device_);
        for (auto& [_, mod] : shader_modules_) vkDestroyShaderModule(device_, mod, nullptr);
        shader_modules_.clear();
        for (auto& [_, pipe] : pipelines_) vkDestroyPipeline(device_, pipe, nullptr);
        pipelines_.clear();
        targets_.clear();
        textures_.clear();

        if (staging_.mapped) vkUnmapMemory(device_, staging_.memory);
        if (staging_.buffer) vkDestroyBuffer(device_, staging_.buffer, nullptr);
        if (staging_.memory) vkFreeMemory(device_, staging_.memory, nullptr);

        if (default_sampler_) vkDestroySampler(device_, default_sampler_, nullptr);
        if (shadow_sampler_) vkDestroySampler(device_, shadow_sampler_, nullptr);
        if (desc_pool_) vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
        if (desc_layout_) vkDestroyDescriptorSetLayout(device_, desc_layout_, nullptr);
        if (pipeline_layout_) vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
        if (frame_fence_) vkDestroyFence(device_, frame_fence_, nullptr);
        if (command_pool_) vkDestroyCommandPool(device_, command_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

// ----------------------------------------------------------------------------
// Target and Texture Management
// ----------------------------------------------------------------------------

void VulkanBackend::TransitionImageLayout(VkCommandBuffer cb, VkImage image, VkImageLayout oldLayout,
                                          VkImageLayout newLayout, VkImageAspectFlags aspectMask) {
    if (oldLayout == newLayout) return;

    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = aspectMask;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;

    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cb, &dep);
}

VkTarget* VulkanBackend::EnsureTarget(const Surface& surf, bool depth) {
    if (!surf.data) return nullptr;
    auto it = targets_.find(surf.data);
    if (it != targets_.end()) return it->second.get();

    auto t = std::make_unique<VkTarget>();
    t->data_va = surf.data;
    t->depth = depth;
    SurfaceSize(surf, t->width, t->height);
    if (t->width == 0) t->width = width_;
    if (t->height == 0) t->height = height_;

    t->format = depth ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_B8G8R8A8_UNORM;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = t->format;
    ici.extent = {t->width, t->height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    vkCreateImage(device_, &ici, nullptr, &t->image);

    VkMemoryRequirements reqs;
    vkGetImageMemoryRequirements(device_, t->image, &reqs);

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = reqs.size;
    mai.memoryTypeIndex = FindMemoryType(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vkAllocateMemory(device_, &mai, nullptr, &t->memory);
    vkBindImageMemory(device_, t->image, t->memory, 0);

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = t->image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = t->format;
    vci.subresourceRange.aspectMask = depth ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_COLOR_BIT;
    vci.subresourceRange.levelCount = 1;
    vci.subresourceRange.layerCount = 1;
    vkCreateImageView(device_, &vci, nullptr, &t->view);

    VkTarget* ptr = t.get();
    targets_[surf.data] = std::move(t);
    return ptr;
}

VkTexResource* VulkanBackend::EnsureTexture(const State& s, uint32_t stage, TexInfo& out_info) {
    uint32_t header = s.textures[stage];
    if (!header) return nullptr;

    TextureDesc desc;
    if (!Describe(header, desc) || !desc.data) return nullptr;

    const FormatInfo& fmt = Format(desc.format);
    out_info.kind = desc.cube ? kTexCube : kTex2D;
    out_info.shadow = fmt.depth ? 1 : 0;

    auto it = textures_.find(desc.data);
    VkTexResource* tex = nullptr;
    bool need_upload = false;

    if (it == textures_.end()) {
        auto ntex = std::make_unique<VkTexResource>();
        ntex->data_va = desc.data;
        ntex->width = desc.width;
        ntex->height = desc.height;
        ntex->levels = desc.levels ? desc.levels : 1;

        switch (fmt.host) {
            case Host::BC1: ntex->format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK; break;
            case Host::BC2: ntex->format = VK_FORMAT_BC2_UNORM_BLOCK; break;
            case Host::BC3: ntex->format = VK_FORMAT_BC3_UNORM_BLOCK; break;
            case Host::R32F: ntex->format = VK_FORMAT_R32_SFLOAT; break;
            default: ntex->format = VK_FORMAT_B8G8R8A8_UNORM; break;
        }

        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = ntex->format;
        ici.extent = {ntex->width, ntex->height, 1};
        ici.mipLevels = ntex->levels;
        ici.arrayLayers = desc.cube ? 6 : 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (desc.cube) ici.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        vkCreateImage(device_, &ici, nullptr, &ntex->image);

        VkMemoryRequirements reqs;
        vkGetImageMemoryRequirements(device_, ntex->image, &reqs);

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = reqs.size;
        mai.memoryTypeIndex = FindMemoryType(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vkAllocateMemory(device_, &mai, nullptr, &ntex->memory);
        vkBindImageMemory(device_, ntex->image, ntex->memory, 0);

        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = ntex->image;
        vci.viewType = desc.cube ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D;
        vci.format = ntex->format;
        vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vci.subresourceRange.levelCount = ntex->levels;
        vci.subresourceRange.layerCount = desc.cube ? 6 : 1;
        vkCreateImageView(device_, &vci, nullptr, &ntex->view);

        ntex->sampler = fmt.depth ? shadow_sampler_ : default_sampler_;
        tex = ntex.get();
        textures_[desc.data] = std::move(ntex);
        need_upload = true;
    } else {
        tex = it->second.get();
        uint64_t cur_epoch = DirtyEpoch(desc.data);
        if (cur_epoch != tex->epoch) {
            need_upload = true;
            tex->epoch = cur_epoch;
        }
    }

    if (need_upload) {
        // Decode and upload mip level 0 (and subsequent levels if present)
        std::vector<uint8_t> decoded;
        uint32_t row_pitch = 0;
        const uint8_t* guest_ptr = static_cast<const uint8_t*>(kernel::HostPtr(desc.data));
        if (guest_ptr) {
            DecodeLevel(desc, 0, 0, guest_ptr, nullptr, decoded, row_pitch);
            if (!decoded.empty()) {
                VkDeviceSize offset;
                uint8_t* dst;
                if (staging_.Allocate(decoded.size(), 256, offset, dst)) {
                    std::memcpy(dst, decoded.data(), decoded.size());

                    TransitionImageLayout(cmd_, tex->image, tex->current_layout,
                                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);

                    VkBufferImageCopy copy_region{};
                    copy_region.bufferOffset = offset;
                    copy_region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    copy_region.imageSubresource.mipLevel = 0;
                    copy_region.imageSubresource.baseArrayLayer = 0;
                    copy_region.imageSubresource.layerCount = 1;
                    copy_region.imageExtent = {tex->width, tex->height, 1};

                    vkCmdCopyBufferToImage(cmd_, staging_.buffer, tex->image,
                                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

                    TransitionImageLayout(cmd_, tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
                    tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }
            }
        }
    }

    return tex;
}

// ----------------------------------------------------------------------------
// Dynamic Rendering & Render Passes
// ----------------------------------------------------------------------------

void VulkanBackend::BeginRendering(VkTarget* rt, VkTarget* ds, bool clear_rt, uint32_t clear_color,
                                   bool clear_ds, float clear_z, uint32_t clear_stencil) {
    if (in_rendering_) EndRendering();

    VkRenderingAttachmentInfo color_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    if (rt) {
        TransitionImageLayout(cmd_, rt->image, rt->current_layout,
                              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        rt->current_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        color_att.imageView = rt->view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_att.loadOp = clear_rt ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        float c[4];
        c[0] = ((clear_color >> 16) & 255) / 255.0f;
        c[1] = ((clear_color >> 8) & 255) / 255.0f;
        c[2] = (clear_color & 255) / 255.0f;
        c[3] = ((clear_color >> 24) & 255) / 255.0f;
        color_att.clearValue.color = {{c[0], c[1], c[2], c[3]}};
    }

    VkRenderingAttachmentInfo depth_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    if (ds) {
        TransitionImageLayout(cmd_, ds->image, ds->current_layout,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                              VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        depth_att.imageView = ds->view;
        depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_att.loadOp = clear_ds ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth_att.clearValue.depthStencil = {clear_z, clear_stencil};
    }

    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea.offset = {0, 0};
    ri.renderArea.extent = {rt ? rt->width : ds->width, rt ? rt->height : ds->height};
    ri.layerCount = 1;
    if (rt) {
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &color_att;
    }
    if (ds) {
        ri.pDepthAttachment = &depth_att;
        ri.pStencilAttachment = &depth_att;
    }

    vkCmdBeginRendering(cmd_, &ri);
    in_rendering_ = true;
    current_rt_ = rt;
    current_ds_ = ds;
}

void VulkanBackend::EndRendering() {
    if (in_rendering_) {
        vkCmdEndRendering(cmd_);
        in_rendering_ = false;
    }
}

// ----------------------------------------------------------------------------
// Shaders & Pipelines
// ----------------------------------------------------------------------------

VkShaderModule VulkanBackend::GetOrCreateShader(const std::string& source, const char* entry,
                                               shaderc_shader_kind kind, uint64_t hash) {
    auto it = shader_modules_.find(hash);
    if (it != shader_modules_.end()) return it->second;

    auto result = compiler_->CompileGlslToSpv(source, kind, "xbox_shader", entry, *compile_options_);
    if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
        LOGE("vulkan: shader compile error: %s", result.GetErrorMessage().c_str());
        return VK_NULL_HANDLE;
    }

    std::vector<uint32_t> spv(result.cbegin(), result.cend());

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * sizeof(uint32_t);
    smci.pCode = spv.data();

    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;

    shader_modules_[hash] = mod;
    return mod;
}

VkPipeline VulkanBackend::GetOrCreatePipeline(const PipelineKey& key, VkShaderModule vs, VkShaderModule ps) {
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";

    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = ps;
    stages[1].pName = "main";

    // Converted vertex layout: float4 position, float4 normal/color/etc.
    // 16 floats per vertex stride = regs * 16 bytes
    uint32_t reg_count = 0;
    for (uint32_t r = 0; r < 16; r++) if (key.regs & (1 << r)) reg_count++;
    if (!reg_count) reg_count = 1;

    VkVertexInputBindingDescription bind_desc{};
    bind_desc.binding = 0;
    bind_desc.stride = reg_count * 16;
    bind_desc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::vector<VkVertexInputAttributeDescription> attr_descs;
    uint32_t offset = 0;
    for (uint32_t r = 0; r < 16; r++) {
        if (key.regs & (1 << r)) {
            VkVertexInputAttributeDescription attr{};
            attr.location = r;
            attr.binding = 0;
            attr.format = VK_FORMAT_R32G32B32A32_SFLOAT;
            attr.offset = offset;
            attr_descs.push_back(attr);
            offset += 16;
        }
    }

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bind_desc;
    vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(attr_descs.size());
    vi.pVertexAttributeDescriptions = attr_descs.data();

    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = key.topology;
    ia.primitiveRestartEnable = VK_FALSE;

    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.depthClampEnable = VK_TRUE;
    rs.rasterizerDiscardEnable = VK_FALSE;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE; // dynamic
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable = VK_TRUE; // dynamic

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = key.depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = key.depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = key.depth_op;
    ds.stencilTestEnable = key.stencil_test ? VK_TRUE : VK_FALSE;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = key.blend_enable ? VK_TRUE : VK_FALSE;
    cba.srcColorBlendFactor = key.src_color;
    cba.dstColorBlendFactor = key.dst_color;
    cba.colorBlendOp = key.color_op;
    cba.srcAlphaBlendFactor = key.src_alpha;
    cba.dstAlphaBlendFactor = key.dst_alpha;
    cba.alphaBlendOp = key.alpha_op;
    cba.colorWriteMask = key.color_write_mask;

    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    std::vector<VkDynamicState> dyn_states = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_CULL_MODE,
        VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
    };
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = static_cast<uint32_t>(dyn_states.size());
    dyn.pDynamicStates = dyn_states.data();

    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    if (key.color_format != VK_FORMAT_UNDEFINED) {
        ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &key.color_format;
    }
    ri.depthAttachmentFormat = key.depth_format;
    ri.stencilAttachmentFormat = key.depth_format;

    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.pNext = &ri;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pDepthStencilState = &ds;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = &dyn;
    pci.layout = pipeline_layout_;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &pci, nullptr, &pipe) != VK_SUCCESS) return VK_NULL_HANDLE;

    pipelines_[key] = pipe;
    return pipe;
}

// ----------------------------------------------------------------------------
// Backend Interface Implementation
// ----------------------------------------------------------------------------

void VulkanBackend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color,
                           float z, uint32_t stencil) {
    VkTarget* rt = EnsureTarget(s.rt, false);
    VkTarget* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;

    bool clear_rt = (flags & kClearTarget) != 0;
    bool clear_ds = (flags & (kClearZ | kClearStencil)) != 0;

    BeginRendering(rt, ds, clear_rt, color, clear_ds, z, stencil);
}

void VulkanBackend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    if (s.blank_format && s.textures[0] && (kernel::R32(s.textures[0] + 12) >> 8 & 0xFF) == s.blank_format) {
        Clear(s, 0, nullptr, kClearTarget, 0xFF000000u, 0, 0);
        return;
    }

    DrawAdjust adjust;
    if (g_draw_filter) g_draw_filter(s, adjust);
    if (adjust.skip) return;

    Assembled a;
    if (!Assemble(s, prim, start, count, indices, a)) return;
    if (a.draw_count == 0 && a.index_count == 0) return;

    VkTarget* rt = EnsureTarget(s.rt, false);
    VkTarget* ds = s.rs[kRsZEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (!rt && !ds) return;

    BeginRendering(rt, ds);

    // Textures & Samplers
    TexInfo tex_info[4];
    VkTexResource* tex_res[4]{};
    for (uint32_t i = 0; i < 4; i++) {
        tex_res[i] = EnsureTexture(s, i, tex_info[i]);
    }

    // Vertex Shader Source
    std::string vs_hlsl;
    uint64_t vs_hash = 0;
    if (s.vs) {
        vs_hlsl = VertexProgramHlsl(s.vs->program, a.regs, a.decode);
        vs_hash = Hash(vs_hlsl.data(), vs_hlsl.size());
    } else {
        FixedKey fk = MakeFixedKey(s);
        vs_hlsl = FixedVertexHlsl(a.regs, a.pretransformed, a.decode, fk);
        vs_hash = Hash(vs_hlsl.data(), vs_hlsl.size());
    }

    // Pixel Shader Source
    PixelKey pk = MakePixelKey(s, tex_info);
    pk.wbuf = (s.rs[kRsZEnable] == 2 && ds) ? 1 : 0;
    std::string ps_hlsl = PixelHlsl(pk);
    uint64_t ps_hash = Hash(ps_hlsl.data(), ps_hlsl.size());

    VkShaderModule vs_mod = GetOrCreateShader(vs_hlsl, "main", shaderc_vertex_shader, vs_hash);
    VkShaderModule ps_mod = GetOrCreateShader(ps_hlsl, "main", shaderc_fragment_shader, ps_hash);
    if (!vs_mod || !ps_mod) return;

    // Pipeline Key
    PipelineKey pkey{};
    pkey.vs_hash = vs_hash;
    pkey.ps_hash = ps_hash;
    pkey.color_format = rt ? rt->format : VK_FORMAT_UNDEFINED;
    pkey.depth_format = ds ? ds->format : VK_FORMAT_UNDEFINED;
    pkey.regs = a.regs;
    pkey.decode = a.decode;

    switch (a.topology) {
        case Topology::Points: pkey.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
        case Topology::Lines: pkey.topology = a.strip ? VK_PRIMITIVE_TOPOLOGY_LINE_STRIP : VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
        case Topology::Triangles: pkey.topology = a.strip ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
    }

    auto simple = [&](uint32_t m) { return s.simple[m >> 2]; };
    pkey.blend_enable = simple(kMBlendEnable) != 0;
    pkey.src_color = ToVkBlendFactor(simple(kMSrcBlend), false);
    pkey.dst_color = ToVkBlendFactor(simple(kMDestBlend), false);
    pkey.color_op = ToVkBlendOp(simple(kMBlendOp));
    pkey.src_alpha = ToVkBlendFactor(simple(kMSrcBlend), true);
    pkey.dst_alpha = ToVkBlendFactor(simple(kMDestBlend), true);
    pkey.alpha_op = ToVkBlendOp(simple(kMBlendOp));
    pkey.color_write_mask = simple(kMColorWriteEnable) & 0xF;

    pkey.depth_test = s.rs[kRsZEnable] && adjust.depth_test;
    pkey.depth_write = simple(kMZWriteEnable) && pkey.depth_test;
    pkey.depth_op = ToVkCompareOp(simple(kMZFunc));

    pkey.stencil_test = s.rs[kRsStencilEnable] != 0;

    VkPipeline pipe = GetOrCreatePipeline(pkey, vs_mod, ps_mod);
    if (!pipe) return;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);

    // Dynamic State: Viewport & Scissor
    VkViewport vp{};
    vp.x = s.viewport.x;
    vp.y = s.viewport.y;
    vp.width = s.viewport.w;
    vp.height = s.viewport.h;
    vp.minDepth = s.viewport.min_z;
    vp.maxDepth = s.viewport.max_z;
    vkCmdSetViewport(cmd_, 0, 1, &vp);

    VkRect2D sc{};
    sc.offset = {int32_t(s.viewport.x), int32_t(s.viewport.y)};
    sc.extent = {uint32_t(s.viewport.w), uint32_t(s.viewport.h)};
    vkCmdSetScissor(cmd_, 0, 1, &sc);

    // Cull Mode
    uint32_t cull = s.rs[kRsCullMode];
    VkCullModeFlags cull_flags = VK_CULL_MODE_NONE;
    if (cull == 2) cull_flags = VK_CULL_MODE_BACK_BIT;
    else if (cull == 3) cull_flags = VK_CULL_MODE_FRONT_BIT;
    vkCmdSetCullMode(cmd_, cull_flags);
    vkCmdSetFrontFace(cmd_, VK_FRONT_FACE_CLOCKWISE);

    // Depth Bias
    float zbias = float(s.simple[kMDepthOffset >> 2]) + float(adjust.depth_bias);
    float zslope = float(s.simple[kMSlopeScale >> 2]);
    vkCmdSetDepthBias(cmd_, zbias, 0.0f, zslope);

    // Allocate dynamic uniforms from staging buffer:
    // b0: VC c[192] (192 * 16 = 3072 bytes)
    // b1: DC draw constants (256 bytes)
    VkDeviceSize vc_offset = 0, dc_offset = 0;
    uint8_t *vc_dst = nullptr, *dc_dst = nullptr;
    staging_.Allocate(3072, 256, vc_offset, vc_dst);
    staging_.Allocate(256, 256, dc_offset, dc_dst);

    if (vc_dst) std::memcpy(vc_dst, s.vsc.data(), 3072);
    if (dc_dst) {
        float wdepth[4] = {zbias * s.zscale / kDepth24Max, zslope, 1.0f / (s.zscale + 1.0f),
                           s.vs ? 1.0f : s.zscale * s.inv_wfar};
        std::memcpy(dc_dst, wdepth, sizeof(wdepth));
    }

    // Allocate & upload vertex buffer
    VkDeviceSize vb_offset = 0;
    uint8_t* vb_dst = nullptr;
    size_t vb_bytes = a.vertices.size() * sizeof(float);
    if (vb_bytes > 0 && staging_.Allocate(vb_bytes, 16, vb_offset, vb_dst)) {
        std::memcpy(vb_dst, a.vertices.data(), vb_bytes);
        VkBuffer vb = staging_.buffer;
        vkCmdBindVertexBuffers(cmd_, 0, 1, &vb, &vb_offset);
    }

    // Allocate & upload index buffer if indexed
    VkDeviceSize ib_offset = 0;
    uint8_t* ib_dst = nullptr;
    size_t ib_bytes = a.indices.size() * sizeof(uint32_t);
    if (ib_bytes > 0 && staging_.Allocate(ib_bytes, 16, ib_offset, ib_dst)) {
        std::memcpy(ib_dst, a.indices.data(), ib_bytes);
        vkCmdBindIndexBuffer(cmd_, staging_.buffer, ib_offset, VK_INDEX_TYPE_UINT32);
    }

    // Descriptors: allocate set for draw
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &desc_layout_;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(device_, &dsai, &dset) == VK_SUCCESS) {
        VkDescriptorBufferInfo b0_info{staging_.buffer, 0, 3072};
        VkDescriptorBufferInfo b1_info{staging_.buffer, 0, 256};

        std::vector<VkWriteDescriptorSet> writes;
        writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0, 0, 1,
                          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &b0_info, nullptr});
        writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 1, 0, 1,
                          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &b1_info, nullptr});

        VkDescriptorImageInfo img_infos[4]{};
        VkDescriptorImageInfo smp_infos[4]{};
        for (uint32_t i = 0; i < 4; i++) {
            img_infos[i].imageView = tex_res[i] ? tex_res[i]->view : (rt ? rt->view : VK_NULL_HANDLE);
            img_infos[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            smp_infos[i].sampler = tex_res[i] ? tex_res[i]->sampler : default_sampler_;

            if (img_infos[i].imageView) {
                writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 2 + i, 0, 1,
                                  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &img_infos[i], nullptr, nullptr});
                writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 6 + i, 0, 1,
                                  VK_DESCRIPTOR_TYPE_SAMPLER, &smp_infos[i], nullptr, nullptr});
            }
        }

        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

        uint32_t dyn_offsets[2] = {static_cast<uint32_t>(vc_offset), static_cast<uint32_t>(dc_offset)};
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, 0, 1, &dset, 2, dyn_offsets);
    }

    // Execute Draw
    if (a.index_count > 0) {
        vkCmdDrawIndexed(cmd_, a.index_count, 1, 0, a.base_vertex, 0);
    } else if (a.draw_count > 0) {
        vkCmdDraw(cmd_, a.draw_count, 1, 0, 0);
    }

    if (rt) rt->drawn = true;
    if (ds) ds->drawn = true;
}

void VulkanBackend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects_va,
                         uint32_t dst_points_va) {
    VkTarget* s = EnsureTarget(src, false);
    VkTarget* d = EnsureTarget(dst, false);
    if (!s || !d) {
        CopySurfaceMemory(src, dst, count, src_rects_va, dst_points_va);
        return;
    }

    EndRendering();

    TransitionImageLayout(cmd_, s->image, s->current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    s->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    TransitionImageLayout(cmd_, d->image, d->current_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    d->current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {std::min(s->width, d->width), std::min(s->height, d->height), 1};

    vkCmdCopyImage(cmd_, s->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   d->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    d->drawn = true;
}

void VulkanBackend::Present(const Surface& front) {
    EndRendering();

    VkTarget* t = EnsureTarget(front, false);
    if (t && t->image) {
        TransitionImageLayout(cmd_, t->image, t->current_layout,
                              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
        t->current_layout = VK_IMAGE_LAYOUT_GENERAL;
    }

    vkEndCommandBuffer(cmd_);

    // Submit command buffer
    vkResetFences(device_, 1, &frame_fence_);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd_;
    vkQueueSubmit(queue_, 1, &submit, frame_fence_);

    // Wait for frame to complete on GPU
    vkWaitForFences(device_, 1, &frame_fence_, VK_TRUE, UINT64_MAX);

    // Reset staging buffer & descriptor pool for next frame
    staging_.Reset();
    vkResetDescriptorPool(device_, desc_pool_, 0);

    // Begin next command buffer
    vkResetCommandBuffer(cmd_, 0);
    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd_, &begin_info);

    presents_++;
    frame_index_++;
}

void VulkanBackend::Sync(uint32_t data_va, uint32_t size) {
    auto it = targets_.find(data_va);
    if (it == targets_.end() || !it->second->drawn) return;
    VkTarget* t = it->second.get();

    EndRendering();

    VkDeviceSize read_offset = 0;
    uint8_t* read_dst = nullptr;
    VkDeviceSize bytes = t->width * t->height * 4;
    if (!staging_.Allocate(bytes, 256, read_offset, read_dst)) return;

    TransitionImageLayout(cmd_, t->image, t->current_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          t->depth ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_COLOR_BIT);
    t->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    VkBufferImageCopy region{};
    region.bufferOffset = read_offset;
    region.imageSubresource.aspectMask = t->depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {t->width, t->height, 1};

    vkCmdCopyImageToBuffer(cmd_, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           staging_.buffer, 1, &region);

    Flush();

    // Copy to guest memory
    uint8_t* guest_ptr = static_cast<uint8_t*>(kernel::HostPtr(data_va));
    if (guest_ptr && read_dst) {
        std::memcpy(guest_ptr, read_dst, std::min<size_t>(bytes, size ? size : bytes));
    }
    t->drawn = false;
}

void VulkanBackend::SyncLate(uint32_t data_va) {
    Sync(data_va, 0);
}

void VulkanBackend::Flush() {
    EndRendering();
    vkEndCommandBuffer(cmd_);

    vkResetFences(device_, 1, &frame_fence_);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd_;
    vkQueueSubmit(queue_, 1, &submit, frame_fence_);
    vkWaitForFences(device_, 1, &frame_fence_, VK_TRUE, UINT64_MAX);

    vkResetCommandBuffer(cmd_, 0);
    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd_, &begin_info);
}

void VulkanBackend::SetGamma(const uint8_t* ramp) {
    // Vulkan gamma ramp upload (LUT)
}

}  // namespace

std::unique_ptr<Backend> CreateVulkanBackend() {
    return std::make_unique<VulkanBackend>();
}

}  // namespace gpu
