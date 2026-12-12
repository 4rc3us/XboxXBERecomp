// Vulkan 1.3 Backend for XboxXBERecomp
// Optimized for modern mobile GPUs (Qualcomm Adreno 830 / Snapdragon 8 Elite)
// Supports dynamic rendering, synchronization2, full render-target sampling, cubemap targets,
// BC1-BC3 hardware compression (with CPU fallback), W-buffering, stencil, point sprites,
// and persistent on-disk SPIR-V + VkPipelineCache.

#include "gpu/vulkan.h"

#include <vulkan/vulkan.h>
#include <shaderc/shaderc.hpp>
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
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

SDL_Window* g_vulkan_window = nullptr;

constexpr uint32_t kFramesInFlight = 2;
constexpr VkDeviceSize kStagingBufferSize = 32 * 1024 * 1024;  // 32 MB staging buffer per in-flight frame
constexpr uint32_t kMaxDescSets = 16384;                       // up to 16k draws per flush
constexpr uint32_t kMaxOcclusionQueries = 2048;                // visibility tests per in-flight submission
constexpr float kDepth24Max = 16777215.0f;
constexpr uint32_t kFillWireframe = 0x1B01;
constexpr uint32_t kCullCw = 0x900;
constexpr uint32_t kQuadVertices = 6;
constexpr uint32_t kFmtP8 = 0x0B;
constexpr uint32_t kFmtD16 = 0x2C;
constexpr uint32_t kFmtLinD16 = 0x30;
constexpr uint32_t kSigWholeMax = 65536;
constexpr uint32_t kSigSamples = 64;
constexpr uint32_t kSigSampleBytes = 64;
constexpr uint32_t kFogTableNone = 0;
constexpr float kFogTableLinear = 3.0f;
constexpr float kAlphaTestAlways = 7.0f;
constexpr uint64_t kDeclarationSalt = 0x10000;
constexpr uint64_t kPretransformedSalt = 0x5A5A;
constexpr uint64_t kQuadSalt = 0xC3C30000;
constexpr uint64_t kPixelKeySalt = 0x9E3779B97F4A7C15ull;

// Shader cache disk format: "XBEVKC1\0", repeated (hash:8, bytes:4, spv_bytes)
constexpr char kShaderCacheMagic[8] = {'X', 'B', 'E', 'V', 'K', 'C', '1', 0};
constexpr uint32_t kShaderCacheMaxBlob = 1u << 22;

// ----------------------------------------------------------------------------
// Console State Conversion Helpers
// ----------------------------------------------------------------------------

inline uint32_t SimpleState(const State& s, uint32_t method) { return s.simple[method >> 2]; }

inline float Bits(uint32_t v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

inline void Color(uint32_t argb, float* o) {
    o[0] = ((argb >> 16) & 255) / 255.0f;
    o[1] = ((argb >> 8) & 255) / 255.0f;
    o[2] = (argb & 255) / 255.0f;
    o[3] = ((argb >> 24) & 255) / 255.0f;
}

inline void BlendFactorColor(const State& s, float* o) {
    Color(SimpleState(s, kMBlendColor), o);
    uint32_t src = SimpleState(s, kMSrcBlend), dst = SimpleState(s, kMDestBlend);
    auto constant_alpha = [](uint32_t v) { return v == 0x8003 || v == 0x8004; };
    auto constant_colour = [](uint32_t v) { return v == 0x8001 || v == 0x8002; };
    if ((constant_alpha(src) || constant_alpha(dst)) && !constant_colour(src) && !constant_colour(dst))
        o[0] = o[1] = o[2] = o[3];
}

// D3DCMP_NEVER 0x200 .. D3DCMP_ALWAYS 0x207 -> 1..8
inline uint32_t Cmp(uint32_t v) {
    uint32_t n = (v >= 0x200 && v <= 0x207) ? v - 0x200 : 7;
    return n + 1;
}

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

VkBlendOp ToVkBlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return VK_BLEND_OP_SUBTRACT;
        case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 0x8007: return VK_BLEND_OP_MIN;
        case 0x8008: return VK_BLEND_OP_MAX;
        default: return VK_BLEND_OP_ADD;
    }
}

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

VkCompareOp ToVkShadowCompareOp(uint32_t shadow_func) {
    // Console compares (texel OP r), Vulkan/D3D12 compares (r OP texel)
    static const VkCompareOp kSwap[8] = {
        VK_COMPARE_OP_NEVER,            // NEVER
        VK_COMPARE_OP_GREATER,          // LESS -> GREATER
        VK_COMPARE_OP_EQUAL,            // EQUAL
        VK_COMPARE_OP_GREATER_OR_EQUAL, // LESS_EQUAL -> GREATER_EQUAL
        VK_COMPARE_OP_LESS,             // GREATER -> LESS
        VK_COMPARE_OP_NOT_EQUAL,        // NOT_EQUAL
        VK_COMPARE_OP_LESS_OR_EQUAL,    // GREATER_EQUAL -> LESS_EQUAL
        VK_COMPARE_OP_ALWAYS,           // ALWAYS
    };
    uint32_t idx = (Cmp(shadow_func) - 1) & 7;
    return kSwap[idx];
}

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

VkSamplerAddressMode ToVkAddressMode(uint32_t v) {
    switch (v) {
        case 2: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 3: case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 4: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        case 1:
        default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

inline uint8_t ShadowDepthKind(uint32_t format) {
    return (format == kFmtD16 || format == kFmtLinD16) ? 2 : 1;
}

inline TexKind TextureKind(const TextureDesc& d) {
    if (d.cube) return kTexCube;
    if (d.depth > 1) return kTex3D;
    return kTex2D;
}

inline uint32_t GuestPitch(uint32_t width) { return (width * 4 + 63) & ~63u; }

inline bool DepthTested(const State& s) {
    return s.rs[kRsZEnable] && SimpleState(s, kMZFunc) != 0x207;
}

bool DepthOnlySampled(const State& s) {
    if (!s.zs.header || DepthTested(s) || SimpleState(s, kMZWriteEnable) || s.rs[kRsStencilEnable]) return false;
    uint32_t zs_phys = s.zs.data & 0x0FFFFFFF;
    for (uint32_t t : s.textures) {
        if (t && (kernel::R32(t + 4) & 0x0FFFFFFF) == zs_phys) return true;
    }
    return false;
}

void DepthReadInfo(uint32_t format, TexInfo& info) {
    if (!Format(format).depth && DepthBytesOrder(format)) {
        int order = DepthBytesOrder(format);
        info.flags |= kTexDepthBytes | (order == 2 ? kTexDepthAbgr : 0) | (order == 3 ? kTexDepthBgra : 0);
        return;
    }
    info.shadow = ShadowDepthKind(format);
}

// 1: L8 (B,B,B,1), 2: AL8 (B,B,B,B), 3: A8 (1,1,1,B), 0: identity
int OneByteSwizzleKind(uint32_t format) {
    switch (format) {
        case 0x00: case 0x13: return 1;  // L8, LIN_L8
        case 0x01: case 0x1B: return 2;  // AL8, LIN_AL8
        case 0x19: case 0x1F: return 3;  // A8, LIN_A8
        default: return 0;
    }
}

uint64_t SurfaceSig(uint32_t data, uint32_t total) {
    if (!data || !total) return 0;
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(data));
    if (!p) return 0;
    uint64_t sig = Hash(&total, sizeof(total));
    if (total <= kSigWholeMax) return Hash(p, total, sig);
    for (uint32_t i = 0; i < kSigSamples; i++) {
        const uint8_t* sample = p + uint64_t(total - kSigSampleBytes) * i / (kSigSamples - 1);
        sig = Hash(sample, kSigSampleBytes, sig);
    }
    return sig;
}

// CPU fallback BC1/BC2/BC3 decoder -> B8G8R8A8
void Unpack565(uint16_t c, uint8_t* o) {
    o[0] = uint8_t((c & 31) * 255 / 31);
    o[1] = uint8_t(((c >> 5) & 63) * 255 / 63);
    o[2] = uint8_t((c >> 11) * 255 / 31);
}

void DecodeBcBlocksToBgra(Host host, uint32_t w, uint32_t h, const std::vector<uint8_t>& in, uint32_t pitch,
                          std::vector<uint8_t>& out) {
    out.assign(size_t(w) * h * 4, 0);
    const uint32_t block = (host == Host::BC1) ? 8 : 16;
    for (uint32_t by = 0; by < (h + 3) / 4; by++) {
        for (uint32_t bx = 0; bx < (w + 3) / 4; bx++) {
            size_t at = size_t(by) * pitch + size_t(bx) * block;
            if (at + block > in.size()) continue;
            const uint8_t* b = &in[at];
            const uint8_t* c = b + (block - 8);
            uint16_t c0 = uint16_t(c[0] | (c[1] << 8));
            uint16_t c1 = uint16_t(c[2] | (c[3] << 8));
            uint8_t pal[4][4] = {};
            Unpack565(c0, pal[0]);
            Unpack565(c1, pal[1]);
            bool four = (host != Host::BC1) || (c0 > c1);
            for (int i = 0; i < 3; i++) {
                pal[2][i] = uint8_t(four ? (2 * pal[0][i] + pal[1][i]) / 3 : (pal[0][i] + pal[1][i]) / 2);
                pal[3][i] = uint8_t(four ? (pal[0][i] + 2 * pal[1][i]) / 3 : 0);
            }
            pal[0][3] = pal[1][3] = pal[2][3] = 255;
            pal[3][3] = four ? 255 : 0;
            uint32_t idx = uint32_t(c[4]) | (uint32_t(c[5]) << 8) | (uint32_t(c[6]) << 16) | (uint32_t(c[7]) << 24);
            uint8_t alpha[16];
            std::memset(alpha, 255, sizeof(alpha));
            if (host == Host::BC2) {
                for (int k = 0; k < 16; k++) alpha[k] = uint8_t(((b[k / 2] >> ((k % 2) * 4)) & 15) * 17);
            } else if (host == Host::BC3) {
                uint8_t a[8] = {b[0], b[1]};
                for (int i = 2; i < 8; i++) {
                    a[i] = uint8_t(b[0] > b[1] ? ((8 - i) * b[0] + (i - 1) * b[1]) / 7
                                   : i < 6     ? ((6 - i) * b[0] + (i - 1) * b[1]) / 5
                                   : i == 6    ? 0
                                               : 255);
                }
                uint64_t bits = 0;
                for (int i = 0; i < 6; i++) bits |= uint64_t(b[2 + i]) << (8 * i);
                for (int k = 0; k < 16; k++) alpha[k] = a[(bits >> (3 * k)) & 7];
            }
            for (int k = 0; k < 16; k++) {
                uint32_t x = bx * 4 + uint32_t(k % 4);
                uint32_t y = by * 4 + uint32_t(k / 4);
                if (x >= w || y >= h) continue;
                const uint8_t* p = pal[(idx >> (2 * k)) & 3];
                uint8_t a = (host == Host::BC1) ? p[3] : alpha[k];
                uint8_t* dst = &out[(size_t(y) * w + x) * 4];
                dst[0] = p[0];
                dst[1] = p[1];
                dst[2] = p[2];
                dst[3] = a;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Fixed-Function Math & Constant Helpers
// ----------------------------------------------------------------------------

void MatMul(const float* x, const float* y, float* o) {
    for (int r = 0; r < 4; r++) {
        for (int col = 0; col < 4; col++) {
            o[r * 4 + col] = x[r * 4] * y[col] + x[r * 4 + 1] * y[4 + col] + x[r * 4 + 2] * y[8 + col] +
                             x[r * 4 + 3] * y[12 + col];
        }
    }
}

void Transpose(const float* m, float* o) {
    for (int r = 0; r < 4; r++) {
        for (int col = 0; col < 4; col++) o[col * 4 + r] = m[r * 4 + col];
    }
}

void InverseTranspose3x3(const float* wv, float* n) {
    float det = wv[0] * (wv[5] * wv[10] - wv[6] * wv[9]) - wv[1] * (wv[4] * wv[10] - wv[6] * wv[8]) +
                wv[2] * (wv[4] * wv[9] - wv[5] * wv[8]);
    float id = det != 0 ? 1.0f / det : 0.0f;
    for (int r = 0; r < 3; r++) {
        for (int col = 0; col < 3; col++) {
            int r1 = (r + 1) % 3;
            int r2 = (r + 2) % 3;
            int c1 = (col + 1) % 3;
            int c2 = (col + 2) % 3;
            n[r * 4 + col] = (wv[r1 * 4 + c1] * wv[r2 * 4 + c2] - wv[r1 * 4 + c2] * wv[r2 * 4 + c1]) * id;
        }
    }
}

constexpr size_t kTsView = 2;
constexpr size_t kTsProjection = 3;
constexpr size_t kTsTexture0 = 16;
constexpr size_t kTsWorld = 256;

void FillTransformConstants(const State& s, uint32_t gw, uint32_t gh, DrawConstants& c) {
    float wv[16];
    float wvp[16];
    MatMul(s.transforms[kTsWorld].data(), s.transforms[kTsView].data(), wv);
    MatMul(wv, s.transforms[kTsProjection].data(), wvp);
    const auto& v = s.viewport;
    float sx = float(v.w) / gw;
    float sy = float(v.h) / gh;
    float ox = (2.0f * v.x + v.w) / gw - 1.0f;
    float oy = 1.0f - (2.0f * v.y + v.h) / gh;
    float vpm[16] = {sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, v.max_z - v.min_z, 0, ox, oy, v.min_z, 1};
    float full[16];
    MatMul(wvp, vpm, full);
    Transpose(full, c.wvp);
    Transpose(wv, c.wv);
    float n[16] = {};
    InverseTranspose3x3(wv, n);
    Transpose(n, c.wvn);
    for (int t = 0; t < 4; t++) Transpose(s.transforms[kTsTexture0 + size_t(t)].data(), c.tm[t]);
}

constexpr int kLightFloats = 26;
constexpr int kLightDiffuse = 1;
constexpr int kLightSpecular = 5;
constexpr int kLightAmbient = 9;
constexpr int kLightPosition = 13;
constexpr int kLightDirection = 16;
constexpr int kLightRange = 19;
constexpr int kLightFalloff = 20;
constexpr int kLightAttenuation0 = 21;
constexpr int kLightAttenuation1 = 22;
constexpr int kLightAttenuation2 = 23;
constexpr int kLightTheta = 24;
constexpr int kLightPhi = 25;

void LightToView(const std::array<uint32_t, kLightFloats>& l, const float* vm, float (&o)[7][4]) {
    float f[kLightFloats];
    std::memcpy(f, l.data(), sizeof(f));
    for (int j = 0; j < 4; j++) {
        o[0][j] = f[kLightDiffuse + j];
        o[1][j] = f[kLightSpecular + j];
        o[2][j] = f[kLightAmbient + j];
    }
    const float* pos = f + kLightPosition;
    const float* dir = f + kLightDirection;
    for (int j = 0; j < 3; j++) {
        o[3][j] = pos[0] * vm[j] + pos[1] * vm[4 + j] + pos[2] * vm[8 + j] + vm[12 + j];
        o[4][j] = dir[0] * vm[j] + dir[1] * vm[4 + j] + dir[2] * vm[8 + j];
    }
    o[3][3] = f[kLightRange];
    o[4][3] = f[kLightFalloff];
    o[5][0] = f[kLightAttenuation0];
    o[5][1] = f[kLightAttenuation1];
    o[5][2] = f[kLightAttenuation2];
    o[6][0] = std::cos(f[kLightTheta] * 0.5f);
    o[6][1] = std::cos(f[kLightPhi] * 0.5f);
}

void FillLightConstants(const State& s, const FixedKey& fk, DrawConstants& c) {
    std::memcpy(c.mat, s.material.data(), sizeof(float) * 16);
    c.mat[4][0] = s.material[16];
    Color(s.rs[kRsAmbient], c.amb);
    const float* vm = s.transforms[kTsView].data();
    for (int i = 0; i < 8; i++) {
        if (!((fk.types >> (i * 2)) & 3)) continue;
        LightToView(s.lights[size_t(i)], vm, c.lt[i]);
    }
}

void FillFogConstants(const State& s, bool vertex_program, DrawConstants& c) {
    if (!s.rs[kRsFogEnable]) return;
    if (vertex_program && s.rs[kRsFogTableMode] == kFogTableNone) {
        c.fog[0] = 1.0f;
        c.fog[1] = 0.0f;
        c.fog[2] = 0.0f;
        c.fog[3] = kFogTableLinear;
        return;
    }
    c.fog[0] = Bits(s.rs[kRsFogStart]);
    c.fog[1] = Bits(s.rs[kRsFogEnd]);
    c.fog[2] = Bits(s.rs[kRsFogDensity]);
    c.fog[3] = float(s.rs[kRsFogTableMode]);
}

// ----------------------------------------------------------------------------
// Vulkan Resource Structs
// ----------------------------------------------------------------------------

struct StagingBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint8_t* mapped = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize capacity = kStagingBufferSize;

    void Reset() { offset = 0; }

    bool CanAllocate(VkDeviceSize size, VkDeviceSize alignment) const {
        VkDeviceSize aligned = (offset + alignment - 1) & ~(alignment - 1);
        return aligned + size <= capacity;
    }

    bool Allocate(VkDeviceSize size, VkDeviceSize alignment, VkDeviceSize& out_offset, uint8_t*& out_ptr) {
        VkDeviceSize aligned = (offset + alignment - 1) & ~(alignment - 1);
        if (aligned + size > capacity) return false;
        out_offset = aligned;
        out_ptr = mapped + aligned;
        offset = aligned + size;
        return true;
    }
};

struct GarbageItem {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t retire_frame = 0;
};

struct VkTarget {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageView depth_sample_view = VK_NULL_HANDLE;  // depth-only view when depth == true
    VkImageView swizzle_views[3] = {};               // L8, AL8, A8 views
    VkImage fb_image = VK_NULL_HANDLE;               // feedback copy when sampling bound RT
    VkDeviceMemory fb_memory = VK_NULL_HANDLE;
    VkImageView fb_view = VK_NULL_HANDLE;
    VkImageView fb_swizzle_views[3] = {};
    VkImageLayout fb_layout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;
    uint32_t gw = 0, gh = 0;
    uint32_t data_va = 0;
    uint32_t bytes = 0;
    uint64_t epoch = 0;
    uint64_t sig = 0;
    uint64_t cpu_checked_frame = 0;
    bool depth = false;
    bool drawn = false;
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct VkTexResource {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    TextureDesc d{};
    uint32_t levels = 1;
    uint64_t sig = 0;
    uint64_t palette_hash = 0;
    uint64_t frame = 0;
    uint64_t cube_faces_frame = 0;
    bool cpu_decoded_bc = false;
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct StageReads {
    bool rt[4] = {};
    uint32_t size[4][2] = {};
    uint32_t desc_w[4] = {};
    uint32_t desc_h[4] = {};
    VkImageView view[4] = {};
    uint32_t levels[4] = {1, 1, 1, 1};
    TexInfo info[4] = {};
};

struct DescSetKey {
    VkImageView views[4] = {};
    VkSampler samplers[4] = {};

    bool operator==(const DescSetKey& o) const {
        return std::memcmp(this, &o, sizeof(*this)) == 0;
    }
};

struct DescSetKeyHash {
    size_t operator()(const DescSetKey& k) const noexcept {
        return static_cast<size_t>(Hash(&k, sizeof(k)));
    }
};

struct StageMemoKey {
    uint32_t header = 0;
    uint32_t palette = 0;
    uint32_t fmt_word = 0;
    uint32_t data_word = 0;
    uint32_t size_word = 0;

    bool operator==(const StageMemoKey& o) const {
        return header == o.header && palette == o.palette && fmt_word == o.fmt_word &&
               data_word == o.data_word && size_word == o.size_word;
    }
};

struct StageMemoKeyHash {
    size_t operator()(const StageMemoKey& k) const noexcept {
        return static_cast<size_t>(Hash(&k, sizeof(k)));
    }
};

struct StageMemoVal {
    VkImageView view = VK_NULL_HANDLE;
    uint32_t levels = 1;
    uint32_t desc_w = 0;
    uint32_t desc_h = 0;
    TexInfo info{};
};

struct CachedShader {
    uint64_t hash = 0;
    VkShaderModule mod = VK_NULL_HANDLE;
};

struct PipelineKey {
    uint64_t vs_hash = 0;
    uint64_t ps_hash = 0;
    uint64_t gs_hash = 0;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkPolygonMode polygon_mode = VK_POLYGON_MODE_FILL;
    uint32_t regs = 0;
    uint64_t decode = 0;
    uint8_t blend_enable = 0;
    uint8_t src_color = 0;
    uint8_t dst_color = 0;
    uint8_t color_op = 0;
    uint8_t src_alpha = 0;
    uint8_t dst_alpha = 0;
    uint8_t alpha_op = 0;
    uint8_t color_write_mask = 0xF;
    uint8_t depth_test = 0;
    uint8_t depth_write = 0;
    uint8_t depth_op = 0;
    uint8_t stencil_test = 0;
    uint8_t stencil_fail = 0;
    uint8_t stencil_zfail = 0;
    uint8_t stencil_pass = 0;
    uint8_t stencil_func = 0;
    uint8_t stencil_read_mask = 0xFF;
    uint8_t stencil_write_mask = 0xFF;

    bool operator==(const PipelineKey& o) const {
        return std::memcmp(this, &o, sizeof(*this)) == 0;
    }
};

struct PipelineKeyHash {
    size_t operator()(const PipelineKey& k) const noexcept {
        return static_cast<size_t>(Hash(&k, sizeof(k)));
    }
};

struct SamplerKey {
    uint8_t addr_u = 1;
    uint8_t addr_v = 1;
    uint8_t addr_w = 1;
    uint8_t mag = 2;
    uint8_t min = 2;
    uint8_t mip = 0;
    uint8_t aniso = 1;
    uint8_t shadow = 0;
    uint8_t shadow_cmp = 0;
    uint8_t min_lod = 0;
    uint8_t max_lod_inf = 0;
    uint8_t border_white = 0;
    int16_t lod_bias_q8 = 0;

    bool operator==(const SamplerKey& o) const {
        return std::memcmp(this, &o, sizeof(*this)) == 0;
    }
};

struct SamplerKeyHash {
    size_t operator()(const SamplerKey& k) const noexcept {
        return static_cast<size_t>(Hash(&k, sizeof(k)));
    }
};

uint64_t TargetMapKey(uint32_t data, bool depth) { return (uint64_t(data) << 1) | (depth ? 1ull : 0ull); }

constexpr int kKeyWidthShift = 34;
constexpr int kKeyHeightShift = 48;

// ----------------------------------------------------------------------------
// VulkanBackend Class
// ----------------------------------------------------------------------------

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
    void Kick() override;
    void SetGamma(const uint8_t* ramp) override;
    void ClearReport() override;
    void GetReport(uint32_t report) override;
    uint32_t Fence() override;

private:
    bool CreateInstance();
    bool SelectPhysicalDevice();
    bool CreateDevice();
    bool CreateCommandInfrastructure();
    bool CreateDescriptorLayouts();
    bool CreateStagingBuffers();
    bool CreateDummyTextures();
    bool CreateSwapchain();
    void DestroySwapchain();
    void LoadShaderCache();
    void SaveShaderBlob(uint64_t hash, const std::vector<uint32_t>& spv);
    void LoadPipelineCache();
    void SavePipelineCache();
    void DrainGarbage(bool force_all = false);
    void FlushAndResetResources();
    void EnsureFrameBudget(VkDeviceSize needed_staging, uint32_t needed_sets);
    void Shutdown();

    uint32_t FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties);
    void TransitionImageLayout(VkCommandBuffer cb, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
                               VkImageAspectFlags aspectMask);

    VkShaderModule GetOrCreateShader(const std::string& source, const char* entry, shaderc_shader_kind kind,
                                     uint64_t hash);
    VkShaderModule EnsurePointGeometryShader(uint64_t& out_hash);
    VkPipeline GetOrCreatePipeline(const PipelineKey& key, VkShaderModule vs, VkShaderModule ps, VkShaderModule gs);
    VkSampler GetStageSampler(const State& s, uint32_t stage, uint32_t levels, uint8_t shadow);

    uint64_t SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const;
    VkTarget* FindTarget(const Surface& surf, bool depth);
    VkTarget* EnsureTarget(const Surface& surf, bool depth, uint32_t override_w = 0, uint32_t override_h = 0);
    VkTarget* DepthTarget(const State& s);
    void DestroyTargetResources(VkTarget& t);
    void DestroyTextureResources(VkTexResource& tex);
    bool LatchCpuWrite(VkTarget& t);
    void UploadTarget(VkTarget& t, const Surface& surf);
    VkImageView GetTargetSwizzleView(VkTarget& t, bool feedback, uint32_t xbox_format);
    VkImageView GetFeedbackView(VkTarget& t, uint32_t xbox_format);
    bool DepthCopy(const State& s);
    void CopyCubeTargets(VkTexResource& tex, const TextureDesc& d);
    void BindStageTexture(const State& s, uint32_t stage, VkTarget* bound_rt, VkTarget* bound_ds, StageReads& reads);

    void BeginRendering(VkTarget* rt, VkTarget* ds, bool clear_rt = false, uint32_t clear_color = 0,
                        bool clear_z = false, float z_val = 1.0f, bool clear_s = false, uint32_t s_val = 0);
    void EndRendering();
    void ResetCmdState();

    // Vulkan Core
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties device_properties_{};
    VkPhysicalDeviceFeatures phys_features_{};
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;

    struct FrameSlot {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkDescriptorPool desc_pool = VK_NULL_HANDLE;
        uint32_t desc_sets_used = 0;
        std::unordered_map<DescSetKey, VkDescriptorSet, DescSetKeyHash> dset_cache;
        StagingBuffer staging;
        VkQueryPool query_pool = VK_NULL_HANDLE;
        uint32_t query_used = 0;
        uint32_t query_reset_count = 0;
        uint64_t submit_seq = 0;
        bool submitted = false;
    };
    FrameSlot frames_[kFramesInFlight];
    uint32_t cur_slot_ = 0;
    FrameSlot& CurFrame() { return frames_[cur_slot_]; }
    StagingBuffer& CurStaging() { return frames_[cur_slot_].staging; }

    struct QuerySample {
        uint64_t submit_seq = 0;
        uint32_t index = 0;
        float samples_per_pixel = 1.0f;
        bool resolved = false;
        uint64_t count = 0;
    };
    struct VisReport {
        uint32_t va = 0;
        std::vector<QuerySample> queries;
        uint64_t submit_seq = 0;
    };
    void ResetFrameQueries(FrameSlot& f);
    void HarvestFrameQueries(FrameSlot& f);
    void PollSubmittedFrames();
    void DeliverReports();
    uint64_t next_submit_seq_ = 1;
    uint64_t completed_submit_seq_ = 0;
    uint32_t fence_polls_since_present_ = 0;
    std::vector<QuerySample> counted_queries_;
    std::deque<VisReport> pending_reports_;

    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;  // alias to frames_[cur_slot_].cmd
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    uint32_t pipelines_since_save_ = 0;

    // Descriptors & Pipeline Layout
    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;

    // Per-frame caches & reusable scratch
    Assembled asm_;
    std::unordered_map<StageMemoKey, StageMemoVal, StageMemoKeyHash> stage_memo_;

    // Per-pass bound Vulkan command state cache
    bool cmd_state_valid_ = false;
    VkPipeline bound_pipe_ = VK_NULL_HANDLE;
    uint32_t bound_vp_w_ = 0, bound_vp_h_ = 0;
    int32_t bound_sc_x0_ = 0, bound_sc_y0_ = 0, bound_sc_x1_ = 0, bound_sc_y1_ = 0;
    VkCullModeFlags bound_cull_ = VK_CULL_MODE_NONE;
    VkFrontFace bound_front_face_ = VK_FRONT_FACE_CLOCKWISE;
    float bound_bias_units_ = 0.0f, bound_bias_slope_ = 0.0f;
    uint32_t bound_stencil_ref_ = 0;
    float bound_blend_const_[4] = {};
    VkDescriptorSet bound_dset_ = VK_NULL_HANDLE;
    uint32_t bound_vc_off_ = UINT32_MAX, bound_dc_off_ = UINT32_MAX;

    // Samplers & Dummy Resources
    std::unordered_map<SamplerKey, VkSampler, SamplerKeyHash> samplers_;
    VkImage dummy_2d_image_ = VK_NULL_HANDLE;
    VkDeviceMemory dummy_2d_mem_ = VK_NULL_HANDLE;
    VkImageView dummy_2d_view_ = VK_NULL_HANDLE;
    VkImage dummy_cube_image_ = VK_NULL_HANDLE;
    VkDeviceMemory dummy_cube_mem_ = VK_NULL_HANDLE;
    VkImageView dummy_cube_view_ = VK_NULL_HANDLE;
    VkImage dummy_3d_image_ = VK_NULL_HANDLE;
    VkDeviceMemory dummy_3d_mem_ = VK_NULL_HANDLE;
    VkImageView dummy_3d_view_ = VK_NULL_HANDLE;
    VkImage dummy_depth_image_ = VK_NULL_HANDLE;
    VkDeviceMemory dummy_depth_mem_ = VK_NULL_HANDLE;
    VkImageView dummy_depth_view_ = VK_NULL_HANDLE;

    // Staging & UBO deduplication
    VkDeviceSize ubo_align_ = 256;
    std::array<std::array<float, 4>, 192> vsc_last_{};
    VkDeviceSize vsc_last_offset_ = 0;
    bool vsc_last_valid_ = false;
    DrawConstants dc_last_{};
    VkDeviceSize dc_last_offset_ = 0;
    bool dc_last_valid_ = false;

    // Deferred deletion queue
    std::vector<GarbageItem> garbage_;

    // Targets & Textures
    std::unordered_map<uint64_t, std::unique_ptr<VkTarget>> targets_;
    std::unordered_map<uint64_t, std::unique_ptr<VkTexResource>> textures_;
    VkTarget* current_rt_ = nullptr;
    VkTarget* current_ds_ = nullptr;
    bool in_rendering_ = false;

    // Shaders & Pipelines
    std::unordered_map<uint64_t, CachedShader> shader_key_to_mod_;  // fast key -> {source hash, module}
    std::unordered_map<uint64_t, VkShaderModule> shader_modules_;
    std::unordered_map<PipelineKey, VkPipeline, PipelineKeyHash> pipelines_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> disk_shader_cache_;
    FILE* shader_cache_file_ = nullptr;
    VkShaderModule point_gs_mod_ = VK_NULL_HANDLE;
    uint64_t point_gs_hash_ = 0;

    // Compiler
    std::unique_ptr<shaderc::Compiler> compiler_;
    std::unique_ptr<shaderc::CompileOptions> compile_options_;

    // Swapchain
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapchain_format_ = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat color_target_format_ = VK_FORMAT_B8G8R8A8_UNORM;
    VkFormat depth_target_format_ = VK_FORMAT_D24_UNORM_S8_UINT;
    VkExtent2D swapchain_extent_{};
    std::vector<VkImage> swapchain_images_;
    std::vector<VkImageView> swapchain_views_;
    std::vector<VkSemaphore> image_available_semaphores_;
    std::vector<VkSemaphore> render_finished_semaphores_;
    uint32_t sem_index_ = 0;

    uint32_t guest_w_ = 640, guest_h_ = 480;
    uint64_t frame_index_ = 0;
    uint64_t presents_ = 0;
    uint64_t draws_in_period_ = 0;
    uint64_t frames_in_period_ = 0;
    std::chrono::steady_clock::time_point perf_last_log_ = std::chrono::steady_clock::now();

    bool has_bc_compression_ = false;
    bool has_geometry_shader_ = false;
    bool has_wireframe_ = false;
    bool has_anisotropy_ = false;
    bool has_extended_dynamic_state_ = false;
    bool has_precise_occlusion_ = false;
};

// ----------------------------------------------------------------------------
// Vulkan Initialization
// ----------------------------------------------------------------------------

bool VulkanBackend::Init(uint32_t width, uint32_t height) {
    guest_w_ = width ? width : 640;
    guest_h_ = height ? height : 480;
    LOGI("vulkan: initializing Vulkan 1.3 backend for %ux%u", guest_w_, guest_h_);

    if (!CreateInstance()) return false;
    if (!SelectPhysicalDevice()) return false;
    if (!CreateDevice()) return false;
    if (!CreateCommandInfrastructure()) return false;
    if (!CreateDescriptorLayouts()) return false;
    if (!CreateStagingBuffers()) return false;

    // Pick best target formats
    VkFormatProperties bgra_props{};
    vkGetPhysicalDeviceFormatProperties(physical_device_, VK_FORMAT_B8G8R8A8_UNORM, &bgra_props);
    VkFormatFeatureFlags need_color = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
                                      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    if ((bgra_props.optimalTilingFeatures & need_color) == need_color) {
        color_target_format_ = VK_FORMAT_B8G8R8A8_UNORM;
    } else {
        color_target_format_ = VK_FORMAT_R8G8B8A8_UNORM;
    }

    VkFormatProperties d24_props{};
    vkGetPhysicalDeviceFormatProperties(physical_device_, VK_FORMAT_D24_UNORM_S8_UINT, &d24_props);
    VkFormatFeatureFlags need_depth = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((d24_props.optimalTilingFeatures & need_depth) == need_depth) {
        depth_target_format_ = VK_FORMAT_D24_UNORM_S8_UINT;
    } else {
        depth_target_format_ = VK_FORMAT_D32_SFLOAT_S8_UINT;
    }
    LOGI("vulkan: target formats color=%u depth=%u bc=%d gs=%d aniso=%d occ=%d uboAlign=%llu",
         color_target_format_, depth_target_format_, has_bc_compression_, has_geometry_shader_,
         has_anisotropy_, has_precise_occlusion_, (unsigned long long)ubo_align_);

    // Initialize Shaderc (level_zero: Adreno driver optimizes SPIR-V during pipeline creation; 10x faster compile)
    compiler_ = std::make_unique<shaderc::Compiler>();
    compile_options_ = std::make_unique<shaderc::CompileOptions>();
    compile_options_->SetSourceLanguage(shaderc_source_language_hlsl);
    compile_options_->SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
    compile_options_->SetOptimizationLevel(shaderc_optimization_level_zero);

    compile_options_->SetHlslRegisterSetAndBinding("b0", "0", "0");
    compile_options_->SetHlslRegisterSetAndBinding("b1", "0", "1");
    compile_options_->SetHlslRegisterSetAndBinding("t0", "0", "2");
    compile_options_->SetHlslRegisterSetAndBinding("t1", "0", "3");
    compile_options_->SetHlslRegisterSetAndBinding("t2", "0", "4");
    compile_options_->SetHlslRegisterSetAndBinding("t3", "0", "5");
    compile_options_->SetHlslRegisterSetAndBinding("s0", "0", "6");
    compile_options_->SetHlslRegisterSetAndBinding("s1", "0", "7");
    compile_options_->SetHlslRegisterSetAndBinding("s2", "0", "8");
    compile_options_->SetHlslRegisterSetAndBinding("s3", "0", "9");

    LoadShaderCache();
    LoadPipelineCache();

    // Begin first command buffer
    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd_, &begin_info);
    ResetFrameQueries(CurFrame());

    if (!CreateDummyTextures()) {
        LOGE("vulkan: failed to create dummy textures");
        return false;
    }

    if (g_vulkan_window) {
        if (!SDL_Vulkan_CreateSurface(g_vulkan_window, instance_, nullptr, &surface_)) {
            LOGE("vulkan: SDL_Vulkan_CreateSurface failed: %s", SDL_GetError());
        } else {
            CreateSwapchain();
        }
    }

    perf_last_log_ = std::chrono::steady_clock::now();
    LOGI("vulkan: initialized successfully on %s", device_properties_.deviceName);
    return true;
}

bool VulkanBackend::CreateDummyTextures() {
    auto make_dummy = [&](VkImageType img_type, VkImageViewType view_type, VkFormat fmt, uint32_t layers,
                          VkImageCreateFlags flags, const void* pixel_bytes, size_t byte_count,
                          VkImage& out_img, VkDeviceMemory& out_mem, VkImageView& out_view) -> bool {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.flags = flags;
        ici.imageType = img_type;
        ici.format = fmt;
        ici.extent = {1, 1, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(device_, &ici, nullptr, &out_img) != VK_SUCCESS) return false;

        VkMemoryRequirements reqs{};
        vkGetImageMemoryRequirements(device_, out_img, &reqs);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = reqs.size;
        mai.memoryTypeIndex = FindMemoryType(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (vkAllocateMemory(device_, &mai, nullptr, &out_mem) != VK_SUCCESS) return false;
        vkBindImageMemory(device_, out_img, out_mem, 0);

        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = out_img;
        vci.viewType = view_type;
        vci.format = fmt;
        vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vci.subresourceRange.levelCount = 1;
        vci.subresourceRange.layerCount = layers;
        if (vkCreateImageView(device_, &vci, nullptr, &out_view) != VK_SUCCESS) return false;

        VkDeviceSize off = 0;
        uint8_t* dst = nullptr;
        if (CurStaging().Allocate(byte_count * layers, 16, off, dst)) {
            for (uint32_t l = 0; l < layers; l++) {
                std::memcpy(dst + l * byte_count, pixel_bytes, byte_count);
            }
            TransitionImageLayout(cmd_, out_img, VK_IMAGE_LAYOUT_UNDEFINED,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            VkBufferImageCopy region{};
            region.bufferOffset = off;
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.layerCount = layers;
            region.imageExtent = {1, 1, 1};
            vkCmdCopyBufferToImage(cmd_, CurStaging().buffer, out_img,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            TransitionImageLayout(cmd_, out_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        }
        return true;
    };

    uint32_t white = 0xFFFFFFFFu;
    float one_f = 1.0f;
    if (!make_dummy(VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM, 1, 0,
                    &white, 4, dummy_2d_image_, dummy_2d_mem_, dummy_2d_view_)) return false;
    if (!make_dummy(VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, VK_FORMAT_B8G8R8A8_UNORM, 6,
                    VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, &white, 4, dummy_cube_image_, dummy_cube_mem_, dummy_cube_view_))
        return false;
    if (!make_dummy(VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_B8G8R8A8_UNORM, 1, 0,
                    &white, 4, dummy_3d_image_, dummy_3d_mem_, dummy_3d_view_)) return false;
    if (!make_dummy(VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_SFLOAT, 1, 0,
                    &one_f, 4, dummy_depth_image_, dummy_depth_mem_, dummy_depth_view_)) return false;
    return true;
}

bool VulkanBackend::CreateSwapchain() {
    if (!surface_) return false;
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &caps) != VK_SUCCESS) return false;

    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX) {
        extent.width = guest_w_;
        extent.height = guest_h_;
    }
    if (extent.width == 0 || extent.height == 0) {
        LOG_FIRST(5, "vulkan: CreateSwapchain deferred (extent 0x0)");
        return false;
    }

    uint32_t format_count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &format_count, nullptr);
    if (!format_count) return false;
    std::vector<VkSurfaceFormatKHR> formats(format_count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &format_count, formats.data());

    VkSurfaceFormatKHR surface_format = formats[0];
    for (const auto& f : formats) {
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM || f.format == VK_FORMAT_B8G8R8A8_UNORM) {
            surface_format = f;
            break;
        }
    }
    swapchain_format_ = surface_format.format;
    swapchain_extent_ = extent;

    uint32_t image_count = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && image_count > caps.maxImageCount) {
        image_count = caps.maxImageCount;
    }

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface_;
    sci.minImageCount = image_count;
    sci.imageFormat = surface_format.format;
    sci.imageColorSpace = surface_format.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                           ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                           : caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;

    if (vkCreateSwapchainKHR(device_, &sci, nullptr, &swapchain_) != VK_SUCCESS) {
        LOGE("vulkan: vkCreateSwapchainKHR failed");
        return false;
    }

    uint32_t actual_image_count = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &actual_image_count, nullptr);
    swapchain_images_.resize(actual_image_count);
    vkGetSwapchainImagesKHR(device_, swapchain_, &actual_image_count, swapchain_images_.data());

    swapchain_views_.resize(actual_image_count);
    for (uint32_t i = 0; i < actual_image_count; i++) {
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = swapchain_images_[i];
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = surface_format.format;
        vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vci.subresourceRange.levelCount = 1;
        vci.subresourceRange.layerCount = 1;
        vkCreateImageView(device_, &vci, nullptr, &swapchain_views_[i]);
    }

    image_available_semaphores_.resize(actual_image_count);
    render_finished_semaphores_.resize(actual_image_count);
    VkSemaphoreCreateInfo sem_ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (uint32_t i = 0; i < actual_image_count; i++) {
        vkCreateSemaphore(device_, &sem_ci, nullptr, &image_available_semaphores_[i]);
        vkCreateSemaphore(device_, &sem_ci, nullptr, &render_finished_semaphores_[i]);
    }

    LOGI("vulkan: swapchain created: %ux%u format=%u (%u images, currentTransform=0x%X)",
         extent.width, extent.height, surface_format.format, actual_image_count, caps.currentTransform);
    return true;
}

void VulkanBackend::DestroySwapchain() {
    if (!device_) return;
    vkDeviceWaitIdle(device_);
    for (auto v : swapchain_views_) {
        if (v) vkDestroyImageView(device_, v, nullptr);
    }
    swapchain_views_.clear();
    for (auto s : image_available_semaphores_) {
        if (s) vkDestroySemaphore(device_, s, nullptr);
    }
    image_available_semaphores_.clear();
    for (auto s : render_finished_semaphores_) {
        if (s) vkDestroySemaphore(device_, s, nullptr);
    }
    render_finished_semaphores_.clear();
    if (swapchain_) {
        vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
    swapchain_images_.clear();
    sem_index_ = 0;
}

bool VulkanBackend::CreateInstance() {
    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = "Project Gotham Racing 2 Recomp";
    app_info.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> extensions;
    if (g_vulkan_window) {
        Uint32 sdl_ext_count = 0;
        const char* const* sdl_exts = SDL_Vulkan_GetInstanceExtensions(&sdl_ext_count);
        if (sdl_exts) {
            for (Uint32 i = 0; i < sdl_ext_count; i++) extensions.push_back(sdl_exts[i]);
        }
    }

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

    vkGetPhysicalDeviceFeatures(physical_device_, &phys_features_);
    has_bc_compression_ = phys_features_.textureCompressionBC != VK_FALSE;
    has_geometry_shader_ = phys_features_.geometryShader != VK_FALSE;
    has_wireframe_ = phys_features_.fillModeNonSolid != VK_FALSE;
    has_anisotropy_ = phys_features_.samplerAnisotropy != VK_FALSE;
    has_precise_occlusion_ = phys_features_.occlusionQueryPrecise != VK_FALSE;
    ubo_align_ = std::max<VkDeviceSize>(256, device_properties_.limits.minUniformBufferOffsetAlignment);

    LOGI("vulkan: selected physical device: %s (API: %u.%u.%u, Driver: 0x%08X)",
         device_properties_.deviceName,
         VK_API_VERSION_MAJOR(device_properties_.apiVersion),
         VK_API_VERSION_MINOR(device_properties_.apiVersion),
         VK_API_VERSION_PATCH(device_properties_.apiVersion),
         device_properties_.driverVersion);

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

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, exts.data());
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, "VK_EXT_extended_dynamic_state") == 0) has_extended_dynamic_state_ = true;
    }
    return true;
}

bool VulkanBackend::CreateDevice() {
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    feat13.dynamicRendering = VK_TRUE;
    feat13.synchronization2 = VK_TRUE;

    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT feat_dyn{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
    feat_dyn.extendedDynamicState = VK_TRUE;

    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (has_extended_dynamic_state_) {
        feat2.pNext = &feat_dyn;
        feat_dyn.pNext = &feat13;
    } else {
        feat2.pNext = &feat13;
    }
    feat2.features.depthClamp = phys_features_.depthClamp;
    feat2.features.depthBiasClamp = phys_features_.depthBiasClamp;
    feat2.features.samplerAnisotropy = phys_features_.samplerAnisotropy;
    feat2.features.textureCompressionBC = phys_features_.textureCompressionBC;
    feat2.features.geometryShader = phys_features_.geometryShader;
    feat2.features.fillModeNonSolid = phys_features_.fillModeNonSolid;
    feat2.features.occlusionQueryPrecise = phys_features_.occlusionQueryPrecise;

    std::vector<const char*> dev_extensions;
    if (g_vulkan_window) dev_extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (has_extended_dynamic_state_) dev_extensions.push_back("VK_EXT_extended_dynamic_state");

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

    VkCommandBuffer cmds[kFramesInFlight]{};
    VkCommandBufferAllocateInfo bai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    bai.commandPool = command_pool_;
    bai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    bai.commandBufferCount = kFramesInFlight;
    if (vkAllocateCommandBuffers(device_, &bai, cmds) != VK_SUCCESS) return false;

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_OCCLUSION;
    qpci.queryCount = kMaxOcclusionQueries;
    for (uint32_t i = 0; i < kFramesInFlight; i++) {
        frames_[i].cmd = cmds[i];
        if (vkCreateFence(device_, &fci, nullptr, &frames_[i].fence) != VK_SUCCESS) return false;
        if (vkCreateQueryPool(device_, &qpci, nullptr, &frames_[i].query_pool) != VK_SUCCESS) {
            LOGE("vulkan: vkCreateQueryPool failed for frame %u", i);
            frames_[i].query_pool = VK_NULL_HANDLE;
        }
        frames_[i].query_used = 0;
        frames_[i].query_reset_count = frames_[i].query_pool ? kMaxOcclusionQueries : 0;
        frames_[i].submit_seq = 0;
        frames_[i].submitted = false;
    }
    cur_slot_ = 0;
    cmd_ = frames_[0].cmd;
    return true;
}

bool VulkanBackend::CreateDescriptorLayouts() {
    VkShaderStageFlags dc_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                                   (has_geometry_shader_ ? VK_SHADER_STAGE_GEOMETRY_BIT : 0);
    std::vector<VkDescriptorSetLayoutBinding> bindings = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, dc_stages, nullptr},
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

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &desc_layout_;
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &pipeline_layout_) != VK_SUCCESS) return false;

    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, kMaxDescSets * 2},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxDescSets * 4},
        {VK_DESCRIPTOR_TYPE_SAMPLER, kMaxDescSets * 4},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = kMaxDescSets;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = pool_sizes;
    for (uint32_t i = 0; i < kFramesInFlight; i++) {
        if (vkCreateDescriptorPool(device_, &dpci, nullptr, &frames_[i].desc_pool) != VK_SUCCESS) return false;
    }
    return true;
}

uint32_t VulkanBackend::FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) {
    VkPhysicalDeviceMemoryProperties memProperties{};
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &memProperties);
    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
        if ((typeFilter & (1u << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    return 0;
}

bool VulkanBackend::CreateStagingBuffers() {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = kStagingBufferSize;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    for (uint32_t i = 0; i < kFramesInFlight; i++) {
        StagingBuffer& st = frames_[i].staging;
        if (vkCreateBuffer(device_, &bci, nullptr, &st.buffer) != VK_SUCCESS) return false;

        VkMemoryRequirements mem_reqs{};
        vkGetBufferMemoryRequirements(device_, st.buffer, &mem_reqs);

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mem_reqs.size;
        mai.memoryTypeIndex = FindMemoryType(mem_reqs.memoryTypeBits,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (vkAllocateMemory(device_, &mai, nullptr, &st.memory) != VK_SUCCESS) return false;
        vkBindBufferMemory(device_, st.buffer, st.memory, 0);

        vkMapMemory(device_, st.memory, 0, kStagingBufferSize, 0, reinterpret_cast<void**>(&st.mapped));
        st.capacity = kStagingBufferSize;
        st.offset = 0;
    }
    return true;
}

// ----------------------------------------------------------------------------
// Disk Shader & Pipeline Cache
// ----------------------------------------------------------------------------

void VulkanBackend::LoadShaderCache() {
    std::filesystem::path file = app::ExeDir() / "vk_shadercache.bin";
    std::string all;
    if (std::ifstream in{file, std::ios::binary}) {
        all.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    size_t good = 0;
    if (all.size() <= (64u << 20) && all.size() >= sizeof(kShaderCacheMagic) &&
        std::memcmp(all.data(), kShaderCacheMagic, sizeof(kShaderCacheMagic)) == 0) {
        size_t at = good = sizeof(kShaderCacheMagic);
        while (at + 12 <= all.size()) {
            uint64_t h = 0;
            uint32_t bytes = 0;
            std::memcpy(&h, all.data() + at, 8);
            std::memcpy(&bytes, all.data() + at + 8, 4);
            if (bytes == 0 || (bytes & 3) != 0 || bytes > kShaderCacheMaxBlob || at + 12 + bytes > all.size()) break;
            std::vector<uint32_t> spv(bytes / 4);
            std::memcpy(spv.data(), all.data() + at + 12, bytes);
            disk_shader_cache_[h] = std::move(spv);
            good = at += 12 + bytes;
        }
    }
    std::error_code ec;
    if (good == 0) {
        if (FILE* f = std::fopen(file.string().c_str(), "wb")) {
            std::fwrite(kShaderCacheMagic, 1, sizeof(kShaderCacheMagic), f);
            std::fclose(f);
        }
    } else if (good != all.size()) {
        std::filesystem::resize_file(file, good, ec);
    }
    shader_cache_file_ = std::fopen(file.string().c_str(), "ab");
    LOGI("vulkan: loaded %zu cached SPIR-V shaders from %s", disk_shader_cache_.size(), file.string().c_str());
}

void VulkanBackend::SaveShaderBlob(uint64_t hash, const std::vector<uint32_t>& spv) {
    uint32_t bytes = static_cast<uint32_t>(spv.size() * sizeof(uint32_t));
    if (!shader_cache_file_ || !bytes || bytes > kShaderCacheMaxBlob) return;
    if (!disk_shader_cache_.emplace(hash, spv).second) return;
    std::fwrite(&hash, 8, 1, shader_cache_file_);
    std::fwrite(&bytes, 4, 1, shader_cache_file_);
    std::fwrite(spv.data(), 1, bytes, shader_cache_file_);
    std::fflush(shader_cache_file_);
}

void VulkanBackend::LoadPipelineCache() {
    std::filesystem::path file = app::ExeDir() / "vk_pipelinecache.bin";
    std::vector<uint8_t> data;
    if (std::ifstream in{file, std::ios::binary | std::ios::ate}) {
        auto sz = in.tellg();
        if (sz > 0 && sz <= (32 << 20)) {
            data.resize(static_cast<size_t>(sz));
            in.seekg(0);
            in.read(reinterpret_cast<char*>(data.data()), sz);
        }
    }
    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    pcci.initialDataSize = data.size();
    pcci.pInitialData = data.empty() ? nullptr : data.data();
    if (vkCreatePipelineCache(device_, &pcci, nullptr, &pipeline_cache_) == VK_SUCCESS) {
        LOGI("vulkan: pipeline cache initialized (%zu bytes loaded)", data.size());
    }
}

void VulkanBackend::SavePipelineCache() {
    if (!device_ || !pipeline_cache_) return;
    size_t sz = 0;
    if (vkGetPipelineCacheData(device_, pipeline_cache_, &sz, nullptr) != VK_SUCCESS || !sz) return;
    std::vector<uint8_t> data(sz);
    if (vkGetPipelineCacheData(device_, pipeline_cache_, &sz, data.data()) != VK_SUCCESS) return;
    std::filesystem::path file = app::ExeDir() / "vk_pipelinecache.bin";
    if (FILE* f = std::fopen(file.string().c_str(), "wb")) {
        std::fwrite(data.data(), 1, sz, f);
        std::fclose(f);
    }
}

void VulkanBackend::DrainGarbage(bool force_all) {
    if (!device_ || garbage_.empty()) return;
    size_t write = 0;
    for (size_t i = 0; i < garbage_.size(); i++) {
        auto& g = garbage_[i];
        if (force_all || g.retire_frame <= frame_index_) {
            if (g.view) vkDestroyImageView(device_, g.view, nullptr);
            if (g.image) vkDestroyImage(device_, g.image, nullptr);
            if (g.memory) vkFreeMemory(device_, g.memory, nullptr);
        } else {
            garbage_[write++] = g;
        }
    }
    garbage_.resize(write);
}

void VulkanBackend::DestroyTargetResources(VkTarget& t) {
    uint64_t ret = frame_index_ + kFramesInFlight;
    if (t.view) garbage_.push_back({VK_NULL_HANDLE, t.view, VK_NULL_HANDLE, ret});
    if (t.depth_sample_view) garbage_.push_back({VK_NULL_HANDLE, t.depth_sample_view, VK_NULL_HANDLE, ret});
    for (auto v : t.swizzle_views) {
        if (v) garbage_.push_back({VK_NULL_HANDLE, v, VK_NULL_HANDLE, ret});
    }
    if (t.image || t.memory) garbage_.push_back({t.image, VK_NULL_HANDLE, t.memory, ret});
    if (t.fb_view) garbage_.push_back({VK_NULL_HANDLE, t.fb_view, VK_NULL_HANDLE, ret});
    for (auto v : t.fb_swizzle_views) {
        if (v) garbage_.push_back({VK_NULL_HANDLE, v, VK_NULL_HANDLE, ret});
    }
    if (t.fb_image || t.fb_memory) garbage_.push_back({t.fb_image, VK_NULL_HANDLE, t.fb_memory, ret});
    t.image = VK_NULL_HANDLE;
    t.memory = VK_NULL_HANDLE;
    t.view = VK_NULL_HANDLE;
    t.depth_sample_view = VK_NULL_HANDLE;
    for (auto& v : t.swizzle_views) v = VK_NULL_HANDLE;
    t.fb_image = VK_NULL_HANDLE;
    t.fb_memory = VK_NULL_HANDLE;
    t.fb_view = VK_NULL_HANDLE;
    for (auto& v : t.fb_swizzle_views) v = VK_NULL_HANDLE;
}

void VulkanBackend::DestroyTextureResources(VkTexResource& tex) {
    if (tex.view || tex.image || tex.memory) {
        garbage_.push_back({tex.image, tex.view, tex.memory, frame_index_ + kFramesInFlight});
    }
    tex.image = VK_NULL_HANDLE;
    tex.view = VK_NULL_HANDLE;
    tex.memory = VK_NULL_HANDLE;
}

void VulkanBackend::FlushAndResetResources() {
    Flush();
    DrainGarbage(false);
    CurFrame().staging.Reset();
    vkResetDescriptorPool(device_, CurFrame().desc_pool, 0);
    CurFrame().desc_sets_used = 0;
    CurFrame().dset_cache.clear();
    stage_memo_.clear();
    vsc_last_valid_ = false;
    dc_last_valid_ = false;
    ResetCmdState();
}

void VulkanBackend::EnsureFrameBudget(VkDeviceSize needed_staging, uint32_t needed_sets) {
    if (!CurStaging().CanAllocate(needed_staging + 4096, ubo_align_) ||
        CurFrame().desc_sets_used + needed_sets > kMaxDescSets) {
        FlushAndResetResources();
    }
}

void VulkanBackend::Shutdown() {
    if (shader_cache_file_) {
        std::fclose(shader_cache_file_);
        shader_cache_file_ = nullptr;
    }
    if (device_) {
        vkDeviceWaitIdle(device_);
        SavePipelineCache();
        if (pipeline_cache_) {
            vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
            pipeline_cache_ = VK_NULL_HANDLE;
        }
        DestroySwapchain();

        for (auto& [_, t] : targets_) DestroyTargetResources(*t);
        targets_.clear();
        for (auto& [_, tex] : textures_) DestroyTextureResources(*tex);
        textures_.clear();
        DrainGarbage(true);

        if (point_gs_mod_) {
            vkDestroyShaderModule(device_, point_gs_mod_, nullptr);
            point_gs_mod_ = VK_NULL_HANDLE;
        }
        for (auto& [_, mod] : shader_modules_) vkDestroyShaderModule(device_, mod, nullptr);
        shader_modules_.clear();
        for (auto& [_, pipe] : pipelines_) vkDestroyPipeline(device_, pipe, nullptr);
        pipelines_.clear();

        for (uint32_t i = 0; i < kFramesInFlight; i++) {
            auto& f = frames_[i];
            if (f.staging.mapped) vkUnmapMemory(device_, f.staging.memory);
            if (f.staging.buffer) vkDestroyBuffer(device_, f.staging.buffer, nullptr);
            if (f.staging.memory) vkFreeMemory(device_, f.staging.memory, nullptr);
            if (f.desc_pool) vkDestroyDescriptorPool(device_, f.desc_pool, nullptr);
            if (f.query_pool) vkDestroyQueryPool(device_, f.query_pool, nullptr);
            if (f.fence) vkDestroyFence(device_, f.fence, nullptr);
            f = {};
        }

        auto destroy_dummy = [&](VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
            if (view) vkDestroyImageView(device_, view, nullptr);
            if (img) vkDestroyImage(device_, img, nullptr);
            if (mem) vkFreeMemory(device_, mem, nullptr);
            img = VK_NULL_HANDLE;
            mem = VK_NULL_HANDLE;
            view = VK_NULL_HANDLE;
        };
        destroy_dummy(dummy_2d_image_, dummy_2d_mem_, dummy_2d_view_);
        destroy_dummy(dummy_cube_image_, dummy_cube_mem_, dummy_cube_view_);
        destroy_dummy(dummy_3d_image_, dummy_3d_mem_, dummy_3d_view_);
        destroy_dummy(dummy_depth_image_, dummy_depth_mem_, dummy_depth_view_);

        for (auto& [_, smp] : samplers_) vkDestroySampler(device_, smp, nullptr);
        samplers_.clear();
        if (desc_layout_) vkDestroyDescriptorSetLayout(device_, desc_layout_, nullptr);
        if (pipeline_layout_) vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
        if (command_pool_) vkDestroyCommandPool(device_, command_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (surface_ && instance_) {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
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

uint64_t VulkanBackend::SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const {
    uint64_t key = TargetMapKey(data, depth);
    bool small_depth = depth && (gw != guest_w_ || gh != guest_h_);
    if (!small_depth) return key;
    return key | (uint64_t(gw) << kKeyWidthShift) | (uint64_t(gh) << kKeyHeightShift);
}

VkTarget* VulkanBackend::FindTarget(const Surface& surf, bool depth) {
    if (!surf.header && !surf.data) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(surf.data);
    if (!data) return nullptr;
    uint32_t gw = 0, gh = 0;
    SurfaceSize(surf, gw, gh);
    if (!gw) gw = guest_w_;
    if (!gh) gh = guest_h_;
    uint64_t key = SizedTargetKey(data, depth, gw, gh);
    auto it = targets_.find(key);
    if (it != targets_.end() && it->second->gw == gw && it->second->gh == gh) return it->second.get();
    return nullptr;
}

VkTarget* VulkanBackend::EnsureTarget(const Surface& surf, bool depth, uint32_t override_w, uint32_t override_h) {
    if (!surf.header && !surf.data) return nullptr;
    uint32_t data = mem::VirtualFromPhysical(surf.data);
    if (!data) return nullptr;

    uint32_t gw = 0, gh = 0;
    SurfaceSize(surf, gw, gh);
    if (override_w && override_h) {
        gw = override_w;
        gh = override_h;
    }
    if (!gw) gw = guest_w_;
    if (!gh) gh = guest_h_;

    uint64_t key = SizedTargetKey(data, depth, gw, gh);
    auto it = targets_.find(key);
    if (it != targets_.end()) {
        if (it->second->gw == gw && it->second->gh == gh) {
            return it->second.get();
        }
        // Size changed: defer-destroy old target
        EndRendering();
        if (current_rt_ == it->second.get()) current_rt_ = nullptr;
        if (current_ds_ == it->second.get()) current_ds_ = nullptr;
        DestroyTargetResources(*it->second);
        targets_.erase(it);
    }

    auto t = std::make_unique<VkTarget>();
    t->data_va = data;
    t->depth = depth;
    t->gw = gw;
    t->gh = gh;
    t->width = gw;
    t->height = gh;
    t->format = depth ? depth_target_format_ : color_target_format_;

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
    if (vkCreateImage(device_, &ici, nullptr, &t->image) != VK_SUCCESS) {
        LOGE("vulkan: failed to create target image %ux%u fmt=%u", t->width, t->height, t->format);
        return nullptr;
    }

    VkMemoryRequirements reqs{};
    vkGetImageMemoryRequirements(device_, t->image, &reqs);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = reqs.size;
    mai.memoryTypeIndex = FindMemoryType(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vkAllocateMemory(device_, &mai, nullptr, &t->memory) != VK_SUCCESS) {
        vkDestroyImage(device_, t->image, nullptr);
        return nullptr;
    }
    vkBindImageMemory(device_, t->image, t->memory, 0);

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = t->image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = t->format;
    vci.subresourceRange.aspectMask =
        depth ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_COLOR_BIT;
    vci.subresourceRange.levelCount = 1;
    vci.subresourceRange.layerCount = 1;
    vkCreateImageView(device_, &vci, nullptr, &t->view);

    if (depth) {
        vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        vkCreateImageView(device_, &vci, nullptr, &t->depth_sample_view);
    }

    // Clear freshly created target so LOAD never sees undefined memory
    EndRendering();
    VkImageAspectFlags aspect =
        depth ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_COLOR_BIT;
    TransitionImageLayout(cmd_, t->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, aspect);
    VkImageSubresourceRange range{aspect, 0, 1, 0, 1};
    if (depth) {
        VkClearDepthStencilValue dsv{1.0f, 0};
        vkCmdClearDepthStencilImage(cmd_, t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dsv, 1, &range);
    } else {
        VkClearColorValue ccv{{0.0f, 0.0f, 0.0f, 0.0f}};
        vkCmdClearColorImage(cmd_, t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &ccv, 1, &range);
    }
    t->current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    t->bytes = depth ? (gw * gh * 4) : (GuestPitch(gw) * gh);
    t->epoch = DirtyEpoch(data);
    t->sig = SurfaceSig(data, t->bytes);
    t->cpu_checked_frame = presents_ + 1;

    VkTarget* ptr = t.get();
    targets_[key] = std::move(t);
    stage_memo_.clear();
    return ptr;
}

VkTarget* VulkanBackend::DepthTarget(const State& s) {
    if (!s.zs.header && !s.zs.data) return nullptr;
    uint32_t rw = 0, rh = 0, zw = 0, zh = 0;
    if ((s.rt.header || s.rt.data) && (s.zs.header || s.zs.data)) {
        SurfaceSize(s.rt, rw, rh);
        SurfaceSize(s.zs, zw, zh);
        if (rw && rh && rw <= zw && rh <= zh && (rw != zw || rh != zh)) {
            return EnsureTarget(s.zs, true, rw, rh);
        }
    }
    return EnsureTarget(s.zs, true);
}

bool VulkanBackend::LatchCpuWrite(VkTarget& t) {
    if (t.depth || !t.bytes) return false;
    uint64_t ep = DirtyEpoch(t.data_va);
    if (ep == t.epoch && t.cpu_checked_frame == presents_ + 1) return false;
    t.cpu_checked_frame = presents_ + 1;
    uint64_t sig = SurfaceSig(t.data_va, t.bytes);
    bool changed = (ep != t.epoch) || (sig != t.sig);
    t.epoch = ep;
    t.sig = sig;
    return changed;
}

void VulkanBackend::UploadTarget(VkTarget& t, const Surface& surf) {
    if (t.depth || !surf.header) return;
    TextureDesc d;
    if (!Describe(surf.header, d) || Format(d.format).depth) return;
    const uint8_t* guest_ptr = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
    if (!guest_ptr) return;

    std::vector<uint8_t> px;
    uint32_t pitch = 0;
    DecodeLevel(d, 0, 0, guest_ptr, nullptr, px, pitch);
    if (px.empty()) return;

    EndRendering();
    VkDeviceSize off = 0;
    uint8_t* dst = nullptr;
    EnsureFrameBudget(px.size(), 0);
    if (!CurStaging().Allocate(px.size(), 256, off, dst)) return;

    if (t.format == VK_FORMAT_R8G8B8A8_UNORM) {
        // Swizzle BGRA -> RGBA if target is RGBA8
        for (size_t i = 0; i + 3 < px.size(); i += 4) {
            dst[i + 0] = px[i + 2];
            dst[i + 1] = px[i + 1];
            dst[i + 2] = px[i + 0];
            dst[i + 3] = px[i + 3];
        }
    } else {
        std::memcpy(dst, px.data(), px.size());
    }

    TransitionImageLayout(cmd_, t.image, t.current_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_ASPECT_COLOR_BIT);
    t.current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    VkBufferImageCopy region{};
    region.bufferOffset = off;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {std::min(d.width, t.width), std::min(d.height, t.height), 1};
    vkCmdCopyBufferToImage(cmd_, CurStaging().buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    t.epoch = DirtyEpoch(t.data_va);
    t.sig = SurfaceSig(t.data_va, t.bytes);
}

VkImageView VulkanBackend::GetTargetSwizzleView(VkTarget& t, bool feedback, uint32_t xbox_format) {
    int kind = OneByteSwizzleKind(xbox_format);
    if (kind == 0) return feedback ? t.fb_view : t.view;
    VkImageView& slot = feedback ? t.fb_swizzle_views[kind - 1] : t.swizzle_views[kind - 1];
    if (slot) return slot;

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = feedback ? t.fb_image : t.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = t.format;
    if (kind == 1) {
        vci.components = {VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_ONE};
    } else if (kind == 2) {
        vci.components = {VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_B};
    } else {
        vci.components = {VK_COMPONENT_SWIZZLE_ONE, VK_COMPONENT_SWIZZLE_ONE, VK_COMPONENT_SWIZZLE_ONE, VK_COMPONENT_SWIZZLE_B};
    }
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCreateImageView(device_, &vci, nullptr, &slot);
    return slot;
}

VkImageView VulkanBackend::GetFeedbackView(VkTarget& t, uint32_t xbox_format) {
    EndRendering();
    if (!t.fb_image) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = t.format;
        ici.extent = {t.width, t.height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (vkCreateImage(device_, &ici, nullptr, &t.fb_image) != VK_SUCCESS) return dummy_2d_view_;

        VkMemoryRequirements reqs{};
        vkGetImageMemoryRequirements(device_, t.fb_image, &reqs);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = reqs.size;
        mai.memoryTypeIndex = FindMemoryType(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vkAllocateMemory(device_, &mai, nullptr, &t.fb_memory);
        vkBindImageMemory(device_, t.fb_image, t.fb_memory, 0);

        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = t.fb_image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = t.format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device_, &vci, nullptr, &t.fb_view);
        t.fb_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    TransitionImageLayout(cmd_, t.image, t.current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    t.current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    TransitionImageLayout(cmd_, t.fb_image, t.fb_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    t.fb_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {t.width, t.height, 1};
    vkCmdCopyImage(cmd_, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   t.fb_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    TransitionImageLayout(cmd_, t.fb_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    t.fb_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return GetTargetSwizzleView(t, true, xbox_format);
}

bool VulkanBackend::DepthCopy(const State& s) {
    TextureDesc d;
    if (!s.rt.header || !s.textures[0] || !Describe(s.textures[0], d) || Format(d.format).depth || d.cube || d.depth != 1) {
        return false;
    }
    uint32_t gw = 0, gh = 0;
    SurfaceSize(s.rt, gw, gh);
    auto di = targets_.find(SizedTargetKey(mem::VirtualFromPhysical(s.rt.data), true, gw, gh));
    auto si = targets_.find(SizedTargetKey(d.data, true, d.width, d.height));
    if (di == targets_.end() || si == targets_.end() || di == si) return false;

    VkTarget& src = *si->second;
    VkTarget& dst = *di->second;
    EndRendering();
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    TransitionImageLayout(cmd_, src.image, src.current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, aspect);
    src.current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    TransitionImageLayout(cmd_, dst.image, dst.current_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, aspect);
    dst.current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
    region.extent = {std::min(src.width, dst.width), std::min(src.height, dst.height), 1};
    vkCmdCopyImage(cmd_, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    dst.drawn = true;
    return true;
}

void VulkanBackend::CopyCubeTargets(VkTexResource& tex, const TextureDesc& d) {
    if (tex.format != color_target_format_ || tex.cube_faces_frame == presents_ + 1) return;
    tex.cube_faces_frame = presents_ + 1;
    uint32_t face_stride = FaceSize(d);
    for (uint32_t f = 0; f < 6; f++) {
        uint32_t face_va = d.data + f * face_stride;
        auto it = targets_.find(TargetMapKey(face_va, false));
        if (it == targets_.end()) continue;
        VkTarget& t = *it->second;
        if (t.depth || !t.drawn || t.gw != d.width || t.gh != d.height) continue;

        EndRendering();
        TransitionImageLayout(cmd_, t.image, t.current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              VK_IMAGE_ASPECT_COLOR_BIT);
        t.current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        TransitionImageLayout(cmd_, tex.image, tex.current_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_IMAGE_ASPECT_COLOR_BIT);
        tex.current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, f, 1};
        region.extent = {d.width, d.height, 1};
        vkCmdCopyImage(cmd_, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
    if (tex.current_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        TransitionImageLayout(cmd_, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        tex.current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
}

void VulkanBackend::BindStageTexture(const State& s, uint32_t stage, VkTarget* bound_rt, VkTarget* bound_ds,
                                     StageReads& reads) {
    TexInfo& info = reads.info[stage];
    info = {};
    reads.rt[stage] = false;
    reads.size[stage][0] = 0;
    reads.size[stage][1] = 0;
    reads.desc_w[stage] = 0;
    reads.desc_h[stage] = 0;
    reads.view[stage] = VK_NULL_HANDLE;
    reads.levels[stage] = 1;

    uint32_t header = s.textures[stage];
    if (!header) return;

    // Fast per-frame memo for normal guest textures (non-RT, non-cube, non-P8, non-depth)
    StageMemoKey mkey{header, s.palettes[stage], kernel::R32(header + 12), kernel::R32(header + 4),
                      kernel::R32(header + 16)};
    auto mit = stage_memo_.find(mkey);
    if (mit != stage_memo_.end()) {
        const StageMemoVal& mv = mit->second;
        reads.view[stage] = mv.view;
        reads.levels[stage] = mv.levels;
        reads.desc_w[stage] = mv.desc_w;
        reads.desc_h[stage] = mv.desc_h;
        info = mv.info;
        return;
    }

    TextureDesc desc;
    if (!Describe(header, desc) || !desc.data) return;

    const FormatInfo& fi = Format(desc.format);
    info.kind = TextureKind(desc);
    info.rect = desc.linear ? 1 : 0;
    reads.desc_w[stage] = desc.width;
    reads.desc_h[stage] = desc.height;

    // 1. Check if this texture refers to a GPU render target (color or depth)
    auto tit = targets_.find(SizedTargetKey(desc.data, fi.depth, desc.width, desc.height));
    if (tit == targets_.end() && !fi.depth && DepthBytesOrder(desc.format)) {
        tit = targets_.find(SizedTargetKey(desc.data, true, desc.width, desc.height));
    }
    if (tit == targets_.end() && fi.depth && desc.linear) {
        auto big = targets_.find(TargetMapKey(desc.data, true));
        if (big != targets_.end() && big->second->gw >= desc.width && big->second->gh >= desc.height) {
            tit = big;
            reads.size[stage][0] = big->second->gw;
            reads.size[stage][1] = big->second->gh;
        }
    }
    if (tit == targets_.end() && !fi.depth && desc.linear) {
        auto big = targets_.find(TargetMapKey(desc.data, false));
        if (big != targets_.end() && big->second->gw >= desc.width && big->second->gh >= desc.height) {
            tit = big;
        }
    }
    if (tit != targets_.end() && !fi.depth && !tit->second->depth && desc.linear &&
        (tit->second->gw > desc.width || tit->second->gh > desc.height) &&
        tit->second->gw >= desc.width && tit->second->gh >= desc.height) {
        reads.size[stage][0] = tit->second->gw;
        reads.size[stage][1] = tit->second->gh;
    }

    if (tit != targets_.end() && !desc.cube && desc.depth == 1 && !fi.compressed) {
        VkTarget& t = *tit->second;
        if (&t == bound_ds) return;  // cannot sample depth while bound as active depth attachment
        reads.rt[stage] = true;
        info.kind = kTex2D;
        if (NoAlphaFormat(desc.format)) info.flags |= kTexOpaque;

        if (!t.depth && LatchCpuWrite(t)) {
            Surface su{};
            su.header = header;
            su.data = desc.data;
            UploadTarget(t, su);
        }

        if (t.depth) {
            DepthReadInfo(desc.format, info);
            if (t.current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                EndRendering();
                TransitionImageLayout(cmd_, t.image, t.current_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                t.current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            reads.view[stage] = t.depth_sample_view;
            reads.levels[stage] = 1;
            return;
        }

        if (&t == bound_rt) {
            reads.view[stage] = GetFeedbackView(t, desc.format);
            reads.levels[stage] = 1;
            return;
        }

        if (t.current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            EndRendering();
            TransitionImageLayout(cmd_, t.image, t.current_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_IMAGE_ASPECT_COLOR_BIT);
            t.current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        reads.view[stage] = GetTargetSwizzleView(t, false, desc.format);
        reads.levels[stage] = 1;
        return;
    }

    // 2. Guest memory texture
    uint32_t colours[256] = {};
    uint32_t pal_va = 0;
    uint64_t pal_hash = 0;
    if (desc.format == kFmtP8 && s.palettes[stage]) {
        uint32_t pheader = s.palettes[stage];
        pal_va = mem::VirtualFromPhysical(kernel::R32(pheader + 4));
        uint32_t size_code = kernel::R32(pheader) >> 30;
        size_t bytes = (256u >> size_code) * sizeof(uint32_t);
        if (const void* pptr = kernel::HostPtr(pal_va)) {
            std::memcpy(colours, pptr, bytes);
            pal_hash = Hash(colours, sizeof(colours));
        }
    }

    uint64_t key = (uint64_t(pal_va) << 32) | desc.data;
    auto it = textures_.find(key);
    VkTexResource* tex = nullptr;
    bool same = false;
    if (it != textures_.end()) {
        tex = it->second.get();
        same = tex->image != VK_NULL_HANDLE &&
               tex->d.format == desc.format && tex->d.width == desc.width && tex->d.height == desc.height &&
               tex->d.depth == desc.depth && tex->d.levels == desc.levels && tex->d.cube == desc.cube &&
               tex->d.pitch == desc.pitch;
    }

    if (!same) {
        if (tex) DestroyTextureResources(*tex);
        auto ntex = std::make_unique<VkTexResource>();
        ntex->d = desc;
        ntex->levels = desc.levels ? desc.levels : 1;

        bool can_hw_bc = has_bc_compression_ && ((desc.width & 3) == 0) && ((desc.height & 3) == 0);
        switch (fi.host) {
            case Host::BC1:
                ntex->format = can_hw_bc ? VK_FORMAT_BC1_RGBA_UNORM_BLOCK : VK_FORMAT_B8G8R8A8_UNORM;
                ntex->cpu_decoded_bc = !can_hw_bc;
                break;
            case Host::BC2:
                ntex->format = can_hw_bc ? VK_FORMAT_BC2_UNORM_BLOCK : VK_FORMAT_B8G8R8A8_UNORM;
                ntex->cpu_decoded_bc = !can_hw_bc;
                break;
            case Host::BC3:
                ntex->format = can_hw_bc ? VK_FORMAT_BC3_UNORM_BLOCK : VK_FORMAT_B8G8R8A8_UNORM;
                ntex->cpu_decoded_bc = !can_hw_bc;
                break;
            case Host::R32F:
                ntex->format = VK_FORMAT_R32_SFLOAT;
                break;
            default:
                ntex->format = VK_FORMAT_B8G8R8A8_UNORM;
                break;
        }

        // Clamp mip levels to valid max for dimensions
        uint32_t max_dim = std::max({desc.width, desc.height, desc.depth});
        uint32_t max_levels = 1;
        while ((1u << max_levels) <= max_dim) max_levels++;
        if (ntex->levels > max_levels) ntex->levels = max_levels;

        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = (desc.depth > 1) ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
        ici.format = ntex->format;
        ici.extent = {desc.width, desc.height, desc.depth};
        ici.mipLevels = ntex->levels;
        ici.arrayLayers = desc.cube ? 6 : 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (desc.cube) ici.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;

        VkResult cr = vkCreateImage(device_, &ici, nullptr, &ntex->image);
        if (cr != VK_SUCCESS) {
            LOGE("vulkan: vkCreateImage failed (%d) for tex %08X fmt=%u %ux%ux%u lvls=%u cube=%d",
                 cr, desc.data, ntex->format, desc.width, desc.height, desc.depth, ntex->levels, desc.cube);
            return;
        }

        VkMemoryRequirements reqs{};
        vkGetImageMemoryRequirements(device_, ntex->image, &reqs);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = reqs.size;
        mai.memoryTypeIndex = FindMemoryType(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (vkAllocateMemory(device_, &mai, nullptr, &ntex->memory) != VK_SUCCESS) {
            vkDestroyImage(device_, ntex->image, nullptr);
            return;
        }
        vkBindImageMemory(device_, ntex->image, ntex->memory, 0);

        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = ntex->image;
        vci.viewType = desc.cube ? VK_IMAGE_VIEW_TYPE_CUBE
                                 : (desc.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D);
        vci.format = ntex->format;
        vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vci.subresourceRange.levelCount = ntex->levels;
        vci.subresourceRange.layerCount = desc.cube ? 6 : 1;
        vkCreateImageView(device_, &vci, nullptr, &ntex->view);

        tex = ntex.get();
        textures_[key] = std::move(ntex);
    }

    // Content change check once per frame (or on create / palette change)
    if (tex->frame != presents_ + 1 || !same || tex->palette_hash != pal_hash) {
        tex->frame = presents_ + 1;
        tex->palette_hash = pal_hash;
        uint32_t total = TotalSize(desc);
        uint64_t sig = SurfaceSig(desc.data, total) ^ DirtyEpoch(desc.data) ^ pal_hash;
        if (sig != tex->sig || !same) {
            tex->sig = sig;
            const uint8_t* guest_ptr = static_cast<const uint8_t*>(kernel::HostPtr(desc.data));
            if (guest_ptr) {
                EndRendering();
                TransitionImageLayout(cmd_, tex->image, tex->current_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      VK_IMAGE_ASPECT_COLOR_BIT);
                tex->current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

                uint32_t faces = desc.cube ? 6 : 1;
                std::vector<uint8_t> decoded, expanded;
                for (uint32_t f = 0; f < faces; f++) {
                    for (uint32_t l = 0; l < tex->levels; l++) {
                        uint32_t row_pitch = 0;
                        DecodeLevel(desc, l, f, guest_ptr, pal_va ? colours : nullptr, decoded, row_pitch);
                        uint32_t lw = desc.linear ? desc.width : std::max(desc.width >> l, 1u);
                        uint32_t lh = desc.linear ? desc.height : std::max(desc.height >> l, 1u);
                        uint32_t ld = desc.linear ? 1 : std::max(desc.depth >> l, 1u);

                        const std::vector<uint8_t>* src_vec = &decoded;
                        if (tex->cpu_decoded_bc && !decoded.empty()) {
                            DecodeBcBlocksToBgra(fi.host, lw, lh, decoded, row_pitch, expanded);
                            src_vec = &expanded;
                        }
                        if (src_vec->empty()) continue;

                        VkDeviceSize offset = 0;
                        uint8_t* dst = nullptr;
                        if (!CurStaging().Allocate(src_vec->size(), 256, offset, dst)) {
                            FlushAndResetResources();
                            CurStaging().Allocate(src_vec->size(), 256, offset, dst);
                        }
                        if (dst) {
                            std::memcpy(dst, src_vec->data(), src_vec->size());
                            VkBufferImageCopy copy_region{};
                            copy_region.bufferOffset = offset;
                            copy_region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                            copy_region.imageSubresource.mipLevel = l;
                            copy_region.imageSubresource.baseArrayLayer = f;
                            copy_region.imageSubresource.layerCount = 1;
                            copy_region.imageExtent = {lw, lh, ld};
                            vkCmdCopyBufferToImage(cmd_, CurStaging().buffer, tex->image,
                                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);
                        }
                    }
                }
                TransitionImageLayout(cmd_, tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
                tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        }
    }

    if (desc.cube && !fi.depth) {
        CopyCubeTargets(*tex, desc);
    }

    if (fi.depth) info.shadow = ShadowDepthKind(desc.format);
    reads.view[stage] = tex->view;
    reads.levels[stage] = tex->levels;

    if (!desc.cube && !fi.depth && desc.format != kFmtP8 && tex->view) {
        stage_memo_[mkey] = {tex->view, tex->levels, desc.width, desc.height, info};
    }
}

VkSampler VulkanBackend::GetStageSampler(const State& s, uint32_t stage, uint32_t levels, uint8_t shadow) {
    const auto& t = s.tss[stage];
    uint32_t mag = t[kTssMagFilter];
    uint32_t min = t[kTssMinFilter];
    uint32_t mip = t[kTssMipFilter];

    SamplerKey key{};
    key.addr_u = uint8_t(t[kTssAddressU] & 7);
    key.addr_v = uint8_t(t[kTssAddressV] & 7);
    key.addr_w = uint8_t(t[kTssAddressW] & 7);
    key.mag = (mag >= 2) ? 2 : 1;
    key.min = (min >= 2) ? 2 : 1;
    key.mip = uint8_t(levels > 1 ? (mip & 3) : 0);

    bool want_aniso = !shadow && has_anisotropy_ && levels > 1 &&
                      ((min == 3 || mag == 3) || (min >= 2 && mip != 0));
    uint32_t max_a = uint32_t(std::min(8.0f, device_properties_.limits.maxSamplerAnisotropy));
    uint32_t an = want_aniso ? std::clamp<uint32_t>(std::max<uint32_t>(t[kTssMaxAnisotropy], 4), 1, std::max(max_a, 1u)) : 1;
    key.aniso = uint8_t(an);
    key.shadow = shadow ? 1 : 0;
    key.shadow_cmp = shadow ? uint8_t(Cmp(s.rs[kRsShadowFunc]) - 1) : 0;

    uint32_t min_lod = std::min<uint32_t>(t[kTssMaxMipLevel], levels > 0 ? levels - 1 : 0);
    key.min_lod = uint8_t(min_lod);
    key.max_lod_inf = (key.mip != 0) ? 1 : 0;

    float bias = Bits(t[kTssMipLodBias]);
    if (!std::isfinite(bias)) bias = 0.0f;
    bias = std::clamp(bias, -15.0f, 15.0f);
    key.lod_bias_q8 = int16_t(std::lround(bias * 256.0f));
    key.border_white = (t[kTssBorderColor] & 0x00FFFFFFu) != 0 ? 1 : 0;

    auto it = samplers_.find(key);
    if (it != samplers_.end()) return it->second;

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.addressModeU = ToVkAddressMode(key.addr_u);
    sci.addressModeV = ToVkAddressMode(key.addr_v);
    sci.addressModeW = ToVkAddressMode(key.addr_w);
    sci.magFilter = (key.mag >= 2) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.minFilter = (key.min >= 2) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.mipmapMode = (key.mip == 2) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.mipLodBias = float(key.lod_bias_q8) / 256.0f;
    sci.minLod = float(key.min_lod);
    sci.maxLod = key.max_lod_inf ? VK_LOD_CLAMP_NONE : sci.minLod;
    sci.borderColor = key.border_white ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;

    if (key.aniso > 1 && !key.shadow) {
        sci.anisotropyEnable = VK_TRUE;
        sci.maxAnisotropy = float(key.aniso);
    }

    if (key.shadow) {
        sci.magFilter = (key.min >= 2 || key.mag >= 2) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        sci.minFilter = sci.magFilter;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.compareEnable = VK_TRUE;
        sci.compareOp = ToVkShadowCompareOp(s.rs[kRsShadowFunc]);
        sci.anisotropyEnable = VK_FALSE;
    }

    VkSampler smp = VK_NULL_HANDLE;
    vkCreateSampler(device_, &sci, nullptr, &smp);
    samplers_[key] = smp;
    return smp;
}

// ----------------------------------------------------------------------------
// Dynamic Rendering & Render Passes
// ----------------------------------------------------------------------------

void VulkanBackend::BeginRendering(VkTarget* rt, VkTarget* ds, bool clear_rt, uint32_t clear_color,
                                   bool clear_z, float z_val, bool clear_s, uint32_t s_val) {
    if (in_rendering_) {
        if (!clear_rt && !clear_z && !clear_s && current_rt_ == rt && current_ds_ == ds) {
            return;
        }
        EndRendering();
    }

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
        Color(clear_color, c);
        color_att.clearValue.color = {{c[0], c[1], c[2], c[3]}};
    }

    VkRenderingAttachmentInfo depth_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo stencil_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    if (ds) {
        TransitionImageLayout(cmd_, ds->image, ds->current_layout,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                              VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        ds->current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        float clamped_z = std::clamp(z_val, 0.0f, 1.0f);
        depth_att.imageView = ds->view;
        depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_att.loadOp = clear_z ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth_att.clearValue.depthStencil = {clamped_z, s_val & 0xFF};

        stencil_att.imageView = ds->view;
        stencil_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        stencil_att.loadOp = clear_s ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        stencil_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        stencil_att.clearValue.depthStencil = {clamped_z, s_val & 0xFF};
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
        ri.pStencilAttachment = &stencil_att;
    }

    vkCmdBeginRendering(cmd_, &ri);
    in_rendering_ = true;
    current_rt_ = rt;
    current_ds_ = ds;
    ResetCmdState();
}

void VulkanBackend::EndRendering() {
    if (in_rendering_) {
        vkCmdEndRendering(cmd_);
        in_rendering_ = false;
        current_rt_ = nullptr;
        current_ds_ = nullptr;
        ResetCmdState();
    }
}

void VulkanBackend::ResetCmdState() {
    cmd_state_valid_ = false;
    bound_pipe_ = VK_NULL_HANDLE;
    bound_dset_ = VK_NULL_HANDLE;
    bound_vc_off_ = UINT32_MAX;
    bound_dc_off_ = UINT32_MAX;
}

// ----------------------------------------------------------------------------
// Shaders & Pipelines
// ----------------------------------------------------------------------------

VkShaderModule VulkanBackend::GetOrCreateShader(const std::string& source, const char* entry,
                                                shaderc_shader_kind kind, uint64_t hash) {
    auto it = shader_modules_.find(hash);
    if (it != shader_modules_.end()) return it->second;

    std::vector<uint32_t> spv;
    auto dit = disk_shader_cache_.find(hash);
    if (dit != disk_shader_cache_.end()) {
        spv = dit->second;
    } else {
        auto result = compiler_->CompileGlslToSpv(source, kind, "xbox_shader", entry, *compile_options_);
        if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
            LOGE("vulkan: shader compile error (kind=%d): %s", int(kind), result.GetErrorMessage().c_str());
            shader_modules_[hash] = VK_NULL_HANDLE;
            return VK_NULL_HANDLE;
        }
        spv.assign(result.cbegin(), result.cend());
        SaveShaderBlob(hash, spv);
        g_shaders_compiled++;
    }

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * sizeof(uint32_t);
    smci.pCode = spv.data();

    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;

    shader_modules_[hash] = mod;
    return mod;
}

VkShaderModule VulkanBackend::EnsurePointGeometryShader(uint64_t& out_hash) {
    if (point_gs_mod_) {
        out_hash = point_gs_hash_;
        return point_gs_mod_;
    }
    std::string src = PointHlsl();
    point_gs_hash_ = Hash(src.data(), src.size(), 0x6E076E07ull);
    point_gs_mod_ = GetOrCreateShader(src, "main", shaderc_geometry_shader, point_gs_hash_);
    out_hash = point_gs_hash_;
    return point_gs_mod_;
}

VkPipeline VulkanBackend::GetOrCreatePipeline(const PipelineKey& key, VkShaderModule vs, VkShaderModule ps,
                                              VkShaderModule gs) {
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;

    VkPipelineShaderStageCreateInfo stages[3]{};
    uint32_t stage_count = 0;
    stages[stage_count].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[stage_count].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[stage_count].module = vs;
    stages[stage_count].pName = "main";
    stage_count++;

    if (gs) {
        stages[stage_count].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_count].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
        stages[stage_count].module = gs;
        stages[stage_count].pName = "main";
        stage_count++;
    }

    stages[stage_count].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[stage_count].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[stage_count].module = ps;
    stages[stage_count].pName = "main";
    stage_count++;

    uint32_t reg_count = 0;
    for (uint32_t r = 0; r < 16; r++) {
        if ((key.regs >> r) & 1u) reg_count++;
    }
    if (!reg_count) reg_count = 1;

    VkVertexInputBindingDescription bind_desc{};
    bind_desc.binding = 0;
    bind_desc.stride = reg_count * 16;
    bind_desc.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::vector<VkVertexInputAttributeDescription> attr_descs;
    uint32_t offset = 0;
    uint32_t loc = 0;
    for (uint32_t r = 0; r < 16; r++) {
        if ((key.regs >> r) & 1u) {
            VkVertexInputAttributeDescription attr{};
            attr.location = loc++;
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
    rs.depthClampEnable = phys_features_.depthClamp ? VK_TRUE : VK_FALSE;
    rs.rasterizerDiscardEnable = VK_FALSE;
    rs.polygonMode = has_wireframe_ ? key.polygon_mode : VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;              // dynamic
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;       // dynamic
    rs.depthBiasEnable = VK_TRUE;                 // dynamic
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkStencilOpState sop{};
    sop.failOp = static_cast<VkStencilOp>(key.stencil_fail);
    sop.depthFailOp = static_cast<VkStencilOp>(key.stencil_zfail);
    sop.passOp = static_cast<VkStencilOp>(key.stencil_pass);
    sop.compareOp = static_cast<VkCompareOp>(key.stencil_func);
    sop.compareMask = key.stencil_read_mask;
    sop.writeMask = key.stencil_write_mask;
    sop.reference = 0;  // dynamic

    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = key.depth_test ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = key.depth_write ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = static_cast<VkCompareOp>(key.depth_op);
    ds.stencilTestEnable = key.stencil_test ? VK_TRUE : VK_FALSE;
    ds.front = sop;
    ds.back = sop;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = key.blend_enable ? VK_TRUE : VK_FALSE;
    cba.srcColorBlendFactor = static_cast<VkBlendFactor>(key.src_color);
    cba.dstColorBlendFactor = static_cast<VkBlendFactor>(key.dst_color);
    cba.colorBlendOp = static_cast<VkBlendOp>(key.color_op);
    cba.srcAlphaBlendFactor = static_cast<VkBlendFactor>(key.src_alpha);
    cba.dstAlphaBlendFactor = static_cast<VkBlendFactor>(key.dst_alpha);
    cba.alphaBlendOp = static_cast<VkBlendOp>(key.alpha_op);
    cba.colorWriteMask = key.color_write_mask;

    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = (key.color_format != VK_FORMAT_UNDEFINED) ? 1 : 0;
    cb.pAttachments = (key.color_format != VK_FORMAT_UNDEFINED) ? &cba : nullptr;

    VkDynamicState dyn_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_CULL_MODE,
        VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS,
    };
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = static_cast<uint32_t>(std::size(dyn_states));
    dyn.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    if (key.color_format != VK_FORMAT_UNDEFINED) {
        ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &key.color_format;
    }
    ri.depthAttachmentFormat = key.depth_format;
    ri.stencilAttachmentFormat = key.depth_format;

    VkGraphicsPipelineCreateInfo pci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pci.pNext = &ri;
    pci.stageCount = stage_count;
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
    VkResult pipe_res = vkCreateGraphicsPipelines(device_, pipeline_cache_, 1, &pci, nullptr, &pipe);
    if (pipe_res != VK_SUCCESS) {
        LOGE("vulkan: vkCreateGraphicsPipelines failed: %d (colorFmt=%u depthFmt=%u topo=%u)",
             pipe_res, key.color_format, key.depth_format, key.topology);
        pipelines_[key] = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }

    pipelines_[key] = pipe;
    pipelines_since_save_++;
    return pipe;
}

// ----------------------------------------------------------------------------
// Backend Interface Implementation
// ----------------------------------------------------------------------------

void VulkanBackend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color,
                          float z, uint32_t stencil) {
    bool clear_rt = (flags & kClearTarget) != 0;
    bool clear_z = (flags & kClearZ) != 0;
    bool clear_s = (flags & kClearStencil) != 0;
    if (!clear_rt && !clear_z && !clear_s) return;

    VkTarget* rt = clear_rt ? EnsureTarget(s.rt, false) : nullptr;
    VkTarget* ds = (clear_z || clear_s) ? DepthTarget(s) : nullptr;
    if (!rt && !ds) return;

    if (rt && LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);

    auto build_rects = [&](uint32_t w, uint32_t h, std::vector<VkClearRect>& out) {
        out.clear();
        auto push = [&](int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
            x0 = std::clamp(x0, 0, int32_t(w));
            y0 = std::clamp(y0, 0, int32_t(h));
            x1 = std::clamp(x1, 0, int32_t(w));
            y1 = std::clamp(y1, 0, int32_t(h));
            if (x1 > x0 && y1 > y0) {
                VkClearRect cr{};
                cr.rect.offset = {x0, y0};
                cr.rect.extent = {uint32_t(x1 - x0), uint32_t(y1 - y0)};
                cr.baseArrayLayer = 0;
                cr.layerCount = 1;
                out.push_back(cr);
            }
        };
        if (count && rects) {
            for (uint32_t i = 0; i < count; i++) {
                int32_t r[4];
                std::memcpy(r, rects + size_t(i) * 16, 16);
                push(r[0] * int32_t(s.aa_x), r[1] * int32_t(s.aa_y), r[2] * int32_t(s.aa_x), r[3] * int32_t(s.aa_y));
            }
        } else {
            const auto& v = s.viewport;
            push(int32_t(v.x * s.aa_x), int32_t(v.y * s.aa_y),
                 int32_t((v.x + v.w) * s.aa_x), int32_t((v.y + v.h) * s.aa_y));
        }
    };

    float col[4];
    Color(color, col);
    float clamped_z = std::clamp(z, 0.0f, 1.0f);

    auto do_clear = [&](VkTarget* cur_rt, VkTarget* cur_ds) {
        uint32_t w = cur_rt ? cur_rt->width : cur_ds->width;
        uint32_t h = cur_rt ? cur_rt->height : cur_ds->height;
        std::vector<VkClearRect> clear_rects;
        build_rects(w, h, clear_rects);
        if (clear_rects.empty()) return;

        bool full = (clear_rects.size() == 1 &&
                     clear_rects[0].rect.offset.x == 0 && clear_rects[0].rect.offset.y == 0 &&
                     clear_rects[0].rect.extent.width == w && clear_rects[0].rect.extent.height == h);
        if (full && !in_rendering_) {
            BeginRendering(cur_rt, cur_ds, cur_rt != nullptr, color,
                           cur_ds && clear_z, clamped_z, cur_ds && clear_s, stencil);
        } else {
            BeginRendering(cur_rt, cur_ds);
            VkClearAttachment atts[2]{};
            uint32_t att_count = 0;
            if (cur_rt) {
                atts[att_count].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                atts[att_count].colorAttachment = 0;
                atts[att_count].clearValue.color = {{col[0], col[1], col[2], col[3]}};
                att_count++;
            }
            if (cur_ds && (clear_z || clear_s)) {
                atts[att_count].aspectMask =
                    (clear_z ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (clear_s ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
                atts[att_count].clearValue.depthStencil = {clamped_z, stencil & 0xFF};
                att_count++;
            }
            if (att_count) {
                vkCmdClearAttachments(cmd_, att_count, atts, static_cast<uint32_t>(clear_rects.size()),
                                      clear_rects.data());
            }
        }
        if (cur_rt) cur_rt->drawn = true;
        if (cur_ds) cur_ds->drawn = true;
    };

    if (rt && ds && (rt->width != ds->width || rt->height != ds->height)) {
        do_clear(rt, nullptr);
        do_clear(nullptr, ds);
    } else {
        do_clear(rt, ds);
    }
}

void VulkanBackend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    if (const State* sprites = PointSpriteStages(s, prim)) {
        Draw(*sprites, prim, start, count, indices);
        return;
    }
    if (s.blank_format && s.textures[0] && ((kernel::R32(s.textures[0] + 12) >> 8) & 0xFF) == s.blank_format) {
        Clear(s, 0, nullptr, kClearTarget, 0xFF000000u, 0, 0);
        return;
    }
    if (DepthCopy(s)) return;

    DrawAdjust adjust;
    if (g_draw_filter) g_draw_filter(s, adjust);
    if (adjust.skip) return;

    Assembled& a = asm_;
    if (!Assemble(s, prim, start, count, indices, a)) return;
    if (a.draw_count == 0 && a.index_count == 0) return;

    // Resolve bound targets matching D3D12 rules
    bool want_depth = (s.rs[kRsZEnable] || s.rs[kRsStencilEnable]) && !DepthOnlySampled(s);
    bool shared = (s.rt.header || s.rt.data) && (s.zs.header || s.zs.data) && s.rt.data == s.zs.data;
    bool color_writes = SimpleState(s, kMColorWriteEnable) != 0;

    VkTarget* rt = (shared && want_depth && !color_writes) ? nullptr : EnsureTarget(s.rt, false);
    VkTarget* ds = (want_depth && !(shared && color_writes)) ? DepthTarget(s) : nullptr;
    if (rt && ds && (rt->width != ds->width || rt->height != ds->height)) ds = nullptr;
    if (!rt && !ds) return;

    // Ensure enough staging + descriptor pool space BEFORE uploading textures or starting render pass
    VkDeviceSize vb_bytes = a.vertices.size() * sizeof(float);
    VkDeviceSize ib_bytes = a.indices.size() * sizeof(uint32_t);
    EnsureFrameBudget(vb_bytes + ib_bytes + 8192, 1);

    if (rt && LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);

    // Prepare & upload stage textures / render target transitions OUTSIDE render pass when needed
    StageReads stages{};
    for (uint32_t i = 0; i < 4; i++) {
        BindStageTexture(s, i, rt, ds, stages);
    }

    // Re-check budget in case large texture uploads consumed staging buffer
    EnsureFrameBudget(vb_bytes + ib_bytes + 8192, 1);

    // Classify shaders & fast hash lookup (avoid HLSL string generation on cache hits!)
    bool is_prog = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
    bool is_points = (a.topology == Topology::Points);
    bool is_quad = (count <= kQuadVertices) && !s.rs[kRsZEnable] && !is_points;
    bool fixed_transform = !is_prog && !a.pretransformed;

    FixedKey fk{};
    if (is_prog) {
        if (!s.vs->hash) s.vs->hash = Hash(s.vs->program.data(), s.vs->program.size() * 4) | 1;
    } else {
        fk = MakeFixedKey(s);
    }

    uint64_t vkey_seed = is_prog ? (s.vs->hash ^ a.regs) : Hash(&s.vs_handle, 4, a.regs | kDeclarationSalt);
    uint64_t vkey = Hash(&a.decode, 8, vkey_seed);
    if (!is_prog && a.pretransformed) vkey ^= kPretransformedSalt;
    if (is_quad) vkey ^= kQuadSalt;
    if (!is_prog) vkey = Hash(&fk, sizeof(fk), vkey);

    uint64_t vs_hash = 0;
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    auto vit = shader_key_to_mod_.find(vkey);
    if (vit != shader_key_to_mod_.end()) {
        vs_hash = vit->second.hash;
        vs_mod = vit->second.mod;
    } else {
        std::string vs_hlsl = is_prog ? VertexProgramHlsl(s.vs->program, a.regs, a.decode)
                                      : FixedVertexHlsl(a.regs, a.pretransformed, a.decode, fk);
        if (is_quad) vs_hlsl = QuadHlsl(std::move(vs_hlsl));
        vs_hash = Hash(vs_hlsl.data(), vs_hlsl.size(), 0x56533133ull);
        vs_mod = GetOrCreateShader(vs_hlsl, "main", shaderc_vertex_shader, vs_hash);
        shader_key_to_mod_[vkey] = {vs_hash, vs_mod};
    }

    PixelKey pk = MakePixelKey(s, stages.info);
    pk.quad = is_quad ? 1 : 0;
    pk.wbuf = (s.rs[kRsZEnable] == 2 && ds) ? 1 : 0;
    uint64_t pkey = Hash(&pk, sizeof(pk)) ^ kPixelKeySalt;

    uint64_t ps_hash = 0;
    VkShaderModule ps_mod = VK_NULL_HANDLE;
    auto pit = shader_key_to_mod_.find(pkey);
    if (pit != shader_key_to_mod_.end()) {
        ps_hash = pit->second.hash;
        ps_mod = pit->second.mod;
    } else {
        std::string ps_hlsl = PixelHlsl(pk);
        ps_hash = Hash(ps_hlsl.data(), ps_hlsl.size(), 0x50533133ull);
        ps_mod = GetOrCreateShader(ps_hlsl, "main", shaderc_fragment_shader, ps_hash);
        shader_key_to_mod_[pkey] = {ps_hash, ps_mod};
    }

    if (!vs_mod || !ps_mod) return;

    VkShaderModule gs_mod = VK_NULL_HANDLE;
    uint64_t gs_hash = 0;
    if (is_points && has_geometry_shader_) {
        gs_mod = EnsurePointGeometryShader(gs_hash);
    }

    // Compute viewport, scissor & drawn extent
    uint32_t target_w = rt ? rt->width : ds->width;
    uint32_t target_h = rt ? rt->height : ds->height;
    uint32_t drawn_w = std::max(1u, target_w / std::max(s.aa_x, 1u));
    uint32_t drawn_h = std::max(1u, target_h / std::max(s.aa_y, 1u));

    float sx = float(target_w) / float(drawn_w);
    float sy = float(target_h) / float(drawn_h);
    int32_t x0 = int32_t(s.viewport.x * sx);
    int32_t y0 = int32_t(s.viewport.y * sy);
    int32_t x1 = int32_t((s.viewport.x + s.viewport.w) * sx);
    int32_t y1 = int32_t((s.viewport.y + s.viewport.h) * sy);
    if (s.scissor_count) {
        x0 = std::max(x0, int32_t(s.scissors[0] * sx));
        y0 = std::max(y0, int32_t(s.scissors[1] * sy));
        x1 = std::min(x1, int32_t(s.scissors[2] * sx));
        y1 = std::min(y1, int32_t(s.scissors[3] * sy));
    }
    x0 = std::clamp(x0, 0, int32_t(target_w));
    y0 = std::clamp(y0, 0, int32_t(target_h));
    x1 = std::clamp(x1, 0, int32_t(target_w));
    y1 = std::clamp(y1, 0, int32_t(target_h));
    if (x1 <= x0 || y1 <= y0) return;

    // Begin rendering pass (no-op if already rendering into the same rt & ds!)
    BeginRendering(rt, ds);

    // Build PipelineKey (with full blend, depth, stencil, fill mode)
    PipelineKey pkey_obj{};
    std::memset(&pkey_obj, 0, sizeof(pkey_obj));
    pkey_obj.vs_hash = vs_hash;
    pkey_obj.ps_hash = ps_hash;
    pkey_obj.gs_hash = gs_hash;
    pkey_obj.color_format = rt ? rt->format : VK_FORMAT_UNDEFINED;
    pkey_obj.depth_format = ds ? ds->format : VK_FORMAT_UNDEFINED;
    pkey_obj.regs = a.regs;
    pkey_obj.decode = a.decode;
    pkey_obj.polygon_mode = (!gs_mod && s.rs[kRsFillMode] == kFillWireframe) ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;

    switch (a.topology) {
        case Topology::Points: pkey_obj.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
        case Topology::Lines:
            pkey_obj.topology = a.strip ? VK_PRIMITIVE_TOPOLOGY_LINE_STRIP : VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
            break;
        case Topology::Triangles:
            pkey_obj.topology = a.strip ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            break;
    }

    pkey_obj.blend_enable = SimpleState(s, kMBlendEnable) != 0 ? 1 : 0;
    if (pkey_obj.blend_enable) {
        pkey_obj.src_color = uint8_t(ToVkBlendFactor(SimpleState(s, kMSrcBlend), false));
        pkey_obj.dst_color = uint8_t(ToVkBlendFactor(SimpleState(s, kMDestBlend), false));
        pkey_obj.color_op = uint8_t(ToVkBlendOp(SimpleState(s, kMBlendOp)));
        pkey_obj.src_alpha = uint8_t(ToVkBlendFactor(SimpleState(s, kMSrcBlend), true));
        pkey_obj.dst_alpha = uint8_t(ToVkBlendFactor(SimpleState(s, kMDestBlend), true));
        pkey_obj.alpha_op = uint8_t(ToVkBlendOp(SimpleState(s, kMBlendOp)));
    }

    uint32_t cw = SimpleState(s, kMColorWriteEnable);
    pkey_obj.color_write_mask =
        uint8_t(((cw >> 16) & 1) | (((cw >> 8) & 1) << 1) | ((cw & 1) << 2) | (((cw >> 24) & 1) << 3));

    bool depth_on = (ds != nullptr) && s.rs[kRsZEnable] && adjust.depth_test;
    pkey_obj.depth_test = depth_on ? 1 : 0;
    pkey_obj.depth_write = (depth_on && SimpleState(s, kMZWriteEnable)) ? 1 : 0;
    pkey_obj.depth_op = uint8_t(depth_on ? ToVkCompareOp(SimpleState(s, kMZFunc)) : VK_COMPARE_OP_ALWAYS);

    bool sten_on = (ds != nullptr) && (s.rs[kRsStencilEnable] != 0);
    pkey_obj.stencil_test = sten_on ? 1 : 0;
    if (sten_on) {
        pkey_obj.stencil_fail = uint8_t(ToVkStencilOp(s.rs[kRsStencilFail]));
        pkey_obj.stencil_zfail = uint8_t(ToVkStencilOp(SimpleState(s, kMStencilZFail)));
        pkey_obj.stencil_pass = uint8_t(ToVkStencilOp(SimpleState(s, kMStencilPass)));
        pkey_obj.stencil_func = uint8_t(ToVkCompareOp(SimpleState(s, kMStencilFunc)));
        pkey_obj.stencil_read_mask = uint8_t(SimpleState(s, kMStencilMask) & 0xFF);
        pkey_obj.stencil_write_mask = uint8_t(SimpleState(s, kMStencilWriteMask) & 0xFF);
    }

    VkPipeline pipe = GetOrCreatePipeline(pkey_obj, vs_mod, ps_mod, gs_mod);
    if (!pipe) return;
    if (!cmd_state_valid_ || bound_pipe_ != pipe) {
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        bound_pipe_ = pipe;
    }

    // Negative viewport height maps D3D NDC (+Y up) to Vulkan framebuffer (+Y down) with [0, 1] depth
    if (!cmd_state_valid_ || bound_vp_w_ != target_w || bound_vp_h_ != target_h) {
        VkViewport vp{};
        vp.x = 0.0f;
        vp.y = float(target_h);
        vp.width = float(target_w);
        vp.height = -float(target_h);
        vp.minDepth = 0.0f;
        vp.maxDepth = 1.0f;
        vkCmdSetViewport(cmd_, 0, 1, &vp);
        bound_vp_w_ = target_w;
        bound_vp_h_ = target_h;
    }

    if (!cmd_state_valid_ || bound_sc_x0_ != x0 || bound_sc_y0_ != y0 || bound_sc_x1_ != x1 || bound_sc_y1_ != y1) {
        VkRect2D sc{{x0, y0}, {uint32_t(x1 - x0), uint32_t(y1 - y0)}};
        vkCmdSetScissor(cmd_, 0, 1, &sc);
        bound_sc_x0_ = x0;
        bound_sc_y0_ = y0;
        bound_sc_x1_ = x1;
        bound_sc_y1_ = y1;
    }

    // Cull Mode & Front Face (matching D3D12 FrontCounterClockwise = (cull == kCullCw))
    VkCullModeFlags want_cull = VK_CULL_MODE_NONE;
    VkFrontFace want_ff = VK_FRONT_FACE_CLOCKWISE;
    if (!gs_mod) {
        uint32_t cull = s.rs[kRsCullMode];
        bool do_cull = (cull != 0) && (a.topology == Topology::Triangles);
        want_cull = do_cull ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
        want_ff = (cull == kCullCw) ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    }
    if (!cmd_state_valid_ || bound_cull_ != want_cull) {
        vkCmdSetCullMode(cmd_, want_cull);
        bound_cull_ = want_cull;
    }
    if (!cmd_state_valid_ || bound_front_face_ != want_ff) {
        vkCmdSetFrontFace(cmd_, want_ff);
        bound_front_face_ = want_ff;
    }

    // Polygon Offset / Depth Bias (float bits decoded properly via Bits()!)
    int32_t zbias_units = 0;
    float zslope = 0.0f;
    if (a.topology == Topology::Triangles && SimpleState(s, kMSolidOffsetEnable)) {
        zbias_units = int32_t(std::lround(Bits(SimpleState(s, kMDepthOffset)) * kDepth24Max / s.zscale));
        zslope = Bits(SimpleState(s, kMSlopeScale));
    }
    zbias_units += adjust.depth_bias;
    float want_bias_u = pk.wbuf ? 0.0f : float(zbias_units);
    float want_bias_s = pk.wbuf ? 0.0f : zslope;
    if (!cmd_state_valid_ || bound_bias_units_ != want_bias_u || bound_bias_slope_ != want_bias_s) {
        vkCmdSetDepthBias(cmd_, want_bias_u, 0.0f, want_bias_s);
        bound_bias_units_ = want_bias_u;
        bound_bias_slope_ = want_bias_s;
    }

    // Stencil ref & blend factor constants
    uint32_t want_sref = SimpleState(s, kMStencilRef) & 0xFF;
    if (!cmd_state_valid_ || bound_stencil_ref_ != want_sref) {
        vkCmdSetStencilReference(cmd_, VK_STENCIL_FACE_FRONT_AND_BACK, want_sref);
        bound_stencil_ref_ = want_sref;
    }
    float bf[4];
    BlendFactorColor(s, bf);
    if (!cmd_state_valid_ || std::memcmp(bound_blend_const_, bf, sizeof(bf)) != 0) {
        vkCmdSetBlendConstants(cmd_, bf);
        std::memcpy(bound_blend_const_, bf, sizeof(bf));
    }
    cmd_state_valid_ = true;

    // Populate DrawConstants (exact D3D12 parity)
    DrawConstants c{};
    c.surf[0] = float(drawn_w);
    c.surf[1] = float(drawn_h);
    c.surf[2] = 1.0f / s.zscale;
    c.surf[3] = is_points ? float(std::max(s.aa_y, 1u)) : 0.0f;

    FillFogConstants(s, is_prog, c);
    Color(s.rs[kRsFogColor], c.fog_color);

    c.misc[0] = float(SimpleState(s, kMAlphaRef) & 0xFF);
    c.misc[1] = SimpleState(s, kMAlphaTestEnable) ? float(Cmp(SimpleState(s, kMAlphaFunc)) - 1) : kAlphaTestAlways;
    c.misc[2] = float(Cmp(s.rs[kRsShadowFunc]) - 1);
    c.misc[3] = s.rs[kRsSpecularEnable] ? 1.0f : 0.0f;

    for (int i = 0; i < 8; i++) {
        Color(SimpleState(s, kMPsConstant0 + i * 4), c.pc[i * 2]);
        Color(SimpleState(s, kMPsConstant1 + i * 4), c.pc[i * 2 + 1]);
    }
    Color(SimpleState(s, kMPsFinalConstant0), c.pc[16]);
    Color(SimpleState(s, kMPsFinalConstant1), c.pc[17]);
    Color(s.rs[kRsTextureFactor], c.tfactor);

    for (int i = 0; i < 4; i++) {
        if (stages.desc_w[i] || stages.desc_h[i]) {
            uint32_t w = stages.size[i][0] ? stages.size[i][0] : stages.desc_w[i];
            uint32_t h = stages.size[i][1] ? stages.size[i][1] : stages.desc_h[i];
            c.texsize[i][0] = float(w);
            c.texsize[i][1] = float(h);
            if (stages.rt[i] && w && h) {
                c.texsize[i][2] = -0.5f / float(w);
                c.texsize[i][3] = -0.5f / float(h);
            }
        }
        const auto& t = s.tss[i];
        c.bump[i][0] = Bits(t[kTssBumpEnvMat00]);
        c.bump[i][1] = Bits(t[kTssBumpEnvMat01]);
        c.bump[i][2] = Bits(t[kTssBumpEnvMat10]);
        c.bump[i][3] = Bits(t[kTssBumpEnvMat11]);
        c.bumpl[i][0] = Bits(t[kTssBumpEnvLScale]);
        c.bumpl[i][1] = Bits(t[kTssBumpEnvLOffset]);
    }

    if (fixed_transform) {
        FillTransformConstants(s, drawn_w, drawn_h, c);
        FillLightConstants(s, fk, c);
    }

    c.wdepth[0] = float(zbias_units) * s.zscale / kDepth24Max;
    c.wdepth[1] = zslope;
    c.wdepth[2] = 1.0f / (s.zscale + 1.0f);
    c.wdepth[3] = is_prog ? 1.0f : s.zscale * s.inv_wfar;

    c.hud[0] = 1.0f;
    c.hud[1] = float(drawn_w) * 0.5f;
    c.hud[2] = DepthTested(s) ? 1.0f : 0.0f;
    c.hud[3] = pk.wbuf ? 1.0f : 0.0f;

    c.pts[0] = s.rs[kRsPointSpriteEnable] ? 1.0f : 0.0f;
    c.pts[1] = Bits(s.rs[kRsPointSizeMin]);
    c.pts[2] = Bits(s.rs[kRsPointSizeMax]);
    c.pts[3] = Bits(s.rs[kRsPointSize]);

    // Upload UBOs (deduplicated within current staging epoch)
    StagingBuffer& st = CurStaging();
    FrameSlot& fr = CurFrame();

    VkDeviceSize vc_offset = 0;
    if (vsc_last_valid_ && std::memcmp(vsc_last_.data(), s.vsc.data(), sizeof(s.vsc)) == 0) {
        vc_offset = vsc_last_offset_;
    } else {
        uint8_t* vc_dst = nullptr;
        if (!st.Allocate(sizeof(s.vsc), ubo_align_, vc_offset, vc_dst)) return;
        std::memcpy(vc_dst, s.vsc.data(), sizeof(s.vsc));
        vsc_last_ = s.vsc;
        vsc_last_offset_ = vc_offset;
        vsc_last_valid_ = true;
    }

    VkDeviceSize dc_offset = 0;
    if (dc_last_valid_ && std::memcmp(&dc_last_, &c, sizeof(c)) == 0) {
        dc_offset = dc_last_offset_;
    } else {
        uint8_t* dc_dst = nullptr;
        if (!st.Allocate(sizeof(DrawConstants), ubo_align_, dc_offset, dc_dst)) return;
        std::memcpy(dc_dst, &c, sizeof(DrawConstants));
        dc_last_ = c;
        dc_last_offset_ = dc_offset;
        dc_last_valid_ = true;
    }

    // Upload vertex & index buffers
    VkDeviceSize vb_offset = 0;
    uint8_t* vb_dst = nullptr;
    if (vb_bytes > 0) {
        if (!st.Allocate(vb_bytes, 16, vb_offset, vb_dst)) return;
        std::memcpy(vb_dst, a.vertices.data(), vb_bytes);
        VkBuffer vb = st.buffer;
        vkCmdBindVertexBuffers(cmd_, 0, 1, &vb, &vb_offset);
    }

    VkDeviceSize ib_offset = 0;
    uint8_t* ib_dst = nullptr;
    if (ib_bytes > 0) {
        if (!st.Allocate(ib_bytes, 16, ib_offset, ib_dst)) return;
        std::memcpy(ib_dst, a.indices.data(), ib_bytes);
        vkCmdBindIndexBuffer(cmd_, st.buffer, ib_offset, VK_INDEX_TYPE_UINT32);
    }

    // Resolve stage views & samplers and look up / allocate cached descriptor set for this frame
    DescSetKey dkey{};
    for (uint32_t i = 0; i < 4; i++) {
        VkImageView view = stages.view[i];
        if (!view) {
            if (stages.info[i].shadow) view = dummy_depth_view_;
            else if (stages.info[i].kind == kTexCube) view = dummy_cube_view_;
            else if (stages.info[i].kind == kTex3D) view = dummy_3d_view_;
            else view = dummy_2d_view_;
        }
        dkey.views[i] = view;
        dkey.samplers[i] = GetStageSampler(s, i, stages.levels[i], stages.info[i].shadow);
    }

    VkDescriptorSet dset = VK_NULL_HANDLE;
    auto dit = fr.dset_cache.find(dkey);
    if (dit != fr.dset_cache.end()) {
        dset = dit->second;
    } else {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = fr.desc_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &desc_layout_;
        VkResult dres = vkAllocateDescriptorSets(device_, &dsai, &dset);
        if (dres != VK_SUCCESS) {
            LOGE("vulkan: vkAllocateDescriptorSets failed (%d) used=%u", dres, fr.desc_sets_used);
            return;
        }
        fr.desc_sets_used++;

        VkDescriptorBufferInfo b0_info{st.buffer, 0, sizeof(s.vsc)};
        VkDescriptorBufferInfo b1_info{st.buffer, 0, sizeof(DrawConstants)};

        VkWriteDescriptorSet writes[10]{};
        uint32_t wcount = 0;
        writes[wcount++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0, 0, 1,
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &b0_info, nullptr};
        writes[wcount++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 1, 0, 1,
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &b1_info, nullptr};

        VkDescriptorImageInfo img_infos[4]{};
        VkDescriptorImageInfo smp_infos[4]{};
        for (uint32_t i = 0; i < 4; i++) {
            img_infos[i].imageView = dkey.views[i];
            img_infos[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            smp_infos[i].sampler = dkey.samplers[i];

            writes[wcount++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 2 + i, 0, 1,
                                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &img_infos[i], nullptr, nullptr};
            writes[wcount++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 6 + i, 0, 1,
                                VK_DESCRIPTOR_TYPE_SAMPLER, &smp_infos[i], nullptr, nullptr};
        }
        vkUpdateDescriptorSets(device_, wcount, writes, 0, nullptr);
        fr.dset_cache[dkey] = dset;
    }

    uint32_t vc_off32 = static_cast<uint32_t>(vc_offset);
    uint32_t dc_off32 = static_cast<uint32_t>(dc_offset);
    if (bound_dset_ != dset || bound_vc_off_ != vc_off32 || bound_dc_off_ != dc_off32) {
        uint32_t dyn_offsets[2] = {vc_off32, dc_off32};
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, 0, 1, &dset, 2, dyn_offsets);
        bound_dset_ = dset;
        bound_vc_off_ = vc_off32;
        bound_dc_off_ = dc_off32;
    }

    uint32_t vis_query = UINT32_MAX;
    if (s.simple[kMCountEnable >> 2] && fr.query_pool && fr.query_used < kMaxOcclusionQueries &&
        (a.index_count > 0 || a.draw_count > 0)) {
        vis_query = fr.query_used++;
        VkQueryControlFlags qflags = has_precise_occlusion_ ? VK_QUERY_CONTROL_PRECISE_BIT : 0;
        vkCmdBeginQuery(cmd_, fr.query_pool, vis_query, qflags);
    }

    if (a.index_count > 0) {
        vkCmdDrawIndexed(cmd_, a.index_count, 1, 0, a.base_vertex, 0);
    } else if (a.draw_count > 0) {
        vkCmdDraw(cmd_, a.draw_count, 1, 0, 0);
    }

    if (vis_query != UINT32_MAX) {
        vkCmdEndQuery(cmd_, fr.query_pool, vis_query);
        float spp = 1.0f;
        const VkTarget* qt = rt ? rt : ds;
        if (qt && qt->gw && qt->gh) {
            spp = float(qt->width) * float(qt->height) / (float(qt->gw) * float(qt->gh));
        }
        counted_queries_.push_back({next_submit_seq_, vis_query, spp, false, 0});
    }

    if (rt) rt->drawn = true;
    if (ds) ds->drawn = true;
    draws_in_period_++;
}

void VulkanBackend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects_va,
                         uint32_t dst_points_va) {
    VkTarget* s = FindTarget(src, false);
    if (!s || !s->drawn) {
        if (CopySurfaceMemory(src, dst, count, src_rects_va, dst_points_va)) {
            if (VkTarget* d = FindTarget(dst, false)) {
                UploadTarget(*d, dst);
            }
        }
        return;
    }

    VkTarget* d = EnsureTarget(dst, false);
    if (!d || s == d) return;

    EndRendering();
    TransitionImageLayout(cmd_, s->image, s->current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          VK_IMAGE_ASPECT_COLOR_BIT);
    s->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    TransitionImageLayout(cmd_, d->image, d->current_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_ASPECT_COLOR_BIT);
    d->current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

    bool listed = (count > 0 && src_rects_va != 0);
    uint32_t n = listed ? count : 1;
    for (uint32_t i = 0; i < n; i++) {
        int32_t sx0 = 0, sy0 = 0;
        int32_t sx1 = int32_t(std::min(s->width, d->width));
        int32_t sy1 = int32_t(std::min(s->height, d->height));
        int32_t dx = 0, dy = 0;
        if (listed) {
            uint32_t r = src_rects_va + i * 16;
            sx0 = int32_t(kernel::R32(r + 0));
            sy0 = int32_t(kernel::R32(r + 4));
            sx1 = int32_t(kernel::R32(r + 8));
            sy1 = int32_t(kernel::R32(r + 12));
            dx = sx0;
            dy = sy0;
            if (dst_points_va) {
                uint32_t p = dst_points_va + i * 8;
                dx = int32_t(kernel::R32(p + 0));
                dy = int32_t(kernel::R32(p + 4));
            }
        }
        sx0 = std::clamp(sx0, 0, int32_t(s->width));
        sy0 = std::clamp(sy0, 0, int32_t(s->height));
        sx1 = std::clamp(sx1, 0, int32_t(s->width));
        sy1 = std::clamp(sy1, 0, int32_t(s->height));
        if (sx1 <= sx0 || sy1 <= sy0 || dx < 0 || dy < 0 || dx >= int32_t(d->width) || dy >= int32_t(d->height))
            continue;
        uint32_t w = std::min(uint32_t(sx1 - sx0), d->width - uint32_t(dx));
        uint32_t h = std::min(uint32_t(sy1 - sy0), d->height - uint32_t(dy));
        if (!w || !h) continue;

        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.srcOffset = {sx0, sy0, 0};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstOffset = {dx, dy, 0};
        region.extent = {w, h, 1};
        vkCmdCopyImage(cmd_, s->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       d->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
    d->drawn = true;
}

void VulkanBackend::Present(const Surface& front) {
    EndRendering();

    VkTarget* t = EnsureTarget(front, false);
    if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);

    if (swapchain_ == VK_NULL_HANDLE && surface_ != VK_NULL_HANDLE) {
        CreateSwapchain();
    }

    uint32_t image_index = 0;
    bool has_swap = false;

    if (swapchain_ != VK_NULL_HANDLE && !swapchain_images_.empty()) {
        VkResult res = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX,
                                             image_available_semaphores_[sem_index_],
                                             VK_NULL_HANDLE, &image_index);
        if (res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR) {
            has_swap = true;
            if (t && t->image) {
                TransitionImageLayout(cmd_, swapchain_images_[image_index],
                                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      VK_IMAGE_ASPECT_COLOR_BIT);

                TransitionImageLayout(cmd_, t->image, t->current_layout,
                                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
                t->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

                int32_t dst_x0 = 0;
                int32_t dst_x1 = int32_t(swapchain_extent_.width);
                int32_t dst_y0 = 0;
                int32_t dst_y1 = int32_t(swapchain_extent_.height);

                static const bool stretch_full = [] {
                    const char* e = std::getenv("PGR2_STRETCH_FULL");
                    return e && *e == '1';
                }();

                if (!stretch_full && swapchain_extent_.height > 0) {
                    float target_aspect = 16.0f / 9.0f;
                    float screen_aspect = float(swapchain_extent_.width) / float(swapchain_extent_.height);
                    if (screen_aspect > target_aspect + 0.01f) {
                        int32_t view_w = int32_t(float(swapchain_extent_.height) * target_aspect);
                        int32_t x_pad = (int32_t(swapchain_extent_.width) - view_w) / 2;
                        dst_x0 = x_pad;
                        dst_x1 = x_pad + view_w;
                    }
                }

                // Clear pillarboxes to pure black so side margins never show undefined memory
                if (dst_x0 > 0 || dst_y0 > 0 || dst_x1 < int32_t(swapchain_extent_.width) ||
                    dst_y1 < int32_t(swapchain_extent_.height)) {
                    VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
                    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    vkCmdClearColorImage(cmd_, swapchain_images_[image_index],
                                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
                }

                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.srcOffsets[0] = {0, 0, 0};
                blit.srcOffsets[1] = {int32_t(t->width), int32_t(t->height), 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.dstOffsets[0] = {dst_x0, dst_y0, 0};
                blit.dstOffsets[1] = {dst_x1, dst_y1, 1};

                vkCmdBlitImage(cmd_, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               swapchain_images_[image_index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &blit, VK_FILTER_LINEAR);

                TransitionImageLayout(cmd_, swapchain_images_[image_index],
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                      VK_IMAGE_ASPECT_COLOR_BIT);
            }
        } else if (res == VK_ERROR_OUT_OF_DATE_KHR || res == VK_ERROR_SURFACE_LOST_KHR) {
            LOGI("vulkan: vkAcquireNextImageKHR returned %d, recreating swapchain...", res);
            DestroySwapchain();
            CreateSwapchain();
        } else {
            LOG_FIRST(10, "vulkan: vkAcquireNextImageKHR returned %d", res);
        }
    }

    if (t) t->drawn = false;

    vkEndCommandBuffer(cmd_);

    FrameSlot& submitted_frame = CurFrame();
    submitted_frame.submit_seq = next_submit_seq_++;
    submitted_frame.submitted = true;
    VkFence submit_fence = submitted_frame.fence;
    vkResetFences(device_, 1, &submit_fence);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (has_swap) {
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = &image_available_semaphores_[sem_index_];
        submit.pWaitDstStageMask = &wait_stage;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &render_finished_semaphores_[sem_index_];
    }
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd_;
    vkQueueSubmit(queue_, 1, &submit, submit_fence);

    if (has_swap) {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &render_finished_semaphores_[sem_index_];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain_;
        pi.pImageIndices = &image_index;
        VkResult pres_res = vkQueuePresentKHR(queue_, &pi);
        if (pres_res == VK_ERROR_OUT_OF_DATE_KHR || pres_res == VK_ERROR_SURFACE_LOST_KHR) {
            LOGI("vulkan: vkQueuePresentKHR returned %d, recreating swapchain...", pres_res);
            DestroySwapchain();
            CreateSwapchain();
        } else if (pres_res != VK_SUCCESS && pres_res != VK_SUBOPTIMAL_KHR) {
            LOG_FIRST(10, "vulkan: vkQueuePresentKHR returned %d", pres_res);
        }
        if (!swapchain_images_.empty()) {
            sem_index_ = (sem_index_ + 1) % swapchain_images_.size();
        }
    }

    presents_++;
    frame_index_++;
    frames_in_period_++;
    fence_polls_since_present_ = 0;

    // Advance to next in-flight frame slot so CPU overlaps recording frame N+1 with GPU rendering frame N
    cur_slot_ = (cur_slot_ + 1) % kFramesInFlight;
    FrameSlot& next = CurFrame();
    cmd_ = next.cmd;

    vkWaitForFences(device_, 1, &next.fence, VK_TRUE, UINT64_MAX);
    HarvestFrameQueries(next);
    DeliverReports();
    DrainGarbage(false);

    next.staging.Reset();
    vkResetDescriptorPool(device_, next.desc_pool, 0);
    next.desc_sets_used = 0;
    next.dset_cache.clear();
    stage_memo_.clear();
    vsc_last_valid_ = false;
    dc_last_valid_ = false;
    ResetCmdState();

    vkResetCommandBuffer(cmd_, 0);
    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd_, &begin_info);
    ResetFrameQueries(next);

    auto now = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(now - perf_last_log_).count();
    if (dt >= 5.0) {
        double fps = frames_in_period_ / dt;
        double avg_draws = frames_in_period_ ? double(draws_in_period_) / double(frames_in_period_) : 0.0;
        LOGI("vulkan: %.1f fps, %.0f draws/frame, %zu pipelines, %zu shaders, %zu textures, %zu targets",
             fps, avg_draws, pipelines_.size(), shader_modules_.size(), textures_.size(), targets_.size());
        frames_in_period_ = 0;
        draws_in_period_ = 0;
        perf_last_log_ = now;
        if (pipelines_since_save_ >= 16) {
            SavePipelineCache();
            pipelines_since_save_ = 0;
        }
    }
}

void VulkanBackend::Sync(uint32_t data_va, uint32_t size) {
    uint32_t va = mem::VirtualFromPhysical(data_va);
    auto it = targets_.find(TargetMapKey(va, false));
    if (it == targets_.end() || !it->second->drawn) return;
    VkTarget* t = it->second.get();

    EndRendering();
    VkDeviceSize bytes = VkDeviceSize(t->width) * t->height * 4;
    EnsureFrameBudget(bytes, 0);

    VkDeviceSize read_offset = 0;
    uint8_t* read_dst = nullptr;
    if (!CurStaging().Allocate(bytes, 256, read_offset, read_dst)) return;

    TransitionImageLayout(cmd_, t->image, t->current_layout,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    t->current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    VkBufferImageCopy region{};
    region.bufferOffset = read_offset;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {t->width, t->height, 1};
    vkCmdCopyImageToBuffer(cmd_, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           CurStaging().buffer, 1, &region);

    Flush();

    uint8_t* guest_ptr = static_cast<uint8_t*>(kernel::HostPtr(va));
    if (guest_ptr && read_dst) {
        uint32_t gpitch = GuestPitch(t->gw);
        uint32_t row_bytes = t->width * 4;
        for (uint32_t y = 0; y < t->height; y++) {
            uint8_t* row_out = guest_ptr + size_t(y) * gpitch;
            const uint8_t* row_in = read_dst + size_t(y) * row_bytes;
            if (size && size_t(y + 1) * gpitch > size) break;
            if (t->format == VK_FORMAT_R8G8B8A8_UNORM) {
                for (uint32_t x = 0; x < t->width; x++) {
                    row_out[x * 4 + 0] = row_in[x * 4 + 2];
                    row_out[x * 4 + 1] = row_in[x * 4 + 1];
                    row_out[x * 4 + 2] = row_in[x * 4 + 0];
                    row_out[x * 4 + 3] = row_in[x * 4 + 3];
                }
            } else {
                std::memcpy(row_out, row_in, row_bytes);
            }
        }
        t->epoch = DirtyEpoch(va);
        t->sig = SurfaceSig(va, t->bytes);
    }
    t->drawn = false;
}

void VulkanBackend::SyncLate(uint32_t data_va) { Sync(data_va, 0); }

void VulkanBackend::ResetFrameQueries(FrameSlot& f) {
    if (f.query_pool && f.query_reset_count > 0) {
        vkCmdResetQueryPool(f.cmd, f.query_pool, 0, f.query_reset_count);
        f.query_reset_count = 0;
    }
    f.query_used = 0;
}

void VulkanBackend::HarvestFrameQueries(FrameSlot& f) {
    if (!f.submitted) return;
    if (f.query_pool && f.query_used > 0) {
        std::vector<uint64_t> results(f.query_used, 0);
        VkResult qr = vkGetQueryPoolResults(
            device_, f.query_pool, 0, f.query_used,
            results.size() * sizeof(uint64_t), results.data(), sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (qr == VK_SUCCESS) {
            auto resolve_vec = [&](std::vector<QuerySample>& vec) {
                for (auto& q : vec) {
                    if (!q.resolved && q.submit_seq == f.submit_seq && q.index < results.size()) {
                        q.count = results[q.index];
                        q.resolved = true;
                    }
                }
            };
            resolve_vec(counted_queries_);
            for (auto& r : pending_reports_) resolve_vec(r.queries);
        }
        f.query_reset_count = std::max(f.query_reset_count, f.query_used);
    }
    if (f.submit_seq > completed_submit_seq_) {
        completed_submit_seq_ = f.submit_seq;
    }
    f.submitted = false;
    f.query_used = 0;
}

void VulkanBackend::PollSubmittedFrames() {
    bool harvested = false;
    for (uint32_t i = 0; i < kFramesInFlight; i++) {
        if (i != cur_slot_ && frames_[i].submitted) {
            if (vkGetFenceStatus(device_, frames_[i].fence) == VK_SUCCESS) {
                HarvestFrameQueries(frames_[i]);
                harvested = true;
            }
        }
    }
    if (harvested) DeliverReports();
}

void VulkanBackend::DeliverReports() {
    constexpr uint32_t kTime = 0, kTimeHigh = 4, kCount = 8, kStatus = 12;
    while (!pending_reports_.empty() && pending_reports_.front().submit_seq <= completed_submit_seq_) {
        const VisReport& r = pending_reports_.front();
        double pixels = 0.0;
        for (const auto& q : r.queries) {
            if (q.resolved && q.samples_per_pixel > 0.0f) {
                pixels += double(q.count) / double(q.samples_per_pixel);
            }
        }
        if (r.va && kernel::HostPtr(r.va)) {
            kernel::W32(r.va + kTime, uint32_t(presents_));
            kernel::W32(r.va + kTimeHigh, 0);
            kernel::W32(r.va + kCount, uint32_t(std::lround(pixels)));
            std::atomic_thread_fence(std::memory_order_release);
            kernel::W32(r.va + kStatus, 0);
        }
        pending_reports_.pop_front();
    }
}

void VulkanBackend::ClearReport() {
    counted_queries_.clear();
}

void VulkanBackend::GetReport(uint32_t report) {
    pending_reports_.push_back({report, counted_queries_, next_submit_seq_});
}

void VulkanBackend::Flush() {
    EndRendering();
    vkEndCommandBuffer(cmd_);

    FrameSlot& cur = CurFrame();
    cur.submit_seq = next_submit_seq_++;
    cur.submitted = true;
    VkFence f = cur.fence;
    vkResetFences(device_, 1, &f);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd_;
    vkQueueSubmit(queue_, 1, &submit, f);
    vkWaitForFences(device_, 1, &f, VK_TRUE, UINT64_MAX);

    // Waiting on cur's fence guarantees all earlier submissions on the graphics queue completed too.
    for (uint32_t i = 0; i < kFramesInFlight; i++) {
        if (i != cur_slot_ && frames_[i].submitted) {
            vkWaitForFences(device_, 1, &frames_[i].fence, VK_TRUE, UINT64_MAX);
            HarvestFrameQueries(frames_[i]);
        }
    }
    HarvestFrameQueries(cur);
    DeliverReports();
    fence_polls_since_present_ = 0;

    vkResetCommandBuffer(cmd_, 0);
    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd_, &begin_info);
    ResetFrameQueries(cur);
}

void VulkanBackend::Kick() {
    PollSubmittedFrames();
    // Avoid stalling the 2-frames-in-flight pipeline on a single per-frame visibility fence:
    // normal frames deliver reports asynchronously on the next Present(). Only flush when the
    // guest polls repeatedly without presenting (e.g. blocking teardown waits).
    if (!pending_reports_.empty() && ++fence_polls_since_present_ >= 4) {
        Flush();
    }
}

uint32_t VulkanBackend::Fence() {
    if (!pending_reports_.empty()) {
        PollSubmittedFrames();
        if (!pending_reports_.empty() && ++fence_polls_since_present_ >= 4) {
            bool need_flush = false;
            for (const auto& r : pending_reports_) {
                if (r.submit_seq >= next_submit_seq_) {
                    need_flush = true;
                    break;
                }
            }
            if (need_flush) {
                Flush();
            } else {
                for (uint32_t i = 0; i < kFramesInFlight; i++) {
                    if (i != cur_slot_ && frames_[i].submitted) {
                        vkWaitForFences(device_, 1, &frames_[i].fence, VK_TRUE, UINT64_MAX);
                        HarvestFrameQueries(frames_[i]);
                    }
                }
                DeliverReports();
                fence_polls_since_present_ = 0;
            }
        }
    }
    return Backend::Fence();
}

void VulkanBackend::SetGamma(const uint8_t* ramp) { (void)ramp; }

}  // namespace

std::unique_ptr<Backend> CreateVulkanBackend() { return std::make_unique<VulkanBackend>(); }

void SetVulkanWindow(void* sdl_window) { g_vulkan_window = static_cast<SDL_Window*>(sdl_window); }

}  // namespace gpu
