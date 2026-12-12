#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <SDL3/SDL_vulkan.h>

#include <android/log.h>
#include <jni.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "app/app.h"
#include "core/input.h"
#include "core/log.h"
#include "gpu/vulkan.h"
#include "image_symbols.h"
#include "kernel/disc.h"
#include "kernel/kernel.h"

#define TAG "PGR2"
#define ALOGI(...) do { __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__); LOGI(__VA_ARGS__); } while (0)
#define ALOGE(...) do { __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__); LOGE(__VA_ARGS__); } while (0)

static SDL_Window* g_window = nullptr;

namespace app {

Settings& Get() {
    static Settings s;
    return s;
}
void Load() {}
void Save() {}
void ApplyDisplay() {}
Mode Desktop() {
    int w = 2340, h = 1080;
    if (g_window) SDL_GetWindowSizeInPixels(g_window, &w, &h);
    return Mode{static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
}
Mode Output() { return Desktop(); }
float RenderScale(uint32_t) { return 1.0f; }
bool Widescreen() { return true; }
float FrameAspect() {
    const char* stretch = std::getenv("PGR2_STRETCH_FULL");
    if (stretch && *stretch == '1') {
        Mode m = Desktop();
        if (m.height != 0) return float(m.width) / float(m.height);
    }
    return 16.0f / 9.0f;
}
std::filesystem::path ExeDir() {
    static const std::filesystem::path dir = "/sdcard/pgr2";
    return dir;
}
int Instance() { return 0; }
void* Window() { return g_window; }
void Quit() {
    ALOGI("app::Quit called");
    logx::Flush();
    kernel::Shutdown(0);
}
bool OpenSplash() { return false; }
void SplashFirstFrame() {}
void CloseSplash() {}
void OpenGameWindow(bool) {}
bool StartHandover() { return false; }
bool HandingOver() { return false; }
void FinishHandover() {}

bool OverlayOpen() { return false; }
void ToggleOverlay() {}
void DrawOverlay() {}
bool OverlayKey(uint16_t) { return false; }
void DrawHud(double) {}
void FeedPad() {}
bool Paused() { return false; }
void* Monitor() { return nullptr; }
std::vector<std::string> Monitors() { return {"Internal Display"}; }
void LogSettings() {}
void LogSystem() {}

std::array<uint16_t, 2> DefaultKeys(int) { return {0, 0}; }
int8_t DefaultWheelButton(int) { return -1; }
const char* GearName(int) { return ""; }
std::string KeyToName(uint16_t) { return ""; }
uint16_t KeyFromName(const std::string&) { return 0; }

std::recursive_mutex& UiLock() {
    static std::recursive_mutex m;
    return m;
}

void Pace(uint32_t vblanks) {
    using clock = std::chrono::steady_clock;
    static clock::time_point next = clock::now();
    uint32_t fps = 60;
    if (vblanks >= 2) fps = 30;
    auto period = std::chrono::nanoseconds(1000000000LL / fps);
    auto now = clock::now();
    next += period;
    if (next < now - period) next = now;
    std::this_thread::sleep_until(next);
}

}  // namespace app

namespace {

std::string FindIsoPath() {
    const std::vector<std::string> candidates = {
        "/sdcard/Android/data/org.recomp.pgr2/files/pgr2.iso",
        "/sdcard/pgr2/pgr2.iso",
        "/sdcard/Download/pgr2.iso",
        "/data/local/tmp/pgr2/pgr2.iso",
        "pgr2.iso",
    };
    for (const auto& path : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) {
            ALOGI("Found game ISO at: %s", path.c_str());
            return path;
        }
    }
    const std::vector<std::string> xbe_candidates = {
        "/sdcard/Android/data/org.recomp.pgr2/files/assets/default.xbe",
        "/sdcard/pgr2/assets/default.xbe",
        "/data/local/tmp/pgr2/assets/default.xbe",
    };
    for (const auto& path : xbe_candidates) {
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) {
            ALOGI("Found game default.xbe at: %s", path.c_str());
            return path;
        }
    }
    return "";
}

}  // namespace

extern "C" JNIEXPORT void JNICALL
Java_org_recomp_pgr2_TouchControlsView_nativeSetTouchControls(JNIEnv* env, jclass, jfloatArray values) {
    if (!values) return;
    jsize len = env->GetArrayLength(values);
    if (len <= 0) return;
    jfloat buf[input::kControls]{};
    jsize n = std::min<jsize>(len, input::kControls);
    env->GetFloatArrayRegion(values, 0, n, buf);
    for (int i = 0; i < n; i++) {
        input::SetTouchControl(i, std::clamp(buf[i], 0.0f, 1.0f));
    }
    for (int i = n; i < input::kControls; i++) {
        input::SetTouchControl(i, 0.0f);
    }
}

extern "C" int SDL_main(int argc, char* argv[]) {
    ALOGI("PGR2 SDL_main starting on Android ARM64...");

    // Default settings for Android / mobile experience (native 30 fps race pacing = 100% real-time speed)
    setenv("PGR2_SKIP_INTRO", "1", 1);

    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO | SDL_INIT_GAMEPAD)) {
        ALOGE("SDL_Init failed: %s", SDL_GetError());
        return 1;
    }

    g_window = SDL_CreateWindow("Project Gotham Racing 2", 0, 0,
                                SDL_WINDOW_FULLSCREEN | SDL_WINDOW_VULKAN);
    if (!g_window) {
        ALOGE("SDL_CreateWindow failed: %s", SDL_GetError());
        return 1;
    }

    gpu::SetVulkanWindow(g_window);

    std::string run_dir = "/sdcard/pgr2";
    std::error_code ec;
    std::filesystem::create_directories(run_dir, ec);
    std::string hdd_dir = run_dir + "/hdd";
    std::filesystem::create_directories(hdd_dir, ec);

    logx::Init(run_dir + "/logs", "pgr2", false);
    ALOGI("Logs initialized at %s/logs", run_dir.c_str());

    app::Load();
    if (app::kGame.init) app::kGame.init();
    if (app::kGame.window) app::kGame.window(nullptr);

    std::string iso_path = FindIsoPath();
    if (iso_path.empty()) {
        ALOGE("Could not locate pgr2.iso or default.xbe! Looked in /sdcard/pgr2/ and /sdcard/Android/data/org.recomp.pgr2/files/");
        return 1;
    }

    std::vector<uint8_t> xbe;
    std::string game_path = iso_path;
    if (std::filesystem::is_regular_file(game_path)) {
        auto disc = std::make_unique<kernel::Disc>();
        std::string error;
        ALOGI("Mounting disc image: %s", game_path.c_str());
        if (!disc->Open(game_path, error) || !disc->Load(IMAGE_XBE, xbe)) {
            ALOGE("Failed to open disc or load %s: %s", IMAGE_XBE, error.c_str());
            return 1;
        }
        kernel::MountDisc(std::move(disc));
        game_path = std::filesystem::path(game_path).parent_path().string();
    } else {
        std::ifstream f(game_path + "/" + IMAGE_XBE, std::ios::binary);
        xbe.assign(std::istreambuf_iterator<char>(f), {});
    }

    input::Init();

    ALOGI("Booting PGR2 kernel...");
    if (!kernel::Boot(std::move(xbe), IMAGE_XBE, game_path, hdd_dir)) {
        ALOGE("kernel::Boot failed!");
        return 1;
    }

    ALOGI("PGR2 kernel booted, entering event loop...");
    bool running = true;
    SDL_Event event;

    while (running) {
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (event.type == SDL_EVENT_KEY_DOWN) {
                if (event.key.key == SDLK_RETURN || event.key.key == SDLK_SPACE) {
                    input::SetTouchControl(input::kStart, 1.0f);
                    input::SetTouchControl(input::kA, 1.0f);
                }
            } else if (event.type == SDL_EVENT_KEY_UP) {
                input::ClearTouchControls();
            }
        }
        SDL_Delay(16);
    }

    kernel::Shutdown(0);
    SDL_DestroyWindow(g_window);
    SDL_Quit();
    return 0;
}
