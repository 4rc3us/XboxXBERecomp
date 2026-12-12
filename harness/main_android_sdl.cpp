#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <SDL3/SDL_vulkan.h>

#include <android/log.h>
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

    struct TouchPoint {
        float x = 0;
        float y = 0;
    };
    std::unordered_map<SDL_FingerID, TouchPoint> active_fingers;

    auto update_touch_inputs = [&]() {
        input::ClearTouchControls();
        for (const auto& [id, pt] : active_fingers) {
            float fx = pt.x;
            float fy = pt.y;

            // Left side (Steering & Navigation)
            if (fx < 0.38f) {
                if (fy < 0.32f) {
                    input::SetTouchControl(input::kUp, 1.0f);
                } else if (fy > 0.68f) {
                    input::SetTouchControl(input::kDown, 1.0f);
                } else {
                    if (fx < 0.19f) {
                        float intensity = std::clamp((0.19f - fx) / 0.15f, 0.5f, 1.0f);
                        input::SetTouchControl(input::kLeft, 1.0f);
                        input::SetTouchControl(input::kLSLeft, intensity);
                    } else {
                        float intensity = std::clamp((fx - 0.19f) / 0.15f, 0.5f, 1.0f);
                        input::SetTouchControl(input::kRight, 1.0f);
                        input::SetTouchControl(input::kLSRight, intensity);
                    }
                }
            }
            // Right side (Gas, Brake, Handbrake, A, B)
            else if (fx > 0.62f) {
                if (fy > 0.50f) {
                    if (fx > 0.80f) {
                        // Accelerate / Gas / Select
                        input::SetTouchControl(input::kRT, 1.0f);
                        input::SetTouchControl(input::kA, 1.0f);
                    } else {
                        // Brake / Reverse / X
                        input::SetTouchControl(input::kLT, 1.0f);
                        input::SetTouchControl(input::kX, 1.0f);
                    }
                } else {
                    if (fx > 0.80f) {
                        // Handbrake / Cancel / B
                        input::SetTouchControl(input::kB, 1.0f);
                    } else {
                        // Gear shift / Camera / Y
                        input::SetTouchControl(input::kY, 1.0f);
                        input::SetTouchControl(input::kWhite, 1.0f);
                    }
                }
            }
            // Center (Start / Pause / Confirm)
            else {
                if (fy < 0.35f) {
                    input::SetTouchControl(input::kStart, 1.0f);
                } else if (fy > 0.65f) {
                    input::SetTouchControl(input::kBack, 1.0f);
                } else {
                    input::SetTouchControl(input::kStart, 1.0f);
                    input::SetTouchControl(input::kA, 1.0f);
                }
            }
        }
    };

    while (running) {
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (event.type == SDL_EVENT_FINGER_DOWN || event.type == SDL_EVENT_FINGER_MOTION) {
                active_fingers[event.tfinger.fingerID] = {event.tfinger.x, event.tfinger.y};
                update_touch_inputs();
            } else if (event.type == SDL_EVENT_FINGER_UP || event.type == SDL_EVENT_FINGER_CANCELED) {
                active_fingers.erase(event.tfinger.fingerID);
                update_touch_inputs();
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
