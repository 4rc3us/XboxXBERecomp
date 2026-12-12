// Audio output for SDL3 (AAudio / OpenSL ES on Android, PipeWire / PulseAudio on Linux)
#include "audio/audio.h"

#include <SDL3/SDL.h>
#include <vector>

namespace audio {

void StartOutput(std::function<void(float* out, uint32_t frames)> render) {
    SDL_AudioSpec spec{};
    spec.format = SDL_AUDIO_F32;
    spec.channels = 2;
    spec.freq = kRate;

    auto* callback_ptr = new std::function<void(float*, uint32_t)>(std::move(render));

    SDL_AudioStream* stream = SDL_OpenAudioDeviceStream(
        SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec,
        [](void* userdata, SDL_AudioStream* st, int additional_amount, int total_amount) {
            if (additional_amount > 0) {
                uint32_t frames = additional_amount / (sizeof(float) * 2);
                std::vector<float> buf(frames * 2);
                auto* cb = static_cast<std::function<void(float*, uint32_t)>*>(userdata);
                (*cb)(buf.data(), frames);
                SDL_PutAudioStreamData(st, buf.data(), static_cast<int>(buf.size() * sizeof(float)));
            }
        }, callback_ptr);

    if (stream) {
        SDL_ResumeAudioStreamDevice(stream);
    }
}

}  // namespace audio

