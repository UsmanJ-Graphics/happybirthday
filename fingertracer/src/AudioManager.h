#ifndef AUDIO_MANAGER_H
#define AUDIO_MANAGER_H

#include <string>

// Thin wrapper around the Windows MCI API for loading, previewing, seeking,
// and eventually trimming an audio file. MCI is used (rather than a full
// audio library) to keep the dependency footprint to just winmm.lib, which
// ships with Windows.
class AudioManager {
public:
    AudioManager();
    ~AudioManager();

    // Open an audio file (wav/mp3) without starting playback. Required before
    // querying duration or seeking.
    bool load(const std::string& filepath);

    // Start playing from the current position. If loop is true, repeats.
    bool play(bool loop = false);

    // Jump to a position (milliseconds) and start playing from there.
    bool playFrom(long positionMs, bool loop = false);

    void pause();
    void resume();

    // Stops playback and closes the device/file.
    void stop();

    bool isPlaying() const;
    bool isLoaded() const;

    // Current playback position in milliseconds (0 if not loaded).
    long getPositionMs() const;

    // Total duration of the loaded file in milliseconds (0 if not loaded).
    long getDurationMs() const;

private:
    bool m_isPlaying;
    bool m_isLoaded;
    std::string m_alias;
    std::string m_loadedPath;

    bool sendCommand(const std::string& cmd) const;
};

#endif // AUDIO_MANAGER_H
