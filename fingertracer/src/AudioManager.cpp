#include "AudioManager.h"
#include <windows.h>
#include <mmsystem.h>
#include <sstream>
#include <iostream>
#include <cstdlib>

#pragma comment(lib, "winmm.lib")

AudioManager::AudioManager()
    : m_isPlaying(false), m_isLoaded(false), m_alias("birthday_music") {
}

AudioManager::~AudioManager() {
    stop();
}

bool AudioManager::sendCommand(const std::string& cmd) const {
    MCIERROR err = mciSendStringA(cmd.c_str(), NULL, 0, NULL);
    if (err != 0) {
        char errText[256];
        mciGetErrorStringA(err, errText, sizeof(errText));
        std::cerr << "Audio Error: " << errText << " (cmd: " << cmd << ")" << std::endl;
        return false;
    }
    return true;
}

bool AudioManager::load(const std::string& filepath) {
    stop();

    std::stringstream openCmd;
    openCmd << "open \"" << filepath << "\" type mpegvideo alias " << m_alias;

    if (!sendCommand(openCmd.str())) {
        m_isLoaded = false;
        return false;
    }

    m_isLoaded = true;
    m_loadedPath = filepath;
    return true;
}

bool AudioManager::play(bool loop) {
    return playFrom(0, loop);
}

bool AudioManager::playFrom(long positionMs, bool loop) {
    if (!m_isLoaded) return false;

    std::stringstream playCmd;
    playCmd << "play " << m_alias << " from " << positionMs;
    if (loop) {
        playCmd << " repeat";
    }

    if (!sendCommand(playCmd.str())) {
        return false;
    }

    m_isPlaying = true;
    return true;
}

void AudioManager::pause() {
    if (m_isLoaded && m_isPlaying) {
        std::stringstream cmd;
        cmd << "pause " << m_alias;
        sendCommand(cmd.str());
        m_isPlaying = false;
    }
}

void AudioManager::resume() {
    if (m_isLoaded && !m_isPlaying) {
        std::stringstream cmd;
        cmd << "resume " << m_alias;
        if (sendCommand(cmd.str())) {
            m_isPlaying = true;
        }
    }
}

void AudioManager::stop() {
    if (m_isLoaded) {
        std::stringstream stopCmd;
        stopCmd << "stop " << m_alias;
        mciSendStringA(stopCmd.str().c_str(), NULL, 0, NULL);

        std::stringstream closeCmd;
        closeCmd << "close " << m_alias;
        mciSendStringA(closeCmd.str().c_str(), NULL, 0, NULL);
    }
    m_isPlaying = false;
    m_isLoaded = false;
}

bool AudioManager::isPlaying() const {
    return m_isPlaying;
}

bool AudioManager::isLoaded() const {
    return m_isLoaded;
}

long AudioManager::getPositionMs() const {
    if (!m_isLoaded) return 0;

    char buffer[128];
    std::stringstream cmd;
    cmd << "status " << m_alias << " position";
    MCIERROR err = mciSendStringA(cmd.str().c_str(), buffer, sizeof(buffer), NULL);
    if (err != 0) return 0;

    return std::atol(buffer);
}

long AudioManager::getDurationMs() const {
    if (!m_isLoaded) return 0;

    char buffer[128];
    std::stringstream cmd;
    cmd << "status " << m_alias << " length";
    MCIERROR err = mciSendStringA(cmd.str().c_str(), buffer, sizeof(buffer), NULL);
    if (err != 0) return 0;

    return std::atol(buffer);
}
