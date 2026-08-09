#include "ParticleSystem.h"
#include <cstdlib>
#include <cmath>
#include <algorithm>

ParticleSystem::ParticleSystem() {
}

static float randRange(float lo, float hi) {
    return lo + static_cast<float>(rand()) / RAND_MAX * (hi - lo);
}

void ParticleSystem::spawnBurst(const cv::Point2f& origin, int count) {
    // Gold and white sparkle palette (BGR order)
    static const cv::Scalar palette[] = {
        cv::Scalar(60, 220, 255),   // gold
        cv::Scalar(180, 240, 255),  // pale gold
        cv::Scalar(255, 255, 255),  // white
        cv::Scalar(120, 200, 255)   // amber
    };
    const int paletteSize = 4;

    for (int i = 0; i < count; ++i) {
        Particle p;
        p.pos = origin;
        // Small random outward drift, with a gentle upward bias so sparkles
        // "float" a little like glitter dust
        float angle = randRange(0.0f, 6.2831853f);
        float speed = randRange(15.0f, 55.0f);
        p.vel = cv::Point2f(std::cos(angle) * speed, std::sin(angle) * speed - 20.0f);
        p.maxLife = randRange(0.35f, 0.75f);
        p.life = p.maxLife;
        p.size = randRange(1.5f, 3.5f);
        p.color = palette[rand() % paletteSize];
        m_particles.push_back(p);
    }
}

void ParticleSystem::update(float deltaSeconds) {
    for (auto& p : m_particles) {
        p.pos += p.vel * deltaSeconds;
        p.vel *= 0.94f; // gentle drag so sparkles slow down and hover
        p.life -= deltaSeconds;
    }

    m_particles.erase(
        std::remove_if(m_particles.begin(), m_particles.end(),
                        [](const Particle& p) { return p.life <= 0.0f; }),
        m_particles.end());
}

void ParticleSystem::render(cv::Mat& frame) const {
    if (frame.empty()) return;

    for (const auto& p : m_particles) {
        float t = p.life / p.maxLife; // 1.0 = just born, 0.0 = about to die
        if (t <= 0.0f) continue;

        // Dim the color toward black as it fades, and shrink slightly
        cv::Scalar drawColor = p.color * static_cast<double>(t);
        float radius = std::max(1.0f, p.size * t);

        cv::circle(frame, p.pos, static_cast<int>(radius), drawColor, -1, cv::LINE_AA);

        // A tiny bright core on the freshest particles gives a "twinkle" look
        if (t > 0.6f) {
            cv::circle(frame, p.pos, 1, cv::Scalar(255, 255, 255), -1, cv::LINE_AA);
        }
    }
}

void ParticleSystem::clear() {
    m_particles.clear();
}

size_t ParticleSystem::particleCount() const {
    return m_particles.size();
}
