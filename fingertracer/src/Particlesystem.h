#ifndef PARTICLE_SYSTEM_H
#define PARTICLE_SYSTEM_H

#include <opencv2/opencv.hpp>
#include <vector>

// A single sparkle/glitter particle
struct Particle {
    cv::Point2f pos;
    cv::Point2f vel;      // pixels per second
    float life;           // seconds remaining
    float maxLife;        // seconds, used to compute fade ratio
    float size;           // radius in pixels
    cv::Scalar color;     // base BGR color (full brightness)
};

// Spawns small gold/white sparkles along the drawing stroke and fades them out.
// NOTE: OpenCV has no built-in alpha blending for individual shapes, so "fading"
// here is approximated by dimming the drawn color toward black as life runs out
// (a true alpha blend would need a per-particle overlay + addWeighted, which is
// too slow for dozens of particles per frame at 30fps). This still reads as a
// glitter trail on screen, just without a soft transparent edge.
class ParticleSystem {
public:
    ParticleSystem();

    // Spawn a small burst of sparkles at a point (call this each time a new
    // stroke point is recorded, e.g. from main's canvas.addPoint hook)
    void spawnBurst(const cv::Point2f& origin, int count = 4);

    // Advance the simulation. deltaSeconds should be real elapsed time since
    // the last update (e.g. 1.0/fps)
    void update(float deltaSeconds);

    // Draw all live particles onto the frame
    void render(cv::Mat& frame) const;

    // Remove all particles instantly (e.g. on canvas clear)
    void clear();

    size_t particleCount() const;

private:
    std::vector<Particle> m_particles;
};

#endif // PARTICLE_SYSTEM_H
