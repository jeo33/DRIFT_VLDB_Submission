#ifndef RABITQ_TEST_DATA_HPP
#define RABITQ_TEST_DATA_HPP

#include <cstddef>
#include <random>
#include <vector>

namespace rabitq_test {

class TestDataGenerator {
   public:
    static std::vector<float> GenerateRandomVector(
        size_t dim, float min = -1.0f, float max = 1.0f, unsigned int seed = 42
    );

    static std::vector<float> GenerateNormalizedVector(size_t dim, unsigned int seed = 42);

    static std::vector<std::vector<float>> GenerateRandomVectors(
        size_t num_vectors,
        size_t dim,
        float min = -1.0f,
        float max = 1.0f,
        unsigned int seed = 42
    );

    static std::vector<float> GenerateGaussianVector(
        size_t dim, float mean = 0.0f, float stddev = 1.0f, unsigned int seed = 42
    );

    static std::vector<float> GenerateSimpleVector(size_t dim);

    static std::vector<float> GenerateZeroVector(size_t dim);

    static std::vector<float> GenerateOnesVector(size_t dim);

    static std::vector<float> GenerateIncrementalVector(size_t dim);
};

}

#endif
