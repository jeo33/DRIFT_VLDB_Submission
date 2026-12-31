#pragma once

#include <cblas.h>
#include <immintrin.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <eigen3/Eigen/Dense>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>
#include "common.h"
#include "faiss/faiss/utils/distances.h"
#include "platform_macros.h"

namespace tribase {

class CsvWriter {
   private:
    std::ofstream file_;
    std::string filename_;
    std::vector<std::string> headers_;
    bool hasData_ = false;
    bool isAppend_ = false;
    bool echo_ = false;

   public:
    CsvWriter() = default;
    CsvWriter(const std::string& filename, bool isAppend = true, bool echo = true)
        : filename_(filename), isAppend_(isAppend), echo_(echo) {
        if (isAppend && std::filesystem::exists(filename)) {
            file_.open(filename, std::ios::app);
        } else {
            file_.open(filename);
        }
        if (!file_.is_open()) {
            throw std::runtime_error("Failed to open file: " + filename);
        }
    }
    CsvWriter(const std::string& filename, const std::vector<std::string>& headers, bool isAppend = true, bool echo = true)
        : filename_(filename), headers_(headers), isAppend_(isAppend), echo_(echo) {
        if (isAppend && std::filesystem::exists(filename)) {
            file_.open(filename, std::ios::app);
            if (!file_.is_open()) {
                throw std::runtime_error("Failed to open file: " + filename);
            }
        } else {
            file_.open(filename);
            if (!file_.is_open()) {
                throw std::runtime_error("Failed to open file: " + filename);
            }
            for (size_t i = 0; i < headers.size(); ++i) {
                file_ << headers[i];
                if (i < headers.size() - 1) {
                    file_ << ",";
                }
            }
            file_ << std::endl;
        }
    }
    CsvWriter(const CsvWriter&) = delete;
    CsvWriter& operator=(const CsvWriter&) = delete;
    ~CsvWriter() {
        file_.close();
    }
    void setHeader(const std::vector<std::string>& headers) {
        headers_ = headers;
        for (size_t i = 0; i < headers.size(); ++i) {
            file_ << headers[i];
            if (i < headers.size() - 1) {
                file_ << ",";
            }
        }
        file_ << std::endl;
    }
    std::ofstream& getFile() {
        return file_;
    }
    template <typename T>
    CsvWriter& operator<<(const T& value) {
        if (file_) {
            if (hasData_) {
                file_ << ",";
                if (echo_) {
                    std::cout << ",";
                }
            }else{
                if(echo_){
                    std::cout << filename_ << ":\t";
                }
            }
            if constexpr (std::is_floating_point<T>::value) {
                file_ << std::fixed << std::setprecision(std::numeric_limits<T>::digits10 + 1) << value;
                if (echo_) {
                    std::cout << std::fixed << std::setprecision(std::numeric_limits<T>::digits10 + 1) << value;
                }
            } else {
                file_ << value;
                if (echo_) {
                    std::cout << value;
                }
            }
            hasData_ = true;
        }
        return *this;
    }
    CsvWriter& operator<<(std::ostream& (*manip)(std::ostream&)) {
        if (manip == static_cast<std::ostream& (*)(std::ostream&)>(std::endl)) {
            if (file_ && hasData_) {
                file_ << std::endl;
                hasData_ = false;
                if (echo_) {
                    std::cout << std::endl;
                }
            }
        }
        return *this;
    }
};

inline std::pair<size_t, int> loadFvecsInfo(const std::string& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return {};
    }

    int d;
    file.read(reinterpret_cast<char*>(&d), sizeof(int));

    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();
    size_t n = fileSize / (4 + d * 4);

    return {n, d};
}

inline std::tuple<std::unique_ptr<float[]>, size_t, int> loadFvecs(const std::string& filePath, std::pair<int, int> bounds = {1, 0}) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return {};
    }

    int d;
    file.read(reinterpret_cast<char*>(&d), sizeof(int));

    int vecSizeof = 4 + d * 4;

    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();
    size_t bmax = fileSize / vecSizeof;

    size_t a = bounds.first;
    size_t b = (bounds.second == 0) ? bmax : bounds.second;

    assert(a >= 1 && b <= bmax && b >= a);

    size_t n = b - a + 1;
    std::unique_ptr<float[]> vectors = std::make_unique<float[]>(n * d);

    file.seekg((a - 1) * vecSizeof, std::ios::beg);

    for (size_t i = 0; i < n; ++i) {
        file.seekg(4, std::ios::cur);
        file.read(reinterpret_cast<char*>(vectors.get() + i * d), d * sizeof(float));
    }

    return std::make_tuple(std::move(vectors), n, d);
}

inline std::pair<size_t, int> loadBvecsInfo(const std::string& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return {};
    }

    int d;
    file.read(reinterpret_cast<char*>(&d), sizeof(int));

    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();
    size_t n = fileSize / (4 + d);

    return {n, d};
}

inline std::tuple<std::unique_ptr<uint8_t[]>, size_t, int> loadBvecs(const std::string& filePath, std::pair<int, int> bounds = {1, 0}) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filePath << std::endl;
        return {};
    }

    file.seekg(0, std::ios::end);
    size_t fileSize = file.tellg();
    file.seekg(0, std::ios::beg);

    int d;
    file.read(reinterpret_cast<char*>(&d), sizeof(int));
    int vecSizeof = 4 + d;

    size_t bmax = (fileSize - 4) / vecSizeof;

    size_t a = bounds.first;
    size_t b = (bounds.second == 0) ? bmax : bounds.second;

    assert(a >= 1 && b <= bmax && b >= a);

    size_t n = b - a + 1;
    std::unique_ptr<uint8_t[]> vectors = std::make_unique<uint8_t[]>(n * d);

    file.seekg(4 + (a - 1) * vecSizeof, std::ios::beg);

    for (size_t i = 0; i < n; ++i) {
        file.seekg(4, std::ios::cur);
        file.read(reinterpret_cast<char*>(vectors.get() + i * d), d * sizeof(uint8_t));
    }

    return std::make_tuple(std::move(vectors), n, d);
}

inline std::tuple<std::unique_ptr<float[]>, size_t, int> loadBvecs2Fvecs(const std::string& filePath, std::pair<int, int> bounds = {1, 0}) {
    auto [vectors, n, d] = loadBvecs(filePath, bounds);
    std::unique_ptr<float[]> vectors2 = std::make_unique<float[]>(n * d);
#pragma omp parallel for
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < d; j++) {
            vectors2[i * d + j] = static_cast<float>(vectors[i * d + j]);
        }
    }
    return std::make_tuple(std::move(vectors2), n, d);
}

inline std::pair<size_t, int> loadXvecsInfo(const std::string& filePath) {
    if (filePath.ends_with(".fvecs")) {
        return loadFvecsInfo(filePath);
    } else if (filePath.ends_with(".bvecs")) {
        return loadBvecsInfo(filePath);
    }
    throw std::runtime_error("no support file");
}

inline std::tuple<std::unique_ptr<float[]>, size_t, int> loadXvecs(const std::string& filePath, std::pair<int, int> bounds = {1, 0}) {
    if (filePath.ends_with(".fvecs")) {
        return loadFvecs(filePath, bounds);
    } else if (filePath.ends_with(".bvecs")) {
        return loadBvecs2Fvecs(filePath, bounds);
    }
    throw std::runtime_error("no support file");
}

class Stopwatch {
   public:
    Stopwatch()
        : start(std::chrono::steady_clock::now()) {}

    inline void reset() { start = std::chrono::steady_clock::now(); }

    inline double elapsedMilliseconds(bool isReset = false) {
        auto end = std::chrono::steady_clock::now();
        auto ret = std::chrono::duration<double, std::milli>(end - start).count();
        if (isReset) {
            reset();
        }
        return ret;
    }

    inline double elapsedSeconds(bool isReset = false) {
        auto end = std::chrono::steady_clock::now();
        auto ret = std::chrono::duration<double>(end - start).count();
        if (isReset) {
            reset();
        }
        return ret;
    }

   private:
    std::chrono::time_point<std::chrono::steady_clock> start;
};












inline float calculatedEuclideanDistance(const float* vec1, const float* vec2, size_t size) {
    float distance = 0.0;
    for (size_t i = 0; i < size; ++i) {
        float diff = vec1[i] - vec2[i];
        distance += diff * diff;
    }
    return distance;
}

__attribute__((optimize("O0"))) inline float calculatedEuclideanDistance0(const float* vec1, const float* vec2, size_t size) {
    float distance = 0.0;
    for (size_t i = 0; i < size; ++i) {
        float diff = vec1[i] - vec2[i];
        distance += diff * diff;
    }
    return distance;
}


























inline float calculatedInnerProduct(const float* vec1, const float* vec2, size_t size) {
    float sum = 0.0;
    for (size_t i = 0; i < size; ++i) {
        sum += vec1[i] * vec2[i];
    }
    return sum;
}

__attribute__((optimize("O0"))) inline float calculatedInnerProduct0(const float* vec1, const float* vec2, size_t size) {
    float sum = 0.0;
    for (size_t i = 0; i < size; ++i) {
        sum += vec1[i] * vec2[i];
    }
    return sum;
}

inline float vectorMagnitude(const float* vec, size_t size) {
    float sum = 0.0;
    for (size_t i = 0; i < size; ++i) {
        sum += vec[i] * vec[i];
    }
    return sqrt(sum);
}

inline float calculateCosineSimilarity(const float* vec1, const float* vec2, size_t size) {
    float dotProduct = 0.0;
    for (size_t i = 0; i < size; ++i) {
        dotProduct += vec1[i] * vec2[i];
    }

    float magnitude1 = vectorMagnitude(vec1, size);
    float magnitude2 = vectorMagnitude(vec2, size);

    if (magnitude1 == 0 || magnitude2 == 0) {
        throw std::invalid_argument("One or both vectors are zero vectors.");
    }

    return dotProduct / (magnitude1 * magnitude2);
}

inline void prepareDirectory(const std::string& filePath) {
    std::filesystem::path path(filePath);
    if (!std::filesystem::exists(path.parent_path())) {
        std::filesystem::create_directories(path.parent_path());
    }
}

inline void writeResultsToFile(const idx_t* labels, const float* distances, size_t nq, size_t k, std::string filePath) {
    prepareDirectory(filePath);

    if (filePath.ends_with("txt")) {
        std::ofstream outFile(filePath);
        if (!outFile.is_open()) {
            std::cerr << std::format("Failed to open file: {}", filePath) << std::endl;
            return;
        }
        for (size_t i = 0; i < nq; ++i) {
            for (size_t j = 0; j < k; ++j) {
                outFile << labels[i * k + j] << " " << std::fixed << std::setprecision(6) << distances[i * k + j];
                if (j < k - 1) {
                    outFile << " ";
                }
            }
            outFile << "\n";
        }
        outFile.close();
    } else {
        std::ofstream outFile(filePath, std::ios::binary);
        if (!outFile.is_open()) {
            std::cerr << std::format("Failed to open file: {}", filePath) << std::endl;
            return;
        }
        outFile.write(reinterpret_cast<const char*>(labels), nq * k * sizeof(idx_t));
        outFile.write(reinterpret_cast<const char*>(distances), nq * k * sizeof(float));
        outFile.close();
    }
}

inline void loadResults(const std::string& filePath, idx_t* labels, float* distances, size_t nq, size_t k) {
    if (filePath.ends_with("txt")) {
        std::ifstream inFile(filePath);
        if (!inFile.is_open()) {
            std::cerr << std::format("Failed to open file: {}", filePath) << std::endl;
            return;
        }
        for (size_t i = 0; i < nq; ++i) {
            for (size_t j = 0; j < k; ++j) {
                inFile >> labels[i * k + j] >> distances[i * k + j];
            }
        }
        inFile.close();
    } else {
        std::ifstream inFile(filePath, std::ios::binary);
        if (!inFile.is_open()) {
            std::cerr << std::format("Failed to open file: {}", filePath) << std::endl;
            return;
        }
        inFile.read(reinterpret_cast<char*>(labels), nq * k * sizeof(idx_t));
        inFile.read(reinterpret_cast<char*>(distances), nq * k * sizeof(float));
        inFile.close();
    }
}

inline float relative_error(float x, float y) {
    if (x == 0) {
        return std::abs(y);
    } else {
        return std::abs((x - y) / x);
    }
}

#define FEPS 1e-4

inline float calculate_recall(const idx_t* I, const float* D, const idx_t* GT, const float* GD, size_t nq, size_t k, MetricType metric, size_t gt_k = 0) {
    if (gt_k == 0) {
        gt_k = k;
    }
    size_t true_correct = 0;
    size_t correct = 0;
    if (k > gt_k) {
        throw std::invalid_argument("k should be less than or equal to gt_k.");
    }
#pragma omp parallel for reduction(+ : true_correct, correct)
    for (size_t i = 0; i < nq; ++i) {
        std::unordered_set<idx_t> groundtruth(GT + i * gt_k, GT + i * gt_k + k);
        for (size_t j = 0; j < k; ++j) {
            if (I[i * k + j] == -1) {
                break;
            }
            if (groundtruth.find(I[i * k + j]) != groundtruth.end()) {
                true_correct++;
            }
        }
    }
    if (metric == MetricType::METRIC_L2) {
#pragma omp parallel for reduction(+ : correct)
        for (size_t i = 0; i < nq; ++i) {
            float topK = std::numeric_limits<float>::max();
            size_t ii = k - 1;
            while (GT[i * gt_k + ii] == -1) {
                ii--;
            }
            topK = GD[i * gt_k + ii];
            for (size_t j = 0; j < k; ++j) {
                if (I[i * k + j] == -1) {
                    break;
                }
                if (D[i * k + j] <= topK || relative_error(D[i * k + j], topK) < FEPS) {
                    correct++;
                } else {
                }
            }
        }
    } else {
#pragma omp parallel for reduction(+ : correct)
        for (size_t i = 0; i < nq; ++i) {
            float topK = std::numeric_limits<float>::lowest();
            size_t ii = k - 1;
            while (GT[i * gt_k + ii] == -1) {
                ii--;
            }
            topK = GD[i * gt_k + ii];
            for (size_t j = 0; j < k; ++j) {
                if (I[i * k + j] == -1) {
                    break;
                }
                if (D[i * k + j] >= topK || relative_error(D[i * k + j], topK) < FEPS) {
                    correct++;
                } else {
                }
            }
        }
    }
    assert(1.0 * true_correct / correct > 0.99);
    return static_cast<float>(correct) / (nq * k);
}

inline float calculate_r2(const idx_t* I, const float* D, const idx_t* GT, const float* GD, size_t nq, size_t k, MetricType metric, size_t gt_k = 0) {
    if (gt_k == 0) {
        gt_k = k;
    }
    size_t true_correct = 0;
    size_t correct = 0;
    if (k > gt_k) {
        throw std::invalid_argument("k should be less than or equal to gt_k.");
    }
    float g_sum = 0;
    float sum = 0;
    for (size_t i = 0; i < nq; i++) {
        for (size_t j = 0; j < k; j++) {
            if (I[i * k + j] == -1) {
                break;
            }
            g_sum += GD[i * gt_k + j];
            sum += D[i * k + j];
        }
    }
    return sum / g_sum - 1;
}

inline void output_codes(const float* code, size_t d) {
    if (code) {
        for (size_t i = 0; i < d; ++i) {
            std::cerr << code[i] << ",";
        }
    }
    std::cerr << std::endl;
}

}