#pragma once

#include <cstddef>

#include "rabitqlib/defines.hpp"

namespace rabitqlib::ivf {

class Cluster {
   private:
    size_t num_;
    char* batch_data_ = nullptr;
    char* ex_data_ = nullptr;
    PID* ids_ = nullptr;

   public:
    explicit Cluster(size_t, char*, char*, PID*);
    Cluster(const Cluster& other);
    Cluster(Cluster&& other) noexcept;
    ~Cluster() {}

    [[nodiscard]] char* batch_data() const { return this->batch_data_; }

    [[nodiscard]] char* ex_data() const { return ex_data_; }

    [[nodiscard]] PID* ids() const { return this->ids_; }

    [[nodiscard]] size_t num() const { return num_; }
};

inline Cluster::Cluster(size_t num, char* batch_data, char* ex_data, PID* ids)
    : num_(num), batch_data_(batch_data), ex_data_(ex_data), ids_(ids) {}

inline Cluster::Cluster(const Cluster& other)
    : num_(other.num_)
    , batch_data_(other.batch_data_)
    , ex_data_(other.ex_data_)
    , ids_(other.ids_) {}

inline Cluster::Cluster(Cluster&& other) noexcept
    : num_(other.num_)
    , batch_data_(other.batch_data_)
    , ex_data_(other.ex_data_)
    , ids_(other.ids_) {}
}