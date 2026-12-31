/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef FAISS_AUX_INDEX_STRUCTURES_H
#define FAISS_AUX_INDEX_STRUCTURES_H

#include <stdint.h>

#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include <faiss/MetricType.h>
#include <faiss/impl/platform_macros.h>

namespace faiss {

struct RangeSearchResult {
    size_t nq;
    size_t* lims;

    idx_t* labels;
    float* distances;

    size_t buffer_size;

    explicit RangeSearchResult(size_t nq, bool alloc_lims = true);

    virtual void do_allocation();

    virtual ~RangeSearchResult();
};


struct BufferList {
    size_t buffer_size;

    struct Buffer {
        idx_t* ids;
        float* dis;
    };

    std::vector<Buffer> buffers;
    size_t wp;

    explicit BufferList(size_t buffer_size);

    ~BufferList();

    void append_buffer();

    void add(idx_t id, float dis);

    void copy_range(size_t ofs, size_t n, idx_t* dest_ids, float* dest_dis);
};

struct RangeSearchPartialResult;

struct RangeQueryResult {
    idx_t qno;
    size_t nres;
    RangeSearchPartialResult* pres;

    void add(float dis, idx_t id);
};

struct RangeSearchPartialResult : BufferList {
    RangeSearchResult* res;

    explicit RangeSearchPartialResult(RangeSearchResult* res_in);

    std::vector<RangeQueryResult> queries;

    RangeQueryResult& new_result(idx_t qno);

    void finalize();

    void set_lims();

    void copy_result(bool incremental = false);

    static void merge(
            std::vector<RangeSearchPartialResult*>& partial_results,
            bool do_delete = true);
};


struct FAISS_API InterruptCallback {
    virtual bool want_interrupt() = 0;
    virtual ~InterruptCallback() {}

    static std::mutex lock;

    static std::unique_ptr<InterruptCallback> instance;

    static void clear_instance();

    static void check();

    static bool is_interrupted();

    static size_t get_period_hint(size_t flops);
};

struct TimeoutCallback : InterruptCallback {
    std::chrono::time_point<std::chrono::steady_clock> start;
    double timeout;
    bool want_interrupt() override;
    void set_timeout(double timeout_in_seconds);
    static void reset(double timeout_in_seconds);
};

struct VisitedTable {
    std::vector<uint8_t> visited;
    uint8_t visno;

    explicit VisitedTable(int size) : visited(size), visno(1) {}

    void set(int no) {
        visited[no] = visno;
    }

    bool get(int no) const {
        return visited[no] == visno;
    }

    void advance() {
        visno++;
        if (visno == 250) {
            memset(visited.data(), 0, sizeof(visited[0]) * visited.size());
            visno = 1;
        }
    }
};

}

#endif
