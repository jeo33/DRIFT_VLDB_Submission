#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <vector>
#include "rabitqlib/index/hnsw/hnsw.hpp"
#include "rabitqlib/utils/io.hpp"
#include "rabitqlib/utils/space.hpp"
using PID = rabitqlib::PID;
using data_type = rabitqlib::RowMajorArray<float>;
using gt_type = rabitqlib::RowMajorArray<uint32_t>;
int main(int argc, char* argv[]) {
    if (argc < 6) { std::cerr << "usage: " << argv[0] << " <index> <query.fvecs> <gt.ivecs> <K> <base.fvecs>\n"; return 1; }
    const size_t K = atoi(argv[4]);
    const size_t R = getenv("RERANK") ? atoi(getenv("RERANK")) : 10 * K;
    std::vector<size_t> efs; if (const char* e = getenv("EFS")) { std::stringstream ss(e); size_t v; while (ss >> v) efs.push_back(v); }
    if (efs.empty()) efs = {100, 150, 200, 300, 400, 500, 700};
    const size_t rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 1;
    data_type query, base; gt_type gt;
    rabitqlib::load_vecs<float, data_type>(argv[2], query);
    rabitqlib::load_vecs<uint32_t, gt_type>(argv[3], gt);
    rabitqlib::load_vecs<float, data_type>(argv[5], base);
    const size_t nq = query.rows(), dim = query.cols(), N = base.rows();
    if ((size_t)gt.cols() < K) { std::cerr << "ground truth has only " << gt.cols() << " columns < K\n"; return 1; }
    if ((size_t)base.cols() != dim) { std::cerr << "base/query dimension mismatch\n"; return 1; }
    rabitqlib::hnsw::HierarchicalNSW hnsw; hnsw.load(argv[1]);
    std::cerr << "[lib-hnsw+rerank] dim=" << hnsw.dimension() << " nbits=" << hnsw.nbits() << " M=" << hnsw.M() << " N=" << N << " nq=" << nq << " K=" << K << " rerank=" << R << " rounds=" << rounds << "\n";
    if (const char* w = getenv("QPS_WARMUP")) {
        double secs = atof(w); auto t0 = std::chrono::steady_clock::now(); volatile double sink = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) sink += 1e-9;
        std::cerr << "[warmup] " << secs << "s\n";
    }
    std::vector<std::pair<float, PID>> cand; cand.reserve(R);
    for (size_t ef : efs) for (size_t r = 0; r < rounds; r++) {
        size_t correct = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        const size_t Re = std::min(R, std::max(ef, K));
        auto res = hnsw.search(query.data(), nq, Re, ef, 1);
        std::vector<std::vector<PID>> top(nq);
        for (size_t i = 0; i < nq; i++) {
            const float* q = query.data() + i * dim; cand.clear();
            for (auto& pr : res[i]) { if (pr.second >= N) continue; cand.emplace_back(rabitqlib::euclidean_sqr<float>(q, base.data() + (size_t)pr.second * dim, dim), pr.second); }
            const size_t k = std::min(K, cand.size());
            std::partial_sort(cand.begin(), cand.begin() + k, cand.end());
            top[i].resize(k); for (size_t j = 0; j < k; j++) top[i][j] = cand[j].second;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        for (size_t i = 0; i < nq; i++) for (PID id : top[i]) for (size_t k = 0; k < K; k++) if (gt((Eigen::Index)i, (Eigen::Index)k) == id) { correct++; break; }
        std::cout << ef << " " << 100.0 * correct / (double)(nq * K) << " " << nq / (us / 1e6) << " " << r << std::endl;
    }
    return 0;
}
