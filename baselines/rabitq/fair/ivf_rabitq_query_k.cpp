#include <chrono>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <sstream>
#include <vector>
#include "rabitqlib/index/ivf/ivf.hpp"
#include "rabitqlib/utils/io.hpp"
using PID = rabitqlib::PID;
using data_type = rabitqlib::RowMajorArray<float>;
using gt_type = rabitqlib::RowMajorArray<uint32_t>;
int main(int argc, char* argv[]) {
    if (argc < 5) { std::cerr << "usage: " << argv[0] << " <index> <query.fvecs> <gt.ivecs> <K>\n"; return 1; }
    const size_t K = atoi(argv[4]);
    std::vector<size_t> nprobes; if (const char* e = getenv("NPROBES")) { std::stringstream ss(e); size_t v; while (ss >> v) nprobes.push_back(v); }
    if (nprobes.empty()) nprobes = {10, 20, 40, 80, 160};
    const size_t rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 1;
    std::optional<bool> hacc; if (const char* h = getenv("HACC")) { std::string s(h); if (s == "true") hacc = true; else if (s == "false") hacc = false; }
    data_type query; gt_type gt;
    rabitqlib::load_vecs<float, data_type>(argv[2], query);
    rabitqlib::load_vecs<uint32_t, gt_type>(argv[3], gt);
    const size_t nq = query.rows();
    if ((size_t)gt.cols() < K) { std::cerr << "ground truth has only " << gt.cols() << " columns < K\n"; return 1; }
    rabitqlib::ivf::IVF ivf; ivf.load(argv[1]);
    std::cerr << "[lib-ivf] dim=" << ivf.dimension() << " nbits=" << ivf.nbits() << " clusters=" << ivf.num_clusters() << " nq=" << nq << " K=" << K << " rounds=" << rounds << "\n";
    if (const char* w = getenv("QPS_WARMUP")) {
        double secs = atof(w); auto t0 = std::chrono::steady_clock::now(); volatile double sink = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) sink += 1e-9;
        std::cerr << "[warmup] " << secs << "s\n";
    }
    std::vector<PID> results(K);
    for (size_t nprobe : nprobes) for (size_t r = 0; r < rounds; r++) {
        size_t correct = 0; double us = 0;
        for (size_t i = 0; i < nq; i++) {
            const float* q = &query((Eigen::Index)i, 0);
            auto t0 = std::chrono::high_resolution_clock::now();
            if (hacc.has_value()) ivf.search(q, K, nprobe, results.data(), *hacc); else ivf.search(q, K, nprobe, results.data());
            auto t1 = std::chrono::high_resolution_clock::now();
            us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            for (size_t j = 0; j < K; j++) { const PID id = results[j]; if (id == rabitqlib::kPidMax) continue;
                for (size_t k = 0; k < K; k++) if (gt((Eigen::Index)i, (Eigen::Index)k) == id) { correct++; break; } }
        }
        std::cout << nprobe << " " << 100.0 * correct / (double)(nq * K) << " " << nq / (us / 1e6) << " " << r << std::endl;
    }
    return 0;
}
