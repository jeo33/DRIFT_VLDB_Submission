#include "hnswlib/hnswlib.h"
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <argparse/argparse.hpp>
#include <filesystem>
#include "tribase.h"

int main(int argc, char* argv[]) {
    argparse::ArgumentParser program("hnswlibtest");
    program.add_argument("--benchmarks_path").help("benchmarks path").default_value(std::string("./benchmarks"));
    program.add_argument("--dataset").help("dataset name").default_value(std::string("sift10k"));
    program.add_argument("--k").help("knn").default_value(size_t(1)).action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--tag").help("csv tag").default_value(std::string(""));
    program.add_argument("--minef").action([](const std::string& value) -> size_t { return std::stoul(value); }).default_value(size_t(1)).help("min ef");
    program.add_argument("--maxef").action([](const std::string& value) -> size_t { return std::stoul(value); }).default_value(size_t(1000)).help("max ef");
    program.add_argument("--pure_hnsw").help("use pure hnsw").default_value(false).implicit_value(true);
    program.add_argument("--build_only").help("build only").default_value(false).implicit_value(true);
    try {
        program.parse_args(argc, argv);
    } catch (const std::runtime_error& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }
    std::string csv_tag = program.get<std::string>("tag");
    if (csv_tag.empty()) {
        csv_tag = std::format("{:%m-%d-%H-%M}", std::chrono::system_clock::now());
    }
    std::string benchmarks_path = program.get<std::string>("benchmarks_path");
    std::string dataset = program.get<std::string>("dataset");
    std::string base_path = std::format("{}/{}/origin/{}_base.fvecs", benchmarks_path, dataset, dataset);
    std::string query_path = std::format("{}/{}/origin/{}_query.fvecs", benchmarks_path, dataset, dataset);

    bool pure_hnsw = program.get<bool>("pure_hnsw");
    bool build_only = program.get<bool>("build_only");
    size_t min_ef = program.get<size_t>("minef");
    size_t max_ef = program.get<size_t>("maxef");

    std::string index_path = std::format("{}/{}/index/hnsw_index_tri={}.index", benchmarks_path, dataset, !pure_hnsw);

    using namespace tribase;
    CsvWriter csv_add_time(std::format("logs/hnswlib_add_time_{}.csv", csv_tag), {"dataset", "pure_hnsw",
                                                                             "ef_construction",
                                                                             "time"});

    auto [codes, nb, d] = loadFvecs(base_path);
    auto [queries, nq, _] = loadFvecs(query_path);
    size_t k = program.get<size_t>("k");
    size_t gt_k = 100;

    size_t nlist = sqrt(nb);

    std::string groundtruth_path = std::format("{}/{}/result/groundtruth_{}.bin", benchmarks_path, dataset, gt_k);

    std::unique_ptr<float[]> dis = std::make_unique<float[]>(nq * k);
    std::unique_ptr<idx_t[]> ids = std::make_unique<idx_t[]>(nq * k);

    int dim = d;
    int max_elements = nb;
    int M = 16;
    int ef_construction = 500;
    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float>* alg_hnsw = new hnswlib::HierarchicalNSW<float>(&space, max_elements, M, ef_construction, 100UL, false, !pure_hnsw);

    float* data = codes.get();
    float* query_data = queries.get();

    auto start_add = std::chrono::high_resolution_clock::now();
    alg_hnsw->addPoint(data, 0);
    std::cout << "Adding..." << std::endl;
#pragma omp parallel for
    for (int i = 1; i < nb; i++) {
        alg_hnsw->addPoint(data + i * dim, i);
    }
    auto end_add = std::chrono::high_resolution_clock::now();
    double time_add = std::chrono::duration_cast<std::chrono::microseconds>(end_add - start_add).count() / 1e6;
    csv_add_time << dataset << pure_hnsw << ef_construction << time_add << std::endl;

    if (build_only) {
        alg_hnsw->saveIndex(index_path);
        CsvWriter csv_index_size(std::format("logs/hnswlib_index_size_{}.csv", csv_tag), {"dataset", "tri", "size(MB)"});
        csv_index_size << dataset << !pure_hnsw << 1.0 * std::filesystem::file_size(index_path) / 1024 / 1024 << std::endl;
        return 0;
    }
    CsvWriter csv_recall(std::format("logs/hnswlib_recall_{}.csv", csv_tag), {"dataset", "k", "ef", "tri_ef", "time", "min_time", "recall"});

    Index index(d, nlist, 0, METRIC_L2, OPT_TRIANGLE, 15, 1, 1, false);
    index.train(nb, codes.get());
    index.add(nb, codes.get());
    auto start = std::chrono::high_resolution_clock::now();
    index.nprobe = nlist;
    Stats stats = index.search(nq, queries.get(), k, dis.get(), ids.get());
    auto end = std::chrono::high_resolution_clock::now();
    double time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1e6;
    

    std::vector<size_t> efs;
    for (size_t ef = k; ef < 30; ef++) {
        efs.push_back(ef);
    }
    for (size_t ef = std::max((size_t)30, k); ef < 100; ef += 10) {
        efs.push_back(ef);
    }
    for (size_t ef = std::max((size_t)100, k); ef < 1000; ef += 100) {
        efs.push_back(ef);
    }
    std::cout << "Testing..." << std::endl;
    bool stop_flag = false;
    for (size_t ef : efs) {
        if(ef < min_ef){
            continue;
        }
        if(ef >= max_ef){
            break;
        }
        const int loop = 5;
        std::unique_ptr<float[]> hnswlib_dis = std::make_unique<float[]>(nq * k);
        std::unique_ptr<idx_t[]> hnswlib_ids = std::make_unique<idx_t[]>(nq * k);
        alg_hnsw->setEf(ef);



        for (int64_t delta = 1; ef >= delta; delta += 4 * (delta >= 30) + 1) {
            if (pure_hnsw) {
                delta = ef;
            }
            size_t tri_ef = ef - delta;
            auto start4 = std::chrono::high_resolution_clock::now();
            double min_time = 1e9;
            for (int t = 0; t < loop; t++) {
                auto start5 = std::chrono::high_resolution_clock::now();
#pragma omp parallel for
                for (int i = 0; i < nq; i++) {
                    auto ret = alg_hnsw->searchKnn(query_data + i * d, k, nullptr, tri_ef);
                    size_t sz = k - 1;
                    while (!ret.empty()) {
                        hnswlib_dis[i * k + sz] = ret.top().first;
                        hnswlib_ids[i * k + sz] = ret.top().second;
                        ret.pop();
                    }
                }
                auto end5 = std::chrono::high_resolution_clock::now();
                double time5 = std::chrono::duration_cast<std::chrono::microseconds>(end5 - start5).count() / 1e6;
                min_time = std::min(min_time, time5);
            }
            auto end4 = std::chrono::high_resolution_clock::now();
            double time4 = std::chrono::duration_cast<std::chrono::microseconds>(end4 - start4).count() / 1e6 / loop;
            double hnswlib_recall2 = calculate_recall(hnswlib_ids.get(), hnswlib_dis.get(), ids.get(), dis.get(), nq, k, MetricType::METRIC_L2);
            csv_recall << dataset << k << ef << tri_ef << time4 << min_time << hnswlib_recall2 << std::endl;
            if (hnswlib_recall2 >= 1 - 1e-7 && tri_ef == 0) {
                stop_flag = true;
                break;
            }
        }
        if (stop_flag) {
            break;
        }
    }
}















