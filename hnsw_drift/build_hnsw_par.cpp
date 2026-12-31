#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <omp.h>
#include "hnswlib/hnswlib.h"

static float* read_fvecs(const char* path, size_t& n, size_t& d) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    uint32_t dim; if (fread(&dim, 4, 1, f) != 1) exit(1);
    d = dim; fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    n = sz / (4 * (d + 1));
    float* X = (float*)malloc(sizeof(float) * n * d);
    for (size_t i = 0; i < n; i++) {
        uint32_t dd; if (fread(&dd, 4, 1, f) != 1) break;
        if (fread(X + i * d, 4, d, f) != d) break;
    }
    fclose(f); return X;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s base.fvecs out.index [efC=500] [M=16] [rot.fvecs|none] [threads]\n", argv[0]); return 1; }
    const char* base_p = argv[1]; const char* out_p = argv[2];
    size_t efC = argc > 3 ? atoi(argv[3]) : 500;
    size_t M   = argc > 4 ? atoi(argv[4]) : 16;
    const char* rot_p = argc > 5 ? argv[5] : "none";
    int threads = argc > 6 ? atoi(argv[6]) : omp_get_max_threads();

    size_t N, D; float* X = read_fvecs(base_p, N, D);
    fprintf(stderr, "[build] N=%zu D=%zu efC=%zu M=%zu threads=%d\n", N, D, efC, M, threads);

    if (std::string(rot_p) != "none") {
        size_t rn, rd; float* R = read_fvecs(rot_p, rn, rd);
        if (rn != D || rd != D) { fprintf(stderr, "rotation must be DxD, got %zux%zu\n", rn, rd); return 1; }
        fprintf(stderr, "[build] rotating base by %s ...\n", rot_p);
        float* Y = (float*)malloc(sizeof(float) * N * D);
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (long long i = 0; i < (long long)N; i++) {
            const float* x = X + (size_t)i * D; float* y = Y + (size_t)i * D;
            for (size_t j = 0; j < D; j++) {
                float s = 0.f;
                for (size_t k = 0; k < D; k++) s += x[k] * R[k * D + j];
                y[j] = s;
            }
        }
        free(X); X = Y; free(R);
    }

    hnswlib::L2Space space(D);
    auto* alg = new hnswlib::HierarchicalNSW<float>(&space, N, M, efC);
    alg->addPoint(X, 0);
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic, 256) num_threads(threads)
    for (long long i = 1; i < (long long)N; i++) {
        alg->addPoint(X + (size_t)i * D, (size_t)i);
        if ((i & 0xFFFFF) == 0) {
            #pragma omp critical
            fprintf(stderr, "\r[build] %lld / %zu  (%.0fs)", i, N, omp_get_wtime() - t0);
        }
    }
    fprintf(stderr, "\n[build] done in %.0fs, saving to %s\n", omp_get_wtime() - t0, out_p);
    alg->saveIndex(out_p);
    return 0;
}
