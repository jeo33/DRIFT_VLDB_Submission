#define EIGEN_DONT_PARALLELIZE
#define EIGEN_DONT_VECTORIZE
#define COUNT_DIMENSION

#include <iostream>
#include <fstream>

#include <ctime>
#include <cmath>
#include <cstring>
#include <unordered_set>
#include <omp.h>
#include <matrix.h>
#include <utils.h>
#include <ivf/ivf.h>
#include <drift/drift.h>
#include <dade.h>
#include <getopt.h>

using namespace std;

const int MAXK = 100;

#ifdef MT_QPS
static int mt_threads() {
    const char* e = getenv("MT_THREADS");
    int t = e ? atoi(e) : omp_get_max_threads();
    return t > 0 ? t : 1;
}
static int mt_repeat() {
    const char* e = getenv("MT_REPEAT");
    int r = e ? atoi(e) : 1;
    return r > 0 ? r : 1;
}
static double rot_us_par(const Matrix<float>& A, const Matrix<float>& B, int T) {
    if (T <= 1) return -1.0;
    Eigen::MatrixXf _B(B.n, B.d);
    for (size_t i = 0; i < B.n; i++)
        for (size_t j = 0; j < B.d; j++)
            _B(i, j) = B.data[i * B.d + j];
    double best = 1e300;
    for (int it = 0; it < 5; ++it) {
        StopW w;
        #pragma omp parallel num_threads(T)
        {
            int t = omp_get_thread_num(), nt = omp_get_num_threads();
            size_t lo = (size_t)A.n * t / nt, hi = (size_t)A.n * (t + 1) / nt;
            if (hi > lo) {
                const size_t m = hi - lo, d = A.d, od = (size_t)_B.cols();
                Eigen::MatrixXf _A(m, d);
                for (size_t i = 0; i < m; i++)
                    for (size_t j = 0; j < d; j++)
                        _A(i, j) = A.data[(lo + i) * d + j];
                Eigen::MatrixXf _C(m, od);
                _C = _A * _B;
                Matrix<float> result(m, od);
                for (size_t i = 0; i < m; i++)
                    for (size_t j = 0; j < od; j++)
                        result.data[i * od + j] = _C(i, j);
                (void)result;
            }
        }
        double e = w.getElapsedTimeMicro();
        if (e < best) best = e;
    }
    return best / (double)A.n;
}
#define DIMS_OUT    (dade::mt_sum_dim() / (unsigned long long)_R)
#define STAT_OUT(x) ((unsigned long long)(x) / (unsigned long long)_R)
#else
#define DIMS_OUT    (dade::tot_dimension)
#define STAT_OUT(x) (x)
#endif

long double rotation_time=0;
#ifdef MT_QPS
double rotation_time_par = 0;
#endif

template <typename F>
static inline void qps_warmup(size_t n_q, F&& per_query) {
    const char* e = getenv("QPS_WARMUP");
    if (!e) return;
    double warm_s = atof(e);
    if (warm_s <= 0.0) return;
    cerr << "[warmup] " << warm_s << "s (steady-turbo ramp) ..." << endl;
    StopW w = StopW();
    do { for (size_t i = 0; i < n_q; ++i) per_query(i); }
    while (w.getElapsedTimeMicro() < warm_s * 1e6);
}

void test(const Matrix<float> &Q, const Matrix<unsigned> &G, const IVF &ivf, int k, const string &method_name){
    float sys_t, usr_t, usr_t_sum = 0, total_time=0, search_time=0;
    struct rusage run_start, run_end;

    vector<int> nprobes;
    {
        bool full = false;
        if (const char* e = getenv("FULL_NPROBE")) full = (e[0] != '0');
        int cap = 0;
        if (const char* e = getenv("MAX_NPROBE")) cap = atoi(e);
        int          n_points = (full || cap > 0) ? 24 : 10;
        if (const char* e = getenv("NPROBE_POINTS")) { int v = atoi(e); if (v > 1) n_points = v; }
        const double frac     = full ? 1.0  : 0.4;
        int max_nprobe = (int)((double)ivf.C * frac);
        if (cap > 0) max_nprobe = (cap < (int)ivf.C) ? cap : (int)ivf.C;
        if (max_nprobe < 1) max_nprobe = 1;
        if (!full && cap == 0 && max_nprobe > 1000) max_nprobe = 1000;
        int last = -1;
        for (int i = 0; i < n_points; ++i) {
            int v = (int)round(pow((double)max_nprobe, (double)i / (n_points - 1)));
            if (v > last) { nprobes.push_back(v); last = v; }
        }
    }

    cout << "# method=" << method_name << endl;
    cout << "nprobe recall(%) QPS total_dimensions"
#if defined(PROFILE_TIME)
         << " t_frac_transform t_frac_dco t_frac_others rotation_us"
#endif
         << endl;

    qps_warmup((size_t)Q.n, [&](size_t i){
        ResultHeap _w = ivf.search(Q.data + i * Q.d, k,
                                   nprobes.empty() ? 1 : nprobes.back());
        (void)_w;
    });

    for(auto nprobe:nprobes){
        total_time=0;
        dade::clear();
        int correct = 0;

        cerr << "[" << method_name << "] running nprobe=" << nprobe << " ..." << endl;

#ifdef MT_QPS
        const int _T = mt_threads(), _R = mt_repeat();
        #pragma omp parallel num_threads(_T)
        { dade::mt_register(); }
        dade::clear();
        std::vector<unsigned> _ids((size_t)Q.n * k, (unsigned)-1);
        double _rus_us = 0;
        const bool _rus_on = (_T == 1);
        StopW _wall = StopW();
        for (int _rep = 0; _rep < _R; ++_rep) {
            #pragma omp parallel for schedule(dynamic, 1) num_threads(_T) reduction(+:_rus_us)
            for (long long i = 0; i < (long long)Q.n; ++i) {
                struct rusage _r0, _r1; float _ut, _st;
                if (_rus_on) GetCurTime(&_r0);
                ResultHeap KNNs = ivf.search(Q.data + i * Q.d, k, nprobe);
                if (_rus_on) { GetCurTime(&_r1); GetTime(&_r0, &_r1, &_ut, &_st); _rus_us += _ut * 1e6; }
                size_t o = (size_t)i * k, c = 0;
                while (!KNNs.empty()) { _ids[o + c++] = (unsigned)KNNs.top().second; KNNs.pop(); }
            }
        }
        const double _search_us = _wall.getElapsedTimeMicro();
        const double _wall_us = _search_us + (double)rotation_time * Q.n;
        for (long long i = 0; i < (long long)Q.n; ++i)
            for (int c = 0; c < k; ++c) {
                if (_ids[(size_t)i * k + c] == (unsigned)-1) continue;
                for (int j = 0; j < k; ++j)
                    if ((int)_ids[(size_t)i * k + c] == (int)G.data[i * G.d + j]) { correct++; break; }
            }
        float qps = (float)((double)Q.n * _R / (_wall_us * 1e-6));
        const double _qps_search = (double)Q.n * _R / (_search_us * 1e-6);
        const double _qps_rusage = _rus_on ? (double)Q.n * _R / (_rus_us * 1e-6) : 0.0;
#else
        for(int i=0;i<Q.n;i++){
            GetCurTime( &run_start);
            ResultHeap KNNs = ivf.search(Q.data + i * Q.d, k, nprobe);
            GetCurTime( &run_end);
            GetTime(&run_start, &run_end, &usr_t, &sys_t);
            total_time += usr_t * 1e6;
            while(KNNs.empty() == false){
                int id = KNNs.top().second;
                KNNs.pop();
                for(int j=0;j<k;j++)
                    if(id == G.data[i * G.d + j])correct ++;
            }
        }
        float time_us_per_query = (float)(total_time / Q.n) + (float)rotation_time;
        float qps = 1e6 / time_us_per_query;
#endif
        float recall = 1.0f * correct / (Q.n * k);

        cout << nprobe << " " << recall * 100.00 << " " << qps << " " << DIMS_OUT;
#ifdef MT_QPS
        cout << " " << _T << " " << _R << " " << _qps_search
             << " " << (double)rotation_time << " " << _qps_rusage
             << " " << rotation_time_par
             << " " << (double)Q.n * _R / ((_search_us + (rotation_time_par > 0 ? rotation_time_par : (double)rotation_time) * Q.n) * 1e-6);
#endif
#if defined(PROFILE_TIME)
        {
            double gt = (double)dade::prof_transform + (double)dade::prof_total;
            if (gt <= 0) gt = 1;
            double dco    = (double)dade::prof_dco;
            double others = (double)dade::prof_total - dco;
            if (others < 0) others = 0;
            cout << " " << dade::prof_transform / gt
                 << " " << dco                 / gt
                 << " " << others              / gt
                 << " " << (double)rotation_time;
        }
#endif
        cout << endl;
    }
}

void test_rtiva_rr(const Matrix<float>& Q, const Matrix<unsigned>& G,
                   const RTIVA& rtiva, int k, float sigma)
{
    Matrix<float> Qm(Q.n, rtiva.D);
    std::memcpy(Qm.data, Q.data, (size_t)Q.n * rtiva.D * sizeof(float));
    Matrix<float> Pf(rtiva.D, rtiva.D);
    std::memcpy(Pf.data, rtiva.pca_full, (size_t)rtiva.D * rtiva.D * sizeof(float));
    { Matrix<float> _warm = mul(Qm, Pf); (void)_warm; }
    double _best_us = 1e300;
    for (int _it = 0; _it < 5; ++_it) {
        StopW _w = StopW();
        Matrix<float> _r = mul(Qm, Pf); (void)_r;
        const double _e = _w.getElapsedTimeMicro();
        if (_e < _best_us) _best_us = _e;
    }
    Matrix<float> Q_rot = mul(Qm, Pf);

    Matrix<float> PprojT(rtiva.D, rtiva.pca_dims);
    for (size_t p = 0; p < rtiva.pca_dims; ++p)
        for (size_t kk = 0; kk < rtiva.D; ++kk)
            PprojT.data[kk * rtiva.pca_dims + p] = rtiva.pca_proj[p * rtiva.D + kk];
    { Matrix<float> _warm2 = mul(Qm, PprojT); (void)_warm2; }
    double _best2_us = 1e300;
    for (int _it = 0; _it < 5; ++_it) {
        StopW _w2 = StopW();
        Matrix<float> _r2 = mul(Qm, PprojT); (void)_r2;
        const double _e2 = _w2.getElapsedTimeMicro();
        if (_e2 < _best2_us) _best2_us = _e2;
    }
    Matrix<float> Pq_all = mul(Qm, PprojT);
    const double rotation_time = (_best_us + _best2_us) / (double)Q.n;
#ifdef MT_QPS
    const double rotation_time_par = rot_us_par(Qm, Pf, mt_threads())
                                   + rot_us_par(Qm, PprojT, mt_threads());
#endif

    vector<int> nprobes;
    {
        bool full = false;
        if (const char* e = getenv("FULL_NPROBE")) full = (e[0] != '0');
        int cap = 0;
        if (const char* e = getenv("MAX_NPROBE")) cap = atoi(e);
        int          n_points = (full || cap > 0) ? 24 : 10;
        if (const char* e = getenv("NPROBE_POINTS")) { int v = atoi(e); if (v > 1) n_points = v; }
        const double frac     = full ? 1.0  : 0.4;
        int max_nprobe = (int)((double)rtiva.C * frac);
        if (cap > 0) max_nprobe = (cap < (int)rtiva.C) ? cap : (int)rtiva.C;
        if (max_nprobe < 1) max_nprobe = 1;
        if (!full && cap == 0 && max_nprobe > 1000) max_nprobe = 1000;
        int last = -1;
        for (int i = 0; i < n_points; ++i) {
            int v = (int)round(pow((double)max_nprobe, (double)i / (n_points - 1)));
            if (v > last) { nprobes.push_back(v); last = v; }
        }
    }

    const size_t n_q = Q.n;

    cout << "# method=RTIVA-RR  sigma=" << sigma
         << "  pca_dims=" << rtiva.pca_dims
         << "  use_dim_mask=" << (rtiva.use_dim_mask ? 1 : 0) << endl;
    cout << "nprobe recall(%) QPS"
         << " cluster_visited ti_pruned hamming_pruned exact_dist total_dimensions"
         << endl;

    float sys_t, usr_t;
    struct rusage run_start, run_end;

    qps_warmup(n_q, [&](size_t i){
        ResultHeap _w = rtiva.search(Q.data      + i * Q.d,
                                     Q_rot.data  + i * rtiva.D,
                                     Pq_all.data + i * rtiva.pca_dims,
                                     k, nprobes.empty() ? 1 : nprobes.back(), sigma);
        (void)_w;
    });

    for (auto nprobe : nprobes) {
        rtiva_stats::clear();
        dade::clear();
        int correct = 0;
        double total_us = 0;

        cerr << "[RTIVA-RR] nprobe=" << nprobe << " ..." << endl;

#ifdef MT_QPS
        const int _T = mt_threads(), _R = mt_repeat();
        #pragma omp parallel num_threads(_T)
        { dade::mt_register(); }
        dade::clear(); rtiva_stats::clear();
        std::vector<unsigned> _ids((size_t)n_q * k, (unsigned)-1);
        double _rus_us = 0;
        const bool _rus_on = (_T == 1);
        StopW _wall = StopW();
        for (int _rep = 0; _rep < _R; ++_rep) {
            #pragma omp parallel for schedule(dynamic, 1) num_threads(_T) reduction(+:_rus_us)
            for (long long i = 0; i < (long long)n_q; ++i) {
                struct rusage _r0, _r1; float _ut, _st;
                if (_rus_on) GetCurTime(&_r0);
                ResultHeap KNNs = rtiva.search(Q.data      + i * Q.d,
                                   Q_rot.data  + i * rtiva.D,
                                   Pq_all.data + i * rtiva.pca_dims,
                                   k, nprobe, sigma);
                if (_rus_on) { GetCurTime(&_r1); GetTime(&_r0, &_r1, &_ut, &_st); _rus_us += _ut * 1e6; }
                size_t o = (size_t)i * k, c = 0;
                while (!KNNs.empty()) { _ids[o + c++] = (unsigned)KNNs.top().second; KNNs.pop(); }
            }
        }
        const double _search_us = _wall.getElapsedTimeMicro();
        const double _wall_us = _search_us + (double)rotation_time * n_q;
        for (long long i = 0; i < (long long)n_q; ++i)
            for (int c = 0; c < k; ++c) {
                if (_ids[(size_t)i * k + c] == (unsigned)-1) continue;
                for (int j = 0; j < k; ++j)
                    if ((int)_ids[(size_t)i * k + c] == (int)G.data[i * G.d + j]) { correct++; break; }
            }
        float qps = (float)((double)n_q * _R / (_wall_us * 1e-6));
        const double _qps_search = (double)n_q * _R / (_search_us * 1e-6);
        const double _qps_rusage = _rus_on ? (double)n_q * _R / (_rus_us * 1e-6) : 0.0;
#else
        for (size_t i = 0; i < n_q; ++i) {
            GetCurTime( &run_start);
            ResultHeap KNNs = rtiva.search(Q.data      + i * Q.d,
                                           Q_rot.data  + i * rtiva.D,
                                           Pq_all.data + i * rtiva.pca_dims,
                                           k, nprobe, sigma);
            GetCurTime( &run_end);
            GetTime(&run_start, &run_end, &usr_t, &sys_t);
            total_us += (double)usr_t * 1e6;

            while (!KNNs.empty()) {
                int rid = (int)KNNs.top().second;
                KNNs.pop();
                for (int j = 0; j < k; ++j)
                    if (rid == (int)G.data[i * G.d + j]) { correct++; break; }
            }
        }

        float qps    = 1e6f / (float)(total_us / n_q + rotation_time);
#endif
        float recall = 1.0f * correct / (n_q * k);

        cout << nprobe
             << " " << recall * 100.0f
             << " " << qps
             << " " << STAT_OUT(rtiva_stats::tot_cluster_visited)
             << " " << STAT_OUT(rtiva_stats::tot_ti_pruned)
             << " " << STAT_OUT(rtiva_stats::tot_hamming_pruned)
             << " " << STAT_OUT(rtiva_stats::tot_exact_dist)
             << " " << DIMS_OUT
#ifdef MT_QPS
             << " " << _T << " " << _R << " " << _qps_search
             << " " << (double)rotation_time << " " << _qps_rusage
             << " " << rotation_time_par
             << " " << (double)n_q * _R / ((_search_us + (rotation_time_par > 0 ? rotation_time_par : (double)rotation_time) * n_q) * 1e-6)
#endif
             << endl;
    }
}

int run_rtiva_rr(char* index_path, char* query_path,
                 char* groundtruth_path, char* result_path,
                 char* epsilon_path, int subk, float sigma)
{
    Matrix<float>    Q(query_path);
    Matrix<unsigned> G(groundtruth_path);

    RTIVA rtiva;
    rtiva.load(index_path);

    if (const char* env = getenv("RTIVA_USE_MASK")) rtiva.use_dim_mask = (env[0] != '0');
    cerr << "RTIVA-RR: use_dim_mask=" << (rtiva.use_dim_mask ? 1 : 0) << endl;

    dade::D       = (unsigned int)rtiva.D;
    dade::USE_PCA = true;
    dade::lmds.clear();
    dade::epsilon.clear();
    dade::epsilon.push_back(1.0e10f);
    Matrix<float> E(epsilon_path);
    for (size_t i = 0; i < rtiva.D; ++i) {
        dade::lmds.push_back(rtiva.lmds_full[i]);
        dade::epsilon.push_back(E.data[i]);
    }
    dade::cdf_lmd.clear();
    dade::compute_cdf_lmd();

    freopen(result_path, "a", stdout);

    test_rtiva_rr(Q, G, rtiva, subk, sigma);

    return 0;
}

int main(int argc, char * argv[]) {

    const struct option longopts[] ={
        {"help",                        no_argument,       0, 'h'},

        {"randomized",                  required_argument, 0, 'd'},
        {"K",                           required_argument, 0, 'k'},
        {"epsilon0",                    required_argument, 0, 'e'},
        {"delta_d",                     required_argument, 0, 'p'},
        {"sigma",                       required_argument, 0, 'S'},

        {"dataset",                     required_argument, 0, 'n'},
        {"index_path",                  required_argument, 0, 'i'},
        {"query_path",                  required_argument, 0, 'q'},
        {"groundtruth_path",            required_argument, 0, 'g'},
        {"result_path",                 required_argument, 0, 'r'},
        {"transformation_path",         required_argument, 0, 't'},
        {"eigenvalue_path",             required_argument, 0, 'l'},
        {"epsilon_path",                required_argument, 0, 's'},
    };

    int ind;
    int iarg = 0;
    opterr = 1;

    char index_path[256] = "";
    char query_path[256] = "";
    char groundtruth_path[256] = "";
    char result_path[256] = "";
    char dataset[256] = "";
    char transformation_path[256] = "";
    char eigenvalue_path[256] = "";
    char epsilon_path[256] = "";

    int randomize = 0;
    int subk = 0;
    float sigma = 2.0f;

    while(iarg != -1){
        iarg = getopt_long(argc, argv, "d:i:q:g:r:t:n:k:e:p:l:s:S:", longopts, &ind);
        switch (iarg){
            case 'd':
                if(optarg)randomize = atoi(optarg);
                break;
            case 'S':
                if(optarg)sigma = atof(optarg);
                break;
            case 'k':
                if(optarg)subk = atoi(optarg);
                break;
            case 'e':
                if(optarg)dade::epsilon0 = atof(optarg);
                break;
            case 'p':
                if(optarg)dade::delta_d = atoi(optarg);
                break;
            case 'i':
                if(optarg)strcpy(index_path, optarg);
                break;
            case 'q':
                if(optarg)strcpy(query_path, optarg);
                break;
            case 'g':
                if(optarg)strcpy(groundtruth_path, optarg);
                break;
            case 'r':
                if(optarg)strcpy(result_path, optarg);
                break;
            case 't':
                if(optarg)strcpy(transformation_path, optarg);
                break;
            case 'l':
                if(optarg)strcpy(eigenvalue_path, optarg);
                break;
            case 's':
                if(optarg)strcpy(epsilon_path, optarg);
                break;
            case 'n':
                if(optarg)strcpy(dataset, optarg);
                break;
        }
    }

    if (randomize == 5)
        return run_rtiva_rr(index_path, query_path, groundtruth_path,
                            result_path, epsilon_path, subk, sigma);

    Matrix<float> Q(query_path);
    Matrix<unsigned> G(groundtruth_path);
    Matrix<float> P(transformation_path);
    Matrix<float> L(eigenvalue_path);
    Matrix<float> E(epsilon_path);

    freopen(result_path,"a",stdout);
    if(randomize){
        { Matrix<float> _warm = mul(Q, P); (void)_warm; }
        double _best_us = 1e300;
        for (int _it = 0; _it < 5; ++_it) {
            StopW _w = StopW();
            Matrix<float> _r = mul(Q, P); (void)_r;
            const double _e = _w.getElapsedTimeMicro();
            if (_e < _best_us) _best_us = _e;
        }
        rotation_time = _best_us / Q.n;
#ifdef MT_QPS
        rotation_time_par = rot_us_par(Q, P, mt_threads());
#endif
        Q = mul(Q, P);
        dade::D = Q.d;
        if(randomize == 3 || randomize == 4){
            dade::epsilon.push_back(1.0e10);
            for(int i=0; i<Q.d; ++i){
                dade::lmds.push_back(L.data[0*L.d+i]);
                dade::epsilon.push_back(E.data[0*L.d+i]);
            }dade::USE_PCA = true;
            dade::compute_cdf_lmd();
            randomize -= 2;
        }
    }

    string method_names[] = {"IVF", "IVF++", "IVF+", "IVF**", "IVF*"};
    string method_name = (randomize >= 0 && randomize <= 4) ? method_names[randomize] : "IVF";

    IVF ivf;
    ivf.load(index_path);
    test(Q, G, ivf, subk, method_name);
    return 0;
}
