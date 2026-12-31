#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <sstream>


#define EIGEN_DONT_PARALLELIZE
#define EIGEN_DONT_VECTORIZE
#define COUNT_DIMENSION

#include <iostream>
#include <fstream>

#include <ctime>
#include <cmath>
#include <matrix.h>
#include <utils.h>
#include <hnswlib/hnswlib.h>
#include <dade.h>

#include <getopt.h>

using namespace std;
using namespace hnswlib;

const int MAXK = 100;

long double rotation_time=0;

static void get_gt(unsigned int *massQA, float *massQ, size_t vecsize, size_t qsize, L2Space &l2space,
       size_t vecdim, vector<std::priority_queue<std::pair<float, labeltype >>> &answers, size_t k, size_t subk, HierarchicalNSW<float> &appr_alg) {

    (vector<std::priority_queue<std::pair<float, labeltype >>>(qsize)).swap(answers);
    DISTFUNC<float> fstdistfunc_ = l2space.get_dist_func();
    for (int i = 0; i < qsize; i++) {
        for (int j = 0; j < subk; j++) {
            answers[i].emplace(appr_alg.fstdistfunc_(massQ + i * vecdim, appr_alg.getDataByInternalId(massQA[k * i + j]), appr_alg.dist_func_param_), massQA[k * i + j]);
        }
    }
}


int recall(std::priority_queue<std::pair<float, labeltype >> &result, std::priority_queue<std::pair<float, labeltype >> &gt){
    unordered_set<labeltype> g;
    int ret = 0;
    while (gt.size()) {
        g.insert(gt.top().second);
        gt.pop();
    }
    while (result.size()) {
        if (g.find(result.top().second) != g.end()) {
            ret++;
        }
        result.pop();
    }    
    return ret;
}


static void test_approx(float *massQ, size_t vecsize, size_t qsize, HierarchicalNSW<float> &appr_alg, size_t vecdim,
            vector<std::priority_queue<std::pair<float, labeltype >>> &answers, size_t k, int adaptive) {
    size_t correct = 0;
    size_t total = 0;
    long double total_time = 0;

    dade::clear();
    appr_alg.rtiva_tot_cand_   = 0;
    appr_alg.rtiva_tot_pruned_ = 0;

    for (int i = 0; i < qsize; i++) {
#ifndef WIN32
        float sys_t, usr_t, usr_t_sum = 0;  
        struct rusage run_start, run_end;
        GetCurTime( &run_start);
#endif
        std::priority_queue<std::pair<float, labeltype >> result = appr_alg.searchKnn(massQ + vecdim * i, k, adaptive);  
#ifndef WIN32
        GetCurTime( &run_end);
        GetTime( &run_start, &run_end, &usr_t, &sys_t);
        total_time += usr_t * 1e6;
#endif
        std::priority_queue<std::pair<float, labeltype >> gt(answers[i]);
        total += gt.size();
        int tmp = recall(result, gt);
        correct += tmp;   
    }
    long double time_us_per_query = total_time / qsize + rotation_time;
    long double recall = 1.0f * correct / total;
    long double qps = (time_us_per_query > 0) ? 1e6L / time_us_per_query : 0;

    cout << appr_alg.ef_ << " " << recall * 100.0 << " " << qps << " " << dade::tot_dimension + dade::tot_full_dist * vecdim << endl;
    if (appr_alg.rtiva_enabled_ && appr_alg.rtiva_tot_cand_ > 0) {
        double pr = 100.0 * (double)appr_alg.rtiva_tot_pruned_ / (double)appr_alg.rtiva_tot_cand_;
        cerr << "  [RTIVA] ef=" << appr_alg.ef_
             << "  Hamming-filtered=" << appr_alg.rtiva_tot_cand_
             << "  pruned=" << appr_alg.rtiva_tot_pruned_
             << "  prune_rate=" << pr << "%" << endl;
    }
    return ;
}

static void test_vs_recall(float *massQ, size_t vecsize, size_t qsize, HierarchicalNSW<float> &appr_alg, size_t vecdim,
               vector<std::priority_queue<std::pair<float, labeltype >>> &answers, size_t k, int adaptive) {
    vector<size_t> efs;
    if (const char* e = getenv("EFS")) {
        std::stringstream ss(e); size_t v; while (ss >> v) efs.push_back(v);
    } else { for (int i=1; i<=15; ++i) efs.push_back(i*100); }
    if (const char* w = getenv("QPS_WARMUP")) {
        double secs = atof(w); auto t0 = std::chrono::steady_clock::now(); volatile double sink = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) sink += 1e-9;
        cerr << "[warmup] " << secs << "s (steady-turbo ramp)" << endl;
    }
    for (size_t ef : efs) {
        appr_alg.setEf(ef);
        test_approx(massQ, vecsize, qsize, appr_alg, vecdim, answers, k, adaptive);
    }
}

int main(int argc, char * argv[]) {

    const struct option longopts[] ={
        {"help",                        no_argument,       0, 'h'}, 

        {"randomized",                  required_argument, 0, 'd'},
        {"k",                           required_argument, 0, 'k'},
        {"epsilon0",                    required_argument, 0, 'e'},
        {"gap",                         required_argument, 0, 'p'},

        {"dataset",                     required_argument, 0, 'n'},
        {"index_path",                  required_argument, 0, 'i'},
        {"query_path",                  required_argument, 0, 'q'},
        {"groundtruth_path",            required_argument, 0, 'g'},
        {"result_path",                 required_argument, 0, 'r'},
        {"transformation_path",         required_argument, 0, 't'},
        {"eigenvalue_path",             required_argument, 0, 'l'},
        {"epsilon_path",                required_argument, 0, 's'},

        {"rtiva_sidecar",               required_argument, 0, 'R'},
        {"rtiva_sigma",                 required_argument, 0, 'S'},
        {"rtiva_sidecar_v2",            required_argument, 0, 'V'},
        {"pq_prefix",                   required_argument, 0, 'P'},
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
    char rtiva_sidecar[256] = "";
    char rtiva_sidecar_v2[256] = "";
    char pq_prefix[512] = "";

    int randomize = 0;
    int subk=100;
    float rtiva_sigma = 2.0f;

    while(iarg != -1){
        iarg = getopt_long(argc, argv, "d:i:q:g:r:t:n:k:e:p:l:s:R:S:V:P:", longopts, &ind);
        switch (iarg){
            case 'd':
                if(optarg)randomize = atoi(optarg);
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
            case 'R':
                if(optarg)strcpy(rtiva_sidecar, optarg);
                break;
            case 'S':
                if(optarg)rtiva_sigma = atof(optarg);
                break;
            case 'V':
                if(optarg)strcpy(rtiva_sidecar_v2, optarg);
                break;
            case 'P':
                if(optarg)strcpy(pq_prefix, optarg);
                break;
        }
    }

    
    
    Matrix<float> Q(query_path);
    Matrix<unsigned> G(groundtruth_path);
    Matrix<float> P(transformation_path);
    Matrix<float> L(eigenvalue_path);
    Matrix<float> E(epsilon_path);

    freopen(result_path,"a",stdout);
    if(randomize){
        StopW stopw = StopW();
        Q = mul(Q, P);
        rotation_time = stopw.getElapsedTimeMicro() / Q.n;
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
    
    L2Space l2space(Q.d);
    HierarchicalNSW<float> *appr_alg = new HierarchicalNSW<float>(&l2space, index_path, false);

    if(rtiva_sidecar[0]){
        appr_alg->loadRTIVASidecar(rtiva_sidecar, rtiva_sigma);
        randomize = 3;
    }

    if(rtiva_sidecar_v2[0]){
        appr_alg->loadRTIVAv2Sidecar(rtiva_sidecar_v2, rtiva_sigma);
        randomize = 5;
    }

    vector<float> pq_cent; vector<uint8_t> pq_codes;
    if(pq_prefix[0]){
        if(randomize != 0){ cerr << "-P requires -d 0 (un-rotated index)" << endl; return 1; }
        string cpath = string(pq_prefix) + "_pq_centroids.bin", kpath = string(pq_prefix) + "_pq_codes.bin";
        FILE* f = fopen(cpath.c_str(), "rb"); if(!f){ cerr << "missing " << cpath << endl; return 1; }
        int mm, kk, dd; if(fread(&mm,4,1,f)!=1||fread(&kk,4,1,f)!=1||fread(&dd,4,1,f)!=1){ cerr << "bad codebook header" << endl; return 1; }
        pq_cent.resize((size_t)mm*kk*dd);
        if(fread(pq_cent.data(), 4, pq_cent.size(), f) != pq_cent.size()){ cerr << "short codebook" << endl; return 1; }
        fclose(f);
        f = fopen(kpath.c_str(), "rb"); if(!f){ cerr << "missing " << kpath << endl; return 1; }
        long long NN; int m2; if(fread(&NN,8,1,f)!=1||fread(&m2,4,1,f)!=1){ cerr << "bad codes header" << endl; return 1; }
        if(m2 != mm || (size_t)NN != appr_alg->cur_element_count || (size_t)mm*dd != Q.d){
            cerr << "PQ/index mismatch: codes N=" << NN << " m=" << m2 << " vs index N=" << appr_alg->cur_element_count
                 << " codebook m=" << mm << " dsub=" << dd << " D=" << Q.d << endl; return 1; }
        pq_codes.resize((size_t)NN * m2);
        if(fread(pq_codes.data(), 1, pq_codes.size(), f) != pq_codes.size()){ cerr << "short codes" << endl; return 1; }
        fclose(f);
        { size_t N = appr_alg->cur_element_count, stride = (size_t)m2, moved = 0;
          vector<uint8_t> out(N * stride);
          for(size_t i = 0; i < N; i++){
              size_t lbl = (size_t)appr_alg->getExternalLabel((tableint)i);
              if(lbl >= N){ cerr << "label out of range" << endl; return 1; }
              if(lbl != i) moved++;
              memcpy(out.data() + i*stride, pq_codes.data() + lbl*stride, stride);
          }
          pq_codes.swap(out);
          cerr << "[pq] m=" << mm << " ksub=" << kk << " dsub=" << dd << " codes=" << pq_codes.size()/1e6 << " MB ("
               << mm << " B/vector); reindexed to internal ids (" << moved << "/" << N << " displaced); rerank="
               << std::max(10*subk, 1) << endl; }
        appr_alg->setPQ((size_t)mm, (size_t)kk, (size_t)dd, pq_cent.data(), pq_codes.data(), (size_t)std::max(10*subk, 1));
        randomize = 8;
    }

    size_t k = G.d;

    vector<std::priority_queue<std::pair<float, labeltype >>> answers;

    get_gt(G.data, Q.data, appr_alg->max_elements_, Q.n, l2space, Q.d, answers, k, subk, *appr_alg);
    test_vs_recall(Q.data, appr_alg->max_elements_, Q.n, *appr_alg, Q.d, answers, subk, randomize);

    return 0;
}
