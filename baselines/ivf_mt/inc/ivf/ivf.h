
#include <limits>
#include <queue>
#include <vector>
#include <algorithm>
#include <map>
#include <omp.h>

#include "dade.h"
#include "matrix.h"
#include "utils.h"
#include "profile.h"


class IVF{
public:
    size_t N;
    size_t D;
    size_t C;
    size_t d;

    float* L1_data;
    float* res_data;
    float* centroids;

    size_t* start;
    size_t* len;
    size_t* id;

    IVF();
    IVF(const Matrix<float> &X, const Matrix<float> &_centroids, int adaptive=0);
    ~IVF();

    ResultHeap search(float* query, size_t k, size_t nprobe, float distK = std::numeric_limits<float>::max()) const;
    void save(char* filename);
    void load(char* filename);

};

IVF::IVF(){
    N = D = C = d = 0;
    start = len = id = NULL;
    L1_data = res_data = centroids = NULL;
}

IVF::IVF(const Matrix<float> &X, const Matrix<float> &_centroids, int adaptive){

    N = X.n;
    D = X.d;
    C = _centroids.n;

    assert(D > 32);
    start = new size_t [C];
    len   = new size_t [C];
    id    = new size_t [N];

    std::vector<size_t> * temp = new std::vector<size_t> [C];

    int nthreads = omp_get_max_threads();
    std::vector<std::vector<size_t>> local_temp(nthreads, std::vector<size_t>(C));

    std::vector<std::vector<std::vector<size_t>>> per_thread(nthreads, std::vector<std::vector<size_t>>(C));

    #pragma omp parallel for schedule(static)
    for(int i=0;i<(int)X.n;i++){
        int tid = omp_get_thread_num();
        int belong = 0;
        float dist_min = X.dist(i, _centroids, 0);
        for(int j=1;j<(int)C;j++){
            float dist = X.dist(i, _centroids, j);
            if(dist < dist_min){
                dist_min = dist;
                belong = j;
            }
        }
        per_thread[tid][belong].push_back(i);
    }

    for(int t=0;t<nthreads;t++)
        for(int c=0;c<(int)C;c++)
            for(auto v : per_thread[t][c])
                temp[c].push_back(v);

    std::cerr << "Cluster Generated!" << std::endl;

    size_t sum = 0;
    for(int i=0;i<C;i++){
        len[i] = temp[i].size();
        start[i] = sum;
        sum += len[i];
        for(int j=0;j<len[i];j++){
            id[start[i] + j] = temp[i][j];
        }
    }

    if(adaptive == 1)d = 32;
    else if(adaptive == 0) d = D;
    else d = 0;

    L1_data   = new float [N * d + 1];
    res_data  = new float [N * (D - d) + 1];
    centroids = new float [C * D];

    for(int i=0;i<N;i++){
        int x = id[i];
        for(int j=0;j<D;j++){
            if(j < d) L1_data[i * d + j] = X.data[x * D + j];
            else res_data[i * (D-d) + j - d] = X.data[x * D + j];
        }
    }

    std::memcpy(centroids, _centroids.data, C * D * sizeof(float));
    delete [] temp;

}

IVF::~IVF(){
    if(id != NULL)delete [] id;
    if(len != NULL)delete [] len;
    if(start != NULL)delete [] start;
    if(L1_data != NULL)delete [] L1_data;
    if(res_data != NULL)delete [] res_data;
    if(centroids != NULL)delete [] centroids;
}

ResultHeap IVF::search(float* query, size_t k, size_t nprobe, float distK) const{

#if defined(PROFILE_TIME)
    const unsigned long long _s0 = prof_cycles();
#endif
    Result* centroid_dist = new Result [C];


    for(int i=0;i<C;i++){
#ifdef COUNT_DIST_TIME
        StopW stopw = StopW();
#endif
        centroid_dist[i].first = sqr_dist(query, centroids+i*D, D);
#ifdef COUNT_DIST_TIME
        dade::distance_time += stopw.getElapsedTimeMicro();
#endif
        centroid_dist[i].second = i;
    }


    std::partial_sort(centroid_dist, centroid_dist + nprobe, centroid_dist + C);

    size_t ncan = 0;
    for(int i=0;i<nprobe;i++)
        ncan += len[centroid_dist[i].second];
    if(d == D){
#ifdef MT_QPS
        dade::tot_dimension += 1ll * ncan * D;
#else
        #pragma omp atomic
        dade::tot_dimension += 1ll * ncan * D;
#endif
    }
    float * dist = new float [ncan];
    Result * candidates = new Result [ncan];
    int * obj= new int [ncan];


#if defined(PROFILE_TIME)
    const unsigned long long _d0 = prof_cycles();
#endif
    int cur = 0;
    for(int i=0;i<nprobe;i++){
        int cluster_id = centroid_dist[i].second;
        for(int j=0;j<len[cluster_id];j++){
            size_t can = start[cluster_id] + j;
#ifdef COUNT_DIST_TIME
            StopW stopw = StopW();
#endif
            float tmp_dist = sqr_dist(query, L1_data + can * d, d);
#ifdef COUNT_DIST_TIME
            dade::distance_time += stopw.getElapsedTimeMicro();
#endif
            if(d > 0)dist[cur] = tmp_dist;
            else dist[cur] = 0;
            obj[cur] = can;
            cur ++;
        }
    }
#if defined(PROFILE_TIME)
    dade::prof_dco += prof_cycles() - _d0;
#endif
    ResultHeap KNNs;


    if(d == D){
        size_t topk = std::min(k, ncan);
        for(int i=0;i<(int)ncan;i++){
            candidates[i].first = dist[i];
            candidates[i].second = id[obj[i]];
        }
        std::partial_sort(candidates, candidates + topk, candidates + ncan);

        for(int i=0;i<(int)topk;i++){
            KNNs.emplace(candidates[i].first, candidates[i].second);
        }
    }

    if(d < D){
        auto cur_dist = dist;
#if defined(PROFILE_TIME)
        const unsigned long long _d1 = prof_cycles();
#endif
        for(int i=0;i<nprobe;i++){
            int cluster_id = centroid_dist[i].second;
            for(int j=0;j<len[cluster_id];j++){
                size_t can = start[cluster_id] + j;
#ifdef COUNT_DIST_TIME
                StopW stopw = StopW();
#endif
                float tmp_dist = dade::dist_comp(distK, res_data + can * (D-d), query + d, *cur_dist, d);
#ifdef COUNT_DIST_TIME
                dade::distance_time += stopw.getElapsedTimeMicro();
#endif
                if(tmp_dist > 0){
                    KNNs.emplace(tmp_dist, id[can]);
                    if(KNNs.size() > k) KNNs.pop();
                }
                if(KNNs.size() == k && KNNs.top().first < distK){
                    distK = KNNs.top().first;
                }
                cur_dist++;
            }
        }
#if defined(PROFILE_TIME)
        dade::prof_dco += prof_cycles() - _d1;
#endif
    }

    delete [] centroid_dist;
    delete [] dist;
    delete [] candidates;
    delete [] obj;
#if defined(PROFILE_TIME)
    dade::prof_total += prof_cycles() - _s0;
#endif
    return KNNs;
}


void IVF::save(char * filename){
    std::ofstream output(filename, std::ios::binary);

    output.write((char *) &N, sizeof(size_t));
    output.write((char *) &D, sizeof(size_t));
    output.write((char *) &C, sizeof(size_t));
    output.write((char *) &d, sizeof(size_t));

    if(d > 0)output.write((char *) L1_data,  N * d       * sizeof(float));
    if(d < D)output.write((char *) res_data, N * (D - d) * sizeof(float));
    output.write((char *) centroids, C * D * sizeof(float));

    output.write((char *) start, C * sizeof(size_t));
    output.write((char *) len  , C * sizeof(size_t));
    output.write((char *) id   , N * sizeof(size_t));

    output.close();
}

void IVF::load(char * filename){
    std::ifstream input(filename, std::ios::binary);
    cerr << filename << endl;

    if (!input.is_open())
        throw std::runtime_error("Cannot open file");

    input.read((char *) &N, sizeof(size_t));
    input.read((char *) &D, sizeof(size_t));
    input.read((char *) &C, sizeof(size_t));
    input.read((char *) &d, sizeof(size_t));
    cerr << N << " " << D << " " << C << " " << d << endl;

    L1_data   = new float [N * d + 10];
    res_data  = new float [N * (D - d) + 10];
    centroids = new float [C * D];

    start = new size_t [C];
    len   = new size_t [C];
    id    = new size_t [N];

    if(d > 0)input.read((char *) L1_data,  N * d       * sizeof(float));
    if(d < D)input.read((char *) res_data, N * (D - d) * sizeof(float));
    input.read((char *) centroids, C * D * sizeof(float));

    input.read((char *) start, C * sizeof(size_t));
    input.read((char *) len  , C * sizeof(size_t));
    input.read((char *) id   , N * sizeof(size_t));

    input.close();
}
