


#pragma once

#include <cmath>
#include <limits>
#include <queue>
#include <vector>
#include <iostream>
#include <omp.h>

using namespace std;

#ifdef IVF_HAND_SIMD
#include <immintrin.h>
static inline float ivf_hs_sqr(const float* a, const float* b, int n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(); int i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 t0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i));
        const __m512 t1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        s0 = _mm512_fmadd_ps(t0, t0, s0); s1 = _mm512_fmadd_ps(t1, t1, s1);
    }
    if (i + 16 <= n) { const __m512 t0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)); s0 = _mm512_fmadd_ps(t0, t0, s0); i += 16; }
    if (i < n) { const __mmask16 m = (__mmask16)((1u << (n - i)) - 1);
        const __m512 t1 = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i)); s1 = _mm512_fmadd_ps(t1, t1, s1); }
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}
#endif

namespace dade{

unsigned int D = 960;
float epsilon0 = 2.1;
unsigned int delta_d = 32;

bool USE_PCA = false;
vector<float> lmds;
vector<float> cdf_lmd;
vector<float> epsilon;
float significance = 0.1;

bool FIX_DIM = false;
unsigned int fixed_d = 32;

long double distance_time = 0;
unsigned long long tot_dimension = 0;
unsigned long long tot_dist_calculation = 0;
unsigned long long tot_full_dist = 0;

#if defined(PROFILE_TIME)


unsigned long long prof_total     = 0;
unsigned long long prof_dco       = 0;
unsigned long long prof_transform = 0;
#endif

void clear(){
    distance_time = 0;
    tot_dimension = 0;
    tot_dist_calculation = 0;
    tot_full_dist = 0;
#if defined(PROFILE_TIME)

    prof_total = 0;
    prof_dco   = 0;
#endif
}

void compute_cdf_lmd(){
    float sum = 0;
    cdf_lmd.push_back(sum);
    for(int i = 0; i < D; ++i){
        sum += lmds[i];
        cdf_lmd.push_back(sum);
    }
}


inline float ratio(const int &D, const int &i){
    if(i == D)return 1.0;
    else if(USE_PCA){
        return cdf_lmd[i] / cdf_lmd[D] * (1.0 + epsilon[i]) * (1.0 + epsilon[i]);
    }else{
        return 1.0 * i / D * (1.0 + epsilon0 / std::sqrt(i)) * (1.0 + epsilon0 / std::sqrt(i));
    }
}


float dist_comp(const float& dis, const void *data, const void *query,
                    float res = 0, int i = 0){
    if (FIX_DIM){
        float * q = (float *) query;
        float * d = (float *) data;

#ifdef IVF_HAND_SIMD
        res = ivf_hs_sqr(d, q, (int)fixed_d);
#else
        res = 0.0f;
        for (int j = 0; j < (int)fixed_d; j++) {
            float t = d[j] - q[j];
            res += t * t;
        }
#endif
#ifdef COUNT_DIMENSION
        tot_dimension += fixed_d;
#endif
        if (res >= dis){
            return -res;
        }else{
            return res;
        }
    }
    else{

        if(i && res >= dis * ratio(D, i)){
#ifdef COUNT_DIMENSION
            tot_dimension += i;
#endif
            if(USE_PCA) return -res * cdf_lmd[D] / cdf_lmd[i];
            else return -res * D / i;
        }
        float * q = (float *) query;
        float * d = (float *) data;

        while(i < (int)D){

            int check = std::min((int)delta_d, (int)D-i);

#ifdef IVF_HAND_SIMD
            res += ivf_hs_sqr(d, q, check);
#else
            for (int j = 0; j < check; j++) {
                float t = d[j] - q[j];
                res += t * t;
            }
#endif
            d += check;
            q += check;
            i += check;

            if(res >= dis * ratio(D, i)){
#ifdef COUNT_DIMENSION
                tot_dimension += i;
#endif


                if(USE_PCA) return -res * cdf_lmd[D] / cdf_lmd[i];
                else return -res * D / i;
            }
        }
#ifdef COUNT_DIMENSION
            tot_dimension += D;
#endif

        return res;
    }
}

};

float sqr_dist(float* a, float* b, int D){
#ifdef IVF_HAND_SIMD
    return ivf_hs_sqr(a, b, D);
#endif
    float ret = 0.0f;
    for (int i = 0; i < D; i++) {
        float tmp = a[i] - b[i];
        ret += tmp * tmp;
    }
    return ret;
}
