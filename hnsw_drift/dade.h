


#pragma once

#include <cmath>
#include <limits>
#include <queue>
#include <vector>
#include <iostream>
#include <omp.h>

using namespace std;

namespace dade{

unsigned int D = 960;
float epsilon0 = 2.1;
unsigned int delta_d = 32;
unsigned int first_check = 0;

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

        res = 0.0f;
        for (int j = 0; j < (int)fixed_d; j++) {
            float t = d[j] - q[j];
            res += t * t;
        }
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
            for (int j = 0; j < check; j++) {
                float t = d[j] - q[j];
                res += t * t;
            }
            d += check;
            q += check;
            i += check;
            if((i >= (int)first_check || i == (int)D) && res >= dis * ratio(D, i)){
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
    float ret = 0.0f;
    for (int i = 0; i < D; i++) {
        float tmp = a[i] - b[i];
        ret += tmp * tmp;
    }
    return ret;
}

