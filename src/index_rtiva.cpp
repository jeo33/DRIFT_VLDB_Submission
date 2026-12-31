#include <iostream>
#include <fstream>
#include <cstring>
#include <getopt.h>

#include "matrix.h"
#include "utils.h"
#include "rtiva/rtiva.h"

using namespace std;

int main(int argc, char* argv[]) {

    const struct option longopts[] = {
        {"data_path",        required_argument, 0, 'd'},
        {"centroid_path",    required_argument, 0, 'c'},
        {"pca_proj_path",    required_argument, 0, 'p'},
        {"eigenvalue_path",  required_argument, 0, 'l'},
        {"pca_full_path",    required_argument, 0, 'P'},
        {"lmds_full_path",   required_argument, 0, 'L'},
        {"index_path",       required_argument, 0, 'i'},
        {0, 0, 0, 0}
    };

    char data_path[256]       = "";
    char centroid_path[256]   = "";
    char pca_proj_path[256]   = "";
    char eigenvalue_path[256] = "";
    char pca_full_path[256]   = "";
    char lmds_full_path[256]  = "";
    char index_path[256]      = "";

    int ind, iarg = 0;
    opterr = 1;
    while (iarg != -1) {
        iarg = getopt_long(argc, argv, "d:c:p:l:P:L:i:", longopts, &ind);
        switch (iarg) {
            case 'd': strcpy(data_path,        optarg); break;
            case 'c': strcpy(centroid_path,    optarg); break;
            case 'p': strcpy(pca_proj_path,    optarg); break;
            case 'l': strcpy(eigenvalue_path,  optarg); break;
            case 'P': strcpy(pca_full_path,    optarg); break;
            case 'L': strcpy(lmds_full_path,   optarg); break;
            case 'i': strcpy(index_path,       optarg); break;
        }
    }

    Matrix<float> X (data_path);
    Matrix<float> C (centroid_path);
    Matrix<float> P (pca_proj_path);
    Matrix<float> L (eigenvalue_path);
    Matrix<float> Pf(pca_full_path);
    Matrix<float> Lf(lmds_full_path);

    RTIVA rtiva(X, C, P, L, Pf, Lf);
    rtiva.save(index_path);

    return 0;
}
