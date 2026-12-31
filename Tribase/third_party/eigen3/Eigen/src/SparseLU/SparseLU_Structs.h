// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2012 Désiré Nuentsa-Wakam <desire.nuentsa_wakam@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.


#ifndef EIGEN_LU_STRUCTS
#define EIGEN_LU_STRUCTS
namespace Eigen {
namespace internal {
  
typedef enum {LUSUP, UCOL, LSUB, USUB, LLVL, ULVL} MemType; 

template <typename IndexVector, typename ScalarVector>
struct LU_GlobalLU_t {
  typedef typename IndexVector::Scalar StorageIndex; 
  IndexVector xsup;
  IndexVector supno;
  ScalarVector  lusup;
  IndexVector lsub;
  IndexVector xlusup;
  IndexVector xlsub;
  Index   nzlmax;
  Index   nzlumax;
  ScalarVector  ucol;
  IndexVector usub;
  IndexVector xusub;
  Index   nzumax;
  Index   n;
  Index   num_expansions; 
};

struct perfvalues {
  Index panel_size;
  Index relax;
  Index maxsuper;
  Index rowblk;
  Index colblk;
  Index fillfactor;
}; 

}

}
#endif
