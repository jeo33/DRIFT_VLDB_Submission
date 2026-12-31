/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

//  Copyright 2004-present Facebook. All Rights Reserved
// -*- c++ -*-
// I/O code for indexes

#ifndef FAISS_INDEX_IO_C_H
#define FAISS_INDEX_IO_C_H

#include <stdio.h>
#include "IndexBinary_c.h"
#include "Index_c.h"
#include "faiss_c.h"

#ifdef __cplusplus
extern "C" {
#endif

int faiss_write_index(const FaissIndex* idx, FILE* f);

int faiss_write_index_fname(const FaissIndex* idx, const char* fname);

#define FAISS_IO_FLAG_MMAP 1
#define FAISS_IO_FLAG_READ_ONLY 2

int faiss_read_index(FILE* f, int io_flags, FaissIndex** p_out);

int faiss_read_index_fname(const char* fname, int io_flags, FaissIndex** p_out);

int faiss_write_index_binary(const FaissIndexBinary* idx, FILE* f);

int faiss_write_index_binary_fname(
        const FaissIndexBinary* idx,
        const char* fname);

int faiss_read_index_binary(FILE* f, int io_flags, FaissIndexBinary** p_out);

int faiss_read_index_binary_fname(
        const char* fname,
        int io_flags,
        FaissIndexBinary** p_out);
#ifdef __cplusplus
}
#endif
#endif
