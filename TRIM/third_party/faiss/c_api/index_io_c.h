/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef FAISS_INDEX_IO_C_H
#define FAISS_INDEX_IO_C_H

#include <stdio.h>
#include "IndexBinary_c.h"
#include "Index_c.h"
#include "VectorTransform_c.h"
#include "faiss_c.h"
#include "impl/io_c.h"

#ifdef __cplusplus
extern "C" {
#endif

int faiss_write_index(const FaissIndex* idx, FILE* f);

int faiss_write_index_fname(const FaissIndex* idx, const char* fname);

int faiss_write_index_custom(
        const FaissIndex* idx,
        FaissIOWriter* io_writer,
        int io_flags);

#define FAISS_IO_FLAG_MMAP 1
#define FAISS_IO_FLAG_READ_ONLY 2

int faiss_read_index(FILE* f, int io_flags, FaissIndex** p_out);

int faiss_read_index_fname(const char* fname, int io_flags, FaissIndex** p_out);

int faiss_read_index_custom(
        FaissIOReader* io_reader,
        int io_flags,
        FaissIndex** p_out);

int faiss_write_index_binary(const FaissIndexBinary* idx, FILE* f);

int faiss_write_index_binary_fname(
        const FaissIndexBinary* idx,
        const char* fname);

int faiss_write_index_binary_custom(
        const FaissIndexBinary* idx,
        FaissIOWriter* io_writer);

int faiss_read_index_binary(FILE* f, int io_flags, FaissIndexBinary** p_out);

int faiss_read_index_binary_fname(
        const char* fname,
        int io_flags,
        FaissIndexBinary** p_out);

int faiss_read_index_binary_custom(
        FaissIOReader* io_reader,
        int io_flags,
        FaissIndexBinary** p_out);

int faiss_read_VectorTransform_fname(
        const char* fname,
        FaissVectorTransform** p_out);
#ifdef __cplusplus
}
#endif
#endif
