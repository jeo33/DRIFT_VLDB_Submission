/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/impl/io.h>
#include <faiss/invlists/InvertedLists.h>
#include <string>

namespace faiss {

struct InvertedListsIOHook {
    const std::string key;
    const std::string classname;

    InvertedListsIOHook(const std::string& key, const std::string& classname);

    virtual void write(const InvertedLists* ils, IOWriter* f) const = 0;

    virtual InvertedLists* read(IOReader* f, int io_flags) const = 0;

    virtual InvertedLists* read_ArrayInvertedLists(
            IOReader* f,
            int io_flags,
            size_t nlist,
            size_t code_size,
            const std::vector<size_t>& sizes) const;

    virtual ~InvertedListsIOHook() {}


    static void add_callback(InvertedListsIOHook*);
    static void print_callbacks();
    static InvertedListsIOHook* lookup(int h);
    static InvertedListsIOHook* lookup_classname(const std::string& classname);
};

}
