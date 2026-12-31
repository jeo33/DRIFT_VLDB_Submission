/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef FAISS_DIRECT_MAP_H
#define FAISS_DIRECT_MAP_H

#include <faiss/invlists/InvertedLists.h>
#include <unordered_map>

namespace faiss {

struct IDSelector;


inline uint64_t lo_build(uint64_t list_id, uint64_t offset) {
    return list_id << 32 | offset;
}

inline uint64_t lo_listno(uint64_t lo) {
    return lo >> 32;
}

inline uint64_t lo_offset(uint64_t lo) {
    return lo & 0xffffffff;
}

struct DirectMap {
    enum Type {
        NoMap = 0,
        Array = 1,
        Hashtable = 2
    };
    Type type;

    std::vector<idx_t> array;
    std::unordered_map<idx_t, idx_t> hashtable;

    DirectMap();

    void set_type(Type new_type, const InvertedLists* invlists, size_t ntotal);

    idx_t get(idx_t id) const;

    bool no() const {
        return type == NoMap;
    }


    void check_can_add(const idx_t* ids);

    void add_single_id(idx_t id, idx_t list_no, size_t offset);

    void clear();


    size_t remove_ids(const IDSelector& sel, InvertedLists* invlists);

    void update_codes(
            InvertedLists* invlists,
            int n,
            const idx_t* ids,
            const idx_t* list_nos,
            const uint8_t* codes);
};

struct DirectMapAdd {
    using Type = DirectMap::Type;

    DirectMap& direct_map;
    DirectMap::Type type;
    size_t ntotal;
    size_t n;
    const idx_t* xids;

    std::vector<idx_t> all_ofs;

    DirectMapAdd(DirectMap& direct_map, size_t n, const idx_t* xids);

    void add(size_t i, idx_t list_no, size_t offset);

    ~DirectMapAdd();
};

}

#endif
