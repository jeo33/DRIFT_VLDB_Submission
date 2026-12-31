/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/gpu/utils/PtxUtils.cuh>
#include <faiss/gpu/utils/WarpShuffles.cuh>

namespace faiss {
namespace gpu {


template <typename WordT, int Bits>
struct WarpPackedBits {
    static __device__ void write(int laneId, WordT v, bool valid, WordT* out) {
        static_assert(sizeof(WordT) == Bits / 8 && (Bits % 8) == 0, "");
        if (valid) {
            out[laneId] = v;
        }
    }

    static inline __device__ WordT read(int laneId, WordT* in) {
        return in[laneId];
    }

    static inline __device__ WordT postRead(int laneId, WordT v) {
        return v;
    }
};

template <>
struct WarpPackedBits<uint8_t, 6> {
    static __device__ void write(
            int laneId,
            uint8_t v,
            bool valid,
            uint8_t* out) {
        int laneFrom = (laneId * 8) / 6;

        v = valid ? v : 0;
        v &= 0x3f;

        uint8_t vLower =
                (uint8_t)SHFL_SYNC((unsigned int)v, laneFrom, kWarpSize);
        uint8_t vUpper =
                (uint8_t)SHFL_SYNC((unsigned int)v, laneFrom + 1, kWarpSize);

        int typeLane = laneId % 3;
        uint8_t vOut = 0;
        switch (typeLane) {
            case 0:
                vOut = vLower | (vUpper << 6);
                break;
            case 1:
                vOut = (vLower >> 2) | (vUpper << 4);
                break;
            case 2:
                vOut = (vLower >> 4) | (vUpper << 2);
                break;
        }

        if (laneId < kWarpSize * 3 / 4) {
            out[laneId] |= vOut;
        }
    }

    static inline __device__ uint8_t read(int laneId, uint8_t* in) {
        uint8_t v = 0;

        if (laneId < kWarpSize * 3 / 4) {
            v = in[laneId];
        }

        return v;
    }

    static inline __device__ uint8_t postRead(int laneId, uint8_t v) {
        int laneFrom = (laneId * 6) / 8;

        auto vLower = SHFL_SYNC((unsigned int)v, laneFrom, kWarpSize);
        auto vUpper = SHFL_SYNC((unsigned int)v, laneFrom + 1, kWarpSize);
        auto vConcat = (vUpper << 8) | vLower;

        unsigned int pos;
        GET_BITFIELD_U32(pos, 0x2460, (laneId & 0x3) * 4, 4);

        unsigned int out;
        GET_BITFIELD_U32(out, vConcat, pos, 6);

        return out;
    }
};

template <>
struct WarpPackedBits<uint8_t, 5> {
    static __device__ void write(
            int laneId,
            uint8_t v,
            bool valid,
            uint8_t* out) {
        int laneFrom = (laneId * 8) / 5;

        v = valid ? v : 0;
        v &= 0x1f;

        uint8_t lo = (uint8_t)SHFL_SYNC((unsigned int)v, laneFrom, kWarpSize);
        uint8_t hi =
                (uint8_t)SHFL_SYNC((unsigned int)v, laneFrom + 1, kWarpSize);
        uint8_t hi2 =
                (uint8_t)SHFL_SYNC((unsigned int)v, laneFrom + 2, kWarpSize);

        uint8_t vOut = 0;

        switch (laneId % 5) {
            case 0:
                vOut = (lo & 0x1f) | (hi << 5);
                break;
            case 1:
                vOut = (lo >> 3) | (hi << 2) | (hi2 << 7);
                break;
            case 2:
                vOut = (lo >> 1) | (hi << 4);
                break;
            case 3:
                vOut = (lo >> 4) | (hi << 1) | (hi2 << 6);
                break;
            case 4:
                vOut = (lo >> 2) | (hi << 3);
                break;
        }

        if (laneId < 20) {
            out[laneId] |= vOut;
        }
    }

    static inline __device__ uint8_t read(int laneId, uint8_t* in) {
        uint8_t v = 0;

        if (laneId < 20) {
            v = in[laneId];
        }

        return v;
    }

    static inline __device__ uint8_t postRead(int laneId, uint8_t v) {
        int laneFrom = (laneId * 5) / 8;

        auto vLower = SHFL_SYNC((unsigned int)v, laneFrom, kWarpSize);
        auto vUpper = SHFL_SYNC((unsigned int)v, laneFrom + 1, kWarpSize);
        auto vConcat = (vUpper << 8) | vLower;

        unsigned int pos;
        GET_BITFIELD_U32(pos, 0x36147250, (laneId & 0x7) * 4, 4);

        unsigned int out;
        GET_BITFIELD_U32(out, vConcat, pos, 5);

        return out;
    }
};

template <>
struct WarpPackedBits<uint8_t, 4> {
    static __device__ void write(
            int laneId,
            uint8_t v,
            bool valid,
            uint8_t* out) {
        int laneFrom = laneId * 2;

        v = valid ? v : 0;

        uint8_t vLower =
                (uint8_t)SHFL_SYNC((unsigned int)v, laneFrom, kWarpSize);
        uint8_t vUpper =
                (uint8_t)SHFL_SYNC((unsigned int)v, laneFrom + 1, kWarpSize);

        uint8_t vOut = (vLower & 0xf) | (vUpper << 4);

        if (laneId < kWarpSize / 2) {
            out[laneId] |= vOut;
        }
    }

    static inline __device__ uint8_t read(int laneId, uint8_t* in) {
        uint8_t v = 0;

        if (laneId < kWarpSize / 2) {
            v = in[laneId];
        }

        return v;
    }

    static inline __device__ uint8_t postRead(int laneId, uint8_t v) {
        int laneFrom = laneId / 2;
        auto v2 = shfl((unsigned int)v, laneFrom);
        return getBitfield(v2, (laneId & 0x1) * 4, 4);
    }
};

}
}
