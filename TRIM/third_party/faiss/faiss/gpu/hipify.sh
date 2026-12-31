#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Usage: ./gpu/hipify.sh
#

function hipify_dir()
{
    cd "$1" || exit
    echo "Hipifying $(pwd)"

    if [ -d ./gpu-tmp ]; then
        echo "Removing old ./gpu-tmp"
        rm -rf ./gpu-tmp
    fi

    if [ -d ./gpu ]; then
        echo "Creating ./gpu-tmp"
        cp -r ./gpu ./gpu-tmp

        for ext in hip cuh h cpp c cu cuh
        do
            while IFS= read -r -d '' src
            do
                sed -i 's@__nv_bfloat162@__hip_bfloat162@' "$src"
                sed -i 's@__nv_bfloat16@__hip_bfloat16@' "$src"
            done <   <(find ./gpu-tmp -name "*.$ext" -print0)
        done
    else
        echo "Can't find the gpu/ dir"
        exit
    fi

    while IFS= read -r -d '' src
    do
        dst="${src//gpu-tmp/gpu-rocm}"

        if [ -d $dst ]; then
            echo "Removing old $dst"
            rm -rf "$dst"
        fi

        echo "Creating $dst"
        mkdir -p "$dst"
    done <   <(find ./gpu-tmp -type d -print0)

    for ext in cu cuh h cpp c
    do
        while IFS= read -r -d '' src
        do
            dst="${src//\.\/gpu-tmp/\.\/gpu-rocm}"
            hipify-perl -o="$dst.tmp" "$src" &
        done <   <(find ./gpu-tmp -name "*.$ext" -print0)
    done
    wait

    while IFS= read -r -d '' src
    do
        dst=${src%.cu.tmp}.hip.tmp
        mv "$src" "$dst"
    done <   <(find ./gpu-rocm -name "*.cu.tmp" -print0)

    if [ -d ./gpu-tmp ]; then
        echo "Removing ./gpu-tmp"
        rm -rf ./gpu-tmp
    fi

    for ext in hip cuh h cpp c
    do
        while IFS= read -r -d '' src
        do
            sed -i 's@#include <faiss/gpu/@#include <faiss/gpu-rocm/@' "$src"
            sed -i 's@thrust::cuda::par@thrust::hip::par@' "$src"
            sed -i 's@#include <hipblas.h>@#include <hipblas/hipblas.h>@' "$src"
            sed -i 's@#include <hiprand_kernel.h>@#include <hiprand/hiprand_kernel.h>@' "$src"
        done <   <(find ./gpu-rocm -name "*.$ext.tmp" -print0)
    done

    for ext in hip cuh h cpp c
    do
        while IFS= read -r -d '' src
        do
            dst=${src%.tmp}
            if test -f "$dst"
            then
                if diff -q "$src" "$dst" >& /dev/null
                then
                    echo "$dst [unchanged]"
                    rm "$src"
                else
                    echo "$dst"
                    mv "$src" "$dst"
                fi
            else
                echo "$dst"
                mv "$src" "$dst"
            fi
        done <   <(find ./gpu-rocm -name "*.$ext.tmp" -print0)
    done

    while IFS= read -r -d '' src
    do
        dst="${src//\.\/gpu/\.\/gpu-rocm}"
        if test -f "$dst"
        then
            if diff -q "$src" "$dst" >& /dev/null
            then
                echo "$dst [unchanged]"
            else
                echo "$dst"
                cp "$src" "$dst"
            fi
        else
            echo "$dst"
            cp "$src" "$dst"
        fi
    done <   <(find ./gpu -name "CMakeLists.txt" -print0)

    other_exts="py"
    for ext in $other_exts
    do
        while IFS= read -r -d '' src
        do
            dst="${src//\.\/gpu/\.\/gpu-rocm}"
            if test -f "$dst"
            then
                if diff -q "$src" "$dst" >& /dev/null
                then
                    echo "$dst [unchanged]"
                else
                    echo "$dst"
                    cp "$src" "$dst"
                fi
            else
                echo "$dst"
                cp "$src" "$dst"
            fi
        done <   <(find ./gpu -name "*.$ext" -print0)
    done
}

dir_name=$(dirname "${BASH_SOURCE[0]}")/..
hipify_dir $dir_name

dir_name=$(dirname "${BASH_SOURCE[0]}")/../../c_api
hipify_dir $dir_name
