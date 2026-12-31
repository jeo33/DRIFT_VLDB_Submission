/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <thread>

namespace faiss {

class WorkerThread {
   public:
    WorkerThread();

    ~WorkerThread();

    void stop();

    void waitForThreadExit();

    std::future<bool> add(std::function<void()> f);

   private:
    void startThread();
    void threadMain();
    void threadLoop();

    std::thread thread_;

    std::mutex mutex_;

    std::condition_variable monitor_;

    bool wantStop_;

    std::deque<std::pair<std::function<void()>, std::promise<bool>>> queue_;
};

}
