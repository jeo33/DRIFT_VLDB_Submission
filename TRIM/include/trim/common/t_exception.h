/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
#pragma once

#include <exception>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef __GNUG__
#include <cxxabi.h>
#endif

namespace trim {

class TrimException : public std::exception {
 public:
  explicit TrimException(const std::string& msg);

  TrimException(const std::string& msg, const char* funcName, const char* file, int line);

  const char* what() const noexcept override;

  std::string msg;
};

void trim_handle_exceptions(std::vector<std::pair<int, std::exception_ptr>>& exceptions);

std::string trim_demangle_cpp_symbol(const char* name);

}

namespace trim {

TrimException::TrimException(const std::string& m) : msg(m) {}

TrimException::TrimException(const std::string& m, const char* funcName, const char* file,
                               int line) {
  int size = snprintf(nullptr, 0, "Error in %s at %s:%d: %s", funcName, file, line, m.c_str());
  msg.resize(size + 1);
  snprintf(&msg[0], msg.size(), "Error in %s at %s:%d: %s", funcName, file, line, m.c_str());
}

const char* TrimException::what() const noexcept { return msg.c_str(); }

void trim_handle_exceptions(std::vector<std::pair<int, std::exception_ptr>>& exceptions) {
  if (exceptions.size() == 1) {
    std::rethrow_exception(exceptions.front().second);

  } else if (exceptions.size() > 1) {
    std::stringstream ss;

    for (auto& p : exceptions) {
      try {
        std::rethrow_exception(p.second);
      } catch (std::exception& ex) {
        if (ex.what()) {
          ss << "Exception thrown from index " << p.first << ": " << ex.what() << "\n";
        } else {
          ss << "Unknown exception thrown from index " << p.first << "\n";
        }
      } catch (...) {
        ss << "Unknown exception thrown from index " << p.first << "\n";
      }
    }

    throw TrimException(ss.str());
  }
}


std::string trim_demangle_cpp_symbol(const char* name) {
#ifdef __GNUG__
  int status = -1;
  const char* res = abi::__cxa_demangle(name, nullptr, nullptr, &status);
  std::string sres;
  if (status == 0) {
    sres = res;
  }
  free((void*)res);
  return sres;
#else
  return std::string(name);
#endif
}

}
