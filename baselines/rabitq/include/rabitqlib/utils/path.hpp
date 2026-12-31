#pragma once

#include <filesystem>
#include <string_view>

namespace rabitqlib::io_impl {

inline std::filesystem::path filesystem_path(std::string_view filename) {
#if defined(_WIN32)
    return std::filesystem::u8path(filename);
#else
    return std::filesystem::path(filename);
#endif
}

}
