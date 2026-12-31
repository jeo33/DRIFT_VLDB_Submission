set(PYBIND11_FINDPYTHON ON)
if(PYTHON_EXECUTABLE AND NOT Python_EXECUTABLE)
    set(Python_EXECUTABLE "${PYTHON_EXECUTABLE}")
endif()

if(CMAKE_VERSION VERSION_LESS 3.18)
    find_package(Python REQUIRED COMPONENTS Interpreter Development NumPy)
else()
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module NumPy)
endif()
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_rabitqlib
    rabitq_bindings.cpp
    hnsw_bindings.cpp
    ivf_bindings.cpp
    symqg_bindings.cpp
)

target_include_directories(_rabitqlib PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
rabitq_enable_warnings(_rabitqlib)

target_link_libraries(_rabitqlib PRIVATE
    rabitq_headers
    Python::NumPy
)

install(TARGETS _rabitqlib DESTINATION rabitqlib)
install(FILES __init__.py DESTINATION rabitqlib)
