#include <pybind11/pybind11.h>

#include "rabitqlib/defines.hpp"
#include "rabitqlib/utils/rotator.hpp"

namespace py = pybind11;

void register_hnsw(py::module_& m);
void register_ivf(py::module_& m);
void register_symqg(py::module_& m);

PYBIND11_MODULE(_rabitqlib, m) {
    m.doc() = "RabitQ Python bindings combined module";

    py::enum_<rabitqlib::MetricType>(m, "MetricType")
        .value("L2", rabitqlib::METRIC_L2)
        .value("IP", rabitqlib::METRIC_IP)
        .export_values();

    py::enum_<rabitqlib::RotatorType>(m, "RotatorType")
        .value("FhtKacRotator", rabitqlib::RotatorType::FhtKacRotator)
        .value("MatrixRotator", rabitqlib::RotatorType::MatrixRotator)
        .export_values();

    register_hnsw(m);
    register_ivf(m);
    register_symqg(m);
}
