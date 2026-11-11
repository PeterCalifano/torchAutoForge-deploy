#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/pybind11.h>
#include <pybind11/operators.h>
#include <pybind11/iostream.h>
#include <pybind11/functional.h>

{includes}

// Project addition to the default gtwrap module template (cmake/HandlePythonWrapper.cmake):
// every wrapped argument of these four Eigen column-vector types, such as the values of the
// typed tensor makers, accepts only numpy arrays of the exact dtype, as MATLAB already
// enforces. Without noconvert, pybind11 would cast a float64 array into int64 values.
namespace gtwrap::internal
{{
    struct PyNoConvertArgPolicy
    {{
        static pybind11::arg make(const char *name)
        {{
            return pybind11::arg(name).noconvert();
        }}
    }};

    template <>
    struct PyArgPolicy<Eigen::Matrix<float, Eigen::Dynamic, 1>> : PyNoConvertArgPolicy
    {{
    }};

    template <>
    struct PyArgPolicy<Eigen::Matrix<int64_t, Eigen::Dynamic, 1>> : PyNoConvertArgPolicy
    {{
    }};

    template <>
    struct PyArgPolicy<Eigen::Matrix<int32_t, Eigen::Dynamic, 1>> : PyNoConvertArgPolicy
    {{
    }};

    template <>
    struct PyArgPolicy<Eigen::Matrix<uint8_t, Eigen::Dynamic, 1>> : PyNoConvertArgPolicy
    {{
    }};
}} // namespace gtwrap::internal

{boost_class_export}

using namespace std;

namespace py = pybind11;

{submodules}

{module_def} {{
    m_.doc() = "pybind11 wrapper of {module_name}";

{submodules_init}

{wrapped_namespace}

}}
