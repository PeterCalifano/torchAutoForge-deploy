# Register compiled product tests while excluding known non-test sources.
set(EXCLUDED_LIST "test_to_exclude")
if(NOT ENABLE_ORT)
  # These sources exercise the ONNX Runtime backend or load the ONNX fixture directly.
  list(APPEND EXCLUDED_LIST
    testCInferenceManager_ORT testFeatureMatchingOnnx testFilmCentroidingOnnx testReloadSafety)
endif()
if(NOT ENABLE_TENSORRT)
  # This source loads generated engines through the standalone TensorRT backend.
  list(APPEND EXCLUDED_LIST testCInferenceManager_TensorRT)
endif()

add_tests(${project_name}
  EXCLUDED_LIST TESTS_LIST
  ${CUDA_COMPILE_TARGET}
  CATCH2_TEST_PROPERTIES Catch2::Catch2WithMain)

# Exercise benchmark CLI behavior through the public model facade.
if(ENABLE_TESTS AND BUILD_TESTING AND TARGET benchmark_model)
  set(_benchmark_fixture_model
    "${PROJECT_SOURCE_DIR}/tests/matlab/testSamples/tracedSampleModel.onnx")
  set(_benchmark_centroid_config
    "${CMAKE_CURRENT_SOURCE_DIR}/model_configs/centroiding_fixture.ptafmodel")
  set(_benchmark_matcher_config
    "${CMAKE_CURRENT_SOURCE_DIR}/model_configs/mixed_dtype_matcher.ptafmodel")

  add_test(NAME ${LIB_NAMESPACE}_benchmark_model_cli_help
    COMMAND $<TARGET_FILE:benchmark_model> --help)

  set_tests_properties(${LIB_NAMESPACE}_benchmark_model_cli_help PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "model.ptafmodel")

  # Manifest and raw-ONNX smoke runs load an ONNX fixture and need the ORT backend.
  if(ENABLE_ORT)
    add_test(NAME ${LIB_NAMESPACE}_benchmark_model_manifest_smoke
      COMMAND $<TARGET_FILE:benchmark_model>
              "${_benchmark_centroid_config}"
              --iterations 1
              --warmup 0)

    set_tests_properties(${LIB_NAMESPACE}_benchmark_model_manifest_smoke PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
      PASS_REGULAR_EXPRESSION "task=centroiding")

    add_test(NAME ${LIB_NAMESPACE}_benchmark_model_preserves_manifest_targets
      COMMAND $<TARGET_FILE:benchmark_model>
              "${_benchmark_centroid_config}" --device 0 --iterations 1 --warmup 0)

    set_tests_properties(${LIB_NAMESPACE}_benchmark_model_preserves_manifest_targets PROPERTIES
      PASS_REGULAR_EXPRESSION "requested_targets=cpu")

    add_test(NAME ${LIB_NAMESPACE}_benchmark_model_raw_onnx_smoke
      COMMAND $<TARGET_FILE:benchmark_model>
              "${_benchmark_fixture_model}"
              --task centroiding
              --targets cpu
              --no-fallback
              --input-shape 1,11
              --iterations 1
              --warmup 0)

    set_tests_properties(${LIB_NAMESPACE}_benchmark_model_raw_onnx_smoke PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
      PASS_REGULAR_EXPRESSION "task=centroiding")

    # The typed tuple entry feeds zero inputs of each model dtype to a mixed-dtype matcher.
    add_test(NAME ${LIB_NAMESPACE}_benchmark_model_tensors_entry_mixed_dtype
      COMMAND $<TARGET_FILE:benchmark_model>
              "${_benchmark_matcher_config}"
              --entry tensors
              --iterations 2
              --warmup 0)

    set_tests_properties(${LIB_NAMESPACE}_benchmark_model_tensors_entry_mixed_dtype PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
      PASS_REGULAR_EXPRESSION "median_ms=")

    add_test(NAME ${LIB_NAMESPACE}_benchmark_model_single_float_input_entry
      COMMAND $<TARGET_FILE:benchmark_model>
              "${_benchmark_fixture_model}"
              --task centroiding
              --targets cpu
              --no-fallback
              --input-shape 1,11
              --entry single_float_input
              --iterations 1
              --warmup 0)

    set_tests_properties(${LIB_NAMESPACE}_benchmark_model_single_float_input_entry PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
      PASS_REGULAR_EXPRESSION "entry=single_float_input")
  endif()

  # Thread counts are rejected for a TensorRT artifact before loading, in every backend build.
  add_test(NAME ${LIB_NAMESPACE}_benchmark_model_rejects_ort_threads_for_tensorrt
    COMMAND $<TARGET_FILE:benchmark_model>
            "${CMAKE_CURRENT_BINARY_DIR}/missing_model.engine"
            --intra-op-threads 2
            --iterations 1
            --warmup 0)

  set_tests_properties(${LIB_NAMESPACE}_benchmark_model_rejects_ort_threads_for_tensorrt PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "apply to the onnxruntime backend only")

  add_test(NAME ${LIB_NAMESPACE}_benchmark_model_rejects_unknown_target
    COMMAND $<TARGET_FILE:benchmark_model>
            "${_benchmark_centroid_config}"
            --targets imaginary
            --iterations 1
            --warmup 0)

  set_tests_properties(${LIB_NAMESPACE}_benchmark_model_rejects_unknown_target PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    WILL_FAIL TRUE)

  add_test(NAME ${LIB_NAMESPACE}_benchmark_model_rejects_negative_trt_profile
    COMMAND $<TARGET_FILE:benchmark_model>
            "${_benchmark_centroid_config}"
            --trt-profile -1
            --iterations 1
            --warmup 0)

  set_tests_properties(${LIB_NAMESPACE}_benchmark_model_rejects_negative_trt_profile PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    WILL_FAIL TRUE)
endif()

# Report compiled backends; the report itself must work in every backend configuration.
if(ENABLE_TESTS AND BUILD_TESTING AND TARGET get_build_info)
  add_test(NAME ${LIB_NAMESPACE}_get_build_info_cli_help
    COMMAND $<TARGET_FILE:get_build_info> --help)

  set_tests_properties(${LIB_NAMESPACE}_get_build_info_cli_help PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "--require-backends")

  add_test(NAME ${LIB_NAMESPACE}_get_build_info_reports_all_backends
    COMMAND $<TARGET_FILE:get_build_info>)

  set_tests_properties(${LIB_NAMESPACE}_get_build_info_reports_all_backends PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "onnxruntime: compiled=.*tensorrt_engine: compiled=")

  if(ENABLE_ORT)
    add_test(NAME ${LIB_NAMESPACE}_get_build_info_ort_compiled
      COMMAND $<TARGET_FILE:get_build_info> --require-backends onnxruntime)

    set_tests_properties(${LIB_NAMESPACE}_get_build_info_ort_compiled PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
      PASS_REGULAR_EXPRESSION "onnxruntime: compiled=yes")

    add_test(NAME ${LIB_NAMESPACE}_get_build_info_cpu_preflight
      COMMAND $<TARGET_FILE:get_build_info> --require-targets cpu)

    set_tests_properties(${LIB_NAMESPACE}_get_build_info_cpu_preflight PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
      PASS_REGULAR_EXPRESSION "required_targets_available=cpu")
  else()
    add_test(NAME ${LIB_NAMESPACE}_get_build_info_ort_disabled
      COMMAND $<TARGET_FILE:get_build_info> --require-backends onnxruntime)

    set_tests_properties(${LIB_NAMESPACE}_get_build_info_ort_disabled PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
      WILL_FAIL TRUE)

    add_test(NAME ${LIB_NAMESPACE}_get_build_info_targets_need_ort
      COMMAND $<TARGET_FILE:get_build_info> --require-targets cpu)

    # The regex check replaces the exit-code check; the explicit message is the contract.
    set_tests_properties(${LIB_NAMESPACE}_get_build_info_targets_need_ort PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
      PASS_REGULAR_EXPRESSION "needs the ONNX Runtime backend")
  endif()
endif()

# Exercise the generic inference CLI. Help and backend listing work in every configuration.
if(ENABLE_TESTS AND BUILD_TESTING AND TARGET run_inference)
  add_test(NAME ${LIB_NAMESPACE}_run_inference_cli_help
    COMMAND $<TARGET_FILE:run_inference> --help)

  set_tests_properties(${LIB_NAMESPACE}_run_inference_cli_help PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "--backend")

  add_test(NAME ${LIB_NAMESPACE}_run_inference_list_backends
    COMMAND $<TARGET_FILE:run_inference> --list-backends)

  set_tests_properties(${LIB_NAMESPACE}_run_inference_list_backends PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "onnxruntime: compiled=.*tensorrt_engine: compiled=")

  add_test(NAME ${LIB_NAMESPACE}_run_inference_rejects_missing_model
    COMMAND $<TARGET_FILE:run_inference>
            "${CMAKE_CURRENT_BINARY_DIR}/missing_model.onnx")

  set_tests_properties(${LIB_NAMESPACE}_run_inference_rejects_missing_model PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    WILL_FAIL TRUE)

  add_test(NAME ${LIB_NAMESPACE}_run_inference_rejects_ort_flags_for_tensorrt
    COMMAND $<TARGET_FILE:run_inference>
            "${CMAKE_CURRENT_BINARY_DIR}/missing_model.engine"
            --intra-op-threads 2)

  set_tests_properties(${LIB_NAMESPACE}_run_inference_rejects_ort_flags_for_tensorrt PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "onnxruntime backend only")

  add_test(NAME ${LIB_NAMESPACE}_run_inference_list_backends_rejects_other_options
    COMMAND $<TARGET_FILE:run_inference> --list-backends --fill 0)

  set_tests_properties(
    ${LIB_NAMESPACE}_run_inference_list_backends_rejects_other_options PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "cannot be combined")

  add_test(NAME ${LIB_NAMESPACE}_run_inference_rejects_unknown_extension
    COMMAND $<TARGET_FILE:run_inference> "${CMAKE_CURRENT_BINARY_DIR}/model.bin")

  set_tests_properties(${LIB_NAMESPACE}_run_inference_rejects_unknown_extension PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "Unsupported model artifact extension")
endif()

# Exercise one-shot ONNX inference and its explicit metadata-only mode.
if(ENABLE_TESTS AND BUILD_TESTING AND TARGET run_inference AND ENABLE_ORT)
  set(_run_inference_fixture_model
    "${PROJECT_SOURCE_DIR}/tests/matlab/testSamples/tracedSampleModel.onnx")
  set(_run_inference_fixture_input
    "${CMAKE_CURRENT_SOURCE_DIR}/test_data/run_inference_input_1x11.f32")

  add_test(NAME ${LIB_NAMESPACE}_run_inference_metadata_only
    COMMAND $<TARGET_FILE:run_inference>
            "${_run_inference_fixture_model}"
            --metadata-only)

  set_tests_properties(${LIB_NAMESPACE}_run_inference_metadata_only PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "model\\.input\\[0\\]\\.shape=\\[-1,11\\]")

  add_test(NAME ${LIB_NAMESPACE}_run_inference_metadata_rejects_tensor_source
    COMMAND $<TARGET_FILE:run_inference>
            "${_run_inference_fixture_model}"
            --metadata-only
            --fill 0)

  set_tests_properties(
    ${LIB_NAMESPACE}_run_inference_metadata_rejects_tensor_source PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    WILL_FAIL TRUE)

  add_test(NAME ${LIB_NAMESPACE}_run_inference_zero_fill
    COMMAND $<TARGET_FILE:run_inference>
            "${_run_inference_fixture_model}"
            --shape 1,11
            --fill 0)

  set_tests_properties(${LIB_NAMESPACE}_run_inference_zero_fill PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "output\\[0\\]\\.values=")

  add_test(NAME ${LIB_NAMESPACE}_run_inference_raw_input_and_output
    COMMAND $<TARGET_FILE:run_inference>
            "${_run_inference_fixture_model}"
            --shape 1,11
            --input "${_run_inference_fixture_input}"
            --output-dir "${CMAKE_CURRENT_BINARY_DIR}/run_inference_cli_outputs")

  set_tests_properties(${LIB_NAMESPACE}_run_inference_raw_input_and_output PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    PASS_REGULAR_EXPRESSION "output\\[0\\]\\.file=.*0_output\\.f32")

  add_test(NAME ${LIB_NAMESPACE}_run_inference_requires_input_source
    COMMAND $<TARGET_FILE:run_inference> "${_run_inference_fixture_model}")

  set_tests_properties(${LIB_NAMESPACE}_run_inference_requires_input_source PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
    WILL_FAIL TRUE)

endif()

# Keep Jetson orchestration coverage as a target-owned dry run on hosted systems.
if(ENABLE_TESTS AND BUILD_TESTING AND TARGET benchmark_model AND TARGET get_build_info)
  add_test(NAME ${LIB_NAMESPACE}_jetson_runtime_runner_dry_run
    COMMAND ${PYTHON_EXECUTABLE}
            "${PROJECT_SOURCE_DIR}/scripts/run_jetson_runtime_smoke.py"
            --dry-run
            --build-dir "${PROJECT_BINARY_DIR}"
            --ort-model "${PROJECT_SOURCE_DIR}/tests/matlab/testSamples/tracedSampleModel.onnx"
            --device 0
            --iterations 1
            --warmup 0)

  set_tests_properties(${LIB_NAMESPACE}_jetson_runtime_runner_dry_run PROPERTIES
    PASS_REGULAR_EXPRESSION "jetson_runtime_smoke_dry_run=ok")
endif()

# Exercise the generated Python facade when wrapper generation is enabled.
set(_python_wrapper_option_name "${LIB_NAMESPACE}_BUILD_PYTHON_WRAPPER")
set(_python_wrapper_target "${${PROJECT_NAME}_PYTHON_WRAPPER_TARGET}")

# Verify the wrapped backend build report in every backend configuration.
if(ENABLE_TESTS
  AND BUILD_TESTING
  AND ${_python_wrapper_option_name}
  AND TARGET ${_python_wrapper_target})
  get_property(_cached_python_executable CACHE PYTHON_EXECUTABLE PROPERTY VALUE)
  if(NOT "${_cached_python_executable}" STREQUAL "")
    set(_python_build_info_executable "${_cached_python_executable}")
  else()
    set(_python_build_info_executable "${PYTHON_EXECUTABLE}")
  endif()

  add_test(NAME ${LIB_NAMESPACE}_python_backend_build_info
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python:$ENV{PYTHONPATH}"
            "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
            ${_python_build_info_executable}
            "${PROJECT_SOURCE_DIR}/tests/python/test_backend_build_info_smoke.py"
            --expect-ort "${ENABLE_ORT}"
            --expect-tensorrt "${ENABLE_TENSORRT}")

  set_tests_properties(${LIB_NAMESPACE}_python_backend_build_info PROPERTIES
    WORKING_DIRECTORY "${PROJECT_BINARY_DIR}/python"
    PASS_REGULAR_EXPRESSION "python_backend_build_info=ok")

  # Typed tensors run in every wrapper build; the matcher cases skip without ORT.
  if(ENABLE_PYTHON_TESTS)
    add_test(NAME ${LIB_NAMESPACE}_python_typed_tensor_bindings
      COMMAND ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python:$ENV{PYTHONPATH}"
              "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
              "PYTHONDONTWRITEBYTECODE=1"
              ${_python_build_info_executable} -m pytest -q -rs -p no:cacheprovider
              "${PROJECT_SOURCE_DIR}/tests/python/test_typed_tensor_bindings.py")

    # pytest exits with 5 when the whole module is skipped, for example without numpy.
    set_tests_properties(${LIB_NAMESPACE}_python_typed_tensor_bindings PROPERTIES
      WORKING_DIRECTORY "${PROJECT_BINARY_DIR}/python"
      LABELS "python;pytest"
      SKIP_RETURN_CODE 5
      TIMEOUT 120)

    # The wrapper and manifest checks run in every wrapper build; the ORT cases skip without ORT.
    add_test(NAME ${LIB_NAMESPACE}_python_allocation_limit
      COMMAND ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python:$ENV{PYTHONPATH}"
              "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
              "PYTHONDONTWRITEBYTECODE=1"
              ${_python_build_info_executable} -m pytest -q -rs -p no:cacheprovider
              "${PROJECT_SOURCE_DIR}/tests/python/test_allocation_limit.py")
    set_tests_properties(${LIB_NAMESPACE}_python_allocation_limit PROPERTIES
      WORKING_DIRECTORY "${PROJECT_BINARY_DIR}/python"
      LABELS "python;pytest"
      SKIP_RETURN_CODE 5
      TIMEOUT 120)

    # The provider settings are read without a model, so these run in every wrapper build.
    add_test(NAME ${LIB_NAMESPACE}_python_ort_provider_settings
      COMMAND ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python:$ENV{PYTHONPATH}"
              "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
              "PYTHONDONTWRITEBYTECODE=1"
              ${_python_build_info_executable} -m pytest -q -rs -p no:cacheprovider
              "${PROJECT_SOURCE_DIR}/tests/python/test_ort_provider_settings.py")
    set_tests_properties(${LIB_NAMESPACE}_python_ort_provider_settings PROPERTIES
      WORKING_DIRECTORY "${PROJECT_BINARY_DIR}/python"
      LABELS "python;pytest"
      SKIP_RETURN_CODE 5
      TIMEOUT 120)

    # The contract is filled by hand, so this runs in every wrapper build.
    add_test(NAME ${LIB_NAMESPACE}_python_model_contract_json
      COMMAND ${CMAKE_COMMAND} -E env
              "PYTHONPATH=${PROJECT_BINARY_DIR}/python:$ENV{PYTHONPATH}"
              "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
              "PYTHONDONTWRITEBYTECODE=1"
              ${_python_build_info_executable} -m pytest -q -rs -p no:cacheprovider
              "${PROJECT_SOURCE_DIR}/tests/python/test_model_contract_json.py")
    set_tests_properties(${LIB_NAMESPACE}_python_model_contract_json PROPERTIES
      WORKING_DIRECTORY "${PROJECT_BINARY_DIR}/python"
      LABELS "python;pytest"
      SKIP_RETURN_CODE 5
      TIMEOUT 120)

    execute_process(COMMAND ${_python_build_info_executable} -B -c "import numpy, PIL, pytest"
      RESULT_VARIABLE _centroiding_python_imports ERROR_QUIET)
    if(_centroiding_python_imports EQUAL 0)
      add_test(NAME ${LIB_NAMESPACE}_python_yolo_image
        COMMAND ${CMAKE_COMMAND} -E env
          "PYTHONPATH=${PROJECT_BINARY_DIR}/python:$ENV{PYTHONPATH}"
          "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
          "PYTHONDONTWRITEBYTECODE=1"
          ${_python_build_info_executable} -m pytest -q -p no:cacheprovider
          "${PROJECT_SOURCE_DIR}/examples/object_detection_yoloV7/test/test_yolo_image.py")
      set_tests_properties(${LIB_NAMESPACE}_python_yolo_image PROPERTIES
        LABELS "python;pytest" TIMEOUT 120)

      if(NOT ENABLE_ORT)
        set(_centroiding_filter -k "test_selection or frame_paths")
      elseif(NOT ENABLE_TENSORRT OR NOT EXISTS "$ENV{PTAFDEPLOY_TENSORRT_TEST_ENGINE}")
        set(_centroiding_filter -k "not raw_engine")
      endif()

      add_test(NAME ${LIB_NAMESPACE}_python_centroiding_sequence
        COMMAND ${CMAKE_COMMAND} -E env
          "PYTHONPATH=${PROJECT_BINARY_DIR}/python:$ENV{PYTHONPATH}"
          "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
          "PYTHONDONTWRITEBYTECODE=1"
          "PTAFDEPLOY_TENSORRT_TEST_ENGINE=$ENV{PTAFDEPLOY_TENSORRT_TEST_ENGINE}"
          ${_python_build_info_executable} -m pytest -q -p no:cacheprovider ${_centroiding_filter}
          "${PROJECT_SOURCE_DIR}/examples/centroiding_models/test/test_centroiding_sequence.py")
      set_tests_properties(${LIB_NAMESPACE}_python_centroiding_sequence PROPERTIES
        LABELS "python;pytest" TIMEOUT 120)
    endif()
  endif()
endif()

if(ENABLE_TESTS
  AND BUILD_TESTING
  AND ENABLE_ORT
  AND ${_python_wrapper_option_name}
  AND TARGET ${_python_wrapper_target})

  set(_python_smoke_test_name "${LIB_NAMESPACE}_python_facade_smoke")
  set(_python_fixture_model "${PROJECT_SOURCE_DIR}/tests/matlab/testSamples/tracedSampleModel.onnx")
  set(_python_centroid_config
    "${CMAKE_CURRENT_SOURCE_DIR}/model_configs/centroiding_fixture.ptafmodel")
  set(_python_smoke_script "${PROJECT_SOURCE_DIR}/tests/python/test_inference_facade_smoke.py")
  get_property(_cached_python_executable CACHE PYTHON_EXECUTABLE PROPERTY VALUE)

  if(NOT "${_cached_python_executable}" STREQUAL "")
    set(_python_smoke_executable "${_cached_python_executable}")
  else()
    set(_python_smoke_executable "${PYTHON_EXECUTABLE}")
  endif()

  add_test(NAME ${_python_smoke_test_name}
    COMMAND ${CMAKE_COMMAND} -E env
            "PYTHONPATH=${PROJECT_BINARY_DIR}/python:$ENV{PYTHONPATH}"
            "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}"
            ${_python_smoke_executable}
            "${_python_smoke_script}"
            --model "${_python_fixture_model}"
            --config "${_python_centroid_config}")

  set_tests_properties(${_python_smoke_test_name} PROPERTIES
    WORKING_DIRECTORY "${PROJECT_BINARY_DIR}/python")
endif()

# Exercise the generated MATLAB facade when MATLAB and its wrapper are available.
set(_matlab_wrapper_option_name "${LIB_NAMESPACE}_BUILD_MATLAB_WRAPPER")
if(ENABLE_TESTS AND BUILD_TESTING AND ENABLE_ORT AND ${_matlab_wrapper_option_name})
  find_program(_matlab_smoke_executable
    NAMES matlab
    HINTS "${Matlab_ROOT_DIR}/bin"
    NO_CACHE)

  if(_matlab_smoke_executable AND DEFINED LIBNAME_WRAP_TARGET)
    set(_matlab_wrapper_dir "${PROJECT_BINARY_DIR}/wrap/${LIBNAME_WRAP_TARGET}")
    set(_matlab_mex_dir "${PROJECT_BINARY_DIR}/wrap/${LIBNAME_WRAP_TARGET}_mex")
    set(_matlab_fixture_model
      "${PROJECT_SOURCE_DIR}/tests/matlab/testSamples/tracedSampleModel.onnx")
    set(_matlab_centroid_config
      "${CMAKE_CURRENT_SOURCE_DIR}/model_configs/centroiding_fixture.ptafmodel")
    set(_matlab_object_detection_config
      "${CMAKE_CURRENT_SOURCE_DIR}/model_configs/object_detection_fixture.ptafmodel")
    set(_matlab_smoke_test_name "${LIB_NAMESPACE}_matlab_model_load")

    string(CONCAT _matlab_smoke_command
      "TestInferenceFacadeSmoke('"
      "${_matlab_wrapper_dir}', '"
      "${_matlab_mex_dir}', '"
      "${_matlab_fixture_model}', '"
      "${_matlab_centroid_config}', '"
      "${_matlab_object_detection_config}')")

    add_test(NAME ${_matlab_smoke_test_name}
      COMMAND ${_matlab_smoke_executable}
              -batch
              "${_matlab_smoke_command}")

    set_tests_properties(${_matlab_smoke_test_name} PROPERTIES
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/tests/matlab"
      ENVIRONMENT "LD_LIBRARY_PATH=${PROJECT_BINARY_DIR}/src:$ENV{LD_LIBRARY_PATH}")
  endif()
endif()

# Export the discovered test targets to the parent test directory.
set(TESTS_LIST ${TESTS_LIST} PARENT_SCOPE)

if(TARGET make_ptafmodel AND TEST inference_test_ptafmodel_cli_py)
  set_tests_properties(inference_test_ptafmodel_cli_py PROPERTIES
    ENVIRONMENT "PTAFMODEL_EXECUTABLE=$<TARGET_FILE:make_ptafmodel>")
endif()

# Runtime ownership checks query CUDA without enabling the project CUDA language.
if(autoforge_deploy_ENABLE_TENSORRT AND TARGET testInferenceCommon)
  target_link_libraries(testInferenceCommon PRIVATE CUDA::cudart)
endif()
