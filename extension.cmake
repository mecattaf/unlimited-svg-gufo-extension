# Adapted from mecattaf/hy-memory-gufo-extension by its author; MIT in this
# repository. Without its tokenizer-rs parts: this extension only decodes token ids, in C++.
gufo_extension_target(
  NAME gufo_unlimited_svg
  SOURCES src/unlimited_svg/provider.cpp
  LINK_LIBRARIES gufo_ext_runtime
)

gufo_extension_target(
  NAME gufo_unlimited_svg_hip
  SOURCES
    src/unlimited_svg/provider.cpp
    src/unlimited_svg/model_files.cpp
    src/unlimited_svg/image.cpp
    src/unlimited_svg/position_tables.cpp
    src/unlimited_svg/prompt.cpp
    src/unlimited_svg/detokenizer.cpp
    src/unlimited_svg/svg_canvas.cpp
    src/unlimited_svg/generation.cpp
    src/unlimited_svg/session.cpp
    src/unlimited_svg/runner.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip hip::host roc::hipblas roc::hipblaslt
)
# The Gufo SDK's HIP build finds these ROCm CMake packages (find_package
# hip/hipblas/hipblaslt); the manifest's packages field names only pkg-config
# modules, so the imported targets are checked here at configure. A missing one
# would otherwise fail only at generate time, with a generic CMake error.
if(TARGET gufo_unlimited_svg_hip)
  foreach(_unlimited_svg_rocm IN ITEMS hip::host roc::hipblas roc::hipblaslt)
    if(NOT TARGET ${_unlimited_svg_rocm})
      message(FATAL_ERROR "unlimited_svg: gufo_unlimited_svg_hip links ${_unlimited_svg_rocm}, "
        "which this Gufo SDK did not provide. Install ROCm HIP, hipBLAS and "
        "hipBLASLt and use a Gufo SDK whose HIP build found them.")
    endif()
  endforeach()
endif()
if(TARGET gufo_unlimited_svg_hip)
  target_compile_definitions(gufo_unlimited_svg_hip PRIVATE UNLIMITED_SVG_PROVIDER_RUNTIME=1)
  target_include_directories(gufo_unlimited_svg_hip PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  set_target_properties(gufo_unlimited_svg_hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
  gufo_extension_hip_sources(gufo_unlimited_svg_hip
    SOURCES
      src/unlimited_svg/native_ops.hip
      src/unlimited_svg/float_ops.hip
      src/unlimited_svg/vision_ops.hip
      src/unlimited_svg/vision.hip
      src/unlimited_svg/text.hip)
endif()

# CPU tests.
gufo_extension_target(
  NAME unlimited_svg_model_contract_test
  SOURCES tests/model_contract_test.cpp src/unlimited_svg/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET unlimited_svg_model_contract_test)
  target_include_directories(unlimited_svg_model_contract_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.model_contract COMMAND unlimited_svg_model_contract_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/config.json")
  set_tests_properties(unlimited_svg.model_contract PROPERTIES LABELS "unlimited_svg;cpu;metadata")
endif()

gufo_extension_target(
  NAME unlimited_svg_prompt_test
  SOURCES tests/prompt_test.cpp src/unlimited_svg/prompt.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET unlimited_svg_prompt_test)
  target_include_directories(unlimited_svg_prompt_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.prompt COMMAND unlimited_svg_prompt_test)
  set_tests_properties(unlimited_svg.prompt PROPERTIES LABELS "unlimited_svg;cpu;prompt")
endif()

gufo_extension_target(
  NAME unlimited_svg_detokenizer_test
  SOURCES tests/detokenizer_test.cpp src/unlimited_svg/detokenizer.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET unlimited_svg_detokenizer_test)
  target_include_directories(unlimited_svg_detokenizer_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.detokenizer COMMAND unlimited_svg_detokenizer_test
    --from-env GUFO_UNLIMITED_SVG_MODEL "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/detokenizer_cases.json")
  set_tests_properties(unlimited_svg.detokenizer PROPERTIES LABELS "unlimited_svg;cpu;tokenizer;model" SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME unlimited_svg_image_test
  SOURCES tests/image_test.cpp src/unlimited_svg/image.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET unlimited_svg_image_test)
  target_include_directories(unlimited_svg_image_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.image COMMAND unlimited_svg_image_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/preprocess_cases.json"
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  set_tests_properties(unlimited_svg.image PROPERTIES LABELS "unlimited_svg;cpu;image")
endif()

gufo_extension_target(
  NAME unlimited_svg_position_tables_test
  SOURCES
    tests/position_tables_test.cpp
    src/unlimited_svg/position_tables.cpp
    src/unlimited_svg/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET unlimited_svg_position_tables_test)
  target_include_directories(unlimited_svg_position_tables_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.position_tables COMMAND unlimited_svg_position_tables_test
    --from-env GUFO_UNLIMITED_SVG_MODEL "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/position_tables.json")
  set_tests_properties(unlimited_svg.position_tables PROPERTIES LABELS "unlimited_svg;cpu;vision")
endif()

gufo_extension_target(
  NAME unlimited_svg_launch_geometry_test
  SOURCES tests/launch_geometry_test.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET unlimited_svg_launch_geometry_test)
  target_include_directories(unlimited_svg_launch_geometry_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.launch_geometry COMMAND unlimited_svg_launch_geometry_test)
  set_tests_properties(unlimited_svg.launch_geometry PROPERTIES LABELS "unlimited_svg;cpu;geometry")
endif()

gufo_extension_target(
  NAME unlimited_svg_svg_canvas_test
  SOURCES tests/svg_canvas_test.cpp src/unlimited_svg/svg_canvas.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET unlimited_svg_svg_canvas_test)
  target_include_directories(unlimited_svg_svg_canvas_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.svg_canvas COMMAND unlimited_svg_svg_canvas_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/svg_canvas_cases.json")
  set_tests_properties(unlimited_svg.svg_canvas PROPERTIES LABELS "unlimited_svg;cpu;canvas")
endif()

gufo_extension_target(
  NAME unlimited_svg_generation_test
  SOURCES tests/generation_test.cpp src/unlimited_svg/generation.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET unlimited_svg_generation_test)
  target_include_directories(unlimited_svg_generation_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.generation COMMAND unlimited_svg_generation_test)
  set_tests_properties(unlimited_svg.generation PROPERTIES LABELS "unlimited_svg;cpu;generation")
endif()

# GPU tests.
gufo_extension_target(
  NAME unlimited_svg_native_ops_test
  SOURCES tests/native_ops_test.cpp
  LINK_LIBRARIES gufo_unlimited_svg_hip gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip hip::host
)
if(TARGET unlimited_svg_native_ops_test)
  target_include_directories(unlimited_svg_native_ops_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.native_ops COMMAND unlimited_svg_native_ops_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/eager_attention_gfx1151.bf16")
  set_tests_properties(unlimited_svg.native_ops PROPERTIES LABELS "unlimited_svg;gpu;operators;gfx1151" RESOURCE_LOCK unlimited_svg_gpu)
endif()

gufo_extension_target(
  NAME unlimited_svg_session_test
  SOURCES tests/session_test.cpp
  LINK_LIBRARIES gufo_unlimited_svg_hip gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip hip::host
)
if(TARGET unlimited_svg_session_test)
  target_include_directories(unlimited_svg_session_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.session COMMAND unlimited_svg_session_test)
  set_tests_properties(unlimited_svg.session PROPERTIES LABELS "unlimited_svg;gpu;cache;gfx1151" RESOURCE_LOCK unlimited_svg_gpu)
endif()

gufo_extension_target(
  NAME unlimited_svg_vision_ops_test
  SOURCES tests/vision_ops_test.cpp
  LINK_LIBRARIES gufo_unlimited_svg_hip gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip hip::host
)
if(TARGET unlimited_svg_vision_ops_test)
  target_include_directories(unlimited_svg_vision_ops_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.vision_ops COMMAND unlimited_svg_vision_ops_test)
  set_tests_properties(unlimited_svg.vision_ops PROPERTIES LABELS "unlimited_svg;gpu;vision;gfx1151" RESOURCE_LOCK unlimited_svg_gpu)
endif()

gufo_extension_target(
  NAME unlimited_svg_text_ops_test
  SOURCES tests/text_ops_test.cpp
  LINK_LIBRARIES gufo_unlimited_svg_hip gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip hip::host
)
if(TARGET unlimited_svg_text_ops_test)
  target_include_directories(unlimited_svg_text_ops_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME unlimited_svg.text_ops COMMAND unlimited_svg_text_ops_test)
  set_tests_properties(unlimited_svg.text_ops PROPERTIES LABELS "unlimited_svg;gpu;decoder;gfx1151" RESOURCE_LOCK unlimited_svg_gpu)
endif()

# Development probe (role test); no ctest entry.
gufo_extension_target(
  NAME unlimited_svg_runner_probe
  SOURCES tools/runner_probe.cpp
  LINK_LIBRARIES gufo_unlimited_svg_hip gufo_ext_runtime gufo_ext_core gufo_ext_cache gufo_ext_hip hip::host
)
if(TARGET unlimited_svg_runner_probe)
  target_include_directories(unlimited_svg_runner_probe PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/pytorch-LICENSE"
  DESTINATION share/licenses/gufo/extensions/unlimited_svg)
