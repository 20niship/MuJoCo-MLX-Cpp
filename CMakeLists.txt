cmake_minimum_required(VERSION 3.25)

# 未指定時はReleaseをデフォルトにする(素のcmake -B buildだと最適化なしになり、batched等のCPU側オーバーヘッドがベンチマークで数十%重く出る)。
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

project(mjmlx VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(MJMLX_BUILD_TESTS "Build tests" ON)
option(MJMLX_BUILD_BENCHMARKS "Build benchmark executables" ON)
option(MJMLX_BUILD_PYTHON "Build Python bindings via nanobind" OFF)
option(MJMLX_BUILD_EXAMPLES "Build example programs" ON)
option(MJMLX_VULKAN_VALIDATION "Enable VK_LAYER_KHRONOS_validation + debug messenger (diagnostics only, needs the validation layer installed)" OFF)

# ── Tensor backend: MKX (Vulkan版MLX相当) ──
# git submoduleとしてvendor化(FetchContent+MKX_GIT_TAGのpin取り違え事故対策、issue #14)。
find_package(Vulkan REQUIRED)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/extern/mlx_vulkan/CMakeLists.txt")
    message(FATAL_ERROR "extern/mlx_vulkan submodule not found. Run: git submodule update --init --recursive")
endif()
# mkx's own CMakeLists builds a plain STATIC lib (no PIC); linking that into our .so needs -fPIC on Linux.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(MKX_ENABLE_VALIDATION ${MJMLX_VULKAN_VALIDATION} CACHE BOOL "" FORCE)  # mkx側の診断用マクロ(OFFなら従来と完全に同じ)
add_subdirectory(extern/mlx_vulkan)

add_library(tensor_backend INTERFACE)
target_link_libraries(tensor_backend INTERFACE mkx)
set(MJMLX_RPATH_DIR "")

# ── Find MuJoCo ──────────────────────────────────────────────
set(MUJOCO_ROOT "" CACHE PATH "Path to MuJoCo installation")

# wheelビルド(SKBUILD)は実行時に依存するpip版mujoco(==4.0.1)のみを使う(システムの別バージョンにリンクしない)
if(NOT MUJOCO_ROOT AND NOT SKBUILD)
    # Try common locations
    foreach(candidate
        "/usr/local"
        "/opt/homebrew"
        "$ENV{HOME}/.mujoco/mujoco-3.0.0"
        "$ENV{HOME}/miniconda3")
        if(EXISTS "${candidate}/include/mujoco/mujoco.h")
            set(MUJOCO_ROOT "${candidate}")
            break()
        endif()
    endforeach()
endif()

# Also try Python mujoco package (pip install mujoco puts headers inside the package)
if(SKBUILD OR NOT MUJOCO_ROOT OR NOT EXISTS "${MUJOCO_ROOT}/include/mujoco/mujoco.h")
    # pipのmujocoパッケージを、使うPython自身(scikit-build-coreの分離環境含む)のimportで探す
    if(NOT Python_EXECUTABLE)
        find_package(Python COMPONENTS Interpreter)
    endif()
    if(Python_EXECUTABLE)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import mujoco, os; print(os.path.dirname(mujoco.__file__), end='')"
            OUTPUT_VARIABLE _PY_MUJOCO_DIR
            ERROR_QUIET
        )
        if(_PY_MUJOCO_DIR AND EXISTS "${_PY_MUJOCO_DIR}/include/mujoco/mujoco.h")
            set(MUJOCO_PKG_DIR "${_PY_MUJOCO_DIR}")
            message(STATUS "MuJoCo found via pip at: ${MUJOCO_PKG_DIR}")
        endif()
    endif()
endif()

# Create imported target for MuJoCo
if(MUJOCO_ROOT AND EXISTS "${MUJOCO_ROOT}/include/mujoco/mujoco.h")
    add_library(mujoco_imported SHARED IMPORTED)
    # Try lib/ subdirectory first (standard install), then root (pip package)
    if(EXISTS "${MUJOCO_ROOT}/lib/libmujoco.dylib")
        set(_MJ_DYLIB_PATH "${MUJOCO_ROOT}/lib/libmujoco.dylib")
    else()
        file(GLOB _MJ_DYLIB "${MUJOCO_ROOT}/lib/libmujoco*.so*" "${MUJOCO_ROOT}/libmujoco*.dylib" "${MUJOCO_ROOT}/libmujoco*.so*")
        if(_MJ_DYLIB)
            list(GET _MJ_DYLIB 0 _MJ_DYLIB_PATH)
        else()
            message(FATAL_ERROR "Found MuJoCo headers at ${MUJOCO_ROOT} but no libmujoco dylib/so")
        endif()
    endif()
    set_target_properties(mujoco_imported PROPERTIES
        IMPORTED_LOCATION "${_MJ_DYLIB_PATH}"
        INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_ROOT}/include"
    )
    message(STATUS "MUJOCO_ROOT: ${MUJOCO_ROOT} -> ${_MJ_DYLIB_PATH}")
elseif(MUJOCO_PKG_DIR AND EXISTS "${MUJOCO_PKG_DIR}/include/mujoco/mujoco.h")
    add_library(mujoco_imported SHARED IMPORTED)
    file(GLOB _MJ_DYLIB "${MUJOCO_PKG_DIR}/libmujoco*.dylib" "${MUJOCO_PKG_DIR}/libmujoco*.so*" "${MUJOCO_PKG_DIR}/mujoco.dll")
    if(_MJ_DYLIB)
        list(GET _MJ_DYLIB 0 _MJ_DYLIB_PATH)
    else()
        file(GLOB _MJ_DYLIB "${MUJOCO_PKG_DIR}/*.dylib" "${MUJOCO_PKG_DIR}/*.so*")
        if(_MJ_DYLIB)
            list(GET _MJ_DYLIB 0 _MJ_DYLIB_PATH)
        endif()
    endif()
    set_target_properties(mujoco_imported PROPERTIES
        IMPORTED_LOCATION "${_MJ_DYLIB_PATH}"
        INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_PKG_DIR}/include"
    )
    if(WIN32)
        # pip版mujocoはmujoco.dllのみでimport libraryを持たないので、dllのexportsから生成する
        execute_process(COMMAND "${CMAKE_LINKER}" /dump /exports "${_MJ_DYLIB_PATH}" OUTPUT_VARIABLE _MJ_EXPORTS COMMAND_ERROR_IS_FATAL ANY)
        string(REPLACE "\n" ";" _MJ_EXPORT_LINES "${_MJ_EXPORTS}")
        set(_MJ_DEF "LIBRARY mujoco\nEXPORTS\n")
        foreach(_line IN LISTS _MJ_EXPORT_LINES)
            if(_line MATCHES "^ +[0-9]+ +[0-9A-Fa-f]+ +[0-9A-Fa-f]+ +([A-Za-z_][A-Za-z_0-9]*)")
                string(APPEND _MJ_DEF "    ${CMAKE_MATCH_1}\n")
            endif()
        endforeach()
        file(WRITE "${CMAKE_BINARY_DIR}/mujoco.def" "${_MJ_DEF}")
        execute_process(COMMAND "${CMAKE_AR}" /nologo "/def:${CMAKE_BINARY_DIR}/mujoco.def" "/out:${CMAKE_BINARY_DIR}/mujoco.lib" /machine:x64 COMMAND_ERROR_IS_FATAL ANY)
        set_target_properties(mujoco_imported PROPERTIES IMPORTED_IMPLIB "${CMAKE_BINARY_DIR}/mujoco.lib")
    endif()
    message(STATUS "MuJoCo (pip): ${MUJOCO_PKG_DIR} -> ${_MJ_DYLIB_PATH}")
else()
    message(FATAL_ERROR
        "Cannot find MuJoCo. Set -DMUJOCO_ROOT=/path/to/mujoco or ensure 'pip install mujoco' is in PATH.")
endif()

# ── Core library: libmjmlx ───────────────────────────────────
set(MJMLX_SOURCES
    src/types.cpp
    src/io.cpp
    src/math.cpp
    src/support.cpp
    src/forward.cpp
    src/smooth_vmap.cpp
    src/constraint_vmap.cpp
    src/solver_vmap.cpp
    src/forward_vmap.cpp
    src/batched.cpp
    src/sensor.cpp
)

# カメラ(Vulkan graphics + multi-draw indirect)は任意機能。OFFだとmjmlx_camera_*はスタブになり、カメラ無しの学習・ビルドには影響しない。
option(MJMLX_BUILD_CAMERA "Build the Vulkan camera sensor (needs graphics queue + multiDrawIndirect at runtime)" ON)
if(MJMLX_BUILD_CAMERA)
    list(APPEND MJMLX_SOURCES src/camera.cpp)
else()
    list(APPEND MJMLX_SOURCES src/camera_stub.cpp)
endif()

# wheel(SKBUILD)ではvkmujocoに静的リンクして、同梱する共有ライブラリを無くす(auditwheel/delocate不要)
if(SKBUILD)
    add_library(mjmlx STATIC ${MJMLX_SOURCES})
else()
    add_library(mjmlx SHARED ${MJMLX_SOURCES})
endif()
target_include_directories(mjmlx
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(mjmlx PRIVATE tensor_backend mujoco_imported)
set_target_properties(mjmlx PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    BUILD_RPATH "${MJMLX_RPATH_DIR}"
    INSTALL_RPATH "${MJMLX_RPATH_DIR}"
)

# Fix MuJoCo's framework-style install name for pip installs.
# The pip mujoco dylib uses @rpath/mujoco.framework/Versions/A/libmujoco.X.Y.Z.dylib
# but the actual file is a flat dylib. Rewrite the reference to an absolute path.
if(APPLE AND _MJ_DYLIB_PATH)
    execute_process(
        COMMAND otool -D "${_MJ_DYLIB_PATH}"
        OUTPUT_VARIABLE _MJ_INSTALL_NAME
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    # Extract the framework-style install name (second line of otool -D output)
    string(REGEX MATCH "@rpath[^\n]+" _MJ_OLD_NAME "${_MJ_INSTALL_NAME}")
    if(_MJ_OLD_NAME)
        add_custom_command(TARGET mjmlx POST_BUILD
            COMMAND install_name_tool -change
                "${_MJ_OLD_NAME}"
                "${_MJ_DYLIB_PATH}"
                "$<TARGET_FILE:mjmlx>"
            COMMENT "Fixing MuJoCo dylib reference: ${_MJ_OLD_NAME} -> ${_MJ_DYLIB_PATH}"
        )
    endif()
endif()

# ── Unified backend library: libmjb ──────────────────────────
add_library(mjb SHARED src/mjb.cpp)
target_include_directories(mjb
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(mjb PRIVATE mjmlx mujoco_imported)
set_target_properties(mjb PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    BUILD_RPATH "${MJMLX_RPATH_DIR}"
    INSTALL_RPATH "${MJMLX_RPATH_DIR}"
)

# Fix MuJoCo dylib reference for libmjb
if(_MJ_DYLIB_PATH AND _MJ_OLD_NAME)
    add_custom_command(TARGET mjb POST_BUILD
        COMMAND install_name_tool -change
            "${_MJ_OLD_NAME}" "${_MJ_DYLIB_PATH}"
            "$<TARGET_FILE:mjb>"
        COMMENT "Fixing MuJoCo dylib for libmjb"
    )
endif()

if(NOT SKBUILD)
    install(TARGETS mjb
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin
    )
endif()

# ── Tests ─────────────────────────────────────────────────────
if(MJMLX_BUILD_TESTS)
    enable_testing()
    # ── Active tests (use current batched API) ──────────────────
    add_executable(test_io tests/test_io.cpp)
    target_link_libraries(test_io PRIVATE mjmlx)

    add_executable(test_batched tests/test_batched.cpp)
    target_link_libraries(test_batched PRIVATE mjmlx)

    add_executable(test_batched_diag tests/test_batched_diag.cpp)
    target_link_libraries(test_batched_diag PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_batched_diag PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_gpu_vs_cpu tests/test_gpu_vs_cpu.cpp)
    target_link_libraries(test_gpu_vs_cpu PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_gpu_vs_cpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_mjcf_flags tests/test_mjcf_flags.cpp)
    target_link_libraries(test_mjcf_flags PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_mjcf_flags PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_hfield_contact tests/test_hfield_contact.cpp)
    target_link_libraries(test_hfield_contact PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_hfield_contact PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_implicit_gpu tests/test_implicit_gpu.cpp)
    target_link_libraries(test_implicit_gpu PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_implicit_gpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_elliptic_cone tests/test_elliptic_cone.cpp)
    target_link_libraries(test_elliptic_cone PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_elliptic_cone PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_equality_gpu tests/test_equality_gpu.cpp)
    target_link_libraries(test_equality_gpu PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_equality_gpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_flex_gpu tests/test_flex_gpu.cpp)
    target_link_libraries(test_flex_gpu PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_flex_gpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(bench_flex tests/bench_flex.cpp)
    target_link_libraries(bench_flex PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(bench_flex PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_cfrc_wrench_gpu tests/test_cfrc_wrench_gpu.cpp)
    target_link_libraries(test_cfrc_wrench_gpu PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_cfrc_wrench_gpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_mocap_keyframe tests/test_mocap_keyframe.cpp)
    target_link_libraries(test_mocap_keyframe PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_mocap_keyframe PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_contact_overflow tests/test_contact_overflow.cpp)
    target_link_libraries(test_contact_overflow PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_contact_overflow PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_sleep tests/test_sleep.cpp)
    target_link_libraries(test_sleep PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_sleep PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    add_executable(test_solver_island tests/test_solver_island.cpp)
    target_link_libraries(test_solver_island PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_solver_island PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    add_executable(test_island_geom_types tests/test_island_geom_types.cpp)
    target_link_libraries(test_island_geom_types PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_island_geom_types PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    add_executable(test_solver_island_sensor tests/test_solver_island_sensor.cpp)
    target_link_libraries(test_solver_island_sensor PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_solver_island_sensor PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_fluid_gpu tests/test_fluid_gpu.cpp)
    target_link_libraries(test_fluid_gpu PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_fluid_gpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_inverse_gpu tests/test_inverse_gpu.cpp)
    target_link_libraries(test_inverse_gpu PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_inverse_gpu PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_ball_limit tests/test_ball_limit.cpp)
    target_link_libraries(test_ball_limit PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_ball_limit PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_sdf_gear tests/test_sdf_gear.cpp)
    target_link_libraries(test_sdf_gear PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_sdf_gear PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_robustness tests/test_robustness.cpp)
    target_link_libraries(test_robustness PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_robustness PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    # GPU Newton反復数と精度/速度の計測ツール(ctest対象外)。tests/bench_solver_iters.cpp
    add_executable(bench_solver_iters tests/bench_solver_iters.cpp)
    target_link_libraries(bench_solver_iters PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(bench_solver_iters PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_sdf_mesh tests/test_sdf_mesh.cpp)
    target_link_libraries(test_sdf_mesh PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_sdf_mesh PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_sdf_primitive tests/test_sdf_primitive.cpp)
    target_link_libraries(test_sdf_primitive PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_sdf_primitive PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_piper_pick tests/test_piper_pick.cpp)
    target_link_libraries(test_piper_pick PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_piper_pick PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    add_test(NAME gpu_vs_cpu_piper_pick_cpu COMMAND test_piper_pick cpu)
    # GPU版はlavapipeで確率的に発散するため、候補ごとに複数回試して1回でも持ち上がればOKにしている(テスト側)
    add_test(NAME gpu_vs_cpu_piper_pick_gpu COMMAND test_piper_pick both)
    set_tests_properties(gpu_vs_cpu_piper_pick_cpu gpu_vs_cpu_piper_pick_gpu PROPERTIES LABELS "correctness")

    add_executable(bench_tendon tests/bench_tendon.cpp)
    target_link_libraries(bench_tendon PRIVATE mjmlx)
    target_include_directories(bench_tendon PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

    add_executable(test_gpu_accuracy tests/test_gpu_accuracy.cpp)
    target_link_libraries(test_gpu_accuracy PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_gpu_accuracy PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_math_full tests/test_math_full.cpp src/math.cpp)
    target_link_libraries(test_math_full PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_math_full PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_linalg_full tests/test_linalg_full.cpp src/smooth_vmap.cpp src/math.cpp)
    target_link_libraries(test_linalg_full PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_linalg_full PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    # Self-contained (embeds its own XML fixtures) GPU-vs-CPU batched collision parity test --
    # no MJMLX_TEST_MODEL needed, so it always runs in CI.
    add_executable(test_batched_collision_primitives tests/test_batched_collision_primitives.cpp)
    target_link_libraries(test_batched_collision_primitives PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_batched_collision_primitives PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_contact_compare tests/test_contact_compare.cpp)
    target_link_libraries(test_contact_compare PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_contact_compare PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_actuator_activation tests/test_actuator_activation.cpp)
    target_link_libraries(test_actuator_activation PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_actuator_activation PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_actuator_actearly tests/test_actuator_actearly.cpp)
    target_link_libraries(test_actuator_actearly PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_actuator_actearly PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_actuator_muscle tests/test_actuator_muscle.cpp)
    target_link_libraries(test_actuator_muscle PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_actuator_muscle PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_env_rand_ext tests/test_env_rand_ext.cpp)
    target_link_libraries(test_env_rand_ext PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_env_rand_ext PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_env_rand_limit_damping tests/test_env_rand_limit_damping.cpp)
    target_link_libraries(test_env_rand_limit_damping PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_env_rand_limit_damping PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_env_rand_geom_size tests/test_env_rand_geom_size.cpp)
    target_link_libraries(test_env_rand_geom_size PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_env_rand_geom_size PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_env_rand tests/test_env_rand.cpp)
    target_link_libraries(test_env_rand PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_env_rand PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_rk4_batched tests/test_rk4_batched.cpp)
    target_link_libraries(test_rk4_batched PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_rk4_batched PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(test_actuator_limits tests/test_actuator_limits.cpp)
    target_link_libraries(test_actuator_limits PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_actuator_limits PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    if(MJMLX_BUILD_CAMERA)
    add_executable(bench_camera tests/bench_camera.cpp)
    target_link_libraries(bench_camera PRIVATE mjmlx)
    target_include_directories(bench_camera PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

    add_executable(camera_dump tests/camera_dump.cpp)
    target_link_libraries(camera_dump PRIVATE mjmlx)
    target_include_directories(camera_dump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

    add_executable(test_camera_tendon tests/test_camera_tendon.cpp)
    target_link_libraries(test_camera_tendon PRIVATE mjmlx)
    target_include_directories(test_camera_tendon PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

    add_executable(test_camera tests/test_camera.cpp)
    target_link_libraries(test_camera PRIVATE mjmlx ${CMAKE_DL_LIBS})
    set_target_properties(test_camera PROPERTIES ENABLE_EXPORTS ON)
    target_include_directories(test_camera PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_camera PRIVATE Vulkan::Vulkan)
    endif()
    add_executable(test_sensors tests/test_sensors.cpp)
    target_link_libraries(test_sensors PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(test_sensors PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    add_executable(diag_go2_compare tests/diag_go2_compare.cpp)
    target_link_libraries(diag_go2_compare PRIVATE mjmlx mujoco_imported tensor_backend)
    target_include_directories(diag_go2_compare PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    # Fix MuJoCo dylib reference for test executables that link mujoco_imported
    if(_MJ_OLD_NAME AND _MJ_DYLIB_PATH)
        foreach(_test test_math_full test_batched_diag test_gpu_accuracy test_gpu_vs_cpu test_linalg_full test_batched_collision_primitives)
            add_custom_command(TARGET ${_test} POST_BUILD
                COMMAND install_name_tool -change
                    "${_MJ_OLD_NAME}" "${_MJ_DYLIB_PATH}"
                    "$<TARGET_FILE:${_test}>"
                COMMENT "Fixing MuJoCo dylib for ${_test}"
            )
        endforeach()
    endif()

    # ── CTest entries ─────────────────────────────────────────
    set(MJMLX_TEST_MODEL "" CACHE FILEPATH "Path to humanoid.xml for model-dependent tests")

    add_test(NAME math_full COMMAND test_math_full)
    add_test(NAME linalg_full COMMAND test_linalg_full)
    add_test(NAME batched_collision_primitives COMMAND test_batched_collision_primitives)
    add_test(NAME contact_compare COMMAND test_contact_compare)
    add_test(NAME env_rand COMMAND test_env_rand)
    set_tests_properties(env_rand PROPERTIES LABELS "correctness")
    add_test(NAME actuator_limits COMMAND test_actuator_limits ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/actuator_limits.xml ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/actuator_limits_noclamp.xml)
    set_tests_properties(actuator_limits PROPERTIES LABELS "correctness")
    if(MJMLX_BUILD_CAMERA)
        add_test(NAME camera COMMAND test_camera)
        add_test(NAME camera_tendon COMMAND test_camera_tendon)
        set_tests_properties(camera_tendon PROPERTIES SKIP_RETURN_CODE 77 LABELS "correctness")
        set_tests_properties(camera PROPERTIES SKIP_RETURN_CODE 77 LABELS "correctness")
    endif()
    set_tests_properties(math_full linalg_full batched_collision_primitives PROPERTIES LABELS "correctness")

    # GPU(MKX) vs CPU(MuJoCo C)のバッチ比較(旧test_metal_synthの代替)。引数は[tol_1step tol_10step tol_100step](qvelは10倍)。
    # humanoidは厳密に一致する。high_dof_tree/contact_stressはGPU-CPU間に既知の乖離があり、現状値を少し超える閾値でのリグレッション検知用(乖離を直したら締める)。
    set(_M "${CMAKE_CURRENT_SOURCE_DIR}/tests/models")
    foreach(_shape sphere capsule box)
        add_test(NAME hfield_contact_${_shape} COMMAND test_hfield_contact ${_M}/hfield_${_shape}.xml)
        set_tests_properties(hfield_contact_${_shape} PROPERTIES LABELS "correctness")
    endforeach()

    # env別ランダム化の拡張(damping/armature/stiffness/重力/接触solref,solimp/invweight近似)。dof系と重力はmjModelを同じ編集にしたMuJoCo Cと、接触系は同じ値をXMLに書いたGPUと比較
    add_test(NAME env_rand_ext COMMAND test_env_rand_ext ${_M}/env_rand_ext.xml)
    add_test(NAME env_rand_geom_size COMMAND test_env_rand_geom_size)
    # env別のjoint limit solref/solimp、tendon damping、actuator dampingを、同じ値に編集したmjModelのMuJoCo Cと比べる
    add_test(NAME gpu_vs_cpu_env_rand_limit_damping COMMAND test_env_rand_limit_damping ${_M}/env_rand_limit_damping.xml)
    set_tests_properties(gpu_vs_cpu_env_rand_limit_damping PROPERTIES LABELS "correctness")
    add_test(NAME gpu_vs_cpu_humanoid COMMAND test_gpu_vs_cpu ${_M}/humanoid.xml 1e-4 1e-3 1.0)
    add_test(NAME gpu_vs_cpu_high_dof COMMAND test_gpu_vs_cpu ${_M}/high_dof_tree.xml 0.5 0.5 3.0)
    add_test(NAME gpu_vs_cpu_contact_stress COMMAND test_gpu_vs_cpu ${_M}/contact_stress.xml 1e-2 5e-2 0.5)
    # 固定ベースのアームより後ろに別ツリーの自由関節ボールがある(自由関節が先頭でない)+台のsolref直接指定。ボールの落下・バウンドがCPUと合うこと。
    add_test(NAME gpu_vs_cpu_ball_after_arm COMMAND test_gpu_vs_cpu ${_M}/ball_after_arm.xml --seconds 1 --tol-joint 5e-2)
    # world 固定の cylinder の上に free の sphere / ellipsoid / cylinder を落として静止させる(以前はGPUだけすり抜けた。issue #53)。0.8秒でobjの位置をCPUと比較
    foreach(_shape sphere ellipsoid cylinder)
        add_test(NAME gpu_vs_cpu_cylinder_rest_${_shape} COMMAND test_gpu_vs_cpu ${_M}/cylinder_rest_${_shape}.xml --seconds 0.8 --bodies obj --tol-pos 5e-3 --tol-rot 5e-2)
        set_tests_properties(gpu_vs_cpu_cylinder_rest_${_shape} PROPERTIES LABELS "correctness")
    endforeach()
    set_tests_properties(gpu_vs_cpu_humanoid gpu_vs_cpu_high_dof gpu_vs_cpu_contact_stress gpu_vs_cpu_ball_after_arm PROPERTIES LABELS "correctness")

    # solverのwarmstart(前stepのqaccとqacc_smoothのコスト比較。issue #53)。iterationsを絞ると warmstart の有無でCPUの結果が変わる。有効ならCPUと関節角/位置が1e-3以内で一致する(無効だと2e-2〜6e-3ずれる)。
    # disabledは <flag warmstart="disable"/>: GPUはwarmstartを使わない従来の0始点なので、qacc_smoothから始めるCPUとの差が大きい(緩い閾値の回帰検知)。
    add_test(NAME gpu_vs_cpu_warmstart_box COMMAND test_gpu_vs_cpu ${_M}/warmstart_box.xml --seconds 1 --bodies box --tol-joint 1e-3 --tol-pos 1e-3)
    add_test(NAME gpu_vs_cpu_warmstart_box_elliptic COMMAND test_gpu_vs_cpu ${_M}/warmstart_box_elliptic.xml --seconds 1 --bodies box --tol-joint 1e-3 --tol-pos 1e-3)
    add_test(NAME gpu_vs_cpu_warmstart_box_disabled COMMAND test_gpu_vs_cpu ${_M}/warmstart_box_disabled.xml --seconds 1 --bodies box --tol-joint 1e-2 --tol-pos 5e-2 --tol-rot 0.5)
    set_tests_properties(gpu_vs_cpu_warmstart_box gpu_vs_cpu_warmstart_box_elliptic gpu_vs_cpu_warmstart_box_disabled PROPERTIES LABELS "correctness")

    # ball関節のlimit(range[1]=最大角のcone制約)のGPUバッチ vs MuJoCo C。limit無効のCPUとも違うこと。
    add_test(NAME ball_limit COMMAND test_ball_limit ${_M}/ball_limit.xml)

    # 接触数/拘束行の上限超過(issue #53): 貫入の深い接触を残す・超過カウンタ・警告。legacyは従来方式(MJMLX_OVERFLOW_PRIORITY=0)、warnはMJMLX_WARN_OVERFLOW=1。
    # GPUのsleep(静止物体を計算から外す): 静止した物体は眠って動かず、近づく物体に起こされ、sleepなしと同じ所に落ち着く
    add_test(NAME sleep COMMAND test_sleep)
    add_test(NAME solver_island COMMAND test_solver_island)
    add_test(NAME solver_island_sensor COMMAND test_solver_island_sensor)
    add_test(NAME island_geom_types COMMAND test_island_geom_types)
    set_tests_properties(sleep PROPERTIES LABELS "correctness")

    add_test(NAME contact_overflow COMMAND test_contact_overflow ${_M}/contact_overflow.xml ${_M}/contact_overflow_rev.xml ${_M}/contact_no_overflow.xml)
    add_test(NAME contact_overflow_legacy COMMAND test_contact_overflow ${_M}/contact_overflow.xml ${_M}/contact_overflow_rev.xml ${_M}/contact_no_overflow.xml legacy)
    add_test(NAME contact_overflow_warn COMMAND test_contact_overflow ${_M}/contact_overflow.xml ${_M}/contact_overflow_rev.xml ${_M}/contact_no_overflow.xml warn)
    set_tests_properties(contact_overflow contact_overflow_legacy contact_overflow_warn PROPERTIES LABELS "correctness")
    set_tests_properties(ball_limit PROPERTIES LABELS "correctness")

    # 楕円錐(cone="elliptic")のGPUバッチソルバ vs MuJoCo C(楕円錐)。ピラミッド錐のCPUとは区別できる(--min-effect)こと、ピラミッド錐のGPU-CPU誤差(接触生成側の差)より悪化しないことも見る。
    # slideの--tol-vが緩いのは、4脚の台が滑りながら起こす接触の微小振動で、位置が合っていても瞬間の角速度がずれるため。contact_stressは50球の山で既知の乖離が大きいので発散しないことと基準より悪化しないことだけを見る。
    add_test(NAME elliptic_cone_slope_ball COMMAND test_elliptic_cone ${_M}/elliptic_slope_ball.xml --steps 400 --tol-q 3e-2 --tol-v 0.15 --min-effect 5e-3)
    add_test(NAME elliptic_cone_slope_stick COMMAND test_elliptic_cone ${_M}/elliptic_slope_stick.xml --steps 400 --tol-q 1e-3 --tol-v 1e-3 --min-effect 3e-3 --static-max 2e-2)
    add_test(NAME elliptic_cone_slope_slide COMMAND test_elliptic_cone ${_M}/elliptic_slope_slide.xml --steps 400 --tol-q 1e-2 --tol-v 1.0 --min-effect 0.05)
    add_test(NAME elliptic_cone_drop_balls COMMAND test_elliptic_cone ${_M}/elliptic_drop_balls.xml --steps 400 --tol-q 5e-2 --tol-v 0.2)
    add_test(NAME elliptic_cone_contact_stress COMMAND test_elliptic_cone ${_M}/contact_stress.xml --force-elliptic --legacy --steps 170 --tol-q 0.5 --tol-v 6 --rel 2.0)
    # 非共有メモリ(solver_use_shared=false、CG+逐次直線探索)とCG(共有メモリ)の経路。
    add_test(NAME elliptic_cone_slope_stick_global COMMAND test_elliptic_cone ${_M}/elliptic_slope_stick.xml --steps 400 --tol-q 1e-3 --tol-v 1e-3 --min-effect 3e-3 --static-max 2e-2)
    add_test(NAME elliptic_cone_slope_slide_global COMMAND test_elliptic_cone ${_M}/elliptic_slope_slide.xml --steps 400 --tol-q 1e-2 --tol-v 1.0 --min-effect 0.05)
    add_test(NAME elliptic_cone_slope_stick_cg COMMAND test_elliptic_cone ${_M}/elliptic_slope_stick.xml --steps 400 --tol-q 1e-3 --tol-v 1e-3 --min-effect 3e-3 --static-max 2e-2)
    set_tests_properties(elliptic_cone_slope_stick_global elliptic_cone_slope_slide_global PROPERTIES ENVIRONMENT "MJMLX_SOLVER_SHARED=0")
    # contact_stressは自由関節50個で高速経路(island PGS、近似ソルバ)が自動onになる。ここは厳密な楕円錐ソルバのCPU一致を見る試験なので従来経路に固定する(islandの精度はsolver_islandで見る)。
    set_tests_properties(elliptic_cone_slope_stick_cg PROPERTIES ENVIRONMENT "MJMLX_SOLVER_CG=1")
    set_tests_properties(elliptic_cone_slope_ball elliptic_cone_slope_stick elliptic_cone_slope_slide elliptic_cone_drop_balls elliptic_cone_contact_stress
                         elliptic_cone_slope_stick_global elliptic_cone_slope_slide_global elliptic_cone_slope_stick_cg PROPERTIES LABELS "correctness")

    # actuatorのactivation動力学(FILTER/FILTEREXACT/INTEGRATOR+actrange)のGPUバッチ vs MuJoCo C(mj_step)。
    # RK4(mj_RungeKutta相当): 接触なし(hinge/slide, free/ball)と接触あり(球と床)をmj_step(RK4)と比較
    add_test(NAME rk4_double_pendulum COMMAND test_rk4_batched ${_M}/rk4_double_pendulum.xml 100 2e-3 5)
    add_test(NAME rk4_free_ball COMMAND test_rk4_batched ${_M}/rk4_free_ball.xml 200 1e-3 5)
    add_test(NAME rk4_sphere_floor COMMAND test_rk4_batched ${_M}/rk4_sphere_floor.xml 200 1e-4 5 0)
    set_tests_properties(rk4_double_pendulum rk4_free_ball rk4_sphere_floor PROPERTIES LABELS "correctness")
    add_test(NAME actuator_activation COMMAND test_actuator_activation ${_M}/actuator_activation.xml ${_M}/stiff_springs.xml)
    set_tests_properties(actuator_activation PROPERTIES LABELS "correctness")

    # actearly=trueのactuator(次のactをforceに使う)のGPUバッチ vs MuJoCo C(mj_step)。
    add_test(NAME actuator_actearly COMMAND test_actuator_actearly ${_M}/actuator_actearly.xml)
    set_tests_properties(actuator_actearly PROPERTIES LABELS "correctness")

    # MUSCLE(gain/bias/dyntype)のGPUバッチ vs MuJoCo C(mj_step)。tendon駆動のarm26 + joint駆動 + tausmooth。
    add_test(NAME actuator_muscle COMMAND test_actuator_muscle ${_M}/tendon_arm26_muscle.xml)
    set_tests_properties(actuator_muscle PROPERTIES LABELS "correctness")

    # tendon(固定/空間)のGPUバッチ vs MuJoCo C。arm26はcylinder wrap+sidesite+2geom、sphereは球wrap+sidesite+spring、pulleyは滑車+limit+frictionloss+tendon駆動actuator。
    # MJCF <equality>(joint / tendon)のGPUソルバ vs MuJoCo C。
    add_test(NAME gpu_vs_cpu_equality_joint COMMAND test_gpu_vs_cpu ${_M}/equality_joint.xml --seconds 2 --ctrl sin --tol-joint 1e-2)
    add_test(NAME gpu_vs_cpu_equality_tendon COMMAND test_gpu_vs_cpu ${_M}/equality_tendon.xml --seconds 2 --ctrl sin --tol-joint 1e-3)
    set_tests_properties(gpu_vs_cpu_equality_joint gpu_vs_cpu_equality_tendon PROPERTIES LABELS "correctness")

    # <option><flag> の disable(gravity/contact/spring/damper/actuation/constraint)。flag有り(_off)と無し(_on)をCPU MuJoCoの軌道と比較する。
    foreach(_t "gravity_off;--bodies;box;--ctrl;sin" "gravity_on;--bodies;box;--ctrl;sin" "contact_off;--bodies;ball;--ctrl;sin" "contact_on;--bodies;ball;--ctrl;sin"
               "spring_off" "damper_off" "passive_on" "actuation_off;--ctrl;max" "actuation_on;--ctrl;max"
               "constraint_off;--bodies;box;--ctrl;max" "constraint_on;--bodies;box;--ctrl;max")
        list(POP_FRONT _t _name)
        add_test(NAME gpu_vs_cpu_flag_${_name} COMMAND test_gpu_vs_cpu ${_M}/flag_${_name}.xml --seconds 1.5 --tol-joint 1e-3 --tol-pos 1e-3 --tol-rot 1e-2 ${_t})
        set_tests_properties(gpu_vs_cpu_flag_${_name} PROPERTIES LABELS "correctness")
    endforeach()

    # SITE / SLIDERCRANK transmission(gearの6成分、refsiteの有無、cranklength)。ctrl=sinでCPUと軌道比較。
    foreach(_name site_gear6 site_gear_mix site_refsite slidercrank)
        add_test(NAME gpu_vs_cpu_${_name} COMMAND test_gpu_vs_cpu ${_M}/${_name}.xml --seconds 1.5 --ctrl sin --tol-joint 1e-3)
        set_tests_properties(gpu_vs_cpu_${_name} PROPERTIES LABELS "correctness")
    endforeach()
    # 未対応機能(BODY adhesion等)の警告と sensor disable
    add_test(NAME gpu_vs_cpu_mjcf_flags COMMAND test_mjcf_flags)
    set_tests_properties(gpu_vs_cpu_mjcf_flags PROPERTIES LABELS "correctness")

    # 関節の actuatorfrcrange/actuatorfrclimited(関節に作用するactuator力の合計のクランプ)。ctrl最大で飽和させ、クランプ有り(_on)/無し(_off)をhinge/slideでCPUと比較する。
    foreach(_name hinge_on hinge_off slide_on slide_off)
        add_test(NAME gpu_vs_cpu_actfrc_${_name} COMMAND test_gpu_vs_cpu ${_M}/actfrc_${_name}.xml --seconds 1.5 --ctrl max --tol-joint 1e-3 --tol-pos 1e-3)
        set_tests_properties(gpu_vs_cpu_actfrc_${_name} PROPERTIES LABELS "correctness")
    endforeach()
    # 等式拘束 connect(4節リンクの閉ループ+worldへのball)/ weld(アーム先端のボディ+worldへのweld, torquescale)のGPUバッチ vs MuJoCo C(mj_step)。
    # --min-effect: 等式無効のMuJoCo Cと十分違う(GPUが拘束を無視していない)こと。inactiveはactive=falseが壊れていない確認。
    add_test(NAME flex_cloth_gpu COMMAND test_flex_gpu ${_M}/flex_cloth.xml --steps 400)
    add_test(NAME flex_solid_gpu COMMAND test_flex_gpu ${_M}/flex_solid.xml --steps 400)
    add_test(NAME flex_cloth_far_sphere_gpu COMMAND test_flex_gpu ${_M}/flex_cloth_sphere_far.xml --steps 1000 --tol-q 1e-3 --tol-v 5e-3)
    add_test(NAME flex_cloth_plane_gpu COMMAND test_flex_gpu ${_M}/flex_cloth_plane.xml --steps 400 --min-effect 0.01 --tol-q 1e-4 --tol-v 2e-3)
    add_test(NAME flex_cloth_sphere_gpu COMMAND test_flex_gpu ${_M}/flex_cloth_sphere.xml --steps 400 --min-effect 0.01 --tol-q 1e-3 --tol-v 5e-2)
    add_test(NAME flex_cloth_box_gpu COMMAND test_flex_gpu ${_M}/flex_cloth_box.xml --steps 400 --min-effect 0.01 --tol-q 3e-4 --tol-v 5e-2)
    add_test(NAME flex_cloth_capsule_gpu COMMAND test_flex_gpu ${_M}/flex_cloth_capsule.xml --steps 400 --min-effect 0.01 --tol-q 2e-4 --tol-v 1e-2)
    add_test(NAME flex_edge_equality_gpu COMMAND test_flex_gpu ${_M}/flex_edge_eq.xml --steps 400 --min-effect 0.01 --tol-q 2e-4 --tol-v 3e-3)
    add_test(NAME flex_solid_plane_gpu COMMAND test_flex_gpu ${_M}/flex_solid_plane.xml --steps 500 --min-effect 0.01 --tol-q 1.5e-3 --tol-v 8e-2)
    add_test(NAME flex_solid_sphere_gpu COMMAND test_flex_gpu ${_M}/flex_solid_sphere.xml --steps 500 --min-effect 0.01 --tol-q 1e-3 --tol-v 5e-2)
    add_test(NAME flex_solid_capsule_gpu COMMAND test_flex_gpu ${_M}/flex_solid_capsule.xml --steps 500 --min-effect 0.01 --tol-q 5e-4 --tol-v 2e-2)
    add_test(NAME flex_trampoline_gpu COMMAND test_flex_gpu ${_M}/flex_trampoline.xml --steps 400 --min-effect 0.01 --tol-q 1e-3 --tol-v 2e-2)
    add_test(NAME flex_cloth_sphere16_gpu COMMAND test_flex_gpu ${_M}/flex_cloth_sphere16.xml --steps 300 --min-effect 0.01 --tol-q 3e-4 --tol-v 5e-3)  # nv=768: solverも疎版(fast)になる経路
    # 補間flex(trilinear/quadratic): 接触なし -> 摩擦なしplane -> 各ジオム(摩擦あり)の順
    add_test(NAME flex_interp_trilinear_gpu COMMAND test_flex_gpu ${_M}/flex_interp_trilinear.xml --steps 400 --tol-q 1e-4 --tol-v 5e-4)
    add_test(NAME flex_interp_quadratic_gpu COMMAND test_flex_gpu ${_M}/flex_interp_quadratic.xml --steps 400 --tol-q 2e-4 --tol-v 1e-3)
    add_test(NAME flex_interp_trilinear_plane_nofric_gpu COMMAND test_flex_gpu ${_M}/flex_interp_trilinear_plane_nofric.xml --steps 400 --min-effect 0.01 --tol-q 1e-5 --tol-v 1e-4)
    add_test(NAME flex_interp_trilinear_tri_gpu COMMAND test_flex_gpu ${_M}/flex_interp_trilinear_tri.xml --steps 400 --min-effect 0.01 --tol-q 1e-5 --tol-v 1e-4)
    add_test(NAME flex_interp_trilinear_plane_gpu COMMAND test_flex_gpu ${_M}/flex_interp_trilinear_plane.xml --steps 400 --min-effect 0.01 --tol-q 6e-3 --tol-v 8e-2)  # 摩擦ありは既存flex(solid_plane)と同程度の差
    add_test(NAME flex_interp_quadratic_plane_gpu COMMAND test_flex_gpu ${_M}/flex_interp_quadratic_plane.xml --steps 400 --min-effect 0.01 --tol-q 1e-4 --tol-v 1e-3)
    add_test(NAME flex_interp_trilinear_sphere_gpu COMMAND test_flex_gpu ${_M}/flex_interp_trilinear_sphere.xml --steps 400 --min-effect 0.01 --tol-q 1e-5 --tol-v 1e-4)
    add_test(NAME flex_interp_quadratic_sphere_gpu COMMAND test_flex_gpu ${_M}/flex_interp_quadratic_sphere.xml --steps 400 --min-effect 0.01 --tol-q 1e-4 --tol-v 1e-3)
    add_test(NAME flex_interp_trilinear_capsule_gpu COMMAND test_flex_gpu ${_M}/flex_interp_trilinear_capsule.xml --steps 400 --min-effect 0.01 --tol-q 2e-3 --tol-v 2e-2)
    add_test(NAME flex_interp_quadratic_capsule_gpu COMMAND test_flex_gpu ${_M}/flex_interp_quadratic_capsule.xml --steps 400 --min-effect 0.01 --tol-q 2e-4 --tol-v 2e-3)
    add_test(NAME equality_connect_gpu COMMAND test_equality_gpu ${_M}/equality_connect.xml --steps 400 --min-effect 0.05)
    add_test(NAME equality_weld_gpu COMMAND test_equality_gpu ${_M}/equality_weld.xml --steps 400 --min-effect 0.05)
    add_test(NAME equality_inactive_gpu COMMAND test_equality_gpu ${_M}/equality_inactive.xml --steps 400)
    set_tests_properties(equality_connect_gpu equality_weld_gpu equality_inactive_gpu PROPERTIES LABELS "correctness")
    # cfrc_ext(摩擦力・ねじり/転がりトルク込み)のGPU vs MuJoCo C。--min-effect: 従来(法線力のみ)との差が十分あること。
    add_test(NAME cfrc_ext_wrench_gpu COMMAND test_cfrc_wrench_gpu ${_M}/cfrc_ext_friction.xml --min-effect 0.05)
    set_tests_properties(cfrc_ext_wrench_gpu PROPERTIES LABELS "correctness")

    # implicitfastの陰的D(M - h*D): 関節PD / tendon駆動actuator(固定+空間) / tendon damper / gain2(ctrl依存)のGPUバッチ vs MuJoCo C(mj_step)。Euler CPUとも違うこと。
    add_test(NAME implicit_joint_pd COMMAND test_implicit_gpu ${_M}/implicit_joint_pd.xml)
    add_test(NAME implicit_tendon_actuator COMMAND test_implicit_gpu ${_M}/implicit_tendon_actuator.xml)
    add_test(NAME implicit_tendon_damper COMMAND test_implicit_gpu ${_M}/implicit_tendon_damper.xml)
    add_test(NAME implicit_gain2 COMMAND test_implicit_gpu ${_M}/implicit_gain2.xml)
    set_tests_properties(implicit_joint_pd implicit_tendon_actuator implicit_tendon_damper implicit_gain2 PROPERTIES LABELS "correctness")

    # mocap body(weld/connectのターゲットを毎step動かす)と keyframe リセット(env別のkey)のGPUバッチ vs MuJoCo C。
    add_test(NAME mocap_keyframe COMMAND test_mocap_keyframe ${_M}/mocap_keyframe.xml --steps 400)
    set_tests_properties(mocap_keyframe PROPERTIES LABELS "correctness")

    # 流体力(density/viscosity/wind): inertia-boxモデルとellipsoidモデル(fluidshape/fluidcoef)。--min-effect: 流体無効のMuJoCo Cと十分違うこと。
    add_test(NAME fluid_inertiabox_gpu COMMAND test_fluid_gpu ${_M}/fluid_inertiabox.xml --steps 300 --min-effect 0.05)
    add_test(NAME fluid_ellipsoid_gpu COMMAND test_fluid_gpu ${_M}/fluid_ellipsoid.xml --steps 300 --min-effect 0.05)
    set_tests_properties(fluid_inertiabox_gpu fluid_ellipsoid_gpu PROPERTIES LABELS "correctness")

    # eq_activeの実行時切替(env別に別タイミング)をMuJoCo Cのd->eq_activeと比較。
    add_test(NAME equality_toggle_connect_gpu COMMAND test_equality_gpu ${_M}/equality_connect.xml --steps 400 --toggle 1 --tol-v 0.5 --min-effect 0.05)
    add_test(NAME equality_toggle_weld_gpu COMMAND test_equality_gpu ${_M}/equality_weld.xml --steps 400 --toggle 1 --tol-v 0.5 --min-effect 0.05)
    add_test(NAME equality_toggle_joint_gpu COMMAND test_equality_gpu ${_M}/equality_joint.xml --steps 400 --toggle 1 --perturb 0.02 --ctrl 0.1 --tol-q 1e-3 --tol-v 1e-3 --min-effect 0.005)
    add_test(NAME equality_toggle_tendon_gpu COMMAND test_equality_gpu ${_M}/equality_tendon.xml --steps 400 --toggle 1 --perturb 0.5 --ctrl 0.5 --tol-q 1e-3 --tol-v 1e-3 --min-effect 0.1)
    add_test(NAME equality_toggle_inactive_gpu COMMAND test_equality_gpu ${_M}/equality_inactive.xml --steps 400 --toggle 1)
    set_tests_properties(equality_toggle_connect_gpu equality_toggle_weld_gpu equality_toggle_joint_gpu equality_toggle_tendon_gpu equality_toggle_inactive_gpu PROPERTIES LABELS "correctness")

    add_test(NAME inverse_gpu_tendon_arm26 COMMAND test_inverse_gpu ${_M}/tendon_arm26.xml --perturb 0.05)
    add_test(NAME inverse_gpu_ball_after_arm COMMAND test_inverse_gpu ${_M}/ball_after_arm.xml --lift 0.5)
    add_test(NAME inverse_gpu_humanoid COMMAND test_inverse_gpu ${_M}/humanoid.xml --lift 1.0 --perturb 0.05)
    add_test(NAME inverse_gpu_high_dof COMMAND test_inverse_gpu ${_M}/high_dof_tree.xml --lift 1.0 --perturb 0.05)
    set_tests_properties(inverse_gpu_tendon_arm26 inverse_gpu_ball_after_arm inverse_gpu_humanoid inverse_gpu_high_dof PROPERTIES LABELS "correctness")
    add_test(NAME gpu_vs_cpu_tendon_arm26 COMMAND test_gpu_vs_cpu ${_M}/tendon_arm26.xml --seconds 2 --ctrl sin --tol-joint 1e-3)
    add_test(NAME gpu_vs_cpu_tendon_arm26_step COMMAND test_gpu_vs_cpu ${_M}/tendon_arm26.xml 1e-4 1e-4 1e-3)
    add_test(NAME gpu_vs_cpu_tendon_sphere COMMAND test_gpu_vs_cpu ${_M}/tendon_sphere.xml 1e-4 1e-4 1e-2)
    add_test(NAME gpu_vs_cpu_tendon_pulley COMMAND test_gpu_vs_cpu ${_M}/tendon_pulley.xml 1e-4 1e-4 1e-3)
    add_test(NAME gpu_vs_cpu_tendon_pulley_traj COMMAND test_gpu_vs_cpu ${_M}/tendon_pulley.xml --seconds 3 --ctrl sin --tol-joint 1e-3)
    set_tests_properties(gpu_vs_cpu_tendon_arm26 gpu_vs_cpu_tendon_arm26_step gpu_vs_cpu_tendon_sphere gpu_vs_cpu_tendon_pulley gpu_vs_cpu_tendon_pulley_traj PROPERTIES LABELS "correctness")

    # GPUバッチの健全性(発散・env間不一致・B依存・反復不一致・MuJoCo C比)をnvと拘束の構成ごとに見る。tests/test_robustness.cpp
    # CI(-R gpu_vs_cpu)は代表だけ(CIのlavapipeはシェーダコンパイルが遅く1ケース約20秒)。全nvの総当たりはrobust_full_*(ラベルrobust_full)。
    # 既知の失敗(contactの長い鎖でのNewton反復不足)はrobust_known_issue_*(ラベルknown_issue)に分ける。直ったら通常側へ移す。
    add_test(NAME gpu_vs_cpu_robust_free COMMAND test_robustness --cfg free --nv 1,9,33)
    add_test(NAME gpu_vs_cpu_robust_tendon COMMAND test_robustness --cfg tendon --nv 3,17)
    add_test(NAME gpu_vs_cpu_robust_floss COMMAND test_robustness --cfg floss --nv 3,32)
    add_test(NAME gpu_vs_cpu_robust_limit COMMAND test_robustness --cfg limit --nv 3,16)
    add_test(NAME gpu_vs_cpu_robust_contact COMMAND test_robustness --cfg contact --nv 3)
    # solver実装の切替(共有メモリ版/グローバル版)でも同じ結果になること。
    add_test(NAME gpu_vs_cpu_robust_global_solver COMMAND test_robustness --case free:17 --case tendon:9 --case floss:17)
    set_tests_properties(gpu_vs_cpu_robust_global_solver PROPERTIES ENVIRONMENT "MJMLX_SOLVER_SHARED=0")
    # lavapipeのスレッド数を1にしても同じ結果になること(実GPUでは無害)。CIのCPUと手元のCPUで挙動が割れる障害の再現条件を振る。
    add_test(NAME gpu_vs_cpu_robust_lp_threads1 COMMAND test_robustness --case free:9 --case tendon:3)
    set_tests_properties(gpu_vs_cpu_robust_lp_threads1 PROPERTIES ENVIRONMENT "LP_NUM_THREADS=1")
    set_tests_properties(gpu_vs_cpu_robust_free gpu_vs_cpu_robust_tendon gpu_vs_cpu_robust_floss gpu_vs_cpu_robust_limit gpu_vs_cpu_robust_contact gpu_vs_cpu_robust_global_solver gpu_vs_cpu_robust_lp_threads1 PROPERTIES LABELS "correctness;robust")
    add_test(NAME robust_full_free COMMAND test_robustness --cfg free)
    add_test(NAME robust_full_tendon COMMAND test_robustness --cfg tendon --nv 1,3,4,7,8,9,16,17,31,32,33)
    add_test(NAME robust_full_floss COMMAND test_robustness --cfg floss --nv 1,3,4,7,8,9,16,17,31,32,33)
    add_test(NAME robust_full_limit COMMAND test_robustness --cfg limit --nv 1,3,4,7,8,9,16,17,31,32,33)
    add_test(NAME robust_full_contact COMMAND test_robustness --cfg contact --nv 1,3,4,8,9,17,31)
    add_test(NAME robust_full_global_solver COMMAND test_robustness --case free:3,9,17,33 --case tendon:3,9,16,17 --case floss:3,9,17 --case limit:3,9,16,17 --case contact:1,3,9)
    set_tests_properties(robust_full_global_solver PROPERTIES ENVIRONMENT "MJMLX_SOLVER_SHARED=0")
    add_test(NAME robust_full_lp_threads1 COMMAND test_robustness --case free:3,9 --case tendon:3,9 --case limit:3 --case floss:3)
    set_tests_properties(robust_full_lp_threads1 PROPERTIES ENVIRONMENT "LP_NUM_THREADS=1")
    set_tests_properties(robust_full_free robust_full_tendon robust_full_floss robust_full_limit robust_full_contact robust_full_global_solver robust_full_lp_threads1 PROPERTIES LABELS "robust_full")
    # contactの長い鎖(nv>=7)はGPUソルバの既定(Newton 3回で頭打ち)だとMuJoCo Cと5e-3rad以上ずれる(CONFORMANCE.md参照)。--iters 8 なら通る(robust_full_contact_iters8)。
    add_test(NAME robust_known_issue_contact COMMAND test_robustness --cfg contact --nv 7,16,32,33)
    add_test(NAME robust_known_issue_global_solver COMMAND test_robustness --case contact:8,16,17)
    set_tests_properties(robust_known_issue_global_solver PROPERTIES ENVIRONMENT "MJMLX_SOLVER_SHARED=0")
    set_tests_properties(robust_known_issue_contact robust_known_issue_global_solver PROPERTIES LABELS "known_issue")
    add_test(NAME robust_full_contact_iters8 COMMAND test_robustness --iters 8 --cfg contact --nv 7,8,9,16,17,32,33)
    add_test(NAME robust_full_contact_iters8_global_solver COMMAND test_robustness --iters 8 --case contact:8,9,16,17)
    set_tests_properties(robust_full_contact_iters8_global_solver PROPERTIES ENVIRONMENT "MJMLX_SOLVER_SHARED=0")
    set_tests_properties(robust_full_contact_iters8 robust_full_contact_iters8_global_solver PROPERTIES LABELS "robust_full")

    # SDFギア(SDF-SDF衝突)。SDFプラグイン(libsdf_plugin)がMuJoCo配布物に無ければ登録しない。
    find_library(MJMLX_SDF_PLUGIN sdf_plugin PATHS "${MUJOCO_ROOT}/plugin" "${MUJOCO_ROOT}/lib/plugin" NO_DEFAULT_PATH)
    if(MJMLX_SDF_PLUGIN)
        add_test(NAME gpu_vs_cpu_sdf_gear COMMAND test_sdf_gear "${MJMLX_SDF_PLUGIN}" ${_M}/sdf_gear.xml)
        set_tests_properties(gpu_vs_cpu_sdf_gear PROPERTIES LABELS "correctness")
        # mesh由来SDF(プラグイン無し)はMuJoCo Cのoctree距離と、mesh geomはMuJoCo Cのレイ近似が粗いので解析値(上面0.30+管半径0.05)と比べる。
        add_test(NAME gpu_vs_cpu_sdf_meshsdf COMMAND test_sdf_mesh "${MJMLX_SDF_PLUGIN}" ${_M}/sdf_meshsdf.xml 0.002)
        add_test(NAME gpu_vs_cpu_sdf_mesh COMMAND test_sdf_mesh "${MJMLX_SDF_PLUGIN}" ${_M}/sdf_mesh.xml 0.003 0.35)
        set_tests_properties(gpu_vs_cpu_sdf_meshsdf gpu_vs_cpu_sdf_mesh PROPERTIES LABELS "correctness")
        # SDF vs 非SDF形状(plane/box/cylinder/sphere/capsule/ellipsoid)。静止高さを解析値と比べる
        add_test(NAME island_geom_types_sdf COMMAND test_island_geom_types "${MJMLX_SDF_PLUGIN}")
        add_test(NAME gpu_vs_cpu_sdf_primitive COMMAND test_sdf_primitive "${MJMLX_SDF_PLUGIN}" ${_M}/sdf_primitive.xml 0.003)
        set_tests_properties(gpu_vs_cpu_sdf_primitive PROPERTIES LABELS "correctness")
    endif()


    # MJCF <sensor>のGPU値 vs MuJoCo C(同一状態でmj_forward)。accelerometerは1step差分なので空中のp95のみ緩い閾値で比較する。
    add_test(NAME sensors_air COMMAND test_sensors ${_M}/sensors.xml 60 1e-4 2.0)
    add_test(NAME sensors_contact COMMAND test_sensors ${_M}/sensors_contact.xml 300 1e-4)
    # touch/rangefinder/camprojection。接触力(touch)はsolverの収束に依存するのでsolver_iters=50で比べる(既定はNewton 3回で数%ずれる)
    add_test(NAME sensors_extra_air COMMAND test_sensors ${_M}/sensors_extra.xml 40 1e-3 0 0.02 0.3 0 0.2 50 0.05)
    add_test(NAME sensors_extra_contact COMMAND test_sensors ${_M}/sensors_extra.xml 40 1e-3 0 0.02 0.3 -0.195 0.2 50 0.05)
    add_test(NAME sensors_force_air COMMAND test_sensors ${_M}/sensors_force.xml 40 1e-3 0 0.02 0.3 0.1 0.2 0 1e-3 1 5e-3)
    add_test(NAME sensors_force_contact COMMAND test_sensors ${_M}/sensors_force.xml 60 1e-3 0 0.02 0.3 -0.43 0.2 50 1e-3 1 0.05)
    set_tests_properties(sensors_force_air sensors_force_contact PROPERTIES LABELS "correctness")
    set_tests_properties(sensors_air sensors_contact sensors_extra_air sensors_extra_contact PROPERTIES LABELS "correctness")

    add_test(NAME sensors_ref COMMAND test_sensors ${_M}/sensors_ref.xml 60 1e-4)
    set_tests_properties(sensors_ref sensors_air sensors_contact sensors_extra_air sensors_extra_contact PROPERTIES LABELS "correctness")

    # mesh付き実ロボットMJCFの軌道比較(関節角・body位置/姿勢のCPU-GPU差)。モデルは `just fetch-models` で benchmarks/models/external/ に取得(git管理外)。
    # 未取得なら登録しない。LABELS=modelsなのでCIの `just check-ci` には含まれず、`just check-models` で実行する。
    # 閾値は実測(NVIDIA)の約2倍。接触(着地)を含む脚ロボットはCPU/GPUの接触解の差で発散するため、自由落下(接触前)は厳しく、着地後は現状値を少し超える緩い閾値で回帰検知のみ行う(乖離を直したら締める)。
    set(_EXT "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/models/external")
    function(mjmlx_add_model_test name model)
        if(EXISTS "${_EXT}/${model}")
            add_test(NAME model_gpu_vs_cpu_${name} COMMAND test_gpu_vs_cpu "${_EXT}/${model}" ${ARGN})
            set_tests_properties(model_gpu_vs_cpu_${name} PROPERTIES LABELS "models" TIMEOUT 1800)
        endif()
    endfunction()
    set(_MG "mujoco_menagerie")
    mjmlx_add_model_test(piper ${_MG}/agilex_piper/scene.xml --seconds 4 --ctrl sin --bodies base_link,link6,link7,link8 --tol-joint 5e-3 --tol-pos 5e-3 --tol-rot 5e-3)  # gripperのjoint等式(joint8=-joint7)込みでCPUと一致
    mjmlx_add_model_test(openarm openarm_mujoco/v1/scene.xml --seconds 4 --ctrl sin --bodies openarm_left_link7,openarm_left_hand_tcp,openarm_right_hand_tcp --tol-joint 0.25 --tol-pos 0.06 --tol-rot 0.4)
    mjmlx_add_model_test(go2_freefall ${_MG}/unitree_go2/scene.xml --seconds 0.6 --lift 3 --ctrl sin --bodies base,FL_calf,FR_calf --tol-joint 1e-3 --tol-pos 1e-2 --tol-rot 5e-3)
    mjmlx_add_model_test(go2_landing ${_MG}/unitree_go2/scene.xml --seconds 1 --lift 0.3 --ctrl sin --bodies base,FL_calf,FR_calf --tol-joint 0.5 --tol-pos 0.15 --tol-rot 0.6)
    mjmlx_add_model_test(g1_freefall ${_MG}/unitree_g1/scene.xml --seconds 0.6 --lift 3 --ctrl sin --bodies pelvis,left_ankle_roll_link,right_wrist_yaw_link --tol-joint 1e-3 --tol-pos 1e-2 --tol-rot 2e-2)
    mjmlx_add_model_test(g1_landing ${_MG}/unitree_g1/scene.xml --seconds 1 --lift 0.1 --ctrl sin --bodies pelvis,left_ankle_roll_link,right_wrist_yaw_link --tol-joint 0.1 --tol-pos 0.15 --tol-rot 0.5)
    mjmlx_add_model_test(h1_freefall ${_MG}/unitree_h1/scene.xml --seconds 0.6 --lift 3 --ctrl sin --bodies pelvis,left_ankle_link,right_elbow_link --tol-joint 0.35 --tol-pos 0.05 --tol-rot 0.15)

    # 実ロボットのMJCF内蔵<sensor>のGPU値 vs MuJoCo C(着地を含む100step、accelerometerは接触の衝撃で差分近似が乖離するため比較しない)。
    if(EXISTS "${_EXT}/${_MG}/unitree_g1/scene.xml")
        add_test(NAME model_sensors_g1 COMMAND test_sensors "${_EXT}/${_MG}/unitree_g1/scene.xml" 100 1e-3 0 0 0 0.1 0)
        set_tests_properties(model_sensors_g1 PROPERTIES LABELS "models" TIMEOUT 600)
    endif()

    if(MJMLX_TEST_MODEL)
        add_test(NAME io COMMAND test_io ${MJMLX_TEST_MODEL})
        add_test(NAME batched COMMAND test_batched ${MJMLX_TEST_MODEL} 64 5)
        add_test(NAME batched_diag COMMAND test_batched_diag ${MJMLX_TEST_MODEL})
        set_tests_properties(io batched batched_diag PROPERTIES LABELS "correctness")
    endif()
endif()

# ── Benchmarks ────────────────────────────────────────────────
if(MJMLX_BUILD_BENCHMARKS AND MJMLX_BUILD_TESTS)
    # Baseline benchmark (uses test_utils.h + bench_utils.h + test_models.h)
    add_executable(bench_baseline tests/bench_baseline.cpp)
    target_link_libraries(bench_baseline PRIVATE mjmlx mujoco_imported)
    target_include_directories(bench_baseline PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    # Fix MuJoCo dylib reference for benchmark executables
    if(_MJ_OLD_NAME AND _MJ_DYLIB_PATH)
        add_custom_command(TARGET bench_baseline POST_BUILD
            COMMAND install_name_tool -change
                "${_MJ_OLD_NAME}" "${_MJ_DYLIB_PATH}"
                "$<TARGET_FILE:bench_baseline>"
            COMMENT "Fixing MuJoCo dylib for bench_baseline"
        )
    endif()

    # Register benchmark in CTest with "benchmark" label
    if(MJMLX_TEST_MODEL)
        add_test(NAME bench_baseline COMMAND bench_baseline ${MJMLX_TEST_MODEL}
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/history.csv")
    else()
        add_test(NAME bench_baseline COMMAND bench_baseline ""
            "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/history.csv")
    endif()
    set_tests_properties(bench_baseline PROPERTIES LABELS "benchmark")

    # Copy benchmark model files to build directory for easy access
    file(COPY tests/models DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/tests)
endif()

# ── Python bindings ───────────────────────────────────────────
if(MJMLX_BUILD_PYTHON)
    find_package(Python 3.9 COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)

    # Find nanobind via Python
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_VARIABLE nanobind_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
    find_package(nanobind CONFIG REQUIRED)
    message(STATUS "nanobind found: ${nanobind_DIR}")

    # Numpy-facing RL bindings (mjmlx.h only, no mlx.core NB_DOMAIN sharing -- see python/rl_bindings.cpp)
    # 単一モジュール`vkmujoco`(vkmujoco.abi3.so)として出力する。
    nanobind_add_module(vkmujoco
        NB_STATIC STABLE_ABI LTO NOMINSIZE
        python/rl_bindings.cpp
    )
    target_link_libraries(vkmujoco PRIVATE mjmlx)
    target_include_directories(vkmujoco PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    # MuJoCo Renderer(GL要)とのhfield/texture比較。GL環境が無いCIでは回さないのでcorrectnessには含めない。
    if(MJMLX_BUILD_TESTS)
        add_test(NAME camera_vs_mujoco COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_camera_mujoco.py ${CMAKE_BINARY_DIR})
        set_tests_properties(camera_vs_mujoco PROPERTIES LABELS "mujoco_render")
        add_test(NAME camera_light_vs_mujoco COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_camera_light.py ${CMAKE_BINARY_DIR})
        set_tests_properties(camera_light_vs_mujoco PROPERTIES LABELS "mujoco_render")
        add_test(NAME camera_shadow_vs_mujoco COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_camera_shadow.py ${CMAKE_BINARY_DIR})
        set_tests_properties(camera_shadow_vs_mujoco PROPERTIES LABELS "mujoco_render")
        add_test(NAME camera_translucent_vs_mujoco COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_camera_translucent.py ${CMAKE_BINARY_DIR})
        set_tests_properties(camera_translucent_vs_mujoco PROPERTIES LABELS "mujoco_render")
        # Vulkan->CUDA interopのテンソルがCPU読み出しとビット一致するか。torch+cudaやinteropが無ければskip(77)。
        # 自由関節ボールの二乗空気抵抗(set_free_drag)がMuJoCo(xfrc_applied)と一致するか。
        add_test(NAME free_drag COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_free_drag.py ${CMAKE_BINARY_DIR})
        set_tests_properties(free_drag PROPERTIES LABELS "correctness")

        # レイキャスト(sim.raycast)がmj_rayと一致するか。
        add_test(NAME raycast COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_raycast.py ${CMAKE_BINARY_DIR})
        set_tests_properties(raycast PROPERTIES LABELS "correctness")
        # RayCaster(height scan/LiDAR, scripts/mjmlx_sensors.py)がmj_rayと一致するか
        add_test(NAME ray_caster COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ray_caster.py ${CMAKE_BINARY_DIR})
        set_tests_properties(ray_caster PROPERTIES LABELS "correctness")

        # アクチュエータモデル(scripts/mjmlx_actuators.py)の単体テストとGo2 envの actuator_model スモーク(Go2モデルが無ければskip)。
        add_test(NAME actuator_models COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_actuator_models.py)
        set_tests_properties(actuator_models PROPERTIES LABELS "correctness")
        add_test(NAME go2_actuator_env COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_go2_actuator_env.py ${CMAKE_BINARY_DIR})
        set_tests_properties(go2_actuator_env PROPERTIES SKIP_RETURN_CODE 77 LABELS "correctness")

        # H1の速度追従env(scripts/examples/h1)のスモーク。menagerieのunitree_h1が無ければskip。
        add_test(NAME h1_env COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_h1_env.py ${CMAKE_BINARY_DIR})
        set_tests_properties(h1_env PROPERTIES SKIP_RETURN_CODE 77 LABELS "correctness")

        # Go2 envの地形カリキュラム(レベル更新ロジックとスモーク)。Go2モデルが無ければskip。
        add_test(NAME go2_terrain_curriculum COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_go2_terrain_curriculum.py ${CMAKE_BINARY_DIR})
        set_tests_properties(go2_terrain_curriculum PROPERTIES SKIP_RETURN_CODE 77 LABELS "correctness")

        # Go2 envの height_scan 観測が地形の解析値と一致するか(Go2モデルが無ければskip)。
        add_test(NAME go2_height_scan COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_go2_height_scan.py ${CMAKE_BINARY_DIR})
        set_tests_properties(go2_height_scan PROPERTIES SKIP_RETURN_CODE 77 LABELS "correctness")
        add_test(NAME camera_cuda COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_camera_cuda.py ${CMAKE_BINARY_DIR})
        set_tests_properties(camera_cuda PROPERTIES SKIP_RETURN_CODE 77 LABELS "camera")
    endif()
    # pip版mujoco(site-packages/mujoco)を実行時に解決する(site-packages/vkmujoco.so -> mujoco/)。
    if(APPLE)
        set(_vk_rpath "@loader_path/mujoco")
    else()
        set(_vk_rpath "$ORIGIN/mujoco")
    endif()
    set_target_properties(vkmujoco PROPERTIES
        BUILD_RPATH "${_vk_rpath}"
        INSTALL_RPATH "${_vk_rpath}"
    )
    if(SKBUILD)
        # scikit-build-core: site-packages直下へ(型情報のvkmujoco.pyiも一緒に)
        install(TARGETS vkmujoco LIBRARY DESTINATION .)
        install(FILES python/vkmujoco.pyi DESTINATION .)
    else()
        # 開発ビルド: build/をsys.pathに足せば`import vkmujoco`できる
        set_target_properties(vkmujoco PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    endif()
    if(_MJ_OLD_NAME AND _MJ_DYLIB_PATH)
        add_custom_command(TARGET vkmujoco POST_BUILD
            COMMAND install_name_tool -change
                "${_MJ_OLD_NAME}" "${_MJ_DYLIB_PATH}"
                "$<TARGET_FILE:vkmujoco>"
            COMMENT "Fixing MuJoCo dylib for vkmujoco"
        )
    endif()
endif()

# ── Install ───────────────────────────────────────────────────
if(NOT SKBUILD)
install(TARGETS mjmlx
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/mjmlx DESTINATION include)
endif()

