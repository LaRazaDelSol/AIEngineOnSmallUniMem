cmake_minimum_required(VERSION 3.21)
project(ps5lm_ds41 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PS5LM_NATIVE "Tune for the PS5 CPU (-march=znver2); OFF for portable host/CI builds" ON)

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
else()
  add_compile_options(-Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
  if(PS5LM_NATIVE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_compile_options(-march=znver2 -mtune=znver2)
  endif()
endif()

add_library(ps5lm_ds41_core INTERFACE)
target_include_directories(ps5lm_ds41_core INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../runtime-qwen4/include)

enable_testing()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(URING REQUIRED IMPORTED_TARGET liburing>=2.4)
  find_package(Threads REQUIRED)
  find_package(Vulkan)
  find_program(GLSLC glslc)

  if(Vulkan_FOUND AND GLSLC)
    set(SPV_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
    file(MAKE_DIRECTORY ${SPV_DIR})
    set(SPVS)
    set(SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/shaders)

    function(ds41_shader name src defs)
      set(out ${SPV_DIR}/${name}.spv)
      separate_arguments(def_list UNIX_COMMAND "${defs}")
      add_custom_command(OUTPUT ${out}
        COMMAND ${GLSLC} -O --target-env=vulkan1.3 -I ${SHADER_SRC} ${def_list} ${SHADER_SRC}/${src} -o ${out}
        DEPENDS ${SHADER_SRC}/${src} ${SHADER_SRC}/ds41_common.glsl
        COMMENT "glslc ${name}.spv")
      set(SPVS ${SPVS} ${out} PARENT_SCOPE)
    endfunction()

    # hVQ 1.6 bpw routed experts over (token, expert) pairs (12-bit L14..39, 13-bit L0..13)
    ds41_shader(ds41_hvq_gu_12      ds41_hvq_mv.comp    "-DMODE_GATEUP=1 -DEXT_BIT=0")
    ds41_shader(ds41_hvq_gu_13      ds41_hvq_mv.comp    "-DMODE_GATEUP=1 -DEXT_BIT=1")
    ds41_shader(ds41_hvq_dn_12      ds41_hvq_mv.comp    "-DMODE_GATEUP=0 -DEXT_BIT=0")
    ds41_shader(ds41_hvq_dn_13      ds41_hvq_mv.comp    "-DMODE_GATEUP=0 -DEXT_BIT=1")

    # Dense trunk GEMV: Q4_K, BF16, FP8_32x32 (Engram wkv)
    ds41_shader(ds41_q4k_mv         ds41_dense_mv.comp  "-DWFMT=0")
    ds41_shader(ds41_bf16_mv        ds41_dense_mv.comp  "-DWFMT=1")
    ds41_shader(ds41_fp8_mv         ds41_dense_mv.comp  "-DWFMT=2")

    # mHC, row ops, RoPE/quant/KV packs, sparse attention, compressor + indexer, router, MoE glue, Engram
    ds41_shader(ds41_hc             ds41_hc.comp        "")
    ds41_shader(ds41_misc           ds41_misc.comp      "")
    ds41_shader(ds41_kv             ds41_kv.comp        "")
    ds41_shader(ds41_attn           ds41_attn.comp      "")
    ds41_shader(ds41_index          ds41_index.comp     "")
    ds41_shader(ds41_router         ds41_router.comp    "")
    ds41_shader(ds41_moe            ds41_moe.comp       "")
    ds41_shader(ds41_engram         ds41_engram.comp    "")

    # Wide (layer-major) prefill: tiled GEMMs over the token dimension and the all-heads attention
    ds41_shader(ds41_q4k_gemm       ds41_gemm.comp      "-DWFMT=0")
    ds41_shader(ds41_bf16_gemm      ds41_gemm.comp      "-DWFMT=1")
    ds41_shader(ds41_fp8_gemm       ds41_gemm.comp      "-DWFMT=2")
    ds41_shader(ds41_hvq_ggu_12     ds41_hvq_gemm.comp  "-DMODE_GATEUP=1 -DEXT_BIT=0")
    ds41_shader(ds41_hvq_ggu_13     ds41_hvq_gemm.comp  "-DMODE_GATEUP=1 -DEXT_BIT=1")
    ds41_shader(ds41_hvq_gdn_12     ds41_hvq_gemm.comp  "-DMODE_GATEUP=0 -DEXT_BIT=0")
    ds41_shader(ds41_hvq_gdn_13     ds41_hvq_gemm.comp  "-DMODE_GATEUP=0 -DEXT_BIT=1")
    ds41_shader(ds41_attn_pf        ds41_attn_pf.comp   "")

    add_custom_target(ds41_shaders ALL DEPENDS ${SPVS})

    add_executable(ds41_flash_decode src/ds41_flash_decode.cpp)
    target_link_libraries(ds41_flash_decode PRIVATE ps5lm_ds41_core Vulkan::Vulkan PkgConfig::URING Threads::Threads)
    add_dependencies(ds41_flash_decode ds41_shaders)
  endif()
endif()
