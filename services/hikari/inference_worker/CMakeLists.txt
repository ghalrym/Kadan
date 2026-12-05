cmake_minimum_required(VERSION 3.24)
project(kadan_inference_worker LANGUAGES C CXX)
if(WIN32)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()
option(KADAN_TRACE_WEIGHT_CACHE "Emit bounded developer weight-cache traces to stderr" OFF)
if(KADAN_TRACE_WEIGHT_CACHE)
  # DeviceWeights is header-defined: every worker, CUDA and unit target must see
  # the same layout. This developer build does not change runtime settings.
  add_compile_definitions(KADAN_TRACE_WEIGHT_CACHE)
endif()
option(KADAN_ENABLE_CUDA "Build native CUDA inference engines (LLM, Speech, TTS, Image)" OFF)
option(KADAN_ENABLE_METAL "Build native Apple Metal inference engines (LLM, Speech, TTS, Image)" OFF)
option(KADAN_ALLOW_MULTI_ARCH "Allow multi-architecture CUDA builds for release packaging" ON)
option(KADAN_ENABLE_IMAGE_GENERATION "Build native GPU image generation (enabled automatically with CUDA or Metal)" ON)
if(KADAN_ENABLE_CUDA AND KADAN_ENABLE_METAL)
  message(FATAL_ERROR "KADAN_ENABLE_CUDA and KADAN_ENABLE_METAL cannot both be enabled.")
endif()
if(KADAN_ENABLE_METAL)
  if(NOT APPLE)
    message(FATAL_ERROR "KADAN_ENABLE_METAL is only supported on macOS.")
  endif()
  enable_language(OBJCXX)
  find_library(KADAN_METAL_FRAMEWORK Metal REQUIRED)
  find_library(KADAN_MPS_FRAMEWORK MetalPerformanceShaders REQUIRED)
  find_library(KADAN_FOUNDATION_FRAMEWORK Foundation REQUIRED)
endif()
if(KADAN_ENABLE_CUDA)
  set(_KADAN_DEFAULT_CUDA_ARCHS OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_KADAN_DEFAULT_CUDA_ARCHS ON)
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(_KADAN_DEFAULT_CUDA_ARCHS AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
    list(APPEND CMAKE_CUDA_ARCHITECTURES "120")
  endif()
  # Compiler checks only. No CUDA device test is registered in CTest.
  add_library(kadan_cuda INTERFACE)
  target_link_libraries(kadan_cuda INTERFACE CUDA::cudart)
  target_compile_features(kadan_cuda INTERFACE cuda_std_20)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(KADAN_STRICT_CXX_FLAGS -Wall -Wextra -Wpedantic -Werror)
elseif(MSVC)
  set(KADAN_STRICT_CXX_FLAGS /W3 /permissive- /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS)
else()
  set(KADAN_STRICT_CXX_FLAGS)
endif()

if(APPLE)
  foreach(_brew_prefix "/opt/homebrew" "/usr/local")
    if(EXISTS "${_brew_prefix}")
      list(APPEND CMAKE_PREFIX_PATH
        "${_brew_prefix}"
        "${_brew_prefix}/opt/openssl@3"
        "${_brew_prefix}/opt/libarchive"
        "${_brew_prefix}/opt/icu4c")
    endif()
  endforeach()
endif()
if(WIN32)
  add_library(kadan_platform src/platform/platform_win32.cpp)
  target_link_libraries(kadan_platform PUBLIC kadan_resources PRIVATE psapi ws2_32)
elseif(APPLE)
  add_library(kadan_platform src/platform/platform_macos.cpp)
  target_link_libraries(kadan_platform PUBLIC kadan_resources PRIVATE ${CMAKE_DL_LIBS})
else()
  add_library(kadan_platform src/platform/platform_posix.cpp)
  target_link_libraries(kadan_platform PUBLIC kadan_resources PRIVATE ${CMAKE_DL_LIBS})
endif()
target_compile_options(kadan_platform PRIVATE ${KADAN_STRICT_CXX_FLAGS})
find_package(Threads REQUIRED)
# GGUF metadata, row dequantization and ggml-cpu's quantized dot kernels for
# host-resident experts, vendored from llama.cpp. Kadan retains execution,
# placement, request state and sampling; no llama.cpp model graph runs.
add_subdirectory(third_party/ggml)
add_library(kadan_resources INTERFACE)
target_include_directories(kadan_resources INTERFACE include)
target_compile_features(kadan_resources INTERFACE cxx_std_20)
target_link_libraries(kadan_resources INTERFACE Threads::Threads)
if(KADAN_ENABLE_METAL)
  target_compile_definitions(kadan_resources INTERFACE KADAN_UNIFIED_MEMORY=1)
endif()
find_package(nlohmann_json 3.10 REQUIRED)
target_link_libraries(kadan_resources INTERFACE nlohmann_json::nlohmann_json)
find_package(CURL REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(LibArchive REQUIRED)
find_package(PNG REQUIRED)
add_library(kadan_preparation src/preparation/preparation_io.cpp src/preparation/model_store.cpp
  src/preparation/gguf_assets.cpp
  src/preparation/preparation.cpp src/preparation/tokenizer_assets.cpp
  src/requests/inference_request.cpp src/preparation/audio_input.cpp src/preparation/image_upload.cpp
  src/requests/inference_chat_request.cpp
  src/requests/inference_image_request.cpp
  src/requests/inference_speech_request.cpp
  src/requests/inference_transcription_request.cpp
  src/preparation/worker_requirement.cpp)
target_link_libraries(kadan_preparation PUBLIC kadan_resources kadan_platform nlohmann_json::nlohmann_json
  PRIVATE kadan_metadata kadan_gguf_text kadan_qwen3_asr CURL::libcurl OpenSSL::Crypto LibArchive::LibArchive PNG::PNG)
target_compile_definitions(kadan_preparation PRIVATE KADAN_WORKER_SOURCE_DATA="${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(kadan_preparation PRIVATE ${KADAN_STRICT_CXX_FLAGS})

# Shared by every worker program: the WebSocket transport to the API, the
# worker contract (one inference lane plus a store lane), and the runtime that
# connects them. Each program under workers/ adds only its own engine.
add_library(kadan_transport src/transport/websocket.cpp)
target_include_directories(kadan_transport PUBLIC include)
target_compile_features(kadan_transport PUBLIC cxx_std_20)
target_link_libraries(kadan_transport PRIVATE OpenSSL::SSL OpenSSL::Crypto $<$<BOOL:${WIN32}>:ws2_32>)
target_compile_options(kadan_transport PRIVATE ${KADAN_STRICT_CXX_FLAGS})

add_library(kadan_worker_host src/worker/worker_host.cpp)
target_link_libraries(kadan_worker_host PUBLIC kadan_resources PRIVATE kadan_preparation)
target_compile_options(kadan_worker_host PRIVATE ${KADAN_STRICT_CXX_FLAGS})

add_library(kadan_worker_runtime src/worker/worker_runtime.cpp)
target_link_libraries(kadan_worker_runtime PUBLIC kadan_worker_host kadan_preparation kadan_platform
  PRIVATE kadan_transport ${CMAKE_DL_LIBS})
target_compile_options(kadan_worker_runtime PRIVATE ${KADAN_STRICT_CXX_FLAGS})
if(KADAN_ENABLE_METAL)
  add_library(kadan_metal_device src/metal/metal_device.mm)
  target_include_directories(kadan_metal_device PUBLIC include PRIVATE src/metal)
  target_compile_features(kadan_metal_device PUBLIC cxx_std_20)
  target_compile_options(kadan_metal_device PRIVATE -fobjc-arc ${KADAN_STRICT_CXX_FLAGS})
  target_link_libraries(kadan_metal_device PUBLIC ${KADAN_METAL_FRAMEWORK} ${KADAN_FOUNDATION_FRAMEWORK})
  target_compile_definitions(kadan_worker_runtime PRIVATE KADAN_WORKER_METAL=1)
  target_link_libraries(kadan_worker_runtime PRIVATE kadan_metal_device)
endif()

add_library(kadan_media_residency src/media/media_residency.cpp)
target_link_libraries(kadan_media_residency PUBLIC kadan_resources)
target_compile_options(kadan_media_residency PRIVATE ${KADAN_STRICT_CXX_FLAGS})

add_library(kadan_media_session src/media/media_session.cpp)
target_link_libraries(kadan_media_session PUBLIC kadan_media_residency)
target_compile_options(kadan_media_session PRIVATE ${KADAN_STRICT_CXX_FLAGS})
if(KADAN_ENABLE_CUDA)
  target_sources(kadan_media_session PRIVATE src/cuda/cuda_media_session.cpp)
  target_link_libraries(kadan_media_session PRIVATE CUDA::cudart CUDA::cuda_driver)
endif()

add_library(kadan_quantization src/weights/quantization.cpp)
target_include_directories(kadan_quantization PUBLIC include)
target_compile_features(kadan_quantization PUBLIC cxx_std_20)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kadan_quantization PRIVATE ${KADAN_STRICT_CXX_FLAGS})
endif()
add_library(kadan_checkpoint src/weights/checkpoint.cpp)
target_include_directories(kadan_checkpoint PUBLIC include)
target_compile_features(kadan_checkpoint PUBLIC cxx_std_20)
target_link_libraries(kadan_checkpoint PUBLIC kadan_quantization Threads::Threads)
add_library(kadan_gguf_checkpoint src/weights/gguf_checkpoint.cpp)
target_link_libraries(kadan_gguf_checkpoint PUBLIC kadan_checkpoint PRIVATE ggml-base)
target_compile_options(kadan_gguf_checkpoint PRIVATE ${KADAN_STRICT_CXX_FLAGS})
add_library(kadan_weight_backing src/weights/weight_backing.cpp)
target_link_libraries(kadan_weight_backing PUBLIC kadan_checkpoint kadan_resources)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kadan_weight_backing PRIVATE ${KADAN_STRICT_CXX_FLAGS})
endif()
add_library(kadan_metadata src/weights/metadata_json.cpp)
target_link_libraries(kadan_metadata PUBLIC kadan_checkpoint)
add_library(kadan_layer_math src/models/text/layer_math.cpp)
target_link_libraries(kadan_layer_math PUBLIC kadan_resources)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kadan_layer_math PRIVATE ${KADAN_STRICT_CXX_FLAGS})
endif()
add_library(kadan_inkling_adapter src/models/text/inkling_adapter.cpp)
target_link_libraries(kadan_inkling_adapter PUBLIC kadan_resources)
target_compile_options(kadan_inkling_adapter PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)

add_library(kadan_inkling_trainer src/models/text/inkling_trainer.cpp)
target_link_libraries(kadan_inkling_trainer PUBLIC kadan_inkling_adapter)
target_compile_options(kadan_inkling_trainer PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)

# Retained native GGUF text + vision models (Inkling 2 Mini and Qwen4-35B-A3B) and single-pass decisions.
add_library(kadan_gguf_text src/models/text/gguf_engine.cpp src/models/text/gguf_weights.cpp
  src/models/text/gguf_placement.cpp src/models/text/cpu_matvec.cpp
  src/models/text/inkling2_loop.cpp src/models/text/inkling2_vision.cpp
  src/models/text/qwen4exp.cpp src/models/text/qwen4_vision.cpp
  src/models/text/text_decision.cpp)
target_link_libraries(kadan_gguf_text PUBLIC kadan_gguf_checkpoint kadan_metadata kadan_resources
  kadan_inkling_adapter kadan_inkling_trainer kadan_text_tokenizer
  PRIVATE ggml-base ggml-cpu PNG::PNG)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kadan_gguf_text PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kadan_metadata PRIVATE ${KADAN_STRICT_CXX_FLAGS})
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kadan_checkpoint PRIVATE ${KADAN_STRICT_CXX_FLAGS})
endif()
include(CTest)
if(BUILD_TESTING)
  add_executable(platform-tests tests/platform.cpp)
  target_link_libraries(platform-tests PRIVATE kadan_platform)
  target_compile_options(platform-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME platform COMMAND platform-tests)
endif()
if(WIN32 AND BUILD_TESTING)
  add_executable(windows-file-io-tests tests/windows_file_io.cpp)
  target_link_libraries(windows-file-io-tests PRIVATE kadan_gguf_checkpoint kadan_preparation)
  add_test(NAME windows-file-io COMMAND windows-file-io-tests)
endif()
if(BUILD_TESTING)
  add_test(NAME worker-packaging
    COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_packaging.cmake)
endif()

# Bounded Whisper-compatible log-mel frontend; no transcription backend.
add_library(kadan_stt src/models/speech/stt.cpp)
target_link_libraries(kadan_stt PUBLIC kadan_resources)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kadan_stt PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
endif()

if(KADAN_ENABLE_CUDA)
  add_library(kadan_h3_cuda src/cuda/h3_compute.cu)
  target_compile_definitions(kadan_gguf_text PRIVATE KADAN_WORKER_CUDA=1)
  target_link_libraries(kadan_gguf_text PUBLIC kadan_h3_cuda)

  target_link_libraries(kadan_h3_cuda PUBLIC kadan_resources kadan_checkpoint kadan_inkling_adapter CUDA::cudart CUDA::cublas CUDA::cuda_driver)
  set_target_properties(kadan_h3_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_compile_options(kadan_h3_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread;--ftz=false>)
elseif(KADAN_ENABLE_METAL)
  set(_KADAN_METAL_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/metal_generated")
  file(MAKE_DIRECTORY "${_KADAN_METAL_GEN_DIR}")
  set(_KADAN_METAL_KERNELS_HDR "${_KADAN_METAL_GEN_DIR}/metal_kernels_source.hpp")
  add_custom_command(
    OUTPUT "${_KADAN_METAL_KERNELS_HDR}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/src/metal/metal_kernels.metal
      -DOUTPUT=${_KADAN_METAL_KERNELS_HDR}
      -DSYMBOL=kMetalKernelsSource
      -P ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/embed_metal.cmake
    DEPENDS
      ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/metal_kernels.metal
      ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/embed_metal.cmake
    COMMENT "Embedding Metal compute kernels")

  add_library(kadan_metal_compute src/metal/metal_compute.mm "${_KADAN_METAL_KERNELS_HDR}")
  target_include_directories(kadan_metal_compute PUBLIC include PRIVATE src/metal "${_KADAN_METAL_GEN_DIR}")
  target_compile_features(kadan_metal_compute PUBLIC cxx_std_20)
  target_compile_options(kadan_metal_compute PRIVATE -fobjc-arc ${KADAN_STRICT_CXX_FLAGS})
  target_link_libraries(kadan_metal_compute PUBLIC kadan_resources kadan_checkpoint kadan_metal_device
    ${KADAN_METAL_FRAMEWORK} ${KADAN_MPS_FRAMEWORK} ${KADAN_FOUNDATION_FRAMEWORK})

  target_compile_definitions(kadan_gguf_text PRIVATE KADAN_WORKER_METAL=1)
  target_link_libraries(kadan_gguf_text PUBLIC kadan_metal_compute)
endif()

# Native Qwen3-ASR 1.7B speech recognition engine (AuT audio encoder + Qwen3 decoder).
add_library(kadan_qwen3_asr src/models/speech/qwen3_asr.cpp)
target_link_libraries(kadan_qwen3_asr PUBLIC kadan_checkpoint kadan_metadata kadan_layer_math
  kadan_resources kadan_stt kadan_text_tokenizer)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kadan_qwen3_asr PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
endif()

option(KADAN_ENABLE_WHISPER_BLAS "Accelerate CPU speech projections with single-thread OpenBLAS" OFF)
if(KADAN_ENABLE_WHISPER_BLAS)
  find_library(KADAN_WHISPER_OPENBLAS openblas REQUIRED)
  target_compile_definitions(kadan_qwen3_asr PRIVATE KADAN_WHISPER_BLAS=1)
  target_link_libraries(kadan_qwen3_asr PRIVATE ${KADAN_WHISPER_OPENBLAS})
endif()

add_library(kadan_tts_audio src/models/speech/tts_audio.cpp)
target_link_libraries(kadan_tts_audio PUBLIC kadan_checkpoint kadan_resources)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kadan_tts_audio PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
endif()

add_library(kadan_tts_generator src/models/speech/tts_generator.cpp)
target_link_libraries(kadan_tts_generator PUBLIC kadan_checkpoint kadan_resources)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(kadan_tts_generator PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
endif()

option(KADAN_ENABLE_TTS_WORKER "Build native custom-voice speech worker (enabled automatically with CUDA)" ON)

# Decoder-boundary helpers remain for shared CUDA utilities and CPU unit checks.
add_library(kadan_image_vae src/models/image/image_vae.cpp)
target_link_libraries(kadan_image_vae PUBLIC kadan_checkpoint kadan_resources kadan_media_session)
target_compile_options(kadan_image_vae PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)

# The text tokenizer serves several worker programs.
find_package(nlohmann_json 3.10 REQUIRED)
target_link_libraries(kadan_resources INTERFACE nlohmann_json::nlohmann_json)
find_package(ICU REQUIRED COMPONENTS uc i18n)
find_library(KADAN_TEXT_PCRE2 pcre2-8 REQUIRED)
add_library(kadan_text_tokenizer src/tokenization/text_tokenizer.cpp)
target_link_libraries(kadan_text_tokenizer PUBLIC kadan_resources PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${KADAN_TEXT_PCRE2})
target_compile_options(kadan_text_tokenizer PRIVATE ${KADAN_STRICT_CXX_FLAGS})

if((KADAN_ENABLE_CUDA OR KADAN_ENABLE_METAL) AND KADAN_ENABLE_IMAGE_GENERATION)
  if(KADAN_ENABLE_CUDA)
    add_library(kadan_flux2_cuda src/cuda/flux2_cuda.cu)
    target_link_libraries(kadan_flux2_cuda PUBLIC kadan_resources CUDA::cudart CUDA::cublas)
    set_target_properties(kadan_flux2_cuda PROPERTIES
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED YES
      CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    target_compile_options(kadan_flux2_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread;--ftz=false>)
    set(_KADAN_FLUX2_BACKEND kadan_flux2_cuda CUDA::cudart)
  else()
    set(_KADAN_FLUX2_KERNELS_HDR "${_KADAN_METAL_GEN_DIR}/flux2_kernels_source.hpp")
    add_custom_command(
      OUTPUT "${_KADAN_FLUX2_KERNELS_HDR}"
      COMMAND ${CMAKE_COMMAND}
        -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/src/metal/flux2_kernels.metal
        -DOUTPUT=${_KADAN_FLUX2_KERNELS_HDR}
        -DSYMBOL=kFlux2KernelsSource
        -P ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/embed_metal.cmake
      DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/flux2_kernels.metal
        ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/embed_metal.cmake
      COMMENT "Embedding Metal FLUX.2 kernels")
    add_library(kadan_flux2_metal src/metal/flux2_metal.mm "${_KADAN_FLUX2_KERNELS_HDR}")
    target_include_directories(kadan_flux2_metal PUBLIC include PRIVATE src/metal "${_KADAN_METAL_GEN_DIR}")
    target_compile_features(kadan_flux2_metal PUBLIC cxx_std_20)
    target_compile_options(kadan_flux2_metal PRIVATE -fobjc-arc ${KADAN_STRICT_CXX_FLAGS})
    target_link_libraries(kadan_flux2_metal PUBLIC kadan_resources kadan_metal_device
      ${KADAN_METAL_FRAMEWORK} ${KADAN_MPS_FRAMEWORK} ${KADAN_FOUNDATION_FRAMEWORK})
    set(_KADAN_FLUX2_BACKEND kadan_flux2_metal)
  endif()

  add_library(kadan_image_aten src/models/image/image_aten.cpp src/models/image/image_checkpoint_config.cpp)
  target_link_libraries(kadan_image_aten PRIVATE ${_KADAN_FLUX2_BACKEND}
    PUBLIC kadan_checkpoint kadan_resources kadan_text_tokenizer)
  target_compile_options(kadan_image_aten PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_library(kadan_image_generation src/models/image/image_generation.cpp src/models/image/image_png.cpp)
  target_link_libraries(kadan_image_generation PUBLIC kadan_image_aten PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(kadan_image_generation PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
endif()

if(BUILD_TESTING)
  add_executable(image-aten-modulation-tests tests/image_aten_modulation.cpp)
  target_compile_features(image-aten-modulation-tests PRIVATE cxx_std_20)
  target_compile_options(image-aten-modulation-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME image-aten-modulation COMMAND image-aten-modulation-tests)
endif()

if(BUILD_TESTING)
  add_executable(image-input-tests tests/image_input.cpp)
  target_link_libraries(image-input-tests PRIVATE kadan_resources)
  target_compile_options(image-input-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME image-input COMMAND image-input-tests)
  add_executable(image-reference-tests tests/image_reference.cpp)
  target_link_libraries(image-reference-tests PRIVATE kadan_resources)
  target_compile_options(image-reference-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME image-reference COMMAND image-reference-tests)
  add_executable(bf16-projection-tests tests/bf16_projection.cpp)
  target_link_libraries(bf16-projection-tests PRIVATE kadan_media_session)
  target_compile_options(bf16-projection-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME bf16-projection COMMAND bf16-projection-tests)
  add_executable(media-session-tests tests/media_session.cpp)
  target_link_libraries(media-session-tests PRIVATE kadan_media_session)
  target_compile_options(media-session-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME media-session COMMAND media-session-tests)
  add_executable(media-residency-tests tests/media_residency.cpp)
  target_link_libraries(media-residency-tests PRIVATE kadan_media_residency)
  target_compile_options(media-residency-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME media-residency COMMAND media-residency-tests)
  add_executable(image-aten-plan-tests tests/image_aten_plan.cpp)
  target_link_libraries(image-aten-plan-tests PRIVATE kadan_resources)
  target_compile_options(image-aten-plan-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME image-aten-plan COMMAND image-aten-plan-tests)
  add_executable(image-aten-performance-tests tests/image_aten_performance.cpp)
  target_link_libraries(image-aten-performance-tests PRIVATE kadan_resources)
  target_compile_options(image-aten-performance-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME image-aten-performance COMMAND image-aten-performance-tests)
  add_executable(image-batch-performance-tests tests/image_batch_performance.cpp)
  target_link_libraries(image-batch-performance-tests PRIVATE kadan_resources)
  target_compile_options(image-batch-performance-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME image-batch-performance COMMAND image-batch-performance-tests)
  add_executable(qwen3-asr-tests tests/qwen3_asr.cpp)
  target_link_libraries(qwen3-asr-tests PRIVATE kadan_qwen3_asr kadan_stt nlohmann_json::nlohmann_json)
  target_compile_definitions(qwen3-asr-tests PRIVATE KADAN_WORKER_SOURCE_DATA="${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(qwen3-asr-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME qwen3-asr COMMAND qwen3-asr-tests)
  add_executable(image-weight-cache-tests tests/image_weight_cache.cpp)
  target_link_libraries(image-weight-cache-tests PRIVATE kadan_checkpoint)
  target_compile_options(image-weight-cache-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME image-weight-cache COMMAND image-weight-cache-tests)
  # Unit tests only. Model/worker integration is reviewed manually through the API.
  if(NOT WIN32)
    add_executable(weight-backing-tests tests/weight_backing.cpp)
    target_link_libraries(weight-backing-tests PRIVATE kadan_weight_backing)
    add_test(NAME weight-backing COMMAND weight-backing-tests)
  endif()
  add_executable(resource-tests tests/resources.cpp)
  target_link_libraries(resource-tests PRIVATE kadan_resources)
  add_test(NAME resources COMMAND resource-tests)
  add_executable(quantization-tests tests/quantization.cpp)
  target_link_libraries(quantization-tests PRIVATE kadan_quantization)
  add_test(NAME quantization COMMAND quantization-tests)
  add_executable(image-activation-tests tests/image_activation.cpp)
  target_compile_features(image-activation-tests PRIVATE cxx_std_20)
  target_compile_options(image-activation-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
  add_test(NAME image-activation COMMAND image-activation-tests)
  if(NOT WIN32)
    add_executable(image-checkpoint-config-tests tests/image_checkpoint_config.cpp src/models/image/image_checkpoint_config.cpp)
    target_compile_features(image-checkpoint-config-tests PRIVATE cxx_std_20)
    target_include_directories(image-checkpoint-config-tests PRIVATE include)
    target_link_libraries(image-checkpoint-config-tests PRIVATE nlohmann_json::nlohmann_json)
    target_compile_options(image-checkpoint-config-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
    add_test(NAME image-checkpoint-config COMMAND image-checkpoint-config-tests)
  endif()
  add_executable(image-schedule-tests tests/image_schedule.cpp)
  target_compile_features(image-schedule-tests PRIVATE cxx_std_20)
  target_include_directories(image-schedule-tests PRIVATE include)
  target_compile_options(image-schedule-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
  add_test(NAME image-schedule COMMAND image-schedule-tests)
  add_executable(image-timing-tests tests/image_timing.cpp)
  target_link_libraries(image-timing-tests PRIVATE kadan_media_session)
  target_compile_options(image-timing-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME image-timing COMMAND image-timing-tests)
  add_executable(image-decoder-input-tests tests/image_decoder_input.cpp)
  target_link_libraries(image-decoder-input-tests PRIVATE kadan_image_vae)
  target_compile_options(image-decoder-input-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
  add_test(NAME image-decoder-input COMMAND image-decoder-input-tests)
  add_executable(image-convolution-tests tests/image_convolution.cpp)
  target_link_libraries(image-convolution-tests PRIVATE kadan_resources)
  target_compile_options(image-convolution-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME image-convolution COMMAND image-convolution-tests)
  add_executable(gguf-batch-partition-tests tests/gguf_batch_partition.cpp)
  target_link_libraries(gguf-batch-partition-tests PRIVATE kadan_resources)
  target_compile_options(gguf-batch-partition-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME gguf-batch-partition COMMAND gguf-batch-partition-tests)
  if(NOT WIN32)
    add_executable(projection-validation-tests tests/projection_validation.cpp)
    target_link_libraries(projection-validation-tests PRIVATE kadan_checkpoint kadan_resources)
    target_compile_options(projection-validation-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
    add_test(NAME projection-validation COMMAND projection-validation-tests)
  endif()
  add_executable(checkpoint-floats-tests tests/checkpoint_floats.cpp)
  target_link_libraries(checkpoint-floats-tests PRIVATE kadan_checkpoint)
  add_test(NAME checkpoint-floats COMMAND checkpoint-floats-tests)
  if(NOT WIN32)
    add_executable(checkpoint-tests tests/checkpoint.cpp)
    target_link_libraries(checkpoint-tests PRIVATE kadan_checkpoint)
    add_test(NAME checkpoint COMMAND checkpoint-tests)
  endif()
  add_executable(device-workspace-tests tests/device_workspace.cpp)
  add_executable(device-weight-tests tests/device_weights.cpp)
  target_link_libraries(device-weight-tests PRIVATE kadan_checkpoint kadan_resources)
  target_compile_options(device-weight-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME device-weights COMMAND device-weight-tests)
  add_executable(packed-read-team-tests tests/packed_read_team.cpp)
  target_link_libraries(packed-read-team-tests PRIVATE kadan_resources)
  target_compile_options(packed-read-team-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME packed-read-team COMMAND packed-read-team-tests)
  if(KADAN_TRACE_WEIGHT_CACHE AND NOT WIN32)
    add_executable(device-weight-trace-tests tests/device_weight_trace.cpp)
    target_link_libraries(device-weight-trace-tests PRIVATE kadan_checkpoint kadan_resources)
    target_compile_options(device-weight-trace-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
    add_test(NAME device-weight-trace COMMAND device-weight-trace-tests)
  endif()
  target_link_libraries(device-workspace-tests PRIVATE kadan_resources)
  target_compile_options(device-workspace-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME device-workspace COMMAND device-workspace-tests)
  set_tests_properties(device-workspace PROPERTIES TIMEOUT 10)
  add_executable(worker-compute-tests tests/worker_compute.cpp)
  target_link_libraries(worker-compute-tests PRIVATE kadan_resources)
  add_test(NAME worker-compute COMMAND worker-compute-tests)
endif()

if(BUILD_TESTING)
  if(NOT WIN32)
    add_executable(preparation-tests tests/preparation.cpp)
    target_link_libraries(preparation-tests PRIVATE kadan_preparation LibArchive::LibArchive)
    target_compile_options(preparation-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
    if(NOT APPLE)
      target_link_options(preparation-tests PRIVATE -Wl,--wrap=pread)
    endif()
    add_test(NAME preparation COMMAND preparation-tests)
  endif()
  if(NOT WIN32)
    add_executable(chat-load-tests tests/chat_load.cpp src/inference/inference_chat.cpp)
    target_link_libraries(chat-load-tests PRIVATE kadan_preparation kadan_gguf_text kadan_text_tokenizer)
    target_compile_options(chat-load-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
    add_test(NAME chat-load COMMAND chat-load-tests)
  endif()
  add_executable(inference-request-tests tests/inference_request.cpp)
  target_link_libraries(inference-request-tests PRIVATE kadan_preparation)
  target_compile_options(inference-request-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME inference-request COMMAND inference-request-tests)
  add_executable(text-prefix-tests tests/text_prefix.cpp)
  target_link_libraries(text-prefix-tests PRIVATE kadan_resources)
  target_compile_options(text-prefix-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME text-prefix COMMAND text-prefix-tests)
  add_executable(inkling-adapter-tests tests/inkling_adapter.cpp)
  target_link_libraries(inkling-adapter-tests PRIVATE kadan_inkling_adapter)
  target_compile_options(inkling-adapter-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
  add_test(NAME inkling-adapter COMMAND inkling-adapter-tests)
  add_executable(inkling-trainer-tests tests/inkling_trainer.cpp)
  target_link_libraries(inkling-trainer-tests PRIVATE kadan_inkling_trainer)
  target_compile_options(inkling-trainer-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
  add_test(NAME inkling-trainer COMMAND inkling-trainer-tests)
  add_executable(text-sampling-tests tests/text_sampling.cpp)
  target_link_libraries(text-sampling-tests PRIVATE kadan_resources)
  target_compile_options(text-sampling-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME text-sampling COMMAND text-sampling-tests)
  if(NOT WIN32)
    add_executable(text-state-tests tests/text_state.cpp)
    target_link_libraries(text-state-tests PRIVATE kadan_gguf_text ggml-base)
    target_compile_options(text-state-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
    add_test(NAME text-state COMMAND text-state-tests)
  endif()
  add_executable(mlx-quantization-tests tests/mlx_quantization.cpp)
  target_link_libraries(mlx-quantization-tests PRIVATE kadan_quantization)
  target_compile_options(mlx-quantization-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME mlx_quantization COMMAND mlx-quantization-tests)
  add_executable(gguf-quantization-tests tests/gguf_quantization.cpp)
  target_link_libraries(gguf-quantization-tests PRIVATE kadan_quantization ggml-base)
  target_compile_options(gguf-quantization-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME gguf_quantization COMMAND gguf-quantization-tests)
  add_executable(gguf-text-tests tests/gguf_text.cpp)
  target_link_libraries(gguf-text-tests PRIVATE kadan_gguf_text ggml-base)
  target_compile_options(gguf-text-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS} $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)
  add_test(NAME gguf_text COMMAND gguf-text-tests)
  if(NOT WIN32)
    add_executable(gguf-checkpoint-tests tests/gguf_checkpoint.cpp)
    if(NOT APPLE)
      target_link_options(gguf-checkpoint-tests PRIVATE -Wl,--wrap=pread)
    endif()
    target_link_libraries(gguf-checkpoint-tests PRIVATE kadan_gguf_checkpoint ggml-base)
    target_compile_options(gguf-checkpoint-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
    add_test(NAME gguf_checkpoint COMMAND gguf-checkpoint-tests)
  endif()
  add_executable(inference-owner-tests tests/inference_owner.cpp)
  target_link_libraries(inference-owner-tests PRIVATE kadan_resources)
  add_test(NAME inference-owner COMMAND inference-owner-tests)
  add_executable(websocket-tests tests/websocket.cpp)
  target_link_libraries(websocket-tests PRIVATE kadan_transport)
  add_test(NAME websocket COMMAND websocket-tests)
  if(KADAN_ENABLE_CUDA)
    add_executable(cuda-telemetry-tests tests/cuda_telemetry.cpp)
    target_link_libraries(cuda-telemetry-tests PRIVATE kadan_resources)
    target_include_directories(cuda-telemetry-tests PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    add_test(NAME cuda-telemetry COMMAND cuda-telemetry-tests)
  endif()
  add_executable(inference-trace-tests tests/inference_trace.cpp)
  target_link_libraries(inference-trace-tests PRIVATE kadan_resources)
  add_test(NAME inference-trace COMMAND inference-trace-tests)
  add_executable(worker-host-tests tests/worker_host.cpp)
  target_link_libraries(worker-host-tests PRIVATE kadan_worker_host kadan_preparation)
  add_test(NAME worker-host COMMAND worker-host-tests)
endif()

# One program per inference type. Each links only its own engine and installs
# as its own component, so each container image carries one worker.
if(MSVC)
  set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
  include(InstallRequiredSystemLibraries)
endif()
function(kadan_install_worker target)
  if(WIN32)
    install(TARGETS ${target}
      RUNTIME_DEPENDENCIES
        DIRECTORIES "${CUDAToolkit_BIN_DIR}" "${CUDAToolkit_BIN_DIR}/x64"
                    "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/bin"
        PRE_EXCLUDE_REGEXES "api-ms-.*" "ext-ms-.*" "[Nn][Vv][Cc][Uu][Dd][Aa][.]dll"
                            "[Vv][Cc][Rr][Uu][Nn][Tt][Ii][Mm][Ee].*[.]dll" "[Mm][Ss][Vv][Cc][Pp].*[.]dll"
                            "[Cc][Oo][Nn][Cc][Rr][Tt].*[.]dll" "[Vv][Cc][Cc][Oo][Rr][Ll][Ii][Bb].*[.]dll"
        POST_EXCLUDE_REGEXES ".*[Ww][Ii][Nn][Dd][Oo][Ww][Ss].*[Ss][Yy][Ss][Tt][Ee][Mm]32.*"
      RUNTIME DESTINATION bin COMPONENT ${target}
      LIBRARY DESTINATION bin COMPONENT ${target})
    install(FILES ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} DESTINATION bin COMPONENT ${target})
  elseif(APPLE)
    install(TARGETS ${target}
      RUNTIME_DEPENDENCIES
        PRE_EXCLUDE_REGEXES "^/System/Library/.*" "^/usr/lib/.*" "^@executable_path/.*"
        POST_EXCLUDE_REGEXES "^/System/Library/.*" "^/usr/lib/.*"
      RUNTIME DESTINATION libexec COMPONENT ${target}
      LIBRARY DESTINATION lib COMPONENT ${target}
      FRAMEWORK DESTINATION lib COMPONENT ${target})
    install(PROGRAMS packaging/run_worker.sh DESTINATION bin RENAME ${target} COMPONENT ${target})
  else()
    install(TARGETS ${target}
      RUNTIME_DEPENDENCIES
        # The NVIDIA runtime supplies the host driver; never bundle its link stub or glibc core libs.
        PRE_EXCLUDE_REGEXES "^linux-vdso" "^ld-linux" "^libcuda[.]so[.]1$"
        POST_EXCLUDE_REGEXES ".*/libc[.]so[.].*" ".*/libm[.]so[.].*" ".*/ld-linux.*" ".*/libdl[.]so[.].*" ".*/libpthread[.]so[.].*" ".*/libresolv[.]so[.].*" ".*/librt[.]so[.].*" ".*/libutil[.]so[.].*"
      RUNTIME DESTINATION libexec COMPONENT ${target}
      LIBRARY DESTINATION lib COMPONENT ${target})
    install(PROGRAMS packaging/run_worker.sh DESTINATION bin RENAME ${target} COMPONENT ${target})
  endif()
  install(FILES catalog.json DESTINATION share/kadan COMPONENT ${target})
  install(FILES third_party/ggml/LICENSE
    DESTINATION share/kadan/licenses RENAME ggml-LICENSE.txt COMPONENT ${target})
endfunction()

if(KADAN_ENABLE_CUDA OR KADAN_ENABLE_METAL)
  if(KADAN_ENABLE_CUDA)
    set(_KADAN_GPU_DEF KADAN_WORKER_CUDA=1)
    set(_KADAN_GPU_LIB kadan_h3_cuda)
  else()
    set(_KADAN_GPU_DEF KADAN_WORKER_METAL=1)
    set(_KADAN_GPU_LIB kadan_metal_compute)
  endif()

  add_executable(kadan-worker-llm workers/llm/main.cpp src/inference/inference_chat.cpp)
  target_compile_definitions(kadan-worker-llm PRIVATE ${_KADAN_GPU_DEF})
  target_link_libraries(kadan-worker-llm PRIVATE kadan_worker_runtime kadan_gguf_text
    kadan_text_tokenizer ${_KADAN_GPU_LIB})
  kadan_install_worker(kadan-worker-llm)

  if(KADAN_ENABLE_TTS_WORKER)
    add_executable(kadan-worker-tts workers/tts/main.cpp src/inference/inference_speech.cpp)
    target_compile_definitions(kadan-worker-tts PRIVATE ${_KADAN_GPU_DEF})
    target_link_libraries(kadan-worker-tts PRIVATE kadan_worker_runtime kadan_tts_generator
      kadan_tts_audio kadan_text_tokenizer ${_KADAN_GPU_LIB})
    kadan_install_worker(kadan-worker-tts)
  endif()

  add_executable(kadan-worker-speech workers/speech/main.cpp
    src/inference/inference_qwen3_asr.cpp)
  target_compile_definitions(kadan-worker-speech PRIVATE ${_KADAN_GPU_DEF})
  target_link_libraries(kadan-worker-speech PRIVATE kadan_worker_runtime kadan_qwen3_asr
    kadan_stt kadan_text_tokenizer ${_KADAN_GPU_LIB})
  kadan_install_worker(kadan-worker-speech)
endif()

# Unified multi-workload worker binary: runs any compiled workload via
# `--workload=<kind>` for desktop tray supervision and single-binary releases.
add_executable(kadan-worker workers/unified/main.cpp)
target_link_libraries(kadan-worker PRIVATE kadan_worker_runtime)
target_compile_options(kadan-worker PRIVATE ${KADAN_STRICT_CXX_FLAGS})
if(KADAN_ENABLE_CUDA OR KADAN_ENABLE_METAL)
  target_sources(kadan-worker PRIVATE
    src/inference/inference_chat.cpp
    src/inference/inference_qwen3_asr.cpp)
  target_compile_definitions(kadan-worker PRIVATE ${_KADAN_GPU_DEF})
  target_link_libraries(kadan-worker PRIVATE kadan_gguf_text kadan_qwen3_asr
    kadan_stt kadan_text_tokenizer ${_KADAN_GPU_LIB})
  if(KADAN_ENABLE_TTS_WORKER)
    target_sources(kadan-worker PRIVATE src/inference/inference_speech.cpp)
    target_compile_definitions(kadan-worker PRIVATE KADAN_HAS_TTS_ENGINE=1)
    target_link_libraries(kadan-worker PRIVATE kadan_tts_generator kadan_tts_audio)
  endif()
  if(KADAN_ENABLE_IMAGE_GENERATION)
    target_sources(kadan-worker PRIVATE src/inference/inference_image.cpp)
    target_compile_definitions(kadan-worker PRIVATE KADAN_HAS_IMAGE_ENGINE=1)
    target_link_libraries(kadan-worker PRIVATE kadan_image_generation)
  endif()
endif()
kadan_install_worker(kadan-worker)

if((KADAN_ENABLE_CUDA OR KADAN_ENABLE_METAL) AND KADAN_ENABLE_IMAGE_GENERATION)
  add_executable(kadan-worker-image workers/image/main.cpp src/inference/inference_image.cpp)
  target_compile_definitions(kadan-worker-image PRIVATE ${_KADAN_GPU_DEF})
  target_link_libraries(kadan-worker-image PRIVATE kadan_worker_runtime
    kadan_image_generation ${_KADAN_GPU_LIB})
  kadan_install_worker(kadan-worker-image)
endif()

if(BUILD_TESTING AND KADAN_ENABLE_METAL)
  add_executable(metal-compute-tests tests/metal_compute.cpp)
  target_compile_definitions(metal-compute-tests PRIVATE KADAN_WORKER_METAL=1)
  target_link_libraries(metal-compute-tests PRIVATE kadan_metal_compute kadan_metal_device
    $<$<BOOL:${KADAN_ENABLE_IMAGE_GENERATION}>:kadan_flux2_metal>)
  target_include_directories(metal-compute-tests PRIVATE src/metal src/cuda)
  target_compile_options(metal-compute-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME metal-compute COMMAND metal-compute-tests)
endif()

if(BUILD_TESTING)
  add_executable(image-upload-tests tests/image_upload.cpp)
  target_link_libraries(image-upload-tests PRIVATE kadan_preparation PNG::PNG)
  add_test(NAME image-upload COMMAND image-upload-tests)
  add_executable(image-edit-tests tests/image_edit.cpp)
  target_link_libraries(image-edit-tests PRIVATE kadan_resources)
  add_test(NAME image-edit COMMAND image-edit-tests)
  add_executable(inference-worker-text-tests tests/inference_worker_text.cpp)
  target_link_libraries(inference-worker-text-tests PRIVATE kadan_resources)
  add_test(NAME inference-worker-text COMMAND inference-worker-text-tests)
endif()

if(BUILD_TESTING AND TARGET kadan_text_tokenizer)
  if(NOT WIN32)
    add_executable(text-tokenizer-tests tests/text_tokenizer.cpp)
    target_link_libraries(text-tokenizer-tests PRIVATE kadan_text_tokenizer nlohmann_json::nlohmann_json ICU::uc)
    add_test(NAME text-tokenizer COMMAND text-tokenizer-tests)
  endif()
  add_executable(text-decision-tests tests/text_decision.cpp)
  target_link_libraries(text-decision-tests PRIVATE kadan_gguf_text kadan_text_tokenizer)
  target_compile_options(text-decision-tests PRIVATE ${KADAN_STRICT_CXX_FLAGS})
  add_test(NAME text-decision COMMAND text-decision-tests)
endif()

option(KADAN_BUILD_TOOLS "Build developer tools exposed by bin/kadan.py" OFF)
if(KADAN_BUILD_TOOLS)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../bin" "${CMAKE_CURRENT_BINARY_DIR}/tools")
endif()

# Unit tests rely on assert(); keep assertions active even in Release builds
# (including scripts/build-kadan-worker.ps1 and Windows CI).
if(BUILD_TESTING)
  get_directory_property(kadan_build_targets BUILDSYSTEM_TARGETS)
  foreach(kadan_target IN LISTS kadan_build_targets)
    if(kadan_target MATCHES "-tests$")
      target_compile_options(${kadan_target} PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG>
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-UNDEBUG>)
    endif()
  endforeach()
endif()
