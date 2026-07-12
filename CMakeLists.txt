cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89) # RTX 4080 Laptop (Ada) — override for your card
endif()
project(gpu-mc-pricer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)

add_executable(pricer src/pricer.cu)
if(MSVC)
  set(HOST_WARN -Xcompiler=/W4 -Xcompiler=/WX)
else()
  set(HOST_WARN -Xcompiler=-Wall,-Wextra,-Werror)
endif()
target_compile_options(pricer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --expt-relaxed-constexpr ${HOST_WARN}>)

# statistical self-test: every engine within 4σ of Black–Scholes
enable_testing()
add_test(NAME pricer_correct COMMAND pricer --check)
