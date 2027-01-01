cmake_minimum_required(VERSION 3.20)
# macOS 11 is the first release for Apple Silicon; nothing here needs a newer one.
set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS version")
# Windows: the C runtime linked in statically, so kite-prst needs no Visual C++ runtime installed
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
project(kite C)

set(CMAKE_C_STANDARD 11)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# NEON/SME kernels on Apple Silicon; elsewhere the portable C backends, plus CUDA when a CUDA
# compiler is found (KITE_CUDA=OFF to skip it).
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  if(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
    set(KITE_INTEL_ON_ARM ON)  # an Intel Mac build made on Apple Silicon, to run under Rosetta
  else()
    set(KITE_NEON ON)
  endif()
endif()
option(KITE_CUDA "Build the CUDA backend if a CUDA compiler is available" ON)
# x86-64: a folder with gwnum.h and the prebuilt libraries under linux64, mac64 or win64, as in PRST's
# framework/gwnum. gwnum has its own licence: see THIRD-PARTY-NOTICES.md.
set(KITE_GWNUM_DIR "" CACHE PATH "gwnum headers and libraries, for the gwnum backend (x86-64)")

if(KITE_NEON)
  enable_language(ASM)
  set(CMAKE_C_FLAGS_RELEASE "-O3 -mcpu=apple-m1")
elseif(MSVC)
  # Windows: clang-cl (the C sources use __int128, which MSVC lacks); cuda.cu still goes through
  # nvcc with MSVC as its host compiler, the only one nvcc takes there
  set(CMAKE_C_FLAGS_RELEASE "/O2")  # no NDEBUG, as elsewhere: asserts stay on
else()
  set(CMAKE_C_FLAGS_RELEASE "-O3")
endif()

if(NOT KITE_INTEL_ON_ARM)  # Homebrew's GMP there is the arm64 one
  find_path(GMP_INCLUDE gmp.h HINTS /opt/homebrew/opt/gmp/include)
  find_library(GMP_LIB gmp HINTS /opt/homebrew/opt/gmp/lib)
endif()

set(KITE_SOURCES
  src/ctx.c
  src/ref_fft.c
  src/fast2p.c
  src/prp.c
  src/threads.c
  src/md5.c
  src/prstproof.c
  src/llr.c
)

if(KITE_NEON)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(ASM_DIR ${CMAKE_BINARY_DIR}/asm)
  set(GEN_ASM ${ASM_DIR}/fft_stages.S ${ASM_DIR}/norm.S ${ASM_DIR}/pass2.S ${ASM_DIR}/sme.S)
  add_custom_command(
    OUTPUT ${GEN_ASM}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/gen/gen_kernels.py ${ASM_DIR}
    DEPENDS ${CMAKE_SOURCE_DIR}/gen/gen_kernels.py
    COMMENT "Generating NEON kernels")
  list(APPEND KITE_SOURCES ${GEN_ASM} src/neon.c)
else()
  find_package(Python3 COMPONENTS Interpreter)
endif()

if(KITE_CUDA AND NOT KITE_NEON)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND KITE_SOURCES src/cuda.cu)
    set(KITE_HAVE_CUDA ON)
  endif()
endif()

if(KITE_GWNUM_DIR)
  if(KITE_NEON)
    message(FATAL_ERROR "The gwnum backend is for x86-64 (on Apple Silicon: -DCMAKE_OSX_ARCHITECTURES=x86_64)")
  endif()
  list(APPEND KITE_SOURCES src/gwnum.c)
  set(KITE_HAVE_GWNUM ON)
endif()

add_library(kitelib STATIC ${KITE_SOURCES})
target_include_directories(kitelib PUBLIC include PRIVATE src)
set_target_properties(kitelib PROPERTIES OUTPUT_NAME kite)
if(WIN32)
  # _USE_MATH_DEFINES: M_PI and friends, which the Windows <math.h> only gives on request
  target_compile_definitions(kitelib PUBLIC _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS
                                            _USE_MATH_DEFINES)
  # complex products inline, not through compiler-rt's __muldc3, which clang-cl doesn't link
  set_source_files_properties(src/ref_fft.c PROPERTIES COMPILE_OPTIONS "/clang:-fcx-limited-range")
  # 128-bit division and conversion (__udivti3 and co.) live in clang's compiler-rt builtins,
  # which clang-cl does not link by itself
  execute_process(COMMAND ${CMAKE_C_COMPILER} /clang:-print-resource-dir
                  OUTPUT_VARIABLE KITE_CLANG_RES OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_library(KITE_CLANG_BUILTINS clang_rt.builtins-x86_64 PATHS "${KITE_CLANG_RES}/lib/windows"
               NO_DEFAULT_PATH REQUIRED)
  target_link_libraries(kitelib PUBLIC ${KITE_CLANG_BUILTINS})
else()
  find_package(Threads REQUIRED)
  target_link_libraries(kitelib PUBLIC Threads::Threads m)
endif()
if(KITE_NEON)
  target_compile_definitions(kitelib PUBLIC KITE_HAVE_NEON)
endif()
if(KITE_HAVE_CUDA)
  target_compile_definitions(kitelib PUBLIC KITE_HAVE_CUDA)
  target_link_libraries(kitelib PUBLIC CUDA::cudart_static)
  message(STATUS "kite: CUDA backend enabled (architectures ${CMAKE_CUDA_ARCHITECTURES})")
endif()
if(KITE_HAVE_GWNUM)
  target_compile_definitions(kitelib PUBLIC KITE_HAVE_GWNUM)
  set_source_files_properties(src/gwnum.c PROPERTIES COMPILE_DEFINITIONS X86_64
                              INCLUDE_DIRECTORIES ${KITE_GWNUM_DIR})
  if(WIN32)
    target_link_libraries(kitelib PUBLIC ${KITE_GWNUM_DIR}/win64/gwnum64.lib)
  elseif(APPLE)
    target_link_libraries(kitelib PUBLIC ${KITE_GWNUM_DIR}/mac64/gwnum.a c++)
    target_link_options(kitelib PUBLIC -Wl,-no_pie)  # its assembly is not position independent
  else()
    # not position independent here either, and gwnum.ld aligns the assembly's data segment
    target_link_libraries(kitelib PUBLIC ${KITE_GWNUM_DIR}/linux64/gwnum.a
                                         ${KITE_GWNUM_DIR}/linux64/gwnum.ld stdc++)
    target_link_options(kitelib PUBLIC -no-pie)
  endif()
  message(STATUS "kite: gwnum backend enabled (${KITE_GWNUM_DIR})")
endif()

enable_testing()
# the GMP comparisons, where GMP is installed (the Windows build has none)
if(GMP_INCLUDE AND GMP_LIB)
  add_executable(gmp_ref tools/gmp_ref.c)
  target_include_directories(gmp_ref PRIVATE ${GMP_INCLUDE})
  target_link_libraries(gmp_ref ${GMP_LIB})

  add_executable(test_gmp tests/test_gmp.c)
  target_include_directories(test_gmp PRIVATE ${GMP_INCLUDE} src)
  target_link_libraries(test_gmp kitelib ${GMP_LIB})

  add_test(NAME gmp_ref_backend COMMAND test_gmp ref)
  add_test(NAME gmp_c2p_backend COMMAND test_gmp c2p)
  if(KITE_HAVE_GWNUM)
    add_test(NAME gmp_gwnum_backend COMMAND test_gmp gwnum)
    add_test(NAME gmp_gwnum_threads COMMAND test_gmp gwnum 40 4)
  endif()
endif()
if(KITE_NEON)
  add_test(NAME gmp_neon_backend COMMAND test_gmp neon)
  add_test(NAME gmp_neon_threads COMMAND test_gmp neon 40 4)
  add_test(NAME gmp_sme_backend COMMAND test_gmp sme 40)
  add_test(NAME gmp_sme_threads COMMAND test_gmp sme 30 3)
endif()

add_executable(sweep_err tools/sweep_err.c)
target_link_libraries(sweep_err kitelib)

add_executable(kite tools/kite.c)
target_link_libraries(kite kitelib)

add_executable(kite-prst tools/kite_prst.c)
target_include_directories(kite-prst PRIVATE src)
target_link_libraries(kite-prst kitelib)
if(WIN32)
  target_link_libraries(kite-prst ws2_32)
endif()

if(KITE_NEON)
  add_executable(test_stages tests/test_stages.c)
  target_include_directories(test_stages PRIVATE src)
  target_link_libraries(test_stages kitelib)
  add_test(NAME asm_stages COMMAND test_stages)
endif()
# only k*2^n-1: another form must be refused, not tested as if it ended in -1
if(KITE_HAVE_GWNUM)  # Mersenne numbers are refused (gwnum's licence)
  add_test(NAME gwnum_rejects_mersenne COMMAND $<TARGET_FILE:kite> prp 1 1279 --backend gwnum)
  set_tests_properties(gwnum_rejects_mersenne PROPERTIES PASS_REGULAR_EXPRESSION "ERROR -1")
endif()
add_test(NAME kite_rejects_plus_one COMMAND $<TARGET_FILE:kite> prp "5*2^5000+1")
set_tests_properties(kite_rejects_plus_one PROPERTIES PASS_REGULAR_EXPRESSION "is not of the form")
add_test(NAME known_residues COMMAND ${CMAKE_SOURCE_DIR}/tests/run_known.sh $<TARGET_FILE:kite> ${CMAKE_SOURCE_DIR}/tests/known_residues.csv 100000)
add_test(NAME known_residues_threads COMMAND ${CMAKE_SOURCE_DIR}/tests/run_known.sh $<TARGET_FILE:kite> ${CMAKE_SOURCE_DIR}/tests/known_residues.csv 100000 --threads 2)
add_test(NAME known_residues_long COMMAND ${CMAKE_SOURCE_DIR}/tests/run_known.sh $<TARGET_FILE:kite> ${CMAKE_SOURCE_DIR}/tests/known_residues.csv 1000000)
set_tests_properties(known_residues_long PROPERTIES LABELS long)
add_test(NAME prst_compat COMMAND ${CMAKE_SOURCE_DIR}/tests/prst_compat.sh $<TARGET_FILE:kite-prst>)
# damaged proof files rejected or mis-verified as PRST 14.0.1888 does
add_test(NAME prst_faults COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/prst_faults.py $<TARGET_FILE:kite-prst>)
# SIGTERM mid-test: stops within a second, resumes from the checkpoint, same residue
add_test(NAME prst_resume COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/prst_resume.py $<TARGET_FILE:kite-prst>)
# SIGKILL inside the first Gerbicz round: resumes from the unverified checkpoint, same residue
# and proof; a fault before the save is caught on resume
add_test(NAME prst_kill COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/prst_kill.py $<TARGET_FILE:kite-prst> $<TARGET_FILE:kite>)
# SIGTERM while compressing the proof: stops within a second, the rerun skips the test and
# finishes the proof from the products written
add_test(NAME prst_proof_stop COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/prst_proof_stop.py $<TARGET_FILE:kite-prst>)
if(NOT KITE_HAVE_GWNUM)  # they test kite's own FFT lengths and the NEON sum check
  add_test(NAME edge_careful COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/edge_careful.py $<TARGET_FILE:kite>)
  add_test(NAME sum_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/sum_check.py $<TARGET_FILE:kite>)
endif()
# LLR (Morrison) results checked against PRST 14.0.1888: two primes, composites by RES64
add_test(NAME llr_prime_3_26459 COMMAND $<TARGET_FILE:kite> llr 3 26459 --expect prime)
add_test(NAME llr_prime_3_41628 COMMAND $<TARGET_FILE:kite> llr 3 41628 --expect prime)
add_test(NAME llr_composite_9357_20000 COMMAND $<TARGET_FILE:kite> llr 9357 20000 --expect DC52061161A0DE1C)
add_test(NAME llr_composite_9357_25000 COMMAND $<TARGET_FILE:kite> llr 9357 25000 --expect 54A27E03D75F2447)
add_test(NAME llr_composite_33_99999 COMMAND $<TARGET_FILE:kite> llr 33 99999 --expect 3FAF838186E8A836)
add_executable(test_llr tests/test_llr.c)
target_include_directories(test_llr PRIVATE src)
target_link_libraries(test_llr kitelib)
add_test(NAME llr_faults COMMAND test_llr)
# answers computed with GMP alone (tools/make_reference.sh): Fermat and LLR residues, proofs and
# their certificates at two FFT lengths, injected errors, and stopping and resuming
add_executable(test_reference tests/test_reference.c)
target_include_directories(test_reference PRIVATE src)
target_link_libraries(test_reference kitelib)
set(REFERENCE_BACKEND auto)
if(KITE_HAVE_GWNUM)
  set(REFERENCE_BACKEND gwnum)  # by name, as it refuses a few of the smallest
endif()
# every tenth number, and all of them (about 50 CPU minutes)
add_test(NAME reference COMMAND test_reference ${CMAKE_SOURCE_DIR}/tests/reference.csv
         ${REFERENCE_BACKEND} 4 200000 1/10)
add_test(NAME reference_all COMMAND test_reference ${CMAKE_SOURCE_DIR}/tests/reference.csv
         ${REFERENCE_BACKEND})
set_tests_properties(reference_all PROPERTIES LABELS long)
add_test(NAME gerbicz_fault COMMAND $<TARGET_FILE:kite> prp 1203 90001 --fault 50000 --expect 4BE9F1953E350085)
# a fault in the tail, after the last Gerbicz block: the run at the second FFT length disagrees
add_test(NAME tail_fault COMMAND $<TARGET_FILE:kite> prp 1203 90001 --fault 90001 --expect 4BE9F1953E350085)
# one squaring at 67.9% is wrong at 40960 with a reported round-off of 0.375: the Gerbicz check
# fails twice and the round is redone at a longer FFT (was error -3 in 0.1.16)
add_test(NAME gerbicz_repeat_longer_fft COMMAND $<TARGET_FILE:kite> prp 5551 582247 --fft 40960 --expect 4C530CA729B28C65)
set_tests_properties(gerbicz_repeat_longer_fft PROPERTIES LABELS long)

if(KITE_NEON)
  add_executable(kbench tools/kbench.c)
  target_include_directories(kbench PRIVATE src)
  target_link_libraries(kbench kitelib)
endif()

add_executable(xcheck tools/xcheck.c)
target_link_libraries(xcheck kitelib)

if(KITE_NEON)
  add_executable(kloop tools/kloop.c)
  target_include_directories(kloop PRIVATE src)
  target_link_libraries(kloop kitelib)
endif()

# CUDA backend: GMP comparison, known residues, and the Gerbicz recovery path
if(KITE_HAVE_CUDA)
  if(TARGET test_gmp)
    add_test(NAME gmp_cuda_backend COMMAND test_gmp cuda)
    add_test(NAME gmp_cuda_graphs COMMAND test_gmp cuda)
    set_tests_properties(gmp_cuda_graphs PROPERTIES ENVIRONMENT "KITE_CUDA_GRAPH=1")
  endif()
  add_test(NAME known_residues_cuda COMMAND ${CMAKE_SOURCE_DIR}/tests/run_known.sh $<TARGET_FILE:kite> ${CMAKE_SOURCE_DIR}/tests/known_residues.csv 1000000 --backend cuda)
  add_test(NAME gerbicz_fault_cuda COMMAND $<TARGET_FILE:kite> prp 1203 90001 --backend cuda --fault 50000 --expect 4BE9F1953E350085)
  add_test(NAME tail_fault_cuda COMMAND $<TARGET_FILE:kite> prp 1203 90001 --backend cuda --fault 90001 --expect 4BE9F1953E350085)
  add_test(NAME llr_prime_3_26459_cuda COMMAND $<TARGET_FILE:kite> llr 3 26459 --backend cuda --expect prime)
  # A value loaded from the host (kite_set_limbs) squared at the coefficient bound: with unsigned
  # digits (0.1.31 to 0.1.35) this n failed its Gerbicz checks at 100% headroom
  add_test(NAME headroom_cuda COMMAND $<TARGET_FILE:kite> prp 7777 2281113 --backend cuda --expect 407C90E1175F8AF7)
  set_tests_properties(headroom_cuda PROPERTIES ENVIRONMENT "KITE_CUDA_FIELD=tp;KITE_CUDA_HEADROOM=100"
                       FAIL_REGULAR_EXPRESSION "gerbicz_errors [1-9]|fft_retries [1-9]")
  add_test(NAME llr_composite_9357_20000_cuda COMMAND $<TARGET_FILE:kite> llr 9357 20000 --backend cuda --expect DC52061161A0DE1C)
endif()
