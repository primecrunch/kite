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
    # part of it is C++, whose library the CUDA link adds by itself, statically in a release
    target_link_libraries(kitelib PUBLIC ${KITE_GWNUM_DIR}/linux64/gwnum.a ${KITE_GWNUM_DIR}/linux64/gwnum.ld
                                         $<$<LINK_LANGUAGE:C>:stdc++>)
    target_link_options(kitelib PUBLIC -no-pie)
  endif()
  message(STATUS "kite: gwnum backend enabled (${KITE_GWNUM_DIR})")
endif()

enable_testing()
# The programs that work out the tests' answers, where GMP is installed. The tests do not need it.
if(GMP_INCLUDE AND GMP_LIB)
  foreach(tool gmp_ref make_reference make_arithmetic)
    add_executable(${tool} tools/${tool}.c src/md5.c)
    target_include_directories(${tool} PRIVATE ${GMP_INCLUDE} src)
    target_link_libraries(${tool} ${GMP_LIB})
  endforeach()
endif()

add_executable(sweep_err tools/sweep_err.c)
target_link_libraries(sweep_err kitelib)

add_executable(kite tools/kite.c)
target_include_directories(kite PRIVATE src)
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
if(WIN32)  # the shell scripts run in Git's bash: the one in System32 is WSL's
  find_program(KITE_BASH bash PATHS "$ENV{ProgramFiles}/Git/bin" NO_DEFAULT_PATH REQUIRED)
endif()
add_test(NAME known_residues COMMAND ${KITE_BASH} ${CMAKE_SOURCE_DIR}/tests/run_known.sh $<TARGET_FILE:kite> ${CMAKE_SOURCE_DIR}/tests/known_residues.csv 100000)
add_test(NAME known_residues_threads COMMAND ${KITE_BASH} ${CMAKE_SOURCE_DIR}/tests/run_known.sh $<TARGET_FILE:kite> ${CMAKE_SOURCE_DIR}/tests/known_residues.csv 100000 --threads 2)
add_test(NAME known_residues_long COMMAND ${KITE_BASH} ${CMAKE_SOURCE_DIR}/tests/run_known.sh $<TARGET_FILE:kite> ${CMAKE_SOURCE_DIR}/tests/known_residues.csv 1000000)
set_tests_properties(known_residues_long PROPERTIES LABELS long)
add_test(NAME prst_compat COMMAND ${KITE_BASH} ${CMAKE_SOURCE_DIR}/tests/prst_compat.sh $<TARGET_FILE:kite-prst>)
# damaged proof files rejected or mis-verified as PRST 14.0.1888 does
add_test(NAME prst_faults COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/prst_faults.py $<TARGET_FILE:kite-prst>)
if(NOT WIN32)  # which has no such signals. test_stop.c covers the same restarts
# SIGTERM mid-test: stops within a second, resumes from the checkpoint, same residue
add_test(NAME prst_resume COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/prst_resume.py $<TARGET_FILE:kite-prst>)
# SIGKILL inside the first Gerbicz round: resumes from the unverified checkpoint, same residue
# and proof; a fault before the save is caught on resume
add_test(NAME prst_kill COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/prst_kill.py $<TARGET_FILE:kite-prst> $<TARGET_FILE:kite>)
# SIGTERM while compressing the proof: stops within a second, the rerun skips the test and
# finishes the proof from the products written
add_test(NAME prst_proof_stop COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/prst_proof_stop.py $<TARGET_FILE:kite-prst>)
# these three go by the clock, so each run stops somewhere else. test_stop.c stops at set iterations
set_tests_properties(prst_resume prst_kill prst_proof_stop PROPERTIES LABELS timed RUN_SERIAL ON)
endif()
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
# ---- each engine against answers GMP gave ----
set(TEST_DATA ${CMAKE_SOURCE_DIR}/tests)
foreach(test arithmetic fft_lengths reference stop repeat)
  add_executable(test_${test} tests/test_${test}.c)
  target_include_directories(test_${test} PRIVATE src)
  target_link_libraries(test_${test} kitelib)
endforeach()

# add_test in a folder of its own, as the tests write files, with the engine as a label. Exit status 77 is
# a machine without the engine: an M1 has no SME, and a CUDA build can be on a machine with no GPU.
function(engine_test engine name)
  set(dir ${CMAKE_BINARY_DIR}/tests/${name}_${engine})
  file(MAKE_DIRECTORY ${dir})
  add_test(NAME ${name}_${engine} COMMAND ${ARGN} WORKING_DIRECTORY ${dir})
  set_tests_properties(${name}_${engine} PROPERTIES LABELS ${engine} SKIP_RETURN_CODE 77)
  if(name MATCHES "fft_lengths|reference|repeat|threads|full_size")
    set_tests_properties(${name}_${engine} PROPERTIES PROCESSORS 4)  # the threads it runs
  endif()
  if(name MATCHES "_all$|^full_size")
    set_tests_properties(${name}_${engine} PROPERTIES LABELS "${engine};long")
  endif()
endfunction()

# The tests of one engine: every operation, every FFT length up to LMAX, every tenth number of
# reference.csv with n up to NMAX, tests stopped and killed, and tests run twice. With the label "long",
# all of reference.csv and, with FULL_THREADS, the numbers of the size primecrunch tests.
function(engine_tests engine backend nmax lmax full_threads)
  engine_test(${engine} arithmetic test_arithmetic ${TEST_DATA}/arithmetic.csv ${backend})
  engine_test(${engine} fft_lengths test_fft_lengths ${TEST_DATA}/fft_lengths.csv ${backend} 4 ${lmax})
  engine_test(${engine} reference test_reference ${TEST_DATA}/reference.csv ${backend} 4 ${nmax} 1/10)
  engine_test(${engine} stop test_stop ${TEST_DATA}/reference.csv ${backend} 1 ${nmax})
  engine_test(${engine} repeat test_repeat ${TEST_DATA}/reference.csv ${backend} ${nmax})
  if(full_threads)
    engine_test(${engine} reference_all test_reference ${TEST_DATA}/reference.csv ${backend})
    engine_test(${engine} full_size test_reference ${TEST_DATA}/full_size.csv ${backend} 1 100000000 1/1 ${full_threads})
  endif()
endfunction()

if(KITE_NEON)
  engine_tests(neon neon 200000 2000000 4)
  engine_tests(sme sme 200000 2000000 4)
  engine_test(neon arithmetic_threads test_arithmetic ${TEST_DATA}/arithmetic.csv neon 4)
  engine_test(sme arithmetic_threads test_arithmetic ${TEST_DATA}/arithmetic.csv sme 3)
endif()
if(KITE_HAVE_GWNUM)
  engine_tests(gwnum gwnum 200000 2000000 4)
  engine_test(gwnum arithmetic_threads test_arithmetic ${TEST_DATA}/arithmetic.csv gwnum 4)
endif()
if(KITE_HAVE_CUDA)
  foreach(field tp tp3 gold)  # kite times them to choose one: here each has its turn
    engine_tests(cuda_${field} cuda 200000 2000000 1)
    # the arithmetic a run checking another uses (kite_opts.variant)
    engine_test(cuda_${field} fft_lengths_variant test_fft_lengths ${TEST_DATA}/fft_lengths.csv cuda 4 2000000 1 1)
  endforeach()
  engine_test(cuda_tp arithmetic_graphs test_arithmetic ${TEST_DATA}/arithmetic.csv cuda)
endif()
# Portable C, which is 20 to 50 times slower, so smaller numbers. "auto" is kite's own choice, which is
# ref where the machine's engine has no FFT short enough.
engine_tests(c2p c2p 10000 20000 0)
engine_test(ref arithmetic test_arithmetic ${TEST_DATA}/arithmetic.csv ref)
engine_test(auto reference test_reference ${TEST_DATA}/reference.csv auto 4 5000 1/10)
add_test(NAME fft_choices COMMAND test_fft_lengths choices ${TEST_DATA}/fft_lengths.csv)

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

# CUDA backend: known residues, and the Gerbicz recovery path
if(KITE_HAVE_CUDA)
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

# ---- the same settings for every test ----
# kite's built-in FFT times, not this machine's tuning file: there is no file of the name given here.
# No GPU arithmetic chosen by timing. Any other KITE_ variable someone has set is taken out.
file(GLOB sources src/*.c src/*.h src/*.cu src/*.cuh tools/kite_prst.c)
foreach(source ${sources})
  file(STRINGS ${source} lines REGEX "(getenv|env_u32)\\(\"KITE_")
  string(REGEX MATCHALL "\"KITE_[A-Z0-9_]+" names "${lines}")
  list(APPEND KITE_VARIABLES ${names})
endforeach()
string(REPLACE "\"" "" KITE_VARIABLES "${KITE_VARIABLES}")
list(REMOVE_DUPLICATES KITE_VARIABLES)
get_property(tests DIRECTORY PROPERTY TESTS)
foreach(test ${tests})
  if(test MATCHES "cuda")
    set_tests_properties(${test} PROPERTIES RESOURCE_LOCK gpu)  # one at a time
  endif()
  get_test_property(${test} ENVIRONMENT env)
  if(NOT env)
    set(env "")
  endif()
  list(APPEND env KITE_FFT_TIMES=built-in)
  if(NOT env MATCHES "KITE_CUDA_FIELD=")
    string(REGEX MATCH "cuda_(tp3|tp|gold)$" field ${test})
    string(REPLACE "cuda_" "" field "${field}")
    if(NOT field)
      set(field tp)
    endif()
    list(APPEND env KITE_CUDA_FIELD=${field})
  endif()
  if(test STREQUAL "arithmetic_graphs_cuda_tp")
    list(APPEND env KITE_CUDA_GRAPH=1)
  endif()
  set(unset "")
  foreach(name ${KITE_VARIABLES})
    if(NOT env MATCHES "${name}=")
      list(APPEND unset ${name}=unset:)
    endif()
  endforeach()
  set_tests_properties(${test} PROPERTIES ENVIRONMENT "${env}" ENVIRONMENT_MODIFICATION "${unset}")
endforeach()
