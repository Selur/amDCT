project('amDCT', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++17'],
  meson_version : '>=0.64.0',
  version : '2.0.0'
)

core_sources = files(
  'src/core/Adapt.cpp',
  'src/core/BuildPreCompVals.cpp',
  'src/core/DctLoop.cpp',
  'src/core/DispatchLoop.cpp',
  'src/core/FitRange.cpp',
  'src/core/FrameInfo.cpp',
  'src/core/LumaBlockInfo.cpp',
  'src/core/LumaFrameInfo.cpp',
  'src/core/Matrix.cpp',
  'src/core/MaxMinFilter.cpp',
  'src/core/Memory.cpp',
  'src/core/Sharp.cpp',
  'src/core/Threading.cpp',
  'src/core/Utilities.cpp',
  'src/core/amDCTmain.cpp',
  'src/core/amFilters.cpp',
  'src/core/avgDctLoop.cpp',
  'src/core/blindPPcode.cpp',
  'src/core/smoothFilters.cpp',
  'src/core/transfer_add.cpp',
  'src/core/engine.cpp',
  'src/core/cpu.cpp',
  'src/core/pool.cpp',
  'src/core/kernels_c.cpp',
  'src/core/quant/quant_h263.cpp',
  'src/core/quant/quant_matrix.cpp',
  'src/core/quant/quant_mpeg.cpp',
)

# Vendored AviSynth+ (3.7.5) and VapourSynth (API 4) headers.
incs = include_directories('include/avisynth', 'include/vapoursynth', 'src', 'src/core')

cxx = meson.get_compiler('cpp')
msvc = cxx.get_argument_syntax() == 'msvc'
clang_cl = cxx.get_id() == 'clang-cl'
cpu = host_machine.cpu_family()

# The tables of the filter are computed in float: no FMA contraction, so that every compiler and CPU gives the same
# values (clang-cl takes MSVC options, but contracts float math by default).
if msvc
  add_project_arguments('/D_CRT_SECURE_NO_WARNINGS', language : 'cpp')
  if clang_cl
    add_project_arguments('/clang:-ffp-contract=off', language : 'cpp')
  endif
else
  add_project_arguments('-ffp-contract=off', '-Wno-unused-variable', '-Wno-unused-but-set-variable', language : 'cpp')
endif

# Instruction set specific kernels, each tier in its own library with its own flags; selected at runtime (cpu.cpp).
simd_libs = []
if cpu == 'x86_64'
  add_project_arguments('-DINTEL_INTRINSICS', language : 'cpp')
  core_sources += files(
    'src/core/quant/quant_h263_sse.cpp',
    'src/core/quant/quant_mpeg_sse.cpp',
    'src/core/kernels_sse.cpp',
  )
  simd = {
    'avx2' : {'src' : 'src/core/kernels_avx2.cpp', 'msvc' : ['/arch:AVX2'], 'gcc' : ['-mavx2']},
  }
  foreach name, t : simd
    simd_libs += static_library('kernels_' + name, t['src'],
      include_directories : incs,
      cpp_args : (msvc and not clang_cl) ? t['msvc'] : t['gcc'],
      gnu_symbol_visibility : 'hidden',
      pic : true
    )
  endforeach
elif cpu == 'aarch64'
  core_sources += files('src/core/kernels_neon.cpp')
endif

core_lib = static_library('amdct_core', core_sources,
  include_directories : incs,
  link_whole : simd_libs,
  dependencies : [dependency('threads')],
  gnu_symbol_visibility : 'hidden',
  pic : true
)

sources = files('src/avs_plugin.cpp', 'src/vs_plugin.cpp')

if host_machine.system() == 'windows'
  windows = import('windows')
  sources += windows.compile_resources('src/amDCT.rc', include_directories : incs)
endif

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
module_kwargs = {}
if host_machine.system() == 'darwin'
  module_kwargs += {'name_suffix' : 'dylib'}
endif

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure : false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  install_dir = join_paths(get_option('prefix'), get_option('libdir'), 'vapoursynth')
endif

shared_module('amDCT', sources,
  include_directories : incs,
  link_whole : core_lib,
  dependencies : [dependency('threads')],
  install : true,
  install_dir : install_dir,
  gnu_symbol_visibility : 'hidden',
  kwargs : module_kwargs
)

# Every SIMD tier against the C kernels on random data (meson test); not part of wheel builds.
if not get_option('python_package')
  kernel_test = executable('kernel_test', 'test/kernel_test.cpp',
    include_directories : incs,
    link_with : core_lib,
    dependencies : [dependency('threads')],
    install : false
  )
  test('kernels', kernel_test, timeout : 600)
endif
