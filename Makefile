# One build file for everything in this repo.
#
#   make                         cuda_metrics with PSNR + SSIM (+ VMAF if libvmaf is found)
#   make libvmaf                 fetch + build Netflix libvmaf (with CUDA) into ./libvmaf-install, then `make`
#   make ffmpeg-filters FFMPEG_SRC=/path/to/FFmpeg     install psnr_cuda / ssim_cuda into an FFmpeg 9.1 tree
#   make lib                     shared library for the Python wrapper (build/libvideometrics_cuda.so)
#   make test                    GPU-vs-CPU self test of cuda_metrics
#   make test-python             unit tests of the Python wrapper (builds the library first)
#   make clean
#
# Variables:
#   ARCH=...        nvcc architecture flags            (default -arch=native, CUDA 11.5+;
#                   e.g. ARCH="-gencode arch=compute_86,code=sm_86")
#   VMAF=0|1|auto   build the VMAF metric              (default auto: on if libvmaf is found)
#   PREFIX=dir      where libvmaf is installed         (default ./libvmaf-install, else pkg-config)
#   CPU_ONLY=1      no CUDA at all: g++ build with the CPU implementations (--cpu only)
NVCC    ?= nvcc
CXX     ?= g++
ARCH    ?= -arch=native
VMAF    ?= auto
PREFIX  ?= $(CURDIR)/libvmaf-install
# separate object directories for the CPU-only and CUDA builds
BUILD   ?= build$(if $(filter 1,$(CPU_ONLY)),-cpu)
OUT     ?= cuda_metrics

# ---- libvmaf detection --------------------------------------------------------------------
PKGPATH := $(foreach d,$(wildcard $(PREFIX)/lib/*/pkgconfig $(PREFIX)/lib/pkgconfig $(PREFIX)/lib64/pkgconfig),$(d):)
# set explicitly on every call: older GNU make does not pass `export`ed variables to $(shell)
PKGCFG  := PKG_CONFIG_PATH='$(PKGPATH)$(PKG_CONFIG_PATH)' pkg-config
HAVE_VMAF_PKG := $(shell $(PKGCFG) --exists libvmaf && echo 1 || echo 0)
ifeq ($(VMAF),auto)
  WITH_VMAF := $(HAVE_VMAF_PKG)
else
  WITH_VMAF := $(VMAF)
endif

SRCS := src/main.cu src/psnr.cu src/ssim.cu src/vmaf.cpp
HDRS := src/common.h src/reduce.cuh
DEFS :=
LIBS :=
VMAF_CFLAGS :=
ifeq ($(WITH_VMAF),1)
  ifeq ($(HAVE_VMAF_PKG),0)
    $(error VMAF=1 but libvmaf was not found: run `make libvmaf` first, or set PREFIX=)
  endif
  VMAF_INC  := $(shell $(PKGCFG) --variable=includedir libvmaf)
  VMAF_LIBD := $(shell $(PKGCFG) --variable=libdir libvmaf)
  VMAF_CFLAGS := $(shell $(PKGCFG) --cflags libvmaf)
  LIBS += $(shell $(PKGCFG) --libs libvmaf)
  DEFS += -DWITH_VMAF $(if $(wildcard $(VMAF_INC)/libvmaf/libvmaf_cuda.h),-DHAVE_CUDA)
endif

comma := ,
ifeq ($(CPU_ONLY),1)
  CC_SRC = $(CXX) -x c++ -O2 -std=c++14 -Wall -Wextra -DCPU_ONLY $(DEFS) $(VMAF_CFLAGS) -Isrc -c $< -o $@
  CC_CPP = $(CXX) -O2 -std=c++14 -Wall -Wextra -DCPU_ONLY $(DEFS) $(VMAF_CFLAGS) -Isrc -c $< -o $@
  LINK   = $(CXX) $^ -o $@ $(LIBS) $(if $(VMAF_LIBD),-Wl$(comma)-rpath$(comma)$(VMAF_LIBD)) -lm
  PIC    = -fPIC
  LIBLINK = $(CXX) -shared $^ -o $@ $(LIBS) $(if $(VMAF_LIBD),-Wl$(comma)-rpath$(comma)$(VMAF_LIBD)) -lm
else
  CC_SRC = $(NVCC) -O3 -std=c++14 $(ARCH) $(DEFS) $(VMAF_CFLAGS:%=-Xcompiler %) -Isrc -c $< -o $@
  CC_CPP = $(CC_SRC)
  LINK   = $(NVCC) $(ARCH) $^ -o $@ $(LIBS:%=-Xlinker %) $(if $(VMAF_LIBD),-Xlinker -rpath=$(VMAF_LIBD))
  PIC    = -Xcompiler -fPIC
  LIBLINK = $(NVCC) -shared $(ARCH) $^ -o $@ $(LIBS:%=-Xlinker %) $(if $(VMAF_LIBD),-Xlinker -rpath=$(VMAF_LIBD))
endif

OBJS := $(BUILD)/main.o $(BUILD)/psnr.o $(BUILD)/ssim.o $(BUILD)/vmaf.o

all: $(OUT)
	@echo "built $(OUT): psnr ssim$(if $(filter 1,$(WITH_VMAF)), vmaf$(if $(findstring HAVE_CUDA,$(DEFS)), [CUDA backend],\
	 [libvmaf CPU backend - rebuild it with: make libvmaf]),) $(if $(filter 1,$(CPU_ONLY)),[CPU only],)"

$(OUT): $(OBJS)
	$(LINK)

$(BUILD)/%.o: src/%.cu $(HDRS) | $(BUILD)
	$(CC_SRC)

$(BUILD)/%.o: src/%.cpp $(HDRS) | $(BUILD)
	$(CC_CPP)

$(BUILD) $(BUILD)/pic:
	mkdir -p $@

# ---- shared library (C API in src/capi.cpp, used by python/) -----------------------------
LIB      := $(BUILD)/libvideometrics_cuda.so
LIB_OBJS := $(BUILD)/pic/psnr.o $(BUILD)/pic/ssim.o $(BUILD)/pic/vmaf.o $(BUILD)/pic/capi.o

lib: $(LIB)
	@echo "built $(LIB) - Python: export VIDEO_METRICS_CUDA_LIB=$(abspath $(LIB))"

$(LIB): $(LIB_OBJS)
	$(LIBLINK)

$(BUILD)/pic/%.o: src/%.cu $(HDRS) | $(BUILD)/pic
	$(CC_SRC) $(PIC) -DVMC_LIBRARY

$(BUILD)/pic/%.o: src/%.cpp $(HDRS) | $(BUILD)/pic
	$(CC_CPP) $(PIC) -DVMC_LIBRARY

test-python: lib
	cd python && VIDEO_METRICS_CUDA_LIB=$(abspath $(LIB)) python3 -m unittest discover -v tests

# ---- libvmaf (Netflix) ---------------------------------------------------------------------
libvmaf:
	PREFIX=$(PREFIX) bash scripts/build_libvmaf.sh

# ---- FFmpeg filters (psnr_cuda, ssim_cuda) -------------------------------------------------
PATCH := $(wildcard ffmpeg/patches/*.patch)
ffmpeg-filters:
	@test -n "$(FFMPEG_SRC)" || { echo "usage: make ffmpeg-filters FFMPEG_SRC=/path/to/FFmpeg (n9.1)"; exit 1; }
	@if (cd "$(FFMPEG_SRC)" && git apply --check -R $(abspath $(PATCH))) >/dev/null 2>&1; then \
	    echo "registration patch already applied"; \
	else \
	    (cd "$(FFMPEG_SRC)" && git apply $(abspath $(PATCH))) && echo "applied $(PATCH)"; \
	fi
	cp ffmpeg/libavfilter/vf_psnr_cuda.c ffmpeg/libavfilter/vf_psnr_cuda.cu \
	   ffmpeg/libavfilter/vf_ssim_cuda.c ffmpeg/libavfilter/vf_ssim_cuda.cu "$(FFMPEG_SRC)/libavfilter/"
	@echo "now configure FFmpeg with --enable-ffnvcodec and --enable-cuda-nvcc (or --enable-cuda-llvm); see README"

# ---- self test -------------------------------------------------------------------------------
test: scripts/selftest.sh $(OUT)
	OUT=$(OUT) bash scripts/selftest.sh

clean:
	rm -rf $(BUILD) $(OUT)

.PHONY: all lib libvmaf ffmpeg-filters test test-python clean
