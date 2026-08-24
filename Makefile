NVCC ?= nvcc
CUDA_ARCH ?= sm_70
TARGET := tchoukaillon_scan
NVCCFLAGS := -O3 -std=c++17 -arch=$(CUDA_ARCH) -lineinfo -Xcompiler -Wall,-Wextra

all: $(TARGET)

$(TARGET): tchoukaillon_scan.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

fixedn: tchoukaillon_fixedn

tchoukaillon_fixedn: tchoukaillon_fixedn.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

clean:
	rm -f $(TARGET) tchoukaillon_fixedn *.o *.csv

.PHONY: all clean
