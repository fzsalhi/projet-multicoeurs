CC = gcc
NVCC = nvcc
CFLAGS = -Wall -g -O3 -fopenmp
NVCCFLAGS = -O3 -arch=native
LDLIBS = -lm

all: histogram

histogram: histogram.o histogram_cuda.o
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp -o $@ $^ $(LDLIBS)

histogram.o: histogram.c histogram_cuda.h
	$(CC) $(CFLAGS) -c -o $@ $<

histogram_cuda.o: histogram_cuda.cu histogram_cuda.h
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

clean:
	rm -f histogram *.o
