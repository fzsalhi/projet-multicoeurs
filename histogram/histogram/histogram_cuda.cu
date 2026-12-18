#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "histogram_cuda.h"

#define CUDA_CHECK(call)                                         \
    do                                                           \
    {                                                            \
        cudaError_t err = (call);                                \
        if (err != cudaSuccess)                                  \
        {                                                        \
            fprintf(stderr, "CUDA error %s:%d : %s\n", __FILE__, \
                    __LINE__, cudaGetErrorString(err));          \
            exit(EXIT_FAILURE);                                  \
        }                                                        \
    } while (0)

#define BLOCK_SIZE 256

/* calcul direct du bin + correction par les bornes (comme la v1) ; -1 si hors intervalle */
__device__ static int find_bin(float value, const float *bounds, int nb_bins, float offset, float factor)
{
    if (value < bounds[0] || value >= bounds[nb_bins])
    {
        return -1;
    }
    int b = (int)((value - offset) * factor);
    if (b < 0)
    {
        b = 0;
    }
    if (b >= nb_bins)
    {
        b = nb_bins - 1;
    }
    while (b > 0 && value < bounds[b])
    {
        b--;
    }
    while (b < nb_bins - 1 && value >= bounds[b + 1])
    {
        b++;
    }
    return b;
}

/* v4 : chaque thread fait atomicAdd directement dans l'histogramme global */
__global__ void histo_global(const float *array, int n, int *hist, const float *bounds,
                             int nb_bins, float offset, float factor)
{
    /* boucle "grid-stride" : chaque thread traite plusieurs éléments */
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    {
        int b = find_bin(array[i], bounds, nb_bins, offset, factor);
        if (b >= 0)
        {
            atomicAdd(&hist[b], 1);
        }
    }
}

/* v5 : histogramme privé par bloc en mémoire partagée, puis fusion dans le global */
__global__ void histo_shared(const float *array, int n, int *hist, const float *bounds,
                             int nb_bins, float offset, float factor)
{
    extern __shared__ int local_hist[];

    /* 1. mise à zéro de l'histogramme du bloc */
    for (int k = threadIdx.x; k < nb_bins; k += blockDim.x)
    {
        local_hist[k] = 0;
    }
    __syncthreads();

    /* 2. remplissage : atomiques en mémoire partagée (rapides) */
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    {
        int b = find_bin(array[i], bounds, nb_bins, offset, factor);
        if (b >= 0)
        {
            atomicAdd(&local_hist[b], 1);
        }
    }
    __syncthreads();

    /* 3. fusion : une seule atomique globale par bin et par bloc */
    for (int k = threadIdx.x; k < nb_bins; k += blockDim.x)
    {
        if (local_hist[k] != 0)
        {
            atomicAdd(&hist[k], local_hist[k]);
        }
    }
}

extern "C" void cuda_compute_histogram(const float *array, int *histogram, int array_len, int nb_bins,
                                       double lower_bound, double upper_bound, int use_shared)
{
    /* bornes calculées EXACTEMENT comme la version naïve (en float) */
    const float offset = lower_bound;
    const float scale = upper_bound - lower_bound;
    float *bounds = (float *)malloc((nb_bins + 1) * sizeof(float));
    if (bounds == NULL)
    {
        fprintf(stderr, "memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    bounds[0] = offset;
    for (int j = 0; j < nb_bins; j++)
    {
        bounds[j + 1] = offset + (j + 1) * scale / nb_bins;
    }
    const float factor = nb_bins / scale;

    /* la mémoire partagée est limitée (48 Ko par bloc par défaut) */
    size_t shared_size = nb_bins * sizeof(int);
    if (use_shared && shared_size > 48 * 1024)
    {
        fprintf(stderr, "too many bins for shared memory, using global version\n");
        use_shared = 0;
    }

    /* allocations et copies CPU -> GPU */
    float *d_array, *d_bounds;
    int *d_hist;
    CUDA_CHECK(cudaMalloc(&d_array, array_len * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bounds, (nb_bins + 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist, nb_bins * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_array, array, array_len * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bounds, bounds, (nb_bins + 1) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hist, 0, nb_bins * sizeof(int)));

    /* nombre de blocs : quelques blocs par SM, la boucle grid-stride fait le reste */
    int nb_sm;
    CUDA_CHECK(cudaDeviceGetAttribute(&nb_sm, cudaDevAttrMultiProcessorCount, 0));
    int nb_blocks = 32 * nb_sm;
    int needed = (array_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (needed < nb_blocks)
    {
        nb_blocks = needed;
    }

    /* chronométrage du kernel seul avec des événements CUDA */
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    if (use_shared)
    {
        histo_shared<<<nb_blocks, BLOCK_SIZE, shared_size>>>(d_array, array_len, d_hist, d_bounds,
                                                             nb_bins, offset, factor);
    }
    else
    {
        histo_global<<<nb_blocks, BLOCK_SIZE>>>(d_array, array_len, d_hist, d_bounds,
                                                nb_bins, offset, factor);
    }
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float kernel_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));
    /* temps du kernel seul sur stderr (le CSV de stdout reste propre) */
    fprintf(stderr, "kernel_ms,%f\n", kernel_ms);

    /* copie du résultat GPU -> CPU */
    CUDA_CHECK(cudaMemcpy(histogram, d_hist, nb_bins * sizeof(int), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_array));
    CUDA_CHECK(cudaFree(d_bounds));
    CUDA_CHECK(cudaFree(d_hist));
    free(bounds);
}