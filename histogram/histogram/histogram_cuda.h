#ifndef HISTOGRAM_CUDA_H
#define HISTOGRAM_CUDA_H

#ifdef __cplusplus
extern "C"
{
#endif

    /* use_shared = 0 : atomique en mémoire globale (v4)
    use_shared = 1 : histogrammes privés en mémoire partagée (v5) */

    void cuda_compute_histogram(const float *array, int *histogram, int array_len, int nb_bins,
                                double lower_bound, double upper_bound, int use_shared);

#ifdef __cplusplus
}
#endif

#endif /* HISTOGRAM_CUDA_H */