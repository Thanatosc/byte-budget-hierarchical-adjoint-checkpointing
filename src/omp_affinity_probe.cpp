#include <windows.h>
#include <omp.h>
#include <stdint.h>
extern "C" __declspec(dllexport) int bind_omp_workers(int n, const int* cores,
                                                     unsigned long* tids,
                                                     uint64_t* masks) {
    int actual = 0;
    #pragma omp parallel num_threads(n)
    {
        int i = omp_get_thread_num();
        DWORD_PTR requested = ((DWORD_PTR)1) << cores[i];
        DWORD_PTR prior = SetThreadAffinityMask(GetCurrentThread(), requested);
        tids[i] = GetCurrentThreadId();
        masks[i] = prior ? requested : 0;
        #pragma omp single
        actual = omp_get_num_threads();
    }
    return actual;
}
