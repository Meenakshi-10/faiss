#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFMutable.h>

int main() {
    int d = 64;
    int nlist = 16;
    int nt = 1000;
    int nb = 5000;

    std::vector<float> xt(nt * d), xb(nb * d);
    for (auto& v : xt) v = float(rand()) / RAND_MAX;
    for (auto& v : xb) v = float(rand()) / RAND_MAX;

    faiss::IndexFlatL2 quantizer(d);
    faiss::IndexIVFMutable index(&quantizer, d, nlist);

    index.train(nt, xt.data());
    printf("trained, is_trained=%d, nlist=%zu\n", index.is_trained, index.nlist);

    // snapshot centroids right after training
    std::vector<float> centroids_before(nlist * d);
    std::memcpy(centroids_before.data(), quantizer.get_xb(),
                nlist * d * sizeof(float));

    index.add(nb, xb.data());
    printf("added, ntotal=%zd\n", index.ntotal);

    // compare to centroids after adding
    const float* centroids_after = quantizer.get_xb();
    double total_drift = 0.0;
    double max_drift = 0.0;
    int moved = 0;
    for (int c = 0; c < nlist; c++) {
        double dist2 = 0.0;
        for (int j = 0; j < d; j++) {
            float diff = centroids_after[c * d + j] - centroids_before[c * d + j];
            dist2 += diff * diff;
        }
        double drift = std::sqrt(dist2);
        total_drift += drift;
        if (drift > max_drift) max_drift = drift;
        if (drift > 1e-8) moved++;
    }
    printf("centroids moved: %d / %d\n", moved, nlist);
    printf("avg drift: %.6f\n", total_drift / nlist);
    printf("max drift: %.6f\n", max_drift);

    return 0;
}