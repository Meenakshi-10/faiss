/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexIVFMutable.h>

#include <cinttypes>
#include <cstdio>

#include <omp.h>

#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/invlists/DirectMap.h>
#include <faiss/invlists/InvertedLists.h>

namespace faiss {

IndexIVFMutable::IndexIVFMutable(
        Index* quantizer,
        size_t d,
        size_t nlist,
        MetricType metric)
        : IndexIVFFlat(quantizer, d, nlist, metric) {}

void IndexIVFMutable::add_core(
        idx_t n,
        const float* x,
        const idx_t* xids,
        const idx_t* coarse_idx) {
    FAISS_THROW_IF_NOT(is_trained);
    FAISS_THROW_IF_NOT(coarse_idx);
    FAISS_THROW_IF_NOT_MSG(invlists, "invlists not initialized");
    direct_map.check_can_add(xids);

    // The coarse quantizer must be a flat index so we can write to its
    // centroid storage directly.
    IndexFlat* flat_q = dynamic_cast<IndexFlat*>(quantizer);
    FAISS_THROW_IF_NOT_MSG(
            flat_q, "IndexIVFMutable requires a flat coarse quantizer");

    int64_t n_add = 0;

    DirectMapAdd dm_adder(direct_map, n, xids);

#pragma omp parallel reduction(+ : n_add)
    {
        int nt = omp_get_num_threads();
        int rank = omp_get_thread_num();

        // each thread takes care of a subset of lists
        for (idx_t i = 0; i < n; i++) {
            idx_t list_no = coarse_idx[i];

            if (list_no >= 0 && list_no % nt == rank) {
                idx_t id = xids ? xids[i] : ntotal + i;
                const float* xi = x + i * d;

                // append the vector to its assigned inverted list
                size_t offset = invlists->add_entry(
                        list_no, id, (const uint8_t*)xi);
                dm_adder.add(i, list_no, offset);

                // streaming-mean update of this cluster's centroid:
                //   c_new = c_old + (1/m) * (xi - c_old)
                // where m is the cluster size after the append.
                float* centroid = flat_q->get_xb() + list_no * d;
                size_t m = invlists->list_size(list_no);
                float eta = 1.0f / float(m);
                for (size_t j = 0; j < d; j++) {
                    centroid[j] += eta * (xi[j] - centroid[j]);
                }

                n_add++;
            } else if (rank == 0 && list_no == -1) {
                dm_adder.add(i, -1, 0);
            }
        }
    }

    if (verbose) {
        printf("IndexIVFMutable::add_core: added %" PRId64 " / %" PRId64
               " vectors\n",
               n_add,
               n);
    }
    ntotal += n;
}

} // namespace faiss