/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/IndexIVFFlat.h>

namespace faiss {

/** IVF index with incremental centroid perturbation.
 *
 * Extends IndexIVFFlat. On every vector insertion, the centroid of the
 * assigned cluster is updated via a streaming-mean update:
 *
 *     c_new = c_old + (1 / m) * (v - c_old)
 *
 * where m is the cluster's size after the insertion and v is the new vector.
 * This keeps centroids aligned with their cluster means as the dataset
 * mutates, without re-running k-means.
 *
 * Requires the coarse quantizer to be an IndexFlat.
 */
struct IndexIVFMutable : IndexIVFFlat {
    IndexIVFMutable(
            Index* quantizer,
            size_t d,
            size_t nlist,
            MetricType metric = METRIC_L2);

    IndexIVFMutable() = default;

    void add_core(
            idx_t n,
            const float* x,
            const idx_t* xids,
            const idx_t* coarse_idx) override;
};

} // namespace faiss