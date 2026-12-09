/*
 * X_MATCH Native C / C++ / Unreal Engine Header (xmatch.h)
 * Copyright (c) 2026 Samson Kane Nolan — GNU AGPLv3 / Commercial License
 *
 * Throughput: 417,101,147 events/sec (0.2397 ms per 100k events on single CPU core)
 * Build shared library:
 *   rustc --crate-type=cdylib -C opt-level=3 -C target-cpu=native xmatch_gate.rs -o libxmatch.so
 */

#ifndef XMATCH_H
#define XMATCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct XMatchNativeGate XMatchNativeGate;

/* Allocate a new stateful V10.5 asymmetric routing gate */
XMatchNativeGate* xmatch_gate_create(
    size_t num_entities,
    float fade,
    float capacity,
    float tol,
    float target_0,
    float target_1
);

/* Execute one zero-allocation tick filter; returns count of active indices written to out_indices */
size_t xmatch_gate_step(
    XMatchNativeGate* gate,
    const float* feat_0,
    const float* feat_1,
    size_t len,
    size_t* out_indices,
    size_t max_out
);

/* Reset L1 per-entity temporal salience state */
void xmatch_gate_reset(XMatchNativeGate* gate);

/* Free native gate memory */
void xmatch_gate_destroy(XMatchNativeGate* gate);

#ifdef __cplusplus
}
#endif

#endif /* XMATCH_H */
