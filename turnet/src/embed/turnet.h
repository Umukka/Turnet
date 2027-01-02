#ifndef TURNET_H
#define TURNET_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TURNET_WEIGHTS 5949u
#define TURNET_OK 0
#define TURNET_NULL -1
#define TURNET_INVALID_WEIGHTS -2
#define TURNET_INVALID_READING -3
#define TURNET_NOT_READY -4
#define TURNET_INVALID_HORIZON -5
#define TURNET_NONFINITE -6

typedef struct {
    float pressures[4];
    double position[3];    /* world coordinates in metres */
    double orientation[4]; /* body to world quaternion, w x y z */
    double timestamp;      /* seconds, strictly increasing */
} turnet_reading;

#ifdef __cplusplus
#define TURNET_ALIGN alignas(8)
#else
#define TURNET_ALIGN _Alignas(8)
#endif
typedef struct { TURNET_ALIGN uint8_t opaque[1152]; } turnet_stream;
#undef TURNET_ALIGN

/* Initialize before use. Keep the weights alive and immutable for the entire
   stream. Do not copy a live context or modify it concurrently. No free needed.
   ready returns 0 or 1, other functions return TURNET_OK or a negative error.
   Predictions leave state unchanged and only write probability on success. */
int32_t turnet_init(turnet_stream *, const float *weights, size_t count);
int32_t turnet_update(turnet_stream *, const turnet_reading *);
int32_t turnet_ready(const turnet_stream *);
int32_t turnet_predict(const turnet_stream *, float seconds, float *probability);
int32_t turnet_reset(turnet_stream *);

#ifdef __cplusplus
}
#endif
#endif
