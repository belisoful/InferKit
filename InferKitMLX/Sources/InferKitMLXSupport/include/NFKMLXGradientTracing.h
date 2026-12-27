//
//  NFKMLXGradientTracing.h
//  InferKitMLXSupport
//
//  Whether MLX is recording a gradient, which mlx-c and mlx-swift do not report. The module is internal to the
//  package: no product exports it.
//
//  Introduced in InferKit 0.4.0.
//

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/*!
	@function   NFKMLXIsTracingGradient
	@abstract   Whether the calling thread is inside a function MLX differentiates (vjp, jvp, or a gradient
				built on them).
	@discussion MLX's fused attention reads the same record to choose its forward. A backward rule runs
				outside the trace, unless it differentiates a function itself. Introduced in InferKit 0.4.0.
*/
bool NFKMLXIsTracingGradient(void);

#ifdef __cplusplus
}
#endif
