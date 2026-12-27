//
//  NFKMLXGradientTracing.cpp
//  InferKitMLXSupport
//

#include "NFKMLXGradientTracing.h"

#include <utility>
#include <vector>

// mlx-swift ships mlx/transforms_impl.h outside its public headers, so this declares the one member read here:
// a pair (dynamic, gradient) for each open trace. NFKMLXAttentionTests fails when an mlx core changes its meaning,
// and the link fails when one removes it.
namespace mlx { namespace core { namespace detail {
struct InTracing {
	static std::vector<std::pair<char, char>> &trace_stack();
};
}}}

bool NFKMLXIsTracingGradient(void) {
	for (const auto &trace : mlx::core::detail::InTracing::trace_stack()) {
		if (trace.second) {
			return true;
		}
	}
	return false;
}
