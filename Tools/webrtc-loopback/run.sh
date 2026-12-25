#!/bin/bash
# Runs a GPT-Live WebRTC session against a real libwebrtc on this Mac, with a second peer in the same
# process in the service's place. No account, key, or internet connection is used.
#
#   Tools/webrtc-loopback/run.sh <WebRTC.framework>                # build and run
#   Tools/webrtc-loopback/run.sh --build-only <WebRTC.framework>   # build alone
#
# The framework is a macOS slice, such as WebRTC.xcframework/macos-x86_64_arm64/WebRTC.framework.
set -euo pipefail

BUILD_ONLY=0
if [ "${1:-}" = "--build-only" ]; then
	BUILD_ONLY=1
	shift
fi
FRAMEWORK="${1:?usage: run.sh [--build-only] <WebRTC.framework>}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
swift build
PRODUCTS="$(swift build --show-bin-path)"
xcrun clang -Wall -Werror=objc-method-access -fobjc-arc -fmodules -std=gnu17 -mmacosx-version-min=12.0 \
	-F "$(dirname "$FRAMEWORK")" -ISources/InferKit/include -ISources/InferKit -ISources/InferKitC/include \
	Tools/webrtc-loopback/loopback.m "$PRODUCTS/InferKit.o" "$PRODUCTS/InferKitC.o" -lc++ -o "$PRODUCTS/webrtc-loopback"
if [ "$BUILD_ONLY" = 0 ]; then
	"$PRODUCTS/webrtc-loopback" "$FRAMEWORK"
fi
