//
//  NFKMLXTransparentImageSupport.swift
//  InferKitMLXTests
//
//  A picture whose transparent pixels hold color, beside the opaque picture of the same stored color. A
//  backend that reads a picture as Pillow's `convert("RGB")` does answers the two alike.
//

import CoreGraphics
import Foundation
import MLX
import XCTest
@testable import InferKitMLX

enum NFKMLXTransparentImage {

    /// Straight RGBA8 noise, every other pixel at zero alpha over a nonzero color.
    static func rgba(width: Int, height: Int, seed: UInt32 = 11) -> [UInt8] {
        var state = seed
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for pixel in 0 ..< (width * height) {
            for channel in 0 ..< 3 {
                state = state &* 1664525 &+ 1013904223
                bytes[pixel * 4 + channel] = UInt8(truncatingIfNeeded: state >> 16) | 0x20
            }
            if pixel % 2 == 0 {
                bytes[pixel * 4 + 3] = 0
            }
        }
        return bytes
    }

    /// `rgba` as a straight-alpha `CGImage`, or as an opaque one of the same stored color.
    static func image(_ rgba: [UInt8], width: Int, opaque: Bool = false) -> CGImage {
        let alpha: CGImageAlphaInfo = opaque ? .noneSkipLast : .last
        let provider = CGDataProvider(data: Data(rgba) as CFData)!
        return CGImage(width: width, height: rgba.count / 4 / width, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: alpha.rawValue), provider: provider, decode: nil,
                       shouldInterpolate: false, intent: .defaultIntent)!
    }

    /// A transparent picture of `width` × `height` and the opaque picture of its stored color.
    static func pair(width: Int, height: Int, seed: UInt32 = 11) -> (transparent: CGImage, opaque: CGImage) {
        let bytes = rgba(width: width, height: height, seed: seed)
        return (image(bytes, width: width), image(bytes, width: width, opaque: true))
    }

    /// The opaque picture the black-under-transparency read made of `pair`'s transparent one, for a control
    /// that the comparison tells the two reads apart.
    static func blackened(width: Int, height: Int, seed: UInt32 = 11) -> CGImage {
        var bytes = rgba(width: width, height: height, seed: seed)
        for pixel in stride(from: 0, to: bytes.count, by: 4) where bytes[pixel + 3] == 0 {
            bytes[pixel] = 0
            bytes[pixel + 1] = 0
            bytes[pixel + 2] = 0
        }
        return image(bytes, width: width, opaque: true)
    }

    /// The stored color of the transparent picture `pair` makes, as `[H, W, 3]` in `0...1`.
    static func stored(width: Int, height: Int, seed: UInt32 = 11) -> MLXArray {
        NFKMLXImageBridge.tensor(rgba: rgba(width: width, height: height, seed: seed), width: width,
                                 height: height, channels: 3)
    }

    /// Asserts that `read` gives the stored color of `pair`'s transparent picture, and a different tensor
    /// for the blackened picture, so the comparison tells the two reads apart.
    static func assertReadsStoredColor(_ read: (CGImage) throws -> MLXArray,
                                       file: StaticString = #filePath, line: UInt = #line) throws {
        let stored = stored(width: 8, height: 8)
        let pixels = try read(pair(width: 8, height: 8).transparent)
        XCTAssertTrue(allClose(pixels, stored).item(Bool.self), "the stored color under zero alpha",
                      file: file, line: line)
        let blackened = try read(blackened(width: 8, height: 8))
        XCTAssertFalse(allClose(blackened, stored).item(Bool.self), "black under transparency reads differently",
                       file: file, line: line)
    }

    /// The bytes of a `CGImage` output, for an exact comparison.
    static func bytes(_ value: Any?, file: StaticString = #filePath, line: UInt = #line) throws -> [UInt8] {
        let image = try XCTUnwrap(value, "an image output", file: file, line: line)
        return try NFKMLXImageBridge.rgbaBytes(from: image, colorSpace: CGColorSpaceCreateDeviceRGB()).bytes
    }
}
