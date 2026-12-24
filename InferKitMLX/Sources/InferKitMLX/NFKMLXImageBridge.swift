//
//  NFKMLXImageBridge.swift
//  InferKitMLX
//

import Foundation
import CoreGraphics
import CoreVideo
import Metal
import InferKit
import MLX

/// How the image bridge reads and writes pixels.
public struct NFKMLXImageOptions: @unchecked Sendable {
    /// The color space CGImages are created in and read against. Defaults to device RGB.
    public var colorSpace: CGColorSpace
    /// When writing an output, premultiply RGB by alpha (compositing) instead of leaving it straight.
    public var premultiply: Bool

    public init(colorSpace: CGColorSpace = CGColorSpaceCreateDeviceRGB(), premultiply: Bool = false) {
        self.colorSpace = colorSpace
        self.premultiply = premultiply
    }
}

/// Converts image values (a `CGImage`, a `CVPixelBuffer`, or an `MTLTexture`, the representations the
/// core accepts wherever an image is taken) to and from `MLXArray`, preserving the alpha channel. Every
/// read returns straight (unpremultiplied) RGBA, the form Pillow decodes a PNG into. The
/// byte-level halves (CoreGraphics, CoreVideo, and Metal) hold no MLX and are exercised directly; only
/// the thin `bytes ↔ MLXArray` step needs the MLX runtime.
enum NFKMLXImageBridge {

    enum BridgeError: Error {
        /// A value that is no image, or a pixel buffer in a format the bridge does not read. The detail names it.
        case unsupportedInput(String)
        /// A texture whose bytes the bridge does not read. The detail names its format, storage, or sampling.
        case unsupportedTexture(String)
        case badShape
        case imageCreationFailed
        case noMetalDevice
    }

    // MARK: CGImage <-> RGBA8 bytes (no MLX)

    /// Straight RGBA8 bytes of `image`, color-matched into `colorSpace`.
    ///
    /// @discussion CoreGraphics draws only into premultiplied RGBA contexts, so the image is drawn at 16
    /// bits per component and divided back by its alpha. At 16 bits the division recovers every straight
    /// 8-bit value under a nonzero alpha exactly; at 8 bits it loses up to 127 levels where alpha is low.
    /// An opaque pixel reads as the 8-bit draw reads it. A pixel of zero alpha reads as zero color.
    static func rgbaBytes(from image: CGImage, colorSpace: CGColorSpace) -> (bytes: [UInt8], width: Int, height: Int) {
        let width = image.width
        let height = image.height
        var premultiplied = [UInt16](repeating: 0, count: width * height * 4)
        premultiplied.withUnsafeMutableBytes { raw in
            let context = CGContext(data: raw.baseAddress, width: width, height: height,
                                    bitsPerComponent: 16, bytesPerRow: width * 8, space: colorSpace,
                                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                                        | CGBitmapInfo.byteOrder16Little.rawValue)
            context?.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        return (unpremultiplied(premultiplied), width, height)
    }

    static func cgImage(rgba: [UInt8], width: Int, height: Int, options: NFKMLXImageOptions) throws -> CGImage {
        let pixels = options.premultiply ? premultiplied(rgba) : rgba
        let alpha = options.premultiply ? CGImageAlphaInfo.premultipliedLast : CGImageAlphaInfo.last
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else {
            throw BridgeError.imageCreationFailed
        }
        guard let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                                  bytesPerRow: width * 4, space: options.colorSpace,
                                  bitmapInfo: CGBitmapInfo(rawValue: alpha.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false,
                                  intent: .defaultIntent) else {
            throw BridgeError.imageCreationFailed
        }
        return image
    }

    // MARK: CGImage -> opaque CGImage, as Pillow's RGB conversions make one (no MLX)

    /// `image` with its alpha dropped and its stored color kept, as Pillow's `convert("RGB")` makes it.
    ///
    /// @discussion
    /// - No alpha → `image` itself.
    /// - Straight 8-bit RGBA → its own pixels re-read as opaque, so every stored byte survives, including
    ///   the color under zero alpha.
    /// - Any other layout → the straight color of ``rgbaBytes(from:colorSpace:)``, in which a premultiplied
    ///   image has already lost the color under zero alpha.
    static func droppingAlpha(_ image: CGImage) -> CGImage {
        guard hasAlpha(image) else {
            return image
        }
        if let opaque = reinterpretedAsOpaque(image) {
            return opaque
        }
        let read = rgbaBytes(from: image, colorSpace: CGColorSpaceCreateDeviceRGB())
        var bytes = read.bytes
        guard !allOpaque(bytes) else {
            return image
        }
        for alpha in stride(from: 3, to: bytes.count, by: 4) {
            bytes[alpha] = 255
        }
        return (try? cgImage(rgba: bytes, width: read.width, height: read.height, options: NFKMLXImageOptions())) ?? image
    }

    /// `image` composited onto white, as Pillow's `alpha_composite` onto a white image and its alpha-masked
    /// `paste` onto one both make it.
    ///
    /// @discussion Each channel is `(c·a + 255·(255 − a)) / 255` rounded to the nearest level, which equals
    /// both Pillow paths at every color and alpha (a 256 × 256 sweep against Pillow 11.3). An image without
    /// alpha, or one whose every pixel is opaque, is `image` itself.
    static func compositedOnWhite(_ image: CGImage) -> CGImage {
        guard hasAlpha(image) else {
            return image
        }
        let read = rgbaBytes(from: image, colorSpace: CGColorSpaceCreateDeviceRGB())
        guard !allOpaque(read.bytes) else {
            return image
        }
        let bytes = compositedOnWhite(rgba: read.bytes)
        return (try? cgImage(rgba: bytes, width: read.width, height: read.height, options: NFKMLXImageOptions())) ?? image
    }

    /// Straight RGBA8 bytes composited onto white as ``compositedOnWhite(_:)`` composites them, every alpha
    /// set to 255.
    static func compositedOnWhite(rgba: [UInt8]) -> [UInt8] {
        var bytes = rgba
        var index = 0
        while index < bytes.count {
            let alpha = UInt32(bytes[index + 3])
            for channel in 0 ..< 3 {
                let blended = UInt32(bytes[index + channel]) * alpha + 255 * (255 - alpha) + 128
                bytes[index + channel] = UInt8(((blended >> 8) + blended) >> 8)
            }
            bytes[index + 3] = 255
            index += 4
        }
        return bytes
    }

    static func hasAlpha(_ image: CGImage) -> Bool {
        switch image.alphaInfo {
        case .none, .noneSkipFirst, .noneSkipLast:
            return false
        default:
            return true
        }
    }

    private static func allOpaque(_ rgba: [UInt8]) -> Bool {
        stride(from: 3, to: rgba.count, by: 4).allSatisfy { rgba[$0] == 255 }
    }

    /// A straight 8-bit RGBA image's own provider under the matching skip-alpha layout, or nil for any
    /// other layout.
    private static func reinterpretedAsOpaque(_ image: CGImage) -> CGImage? {
        let skip: CGImageAlphaInfo
        switch image.alphaInfo {
        case .last: skip = .noneSkipLast
        case .first: skip = .noneSkipFirst
        default: return nil
        }
        guard image.bitsPerComponent == 8, image.bitsPerPixel == 32,
              !image.bitmapInfo.contains(.floatComponents),
              let space = image.colorSpace, space.model == .rgb,
              let provider = image.dataProvider else {
            return nil
        }
        let byteOrder = image.bitmapInfo.rawValue & CGBitmapInfo.byteOrderMask.rawValue
        return CGImage(width: image.width, height: image.height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: image.bytesPerRow, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: byteOrder | skip.rawValue), provider: provider,
                       decode: image.decode, shouldInterpolate: image.shouldInterpolate,
                       intent: image.renderingIntent)
    }

    // MARK: MTLTexture <-> RGBA8 bytes (no MLX)

    /// - Throws: ``BridgeError/unsupportedTexture(_:)`` for a texture that is not 8-bit RGBA or BGRA, whose
    ///   storage the CPU cannot read, or that is multisampled.
    static func rgbaBytes(from texture: MTLTexture) throws -> (bytes: [UInt8], width: Int, height: Int) {
        // The copy below fits four bytes a pixel, so a wider format would write past the buffer.
        try verifyReadable(texture)
        let width = texture.width
        let height = texture.height
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        bytes.withUnsafeMutableBytes { raw in
            texture.getBytes(raw.baseAddress!, bytesPerRow: width * 4,
                             from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        }
        if texture.pixelFormat == .bgra8Unorm || texture.pixelFormat == .bgra8Unorm_srgb {
            for pixel in 0 ..< (width * height) {                    // swap B and R
                bytes.swapAt(pixel * 4, pixel * 4 + 2)
            }
        }
        return (bytes, width, height)
    }

    private static func verifyReadable(_ texture: MTLTexture) throws {
        switch texture.pixelFormat {
        case .rgba8Unorm, .rgba8Unorm_srgb, .bgra8Unorm, .bgra8Unorm_srgb:
            break
        default:
            throw BridgeError.unsupportedTexture("MTLPixelFormat \(texture.pixelFormat.rawValue)")
        }
        guard texture.storageMode != .private, texture.storageMode != .memoryless else {
            throw BridgeError.unsupportedTexture(texture.storageMode == .private ? "private storage" : "memoryless storage")
        }
        guard texture.sampleCount == 1 else {
            throw BridgeError.unsupportedTexture("\(texture.sampleCount) samples a pixel")
        }
    }

    static func texture(rgba: [UInt8], width: Int, height: Int, device: MTLDevice,
                        options: NFKMLXImageOptions) throws -> MTLTexture {
        let pixels = options.premultiply ? premultiplied(rgba) : rgba
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm,
                                                                  width: width, height: height,
                                                                  mipmapped: false)
        descriptor.usage = [.shaderRead, .shaderWrite]
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            throw BridgeError.imageCreationFailed
        }
        pixels.withUnsafeBytes { raw in
            texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                            withBytes: raw.baseAddress!, bytesPerRow: width * 4)
        }
        return texture
    }

    // MARK: RGBA8 bytes <-> MLXArray (needs the MLX runtime)

    static func tensor(rgba: [UInt8], width: Int, height: Int, channels: Int) -> MLXArray {
        var floats = [Float](repeating: 0, count: width * height * channels)
        for pixel in 0 ..< (width * height) {
            for channel in 0 ..< channels {
                floats[pixel * channels + channel] = Float(rgba[pixel * 4 + channel]) / 255.0
            }
        }
        return floats.withUnsafeBufferPointer { MLXArray($0, [height, width, channels]) }
    }

    /// Straight RGBA8 bytes from an `[H, W, C]` tensor (C is 1, 3, or 4). C=1 replicates to gray.
    static func rgbaBytes(from array: MLXArray) throws -> (bytes: [UInt8], width: Int, height: Int) {
        let values = array.asType(Float.self)
        eval(values)
        let shape = values.shape
        guard shape.count >= 3 else {
            throw BridgeError.badShape
        }
        let channels = shape[shape.count - 1]
        let width = shape[shape.count - 2]
        let height = shape[shape.count - 3]
        guard channels == 1 || channels == 3 || channels == 4 else {
            throw BridgeError.badShape
        }

        let flat = values.asArray(Float.self)
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        func byte(_ v: Float) -> UInt8 { UInt8((max(0, min(1, v)) * 255).rounded()) }
        for pixel in 0 ..< (width * height) {
            let base = pixel * channels
            let out = pixel * 4
            switch channels {
            case 4:
                rgba[out] = byte(flat[base]); rgba[out + 1] = byte(flat[base + 1])
                rgba[out + 2] = byte(flat[base + 2]); rgba[out + 3] = byte(flat[base + 3])
            case 3:
                rgba[out] = byte(flat[base]); rgba[out + 1] = byte(flat[base + 1])
                rgba[out + 2] = byte(flat[base + 2]); rgba[out + 3] = 255
            default:
                let v = byte(flat[base])
                rgba[out] = v; rgba[out + 1] = v; rgba[out + 2] = v; rgba[out + 3] = 255
            }
        }
        return (rgba, width, height)
    }

    // MARK: Composed — a value (CGImage, CVPixelBuffer, or MTLTexture) in, a value out

    /// `value` as a `CGImage`: a `CGImage` as given, a `CVPixelBuffer` drawn by `NFKImageCoding`, and
    /// an `MTLTexture` read back as 8-bit RGBA. A pixel buffer must be 32BGRA or 32RGBA, and a texture
    /// BGRA8 or RGBA8.
    static func cgImage(fromValue value: Any) throws -> CGImage {
        let cf = value as CFTypeRef
        if CFGetTypeID(cf) == CGImage.typeID {
            return cf as! CGImage
        }
        if CFGetTypeID(cf) == CVPixelBufferGetTypeID() {
            guard let image = NFKImageCoding.cgImage(forImage: value) else {
                throw BridgeError.unsupportedInput(pixelFormatName(cf as! CVPixelBuffer))
            }
            return image
        }
        let (bytes, width, height) = try rgbaBytes(from: value, colorSpace: CGColorSpaceCreateDeviceRGB())
        return try cgImage(rgba: bytes, width: width, height: height, options: NFKMLXImageOptions())
    }

    /// Straight RGBA8 bytes + dimensions from a `CGImage`, a `CVPixelBuffer`, or an `MTLTexture` input
    /// value.
    ///
    /// @discussion Each representation reads by its own alpha convention:
    /// - `CGImage` → its alpha info; premultiplied color is divided back by alpha.
    /// - `CVPixelBuffer` → the premultiplied `CGImage` `NFKImageCoding` makes of it, divided back by
    ///   alpha. A buffer `NFKImageCoding` drew holds 8-bit premultiplied color, so a translucent pixel
    ///   comes back within that storage's rounding.
    /// - `MTLTexture` → its bytes as stored, read as straight color, the form `texture(rgba:…)` writes
    ///   unless its options premultiply.
    static func rgbaBytes(from value: Any, colorSpace: CGColorSpace) throws -> (bytes: [UInt8], width: Int, height: Int) {
        if let texture = value as? MTLTexture {
            return try rgbaBytes(from: texture)
        }
        let cf = value as CFTypeRef
        if CFGetTypeID(cf) == CGImage.typeID {
            return rgbaBytes(from: cf as! CGImage, colorSpace: colorSpace)
        }
        if CFGetTypeID(cf) == CVPixelBufferGetTypeID() {
            return rgbaBytes(from: try cgImage(fromValue: value), colorSpace: colorSpace)
        }
        throw BridgeError.unsupportedInput("a value of type \(type(of: value))")
    }

    /// A pixel buffer named by its format, as its four-character code where it is one.
    private static func pixelFormatName(_ buffer: CVPixelBuffer) -> String {
        let format = CVPixelBufferGetPixelFormatType(buffer)
        let characters = [24, 16, 8, 0].map { UInt8(truncatingIfNeeded: format >> UInt32($0)) }
        guard characters.allSatisfy({ (0x20 ..< 0x7F).contains($0) }) else {
            return "a pixel buffer of format \(format)"
        }
        return "a pixel buffer of format '\(String(decoding: characters, as: UTF8.self))'"
    }

    /// The picture's own pixels as RGB bytes, at its own size.
    ///
    /// @discussion A preprocessor whose reference is PIL works in 8 bits and rounds between its
    /// resampling passes, so it needs the bytes rather than the floats `tensor(from:…)` produces:
    /// converting to float first and back would round twice. `opaque` chooses the color under
    /// transparency; nil reads black under zero alpha.
    static func rgbBytes(from value: Any, opaque: OpaqueColor? = nil, colorSpace: CGColorSpace) throws
        -> (bytes: [UInt8], width: Int, height: Int) {
        let rgba = try opaque.map { try opaqueBytes(from: value, opaque: $0, colorSpace: colorSpace) }
            ?? rgbaBytes(from: value, colorSpace: colorSpace)
        var rgb = [UInt8](repeating: 0, count: rgba.width * rgba.height * 3)
        for pixel in 0 ..< (rgba.width * rgba.height) {
            rgb[pixel * 3] = rgba.bytes[pixel * 4]
            rgb[pixel * 3 + 1] = rgba.bytes[pixel * 4 + 1]
            rgb[pixel * 3 + 2] = rgba.bytes[pixel * 4 + 2]
        }
        return (rgb, rgba.width, rgba.height)
    }

    static func tensor(from value: Any, channels: Int, colorSpace: CGColorSpace) throws -> MLXArray {
        let (bytes, width, height) = try rgbaBytes(from: value, colorSpace: colorSpace)
        return tensor(rgba: bytes, width: width, height: height, channels: channels)
    }

    /// What a three-channel read puts where the picture is transparent.
    enum OpaqueColor {
        /// Each pixel's stored color, as Pillow's `convert("RGB")` and OpenCV's `imread` keep it.
        case stored
        /// The picture composited onto white.
        case compositedOnWhite
    }

    /// Straight RGBA8 bytes of `value` with every alpha 255, its color under transparency chosen by
    /// `opaque`.
    ///
    /// @discussion `tensor(from:channels:colorSpace:)` with three channels reads a pixel of zero alpha as
    /// black, which no reference image loader does. Each representation reads as follows:
    /// - `MTLTexture` → its stored bytes, which hold straight color.
    /// - `CGImage` → its own color with the alpha ignored, or ``compositedOnWhite(_:)``. A premultiplied
    ///   image has already lost the color under zero alpha, and reads black there under `.stored`.
    /// - `CVPixelBuffer` → the premultiplied `CGImage` `NFKImageCoding` makes of it, read the same way.
    static func opaqueBytes(from value: Any, opaque: OpaqueColor,
                            colorSpace: CGColorSpace) throws -> (bytes: [UInt8], width: Int, height: Int) {
        if let texture = value as? MTLTexture {
            let read = try rgbaBytes(from: texture)
            return (opaqueBytes(rgba: read.bytes, opaque: opaque), read.width, read.height)
        }
        let image = try cgImage(fromValue: value)
        guard opaque == .stored else {
            return rgbaBytes(from: compositedOnWhite(image), colorSpace: colorSpace)
        }
        // One draw into `colorSpace`, so an opaque image reads exactly as the plain read reads it.
        let read = rgbaBytes(from: reinterpretedAsOpaque(image) ?? image, colorSpace: colorSpace)
        return (opaqueBytes(rgba: read.bytes, opaque: .stored), read.width, read.height)
    }

    /// Straight RGBA8 bytes with every alpha 255: the stored color, or the color composited onto white.
    static func opaqueBytes(rgba: [UInt8], opaque: OpaqueColor) -> [UInt8] {
        if opaque == .compositedOnWhite {
            return compositedOnWhite(rgba: rgba)
        }
        var bytes = rgba
        for alpha in stride(from: 3, to: bytes.count, by: 4) {
            bytes[alpha] = 255
        }
        return bytes
    }

    /// `value` as an `[H, W, 3]` RGB tensor in `0...1`, its color under transparency chosen by `opaque`.
    static func rgbTensor(from value: Any, opaque: OpaqueColor, colorSpace: CGColorSpace) throws -> MLXArray {
        let (bytes, width, height) = try opaqueBytes(from: value, opaque: opaque, colorSpace: colorSpace)
        return tensor(rgba: bytes, width: width, height: height, channels: 3)
    }

    /// An 8-bit gray image without alpha over `gray` (`height × width`, row-major), the layout
    /// `CGContext.clip(to:mask:)` reads as a mask.
    static func grayImage(_ gray: [UInt8], width: Int, height: Int) throws -> CGImage {
        guard gray.count == width * height, let provider = CGDataProvider(data: Data(gray) as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8,
                                  bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false,
                                  intent: .defaultIntent) else {
            throw BridgeError.imageCreationFailed
        }
        return image
    }

    static func cgImage(from array: MLXArray, options: NFKMLXImageOptions) throws -> CGImage {
        let (bytes, width, height) = try rgbaBytes(from: array)
        return try cgImage(rgba: bytes, width: width, height: height, options: options)
    }

    static func texture(from array: MLXArray, device: MTLDevice, options: NFKMLXImageOptions) throws -> MTLTexture {
        let (bytes, width, height) = try rgbaBytes(from: array)
        return try texture(rgba: bytes, width: width, height: height, device: device, options: options)
    }

    // MARK: Helpers

    static func premultiplied(_ rgba: [UInt8]) -> [UInt8] {
        var out = rgba
        var index = 0
        while index < out.count {
            let alpha = Float(out[index + 3]) / 255.0
            out[index] = UInt8((Float(out[index]) * alpha).rounded())
            out[index + 1] = UInt8((Float(out[index + 1]) * alpha).rounded())
            out[index + 2] = UInt8((Float(out[index + 2]) * alpha).rounded())
            index += 4
        }
        return out
    }

    /// Straight RGBA8 from premultiplied RGBA16, each channel rounded to the nearest 8-bit level.
    static func unpremultiplied(_ rgba16: [UInt16]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: rgba16.count)
        var index = 0
        while index < rgba16.count {
            let alpha = UInt32(rgba16[index + 3])
            if alpha > 0 {
                for channel in 0 ..< 3 {
                    let straight = min(65535, (UInt32(rgba16[index + channel]) * 65535 + alpha / 2) / alpha)
                    out[index + channel] = UInt8((straight + 128) / 257)
                }
            }
            out[index + 3] = UInt8((alpha + 128) / 257)
            index += 4
        }
        return out
    }
}

extension NFKMLXImageBridge.BridgeError: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .unsupportedInput(let found):
            return "an image is a CGImage, a CVPixelBuffer (32BGRA, 32RGBA, or 8-bit biplanar 4:2:0), or an MTLTexture, "
                + "not \(found)"
        case .unsupportedTexture(let found):
            return "a texture image is RGBA8 or BGRA8, single-sampled, in storage the CPU reads, not \(found)"
        case .badShape:
            return "the model's output is not an image of 1, 3, or 4 channels"
        case .imageCreationFailed:
            return "the image could not be created"
        case .noMetalDevice:
            return "no Metal device is available for the texture"
        }
    }
}
