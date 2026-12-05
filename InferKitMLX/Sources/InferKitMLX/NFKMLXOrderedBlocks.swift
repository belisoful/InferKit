//
//  NFKMLXOrderedBlocks.swift
//  InferKitMLX
//
//  One large computation split into pieces that MLX runs one after another, so a lazy graph holds one
//  piece's intermediates at a time. Each piece computes what the whole computation computes for its
//  share, so the result equals the unsplit one.
//
//  Introduced in InferKit 0.4.0.
//

import MLX
import MLXNN

/// Pieces of one computation, each ordered after the piece before it.
///
/// @discussion MLX schedules a lazy graph as a whole and runs independent branches side by side, so a
/// computation split into independent pieces still holds every piece's intermediates at once. Each piece
/// here takes its input through `MLX.depends` on the previous piece's result, which leaves MLX one piece
/// to run at a time. `depends` is a graph edge rather than an evaluation, so a split forward stays
/// differentiable.
enum NFKMLXOrderedBlocks {

    /// The bytes one piece's largest intermediate stays within. A test lowers it to split small inputs.
    @TaskLocal static var pieceBytes = 512 << 20

    /// Whether ``convolved(_:_:)`` strips a convolution and the Stable Diffusion feed-forward splits its
    /// tokens. A model whose maps reach pixel size sets it around an inference forward; the strips evaluate
    /// as they run, so no gradient passes through. Every other model's graph stays as it is.
    @TaskLocal static var stripsLargeMaps = false

    /// The rows a strip's start and halo are multiples of. MLX's Winograd convolution computes 6 × 6
    /// output tiles from the padded input's origin, and a strip that starts on that grid rounds every
    /// output the way the whole image does.
    static let rowAlignment = 6

    /// The input pixels from which MLX takes its Winograd convolution (`inp_large` in `conv.cpp`). A strip
    /// holds at least this many, so each of its convolutions takes the kernel the whole image takes.
    static let winogradPixels = 4096

    /// The input rows past its own that an output row of a `kernel` × `kernel` convolution reads in floating
    /// point.
    ///
    /// @discussion MLX's Winograd kernel (3 × 3, both channel counts multiples of 32 that sum to at least 256)
    /// forms each 6 × 6 output tile from the 8 × 8 input tile around it, and its rounding carries every interior
    /// row of that tile into every output of the tile. So an output row there reads up to five rows past its
    /// own, where the direct kernels read the kernel's half width. A strip's halo sums its convolutions' reach,
    /// each at its own resolution.
    static func rowReach(kernel: Int, inputChannels: Int, outputChannels: Int) -> Int {
        takesWinograd(kernel: kernel, inputChannels: inputChannels, outputChannels: outputChannels)
            ? 5 : (kernel - 1) / 2
    }

    /// Whether a stride-1 convolution of this geometry over an input of at least ``winogradPixels`` pixels
    /// takes MLX's Winograd kernel.
    static func takesWinograd(kernel: Int, inputChannels: Int, outputChannels: Int) -> Bool {
        kernel == 3 && inputChannels % 32 == 0 && outputChannels % 32 == 0 && inputChannels + outputChannels >= 256
    }

    /// ``rowReach(kernel:inputChannels:outputChannels:)`` for an MLX 2-D convolution, whose weight is
    /// `[out, kernel, kernel, in]`.
    static func rowReach(_ convolution: Conv2d) -> Int {
        let weight = convolution.weight
        return rowReach(kernel: weight.dim(1), inputChannels: weight.dim(3), outputChannels: weight.dim(0))
    }

    /// `rows` rounded up to ``rowAlignment``.
    static func aligned(_ rows: Int) -> Int {
        (rows + rowAlignment - 1) / rowAlignment * rowAlignment
    }

    /// The outputs (`batch · M · N`) from which MLX's GEMM takes its large-matmul tile shape
    /// (`GEMM_TPARAM_MACRO` in `matmul.cpp`). The two shapes reduce a K that is not a multiple of their
    /// K-tile in different orders.
    static let largeMatmulOutputs = 1 << 20

    /// `count` items in consecutive ranges of at most `pieceBytes / bytesPerItem` items, at least one per
    /// range.
    ///
    /// @discussion `outputsPerItem` lists the `batch · M · N` an item adds to each matmul a piece runs.
    /// Where one of the whole computation's matmuls reaches ``largeMatmulOutputs``, a piece holds enough
    /// items for that matmul to reach it too, so each piece takes the tile shapes the whole computation
    /// takes; a short last range joins the one before it.
    static func ranges(count: Int, bytesPerItem: Int, outputsPerItem: Int...) -> [Range<Int>] {
        var block = max(1, pieceBytes / max(bytesPerItem, 1))
        var minimum = 1
        if let outputs = outputsPerItem.filter({ $0 > 0 && count * $0 >= largeMatmulOutputs }).min() {
            minimum = (largeMatmulOutputs + outputs - 1) / outputs
            block = max(block, minimum)
        }
        var ranges = stride(from: 0, to: count, by: block).map { $0 ..< min($0 + block, count) }
        if ranges.count > 1, let last = ranges.last, last.count < minimum {
            ranges.removeLast(2)
            ranges.append((last.lowerBound - block) ..< count)
        }
        return ranges
    }

    /// `body` over each of `ranges`, the results concatenated along `axis`. `body` passes each input it
    /// reads through its `ordered` argument, which makes the input wait on the previous range's result.
    ///
    /// `evaluatingEach` evaluates each range's result before the next range runs, for a forward no gradient
    /// passes through: MLX keeps a convolution's workspace until its command buffer completes.
    static func concatenating(_ ranges: [Range<Int>], axis: Int, evaluatingEach: Bool = false,
                              _ body: (_ range: Range<Int>, _ ordered: (MLXArray) -> MLXArray) -> MLXArray) -> MLXArray {
        var results = [MLXArray]()
        for range in ranges {
            let previous = results.last
            let result = body(range) { input in
                previous.map { depends(inputs: [input], dependencies: [$0])[0] } ?? input
            }
            if evaluatingEach {
                eval(result)
            }
            results.append(result)
        }
        return results.count == 1 ? results[0] : concatenated(results, axis: axis)
    }

    /// The rows of each strip ``rowStrips(_:halo:scale:bytesPerRow:_:)`` runs over a `height` × `width` input
    /// with an aligned `halo`.
    static func strips(height: Int, width: Int, halo: Int, bytesPerRow: Int) -> [Range<Int>] {
        let fitting = pieceBytes / max(bytesPerRow, 1) / rowAlignment * rowAlignment
        let rows = max(aligned((winogradPixels + width - 1) / width), fitting - 2 * halo)
        guard rows < height else { return [0 ..< height] }
        var strips = stride(from: 0, to: height, by: rows).map { $0 ..< min($0 + rows, height) }
        if let last = strips.last, last.count < rows {
            strips.removeLast(2)
            strips.append((last.lowerBound - rows) ..< height)
        }
        return strips
    }

    /// `convolution` over `x` (`[B, H, W, C]`). With ``stripsLargeMaps`` set, a stride-1 convolution that
    /// takes MLX's Winograd kernel runs over row strips of about ``pieceBytes`` of its transforms each. The
    /// transforms hold 64 values per 6 × 6 output tile for every input and output channel: 5.7 GB for a
    /// 1024² map from 512 channels to 256.
    ///
    /// @discussion Each strip evaluates before the next one is encoded. MLX holds a Winograd convolution's
    /// transforms until its command buffer completes, and the strips of one lazy graph are all encoded
    /// before the first completes, so unevaluated strips hold the whole map's transforms at once.
    ///
    /// `preparing`, an elementwise map, runs on each strip's input rows before the convolution, so its whole
    /// result is never held. Each strip budgets four float32 copies of its input for it.
    static func convolved(_ convolution: Conv2d, _ x: MLXArray,
                          preparing: ((MLXArray) -> MLXArray)? = nil) -> MLXArray {
        let weight = convolution.weight
        let (inputChannels, outputChannels) = (weight.dim(3), weight.dim(0))
        guard stripsLargeMaps, convolution.stride == (1, 1),
              takesWinograd(kernel: weight.dim(1), inputChannels: inputChannels, outputChannels: outputChannels) else {
            return convolution(preparing.map { $0(x) } ?? x)
        }
        let preparedValues = preparing == nil ? 0 : 4 * inputChannels
        let bytesPerRow = x.dim(0) * x.dim(2) * ((inputChannels + outputChannels) * 64 / 36 + preparedValues)
            * MemoryLayout<Float>.size
        return rowStrips([x], halo: rowReach(convolution), scale: 1, bytesPerRow: bytesPerRow,
                         evaluatingEach: true) { strip in
            convolution(preparing.map { $0(strip[0]) } ?? strip[0])
        }
    }

    /// `body` over overlapping row strips of `inputs` (`[1, H, W, C]` each, one `H`), the strips' own rows
    /// of the results concatenated.
    ///
    /// @discussion `body` maps rows to `scale` rows each, and every output row reads input rows within
    /// `halo` of its own. A strip carries `halo` extra rows past each inner edge and keeps the output rows
    /// of its own rows, so an output row sees exactly the rows it sees in the whole image. A strip at the
    /// image's top or bottom edge pads there as the whole image does. The strips hold about
    /// ``pieceBytes`` each, from `bytesPerRow`, the bytes `body`'s largest intermediate takes per input
    /// row, and at least ``winogradPixels`` pixels; a short last strip joins the one before it. `halo` is
    /// rounded up to ``rowAlignment``.
    static func rowStrips(_ inputs: [MLXArray], halo: Int, scale: Int, bytesPerRow: Int, evaluatingEach: Bool = false,
                          _ body: ([MLXArray]) -> MLXArray) -> MLXArray {
        let height = inputs[0].dim(1)
        let halo = aligned(halo)
        let strips = self.strips(height: height, width: inputs[0].dim(2), halo: halo, bytesPerRow: bytesPerRow)
        guard strips.count > 1 else { return body(inputs) }
        return concatenating(strips, axis: 1, evaluatingEach: evaluatingEach) { strip, ordered in
            let start = max(0, strip.lowerBound - halo)
            let end = min(height, strip.upperBound + halo)
            let produced = body(inputs.map { ordered($0[0..., start ..< end]) })
            let keep = ((strip.lowerBound - start) * scale) ..< ((strip.upperBound - start) * scale)
            return produced[0..., keep]
        }
    }
}
