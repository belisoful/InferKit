//
//  NFKMLXTrainingImageFit.swift
//  InferKitMLX
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation

/// The size a training image is scaled to, and the part of it that is kept.
///
/// @discussion A network reads sides that are multiples of a fixed number of pixels. The size is the one that
/// keeps the most of the image among those whose area is at most the resolution's square, weighed against the
/// pixels it gives up. Where no such size has the image's proportions, the image loses an equal strip from both
/// ends of one axis, and is never stretched. ``cropRect`` and ``trimmedFraction`` state what it loses.
///
/// ``NFKMLXTrainingEngine/imageFit(for:imageWidth:imageHeight:)`` answers the fit a request's run uses, so an app
/// shows it before the run. Introduced in InferKit 0.4.0.
@objc(NFKMLXTrainingImageFit)
public final class NFKMLXTrainingImageFit: NSObject, Sendable {

    /// The size the image trains at, in pixels.
    @objc public let width: Int
    @objc public let height: Int

    /// The part of the image that is kept, in the image's own pixels.
    @objc public let cropRect: CGRect

    /// How much of the image's area is cut, from 0 to 1.
    @objc public let trimmedFraction: Double

    /// The fit of an image of `imageWidth` × `imageHeight` pixels.
    ///
    /// - Parameters:
    ///   - resolution: the side of the square whose area the size stays within.
    ///   - sideMultiple: what both sides divide by.
    init(imageWidth: Int, imageHeight: Int, resolution: Int, sideMultiple: Int) {
        let image = (width: max(imageWidth, 1), height: max(imageHeight, 1))
        let proportion = Double(image.width) / Double(image.height)
        let cells = max((resolution * resolution) / (sideMultiple * sideMultiple), 1)
        var best = (columns: 1, rows: 1), bestScore = -1.0, bestKept = 0.0
        for columns in 1 ... cells {
            for rows in 1 ... cells / columns {
                let ratio = Double(columns) / Double(rows)
                let kept = min(proportion / ratio, ratio / proportion)
                let score = kept * kept * Double(columns * rows)
                if score > bestScore || (score == bestScore && kept > bestKept) {
                    (best, bestScore, bestKept) = ((columns, rows), score, kept)
                }
            }
        }
        width = best.columns * sideMultiple
        height = best.rows * sideMultiple

        var kept = image
        if image.width * best.rows > image.height * best.columns {
            let exact = Double(image.height * best.columns) / Double(best.rows)
            kept.width = max(Int(exact.rounded()), 1)
        } else {
            let exact = Double(image.width * best.rows) / Double(best.columns)
            kept.height = max(Int(exact.rounded()), 1)
        }
        cropRect = CGRect(x: (image.width - kept.width) / 2, y: (image.height - kept.height) / 2,
                          width: kept.width, height: kept.height)
        trimmedFraction = 1 - Double(kept.width * kept.height) / Double(image.width * image.height)
        super.init()
    }

    /// The kept part of `image`, still at the image's own scale.
    func cropped(_ image: CGImage) -> CGImage? {
        trimmedFraction == 0 ? image : image.cropping(to: cropRect)
    }
}
