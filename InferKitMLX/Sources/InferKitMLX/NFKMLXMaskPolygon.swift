//
//  NFKMLXMaskPolygon.swift
//  InferKitMLX
//
//  The polygon refinement of a binary mask as MIDI-3D's grounded segmentation runs it with OpenCV: the external
//  borders `findContours` traces (`RETR_EXTERNAL`, `CHAIN_APPROX_SIMPLE`), the one `contourArea` ranks largest,
//  and that polygon filled as `fillPoly` fills it.
//

import Foundation

/// The polygon refinement of a binary mask: its largest external border, filled.
///
/// @discussion
/// - Borders follow Suzuki and Abe's border following over the mask framed by background, 8-connected, with
///   only the outer borders of components that no other component encloses.
/// - A border keeps the pixels where its step direction changes, starting with its first pixel in raster
///   order. The borders are listed last found first.
/// - The largest border is the first of greatest area, by the shoelace formula.
/// - The fill draws each polygon edge as an 8-connected line, then fills each row between pairs of
///   non-horizontal edges by the even-odd rule, an edge covering the rows from its upper end to just above its
///   lower end, its column stepping in 16.16 fixed point.
enum NFKMLXMaskPolygon {
    /// A pixel position, `x` across and `y` down.
    struct Point: Equatable, Hashable {
        var x: Int
        var y: Int
    }

    /// The eight neighbor steps, counterclockwise on screen from the right.
    static let steps: [(x: Int, y: Int)] = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)]

    /// The polygon refinement of a `width` × `height` mask: 255 inside the filled largest border, 0 elsewhere;
    /// nil where the mask has no set pixel.
    static func refined(_ mask: [UInt8], width: Int, height: Int) -> [UInt8]? {
        guard let polygon = largest(externalBorders(mask, width: width, height: height)) else {
            return nil
        }
        return filled(polygon, width: width, height: height)
    }

    /// The outer borders of the mask's top-level components, each as its direction-change pixels, last found first.
    static func externalBorders(_ mask: [UInt8], width: Int, height: Int) -> [[Point]] {
        guard width > 0, height > 0 else {
            return []
        }
        let stride = width + 2
        var plane = [Int8](repeating: 0, count: stride * (height + 2))
        for y in 0 ..< height {
            for x in 0 ..< width where mask[y * width + x] != 0 {
                plane[(y + 1) * stride + x + 1] = 1
            }
        }
        var borders = [[Point]]()
        for y in 1 ... height {
            var previous: Int8 = 0
            var lastMark: Int8 = 0
            for x in 1 ... width {
                let index = y * stride + x
                let value = plane[index]
                guard value != previous else {
                    continue
                }
                previous = value
                if value == 1, plane[index - 1] == 0, lastMark <= 0 {
                    borders.append(traced(&plane, stride: stride, start: index))
                } else if value != 0, value != 1 {
                    lastMark = value
                }
            }
        }
        return borders.reversed()
    }

    /// The marks a traced pixel takes: `inner` where its right neighbor is set or unexamined, `right` where the
    /// trace examined its background right neighbor. Any value other than 0 and 1 is a mark.
    static let innerMark: Int8 = 2
    static let rightMark: Int8 = -2

    /// The outer border from `start`, the first pixel of a component in raster order, marking its pixels.
    static func traced(_ plane: inout [Int8], stride: Int, start: Int) -> [Point] {
        let offsets = steps.map { $0.y * stride + $0.x }
        func point(_ index: Int) -> Point { Point(x: index % stride - 1, y: index / stride - 1) }

        var first = -1
        for turn in 1 ... 8 where plane[start + offsets[(4 - turn + 8) % 8]] != 0 {
            first = (4 - turn + 8) % 8
            break
        }
        guard first >= 0 else {
            plane[start] = rightMark
            return [point(start)]
        }
        let last = start + offsets[first]
        var current = start, incoming = first, previousStep = -1
        var points = [Point]()
        while true {
            var direction = incoming, rightExamined = false, next = current
            for _ in 0 ..< 8 {
                direction = (direction + 1) % 8
                next = current + offsets[direction]
                if plane[next] != 0 {
                    break
                }
                if direction == 0 {
                    rightExamined = true
                }
            }
            if rightExamined {
                plane[current] = rightMark
            } else if plane[current] == 1 {
                plane[current] = innerMark
            }
            if direction != previousStep {
                points.append(point(current))
                previousStep = direction
            }
            if next == start, current == last {
                return points
            }
            incoming = (direction + 4) % 8
            current = next
        }
    }

    /// Twice the polygon's area by the shoelace formula, exact.
    static func doubledArea(_ polygon: [Point]) -> Int {
        guard var previous = polygon.last else {
            return 0
        }
        var sum = 0
        for point in polygon {
            sum += previous.x * point.y - previous.y * point.x
            previous = point
        }
        return abs(sum)
    }

    /// The first border of greatest area; nil for none.
    static func largest(_ borders: [[Point]]) -> [Point]? {
        var best: [Point]?, bestArea = -1
        for border in borders {
            let area = doubledArea(border)
            if area > bestArea {
                best = border
                bestArea = area
            }
        }
        return best
    }

    /// The polygon filled into a `width` × `height` plane of 0 and 255. Each edge of a traced border steps along
    /// one of the eight neighbor directions.
    static func filled(_ polygon: [Point], width: Int, height: Int) -> [UInt8] {
        var plane = [UInt8](repeating: 0, count: width * height)
        func set(_ x: Int, _ y: Int) {
            if x >= 0, x < width, y >= 0, y < height {
                plane[y * width + x] = 255
            }
        }
        struct Edge {
            let top: Int
            let bottom: Int
            let x: Int
            let step: Int
        }
        let shift = 16
        var edges = [Edge]()
        for (index, from) in polygon.enumerated() {
            let to = polygon[(index + 1) % polygon.count]
            let (dx, dy) = (to.x - from.x, to.y - from.y)
            let length = max(abs(dx), abs(dy))
            precondition(dx == 0 || dy == 0 || abs(dx) == abs(dy), "a traced border's edge steps along a neighbor direction")
            for t in 0 ... length {
                set(from.x + (length == 0 ? 0 : dx / length * t), from.y + (length == 0 ? 0 : dy / length * t))
            }
            if dy != 0 {
                let (upper, lower) = dy > 0 ? (from, to) : (to, from)
                edges.append(Edge(top: upper.y, bottom: lower.y, x: upper.x << shift,
                                  step: ((lower.x - upper.x) << shift) / (lower.y - upper.y)))
            }
        }
        guard edges.count >= 2, let first = edges.map(\.top).min(), let end = edges.map(\.bottom).max() else {
            return plane
        }
        for y in max(first, 0) ..< min(end, height) {
            let crossings = edges.filter { $0.top <= y && y < $0.bottom }.map { $0.x + (y - $0.top) * $0.step }.sorted()
            for pair in Swift.stride(from: 0, to: crossings.count - 1, by: 2) {
                let (left, right) = (crossings[pair] >> shift, crossings[pair + 1] >> shift)
                guard left < width, right >= 0 else {
                    continue
                }
                for x in max(left, 0) ... min(right, width - 1) {
                    plane[y * width + x] = 255
                }
            }
        }
        return plane
    }
}
