import CoreGraphics
import FLiToRuntime
import Foundation
import MLX

/// Bounded, sRGB premultiplied RGBA8 raster in top-to-bottom row order.
struct ConditioningImage {
    let width: Int
    let height: Int
    let bytes: [UInt8]
    let image: CGImage

    init(_ source: CGImage) throws {
        let scale = min(1, 1024 / Double(max(source.width, source.height)))
        let w = max(1, Int(Double(source.width) * scale))
        let h = max(1, Int(Double(source.height) * scale))
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                                      bytesPerRow: 4 * w, space: space,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                                          | CGBitmapInfo.byteOrder32Big.rawValue) else {
            throw TRELLIS2Error.invalidImage(reason: "could not allocate RGBA raster")
        }
        context.interpolationQuality = .high
        context.setBlendMode(.copy)
        context.draw(source, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let data = context.data, let rendered = context.makeImage() else {
            throw TRELLIS2Error.invalidImage(reason: "could not render image")
        }
        width = w
        height = h
        bytes = Array(UnsafeBufferPointer(start: data.assumingMemoryBound(to: UInt8.self), count: w * h * 4))
        image = rendered
    }

    var opaque: Bool {
        stride(from: 3, to: bytes.count, by: 4).allSatisfy { bytes[$0] == 255 }
    }

    static func prepare(
        _ source: CGImage, imageSize: Int = 512, removeBackground: ((CGImage) throws -> CGImage)?
    ) throws -> MLXArray {
        guard imageSize > 0, imageSize.isMultiple(of: 16) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "conditioning image size must be a positive multiple of 16")
        }
        var raster = try ConditioningImage(source)
        if raster.opaque {
            guard let removeBackground else { throw TRELLIS2Error.notYetImplemented(stage: .rembg) }
            do {
                let cutout = try removeBackground(raster.image)
                guard cutout.width == raster.width, cutout.height == raster.height else {
                    throw TRELLIS2Error.invalidImage(reason: "background removal changed image dimensions")
                }
                raster = try ConditioningImage(cutout)
                guard !raster.opaque else {
                    throw TRELLIS2Error.invalidImage(reason: "background removal returned an opaque image")
                }
            } catch is CancellationError {
                throw CancellationError()
            } catch let error as TRELLIS2Error {
                throw error
            } catch {
                throw TRELLIS2Error.invalidImage(reason: "background removal failed: \(error)")
            }
        }
        let square = try raster.foreground()
        do {
            let rgb = try FLiToImageProcessor(imageSize: imageSize, fitMode: .stretch)
                .preprocess(cgImage: square).premultipliedRGB
            let mean = MLXArray([Float(0.485), 0.456, 0.406])
            let std = MLXArray([Float(0.229), 0.224, 0.225])
            return (rgb.asType(.float32) - mean) / std
        } catch {
            throw TRELLIS2Error.invalidImage(reason: "cannot resize foreground: \(error)")
        }
    }

    /// Match the upstream alpha > 0.8 bounds and square crop. Pad beyond
    /// the source in transparent black, retaining premultiplication once.
    func foreground() throws -> CGImage {
        var left = width, right = -1, top = height, bottom = -1
        for i in 0..<(width * height) where bytes[i * 4 + 3] > 204 {
            left = min(left, i % width)
            right = max(right, i % width)
            top = min(top, i / width)
            bottom = max(bottom, i / width)
        }
        guard right >= left else { throw TRELLIS2Error.invalidImage(reason: "no foreground above alpha threshold") }
        let half = max(right - left, bottom - top) / 2
        let size = max(1, 2 * half)
        let x = Int((Double(left + right) / 2).rounded(.toNearestOrEven)) - half
        let y = Int((Double(top + bottom) / 2).rounded(.toNearestOrEven)) - half
        guard let space = image.colorSpace,
              let context = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8,
                                      bytesPerRow: 4 * size, space: space, bitmapInfo: image.bitmapInfo.rawValue)
        else { throw TRELLIS2Error.invalidImage(reason: "cannot allocate foreground crop") }
        context.clear(CGRect(x: 0, y: 0, width: size, height: size))
        context.draw(image, in: CGRect(x: -x, y: size + y - height, width: width, height: height))
        guard let result = context.makeImage() else {
            throw TRELLIS2Error.invalidImage(reason: "cannot crop foreground")
        }
        return result
    }
}
