import FLiToRuntime
import CoreGraphics
import MLX
import XCTest
@testable import TRELLIS2Runtime

final class ConditioningImageTests: XCTestCase {
    private func image(width: Int = 8, height: Int = 8, alpha: CGFloat = 1,
                       rect: CGRect? = nil) throws -> CGImage {
        let context = try XCTUnwrap(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 4 * width,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(red: 1, green: 0, blue: 0, alpha: alpha)
        context.fill(rect ?? CGRect(x: 0, y: 0, width: width, height: height))
        return try XCTUnwrap(context.makeImage())
    }

    func testAlphaCropAndNormalization() throws {
        let source = try image(rect: CGRect(x: 1, y: 2, width: 5, height: 5))
        let crop = try ConditioningImage(source).foreground()
        XCTAssertEqual(crop.width, 4)
        XCTAssertEqual(crop.height, 4)
        let pixels = try ConditioningImage.prepare(source) { _ in
            XCTFail("Existing alpha should bypass background removal")
            return source
        }
        XCTAssertEqual(pixels.shape, [1, 512, 512, 3])
        XCTAssertEqual(pixels.dtype, .float32)
        let values = pixels.asArray(Float.self)
        XCTAssertEqual(values[0], (1 - 0.485) / 0.229, accuracy: 1e-5)
        XCTAssertEqual(values[1], -0.456 / 0.224, accuracy: 1e-5)
        XCTAssertEqual(values[2], -0.406 / 0.225, accuracy: 1e-5)
    }

    func testOpaqueInputRequiresCutoutAtBoundedSize() throws {
        let source = try image(width: 2048, height: 512)
        XCTAssertThrowsError(try ConditioningImage.prepare(source, removeBackground: nil)) {
            XCTAssertEqual($0 as? TRELLIS2Error, .notYetImplemented(stage: .rembg))
        }
        let cutout = try image(width: 1024, height: 256, rect: CGRect(x: 0, y: 0, width: 80, height: 40))
        let pixels = try ConditioningImage.prepare(source) { input in
            XCTAssertEqual(input.width, 1024)
            XCTAssertEqual(input.height, 256)
            return cutout
        }
        XCTAssertEqual(pixels.shape, [1, 512, 512, 3])
        XCTAssertThrowsError(try ConditioningImage.prepare(source) { $0 })
        XCTAssertThrowsError(try ConditioningImage.prepare(source) { _ in source })
    }

    func testEmptyAndLowAlphaAreRejected() throws {
        for alpha: CGFloat in [0, 0.8] {
            XCTAssertThrowsError(try ConditioningImage.prepare(image(alpha: alpha), removeBackground: nil)) {
                guard case TRELLIS2Error.invalidImage = $0 else { return XCTFail("Unexpected error: \($0)") }
            }
        }
    }

    func testImageToCoordinatesWithReducedCheckpoints() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let visionURL = root.appendingPathComponent("vision.safetensors")
        let flowURL = root.appendingPathComponent("flow.safetensors")
        let decoderURL = root.appendingPathComponent("decoder.safetensors")
        let vision = DINOv3Conditioner.Dimensions(width: 8, depth: 1, heads: 2, patch: 32, registers: 1)
        let flow = SparseStructureFlowModel.Dimensions(
            resolution: 4, width: 8, heads: 1, hidden: 16, depth: 1, context: 8)
        let decoder = SparseStructureDecoderConfiguration(
            numResBlocks: 0, numResBlocksMiddle: 0, channels: [4, 4, 4, 4, 4])

        var tensors: [String: MLXArray] = [:]
        for (name, value) in DINOv3Conditioner(vision).parameters().flattened() {
            let shape = name == "patch.proj.weight" ? [8, 3, 32, 32] : value.shape
            tensors[DINOv3Conditioner.sourceKey(name)] = .zeros(shape)
        }
        try save(arrays: tensors, url: visionURL)
        tensors.removeAll()
        for (name, value) in SparseStructureFlowModel(flow).parameters().flattened() {
            tensors[SparseStructureFlowModel.sourceKey(name)] = .zeros(value.shape, dtype: .bfloat16)
        }
        try save(arrays: tensors, url: flowURL)
        tensors.removeAll()
        for (name, value) in SparseStructureDecoder(config: decoder).parameters().flattened() {
            tensors[name] = .zeros(value.shape, dtype: .float16)
        }
        tensors["out_conv.bias"] = .ones([1], dtype: .float16)
        try save(arrays: tensors, url: decoderURL)
        var config = TRELLIS2Configuration.upstreamDefault
        config.sparseStructureSampler.steps = 1
        let result = try SparseStructureStage.coordinates(
            image: image(rect: CGRect(x: 1, y: 1, width: 5, height: 5)),
            conditioner: visionURL, flow: flowURL, decoder: decoderURL,
            configuration: config, removeBackground: nil,
            visionDimensions: vision, flowDimensions: flow, decoderConfig: decoder)
        XCTAssertEqual(result.coordinates.count, 32 * 32 * 32)
        XCTAssertEqual(result.coordinates.last, SparseCoordinate(batch: 0, x: 31, y: 31, z: 31))
    }
}
