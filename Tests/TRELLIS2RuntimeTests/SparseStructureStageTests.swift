import FLiToRuntime
import MLX
import XCTest
@testable import TRELLIS2Runtime

final class SparseStructureStageTests: XCTestCase {
    func testThresholdPoolingAndAxisOrder() throws {
        var values = [Float](repeating: -1, count: 64 * 64 * 64)
        values[0] = 0
        values[(2 * 64 + 4) * 64 + 6] = 1
        values[(3 * 64 + 5) * 64 + 7] = 2
        let logits = MLXArray(values, [1, 64, 64, 64, 1]).asType(.float16)
        XCTAssertEqual(try SparseStructureStage.coordinates(logits: logits, resolution: 64).coordinates, [
            SparseCoordinate(batch: 0, x: 2, y: 4, z: 6),
            SparseCoordinate(batch: 0, x: 3, y: 5, z: 7),
        ])
        XCTAssertEqual(try SparseStructureStage.coordinates(logits: logits, resolution: 32).coordinates,
                       [SparseCoordinate(batch: 0, x: 1, y: 2, z: 3)])
        values[0] = .nan
        XCTAssertThrowsError(try SparseStructureStage.coordinates(
            logits: MLXArray(values, logits.shape), resolution: 32))
    }

    func testStrictLoadAndSmallDecoderForward() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let config = SparseStructureDecoderConfiguration(
            numResBlocks: 1, numResBlocksMiddle: 1, channels: [4, 2], voxelResolution: 4)
        let model = SparseStructureDecoder(config: config)
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            .mapValues { MLXArray.zeros($0.shape, dtype: .float16) }
        weights["out_conv.bias"] = MLXArray.ones([1], dtype: .float16)
        try save(arrays: weights, url: url)
        let loaded = try SparseStructureStage.load(checkpoint: url, config: config)
        let result = loaded(MLXArray.zeros([1, 2, 2, 2, 8], dtype: .float16))
        XCTAssertEqual(result.shape, [1, 4, 4, 4, 1])
        XCTAssertEqual(result.asArray(Float.self), [Float](repeating: 1, count: 64))

        for replacement: MLXArray? in [nil, MLXArray.zeros([2], dtype: .float16), MLXArray.zeros([1])] {
            var invalid = weights
            invalid["out_conv.bias"] = replacement
            try reject(invalid, url: url, config: config)
        }
        var mixed = weights
        for (key, tensor) in weights where key.hasPrefix("input_layer.") || key.hasPrefix("out_")
            || key.contains(".norm1.") || key.contains(".norm2.") {
            mixed[key] = tensor.asType(.float32)
        }
        mixed["out_conv.bias"] = MLXArray([Float(1.0001)])
        try save(arrays: mixed, url: url)
        let decoder = try SparseStructureStage.load(checkpoint: url, config: config)
        let logits = SparseStructureStage.forward(decoder, input: MLXArray.zeros([1, 2, 2, 2, 8]))
        XCTAssertEqual(logits.dtype, .float32)
        XCTAssertEqual(logits.asArray(Float.self), [Float](repeating: 1.0001, count: 64))
        mixed["blocks.0.conv1.bias"] = MLXArray.zeros([4])
        try reject(mixed, url: url, config: config)

        weights["unexpected"] = MLXArray.zeros([1], dtype: .float16)
        try reject(weights, url: url, config: config)
    }

    private func reject(_ weights: [String: MLXArray], url: URL,
                        config: SparseStructureDecoderConfiguration) throws {
        try save(arrays: weights, url: url)
        XCTAssertThrowsError(try SparseStructureStage.load(checkpoint: url, config: config)) { error in
            guard case TRELLIS2Error.incompatibleWeights = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
    }
}
