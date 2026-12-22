import MLX
import XCTest
@testable import TRELLIS2Runtime

final class DINOv3ConditionerTests: XCTestCase {
    func testRotaryPatchCentersAndUnchangedPrefix() {
        let rotation = DINOv3Conditioner.Rotation(rows: 2, columns: 4, prefix: 2, headWidth: 4)
        let input = MLXArray(Array(repeating: [Float(1), 1, 0, 0], count: 10).flatMap { $0 }, [1, 1, 10, 4])
        let output = rotation.apply(input).asArray(Float.self)
        XCTAssertEqual(Array(output.prefix(8)), [1, 1, 0, 0, 1, 1, 0, 0])
        // First center is (-0.5, -0.75) in normalized row-column order.
        XCTAssertEqual(output[8], -1, accuracy: 1e-5)
        XCTAssertEqual(output[9], 0, accuracy: 1e-5)
        XCTAssertEqual(output[10], 0, accuracy: 1e-5)
        XCTAssertEqual(output[11], 1, accuracy: 1e-5)
    }

    func testStrictTransformerLayoutAndUnlearnedFinalNormalization() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = DINOv3Conditioner(.init(width: 8, depth: 1, heads: 2, patch: 2, registers: 1))
        let token = MLXArray([Float(-1), 1, -1, 1, -1, 1, -1, 1], [1, 1, 8])
        var tensors: [String: MLXArray] = [
            "embeddings.cls_token": token, "embeddings.register_tokens": -token,
            "embeddings.mask_token": .zeros([1, 1, 8]),
            "embeddings.patch_embeddings.weight": .ones([8, 3, 2, 2], dtype: .float16),
            "embeddings.patch_embeddings.bias": token.reshaped([8]),
            "norm.weight": .zeros([8]), "norm.bias": .ones([8]),
        ]
        for name in ["norm1", "norm2"] {
            tensors["layer.0.\(name).weight"] = .ones([8])
            tensors["layer.0.\(name).bias"] = .zeros([8])
        }
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors["layer.0.attention.\(name).weight"] = .ones([8, 8])
            if name != "k_proj" { tensors["layer.0.attention.\(name).bias"] = .zeros([8]) }
        }
        tensors["layer.0.layer_scale1.lambda1"] = .ones([8])
        tensors["layer.0.layer_scale2.lambda1"] = .ones([8])
        tensors["layer.0.mlp.up_proj.weight"] = .zeros([32, 8])
        tensors["layer.0.mlp.up_proj.bias"] = .zeros([32])
        tensors["layer.0.mlp.down_proj.weight"] = .zeros([8, 32])
        tensors["layer.0.mlp.down_proj.bias"] = .zeros([8])
        try save(arrays: tensors, url: url)
        try model.load(from: url)
        let features = model.features(.ones([1, 4, 4, 3]))
        XCTAssertEqual(features.shape, [1, 6, 8])
        XCTAssertEqual(features.dtype, .float32)
        for (index, value) in features.asArray(Float.self).enumerated() {
            let expected: Float = index.isMultiple(of: 2) ? -1 : 1
            XCTAssertEqual(value, index / 8 == 1 ? -expected : expected, accuracy: 1e-4)
        }
        for invalid: MLXArray? in [nil, .zeros([1]), MLXArray([Int32](repeating: 0, count: 8))] {
            var bad = tensors
            bad["norm.weight"] = invalid
            try save(arrays: bad, url: url)
            XCTAssertThrowsError(try model.load(from: url))
        }
        tensors["layer.0.attention.k_proj.bias"] = .zeros([8])
        try save(arrays: tensors, url: url)
        XCTAssertThrowsError(try model.load(from: url))
    }
}
