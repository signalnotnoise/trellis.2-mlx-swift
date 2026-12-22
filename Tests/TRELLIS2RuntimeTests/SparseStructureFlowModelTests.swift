import MLX
import XCTest
@testable import TRELLIS2Runtime

final class SparseStructureFlowModelTests: XCTestCase {
    typealias Flow = SparseStructureFlowModel

    func testProductionParameterLayoutMatchesHeader() throws {
        let fixture = try FixtureLoader.data(named: "sparse-flow-shapes.json")
        let template = try JSONDecoder().decode([String: [Int]].self, from: fixture)
        var expected = template
        for (key, shape) in template where key.hasPrefix("blocks.0.") {
            for index in 1..<30 {
                expected[key.replacingOccurrences(of: "blocks.0.", with: "blocks.\(index).")] = shape
            }
        }
        let parameters = Flow().parameters().flattened()
        XCTAssertEqual(parameters.count, 640)
        for (key, parameter) in parameters {
            let name = Flow.sourceKey(key)
            XCTAssertEqual(expected.removeValue(forKey: name), parameter.shape, name)
        }
        XCTAssertTrue(expected.isEmpty)
    }

    func testFeedForwardGELURoundsOnlyAfterFloat32Approximation() {
        let values: [Float] = [-3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 2, 3]
        let expected = values.map { x in
            let phase = sqrt(2 / Float.pi) * (x + 0.044715 * x * x * x)
            return 0.5 * x * (1 + tanh(phase))
        }
        let result = Flow.Block.activation(MLXArray(values).asType(.bfloat16))
        XCTAssertEqual(result.dtype, .bfloat16)
        XCTAssertEqual(result.asArray(Float.self), MLXArray(expected).asType(.bfloat16).asArray(Float.self))
    }

    func testRotaryAxisOrderAndPadding() {
        let rotation = Flow.Rotation(.init(resolution: 2, width: 8, heads: 1))
        let input = MLXArray(Array(repeating: [Float(1), 0, 1, 0, 1, 0, 1, 0], count: 8)
            .flatMap { $0 }, [1, 8, 1, 8])
        let result = rotation.apply(input).asArray(Float.self)
        for i in 0..<8 {
            for (j, angle) in [i / 4, i / 2 % 2, i % 2, 0].enumerated() {
                XCTAssertEqual(result[8 * i + 2 * j], cos(Float(angle)), accuracy: 0.00001)
                XCTAssertEqual(result[8 * i + 2 * j + 1], sin(Float(angle)), accuracy: 0.00001)
            }
        }
    }

    func testReducedFlowWithStrictWeights() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = Flow(.init(resolution: 2, width: 16, heads: 2, hidden: 32, depth: 1, context: 4))
        var weights: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            let data = (0..<value.size).map { Float(($0 * 7 + key.count) % 23 - 11) / 32 }
            weights[Flow.sourceKey(key)] = MLXArray(data, value.shape).asType(.bfloat16)
        }
        try save(arrays: weights, url: url)
        try model.load(from: url)
        let noise = MLXArray((0..<64).map { Float($0 % 13) / 8 }, [1, 2, 2, 2, 8])
        let context = MLXArray([Float(1), 2, 3, 4, -1, 0, 1, 2], [1, 2, 4])
        var p = SamplerParameters.sparseStructure
        p.steps = 2
        let sampled = try model.sample(noise: noise, context: context, parameters: p)
        XCTAssertEqual(sampled.shape, noise.shape)
        XCTAssertEqual(sampled.dtype, .float32)
        let values = sampled.asArray(Float.self)
        // Independent NumPy reference with BF16 rounding at layer boundaries.
        // Compare across the entire grid, allowing fused kernel differences.
        let reference: [Float] = [
            1.729744, 1.807556, -1.452632, 0.082006, 2.269626, 1.499611, -0.113952, -1.632163,
            2.279452, 0.886728, -0.132862, 1.053972, 2.890717, 1.057913, -0.288252, -1.178975,
            1.905344, 1.935020, -1.246967, 0.267759, 2.386168, 1.725168, 0.184492, -1.424977,
            2.170659, 1.006136, -1.005857, 0.207119, 2.071241, 1.579710, 0.338178, -1.249753,
            2.141302, 1.789152, -1.125378, 0.504108, 2.745984, 2.284133, 0.709910, -2.090920,
            1.811149, 1.894698, -1.414362, 0.110007, 2.311337, 1.571564, -0.033635, -1.592552,
            2.115826, -0.181078, -0.599920, 1.294998, 2.683111, 1.923420, 0.782757, -1.569268,
            1.948430, 1.880658, -1.161160, 0.332756, 2.436234, 1.813583, 0.331412, -1.335802,
        ]
        let squaredErrors = zip(values, reference).map { ($0 - $1) * ($0 - $1) }
        XCTAssertLessThan(sqrt(squaredErrors.reduce(0, +) / Float(values.count)), 0.06)
        XCTAssertTrue(values.allSatisfy(\.isFinite))
        let blank = try model.sample(noise: noise, context: .zeros(context.shape), parameters: p)
        XCTAssertNotEqual(values, blank.asArray(Float.self))

        for promote in [false, true] {
            let diagnostic = Flow(model.dimensions)
            try diagnostic.load(from: url, promoteForDiagnostics: promote)
            XCTAssertEqual(diagnostic.input.weight.dtype, promote ? .float32 : .bfloat16)
            let trace = diagnostic.finalBlockTrace(state: noise, context: context)
            XCTAssertEqual(Set(trace.keys), ["input", "modulation", "block_0_self", "block_0_cross", "block_0", "velocity"])
            XCTAssertEqual(trace["modulation"]?.shape, [1, 96])
            XCTAssertEqual(trace["block_0"]?.shape, [1, 8, 16])
            XCTAssertEqual(trace["velocity"]?.shape, noise.shape)
            for value in trace.values {
                XCTAssertEqual(value.dtype, .float32)
                XCTAssertTrue(value.asArray(Float.self).allSatisfy(\.isFinite))
            }
        }

        for bad: MLXArray? in [nil, .zeros([8], dtype: .float16), .zeros([7], dtype: .bfloat16)] {
            var invalid = weights
            invalid["out_layer.bias"] = bad
            try save(arrays: invalid, url: url)
            XCTAssertThrowsError(try model.load(from: url))
            XCTAssertThrowsError(try model.load(from: url, promoteForDiagnostics: true))
        }
        weights["unexpected"] = .zeros([8], dtype: .bfloat16)
        try save(arrays: weights, url: url)
        XCTAssertThrowsError(try model.load(from: url))
    }

    func testHostInputsUseConcreteTokenCounts() throws {
        let noise = [Float](repeating: 0, count: 16 * 16 * 16 * 8)
        for count in [1, 1029] {
            var tokens = [Float](repeating: 0, count: count * 1024)
            tokens[0] = 0.5
            tokens[tokens.count - 1] = -1
            let inputs = try SparseStructureStage.flowInputs(noise: noise, conditioning: tokens)
            XCTAssertEqual(inputs.noise.shape, [1, 16, 16, 16, 8])
            XCTAssertEqual(inputs.context.shape, [1, count, 1024])
            XCTAssertEqual(inputs.context.asArray(Float.self), tokens)
        }
    }

    func testMalformedTokensRejectedBeforeLoading() {
        XCTAssertThrowsError(try SparseStructureStage.sample(
            noise: Array(repeating: 0, count: 32768), conditioning: [1],
            checkpoint: URL(fileURLWithPath: "/missing.safetensors"))
        ) { error in
            guard case TRELLIS2Error.invalidConfiguration = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
    }
}
