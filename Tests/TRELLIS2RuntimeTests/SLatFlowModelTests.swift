import MLX
import XCTest
@testable import TRELLIS2Runtime

final class SLatFlowModelTests: XCTestCase {
    private typealias Flow = SLatFlowModel
    private typealias Rotation = SparseStructureFlowModel.Rotation

    private func writeDeterministicWeights(
        for model: Flow, to url: URL
    ) throws -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            let data: [Float] = (0..<value.size).map { (i: Int) -> Float in
                let v: Int = ((i * 7 + key.count) % 23) - 11
                return Float(v) / 32.0
            }
            weights[Flow.sourceKey(key)] = MLXArray(data, value.shape).asType(.bfloat16)
        }
        try save(arrays: weights, url: url)
        return weights
    }

    func testProductionParameterLayoutMatchesHeader() throws {
        let fixture = try FixtureLoader.data(named: "shape-slat-flow-shapes.json")
        let template = try JSONDecoder().decode([String: [Int]].self, from: fixture)
        var expected = template
        for (key, shape) in template where key.hasPrefix("blocks.0.") {
            for index in 1..<30 {
                expected[key.replacingOccurrences(of: "blocks.0.", with: "blocks.\(index).")] = shape
            }
        }
        let shapeParams = Flow(.shape).parameters().flattened()
        XCTAssertEqual(shapeParams.count, 640)
        for (key, parameter) in shapeParams {
            let name = Flow.sourceKey(key)
            XCTAssertEqual(expected.removeValue(forKey: name), parameter.shape, name)
        }
        XCTAssertTrue(expected.isEmpty)

        let texParams = Dictionary(uniqueKeysWithValues: Flow(.texture).parameters().flattened())
        XCTAssertEqual(texParams.count, 640)
        XCTAssertEqual(texParams["input.weight"]?.shape, [1536, 64])
        XCTAssertEqual(texParams["output.weight"]?.shape, [32, 1536])
    }

    func testSparseRotaryMatchesDenseGridAndArbitraryCoordinates() {
        let r = 16
        var dense: [SparseCoordinate] = []
        dense.reserveCapacity(r * r * r)
        for i in 0..<(r * r * r) {
            dense.append(SparseCoordinate(
                batch: 0, x: Int32(i / (r * r)), y: Int32(i / r % r), z: Int32(i % r)))
        }
        let expected = Rotation(.init())
        let actual = Rotation(coordinates: dense, headWidth: 128)
        XCTAssertEqual(actual.cosine.shape, expected.cosine.shape)
        XCTAssertEqual(actual.sine.shape, expected.sine.shape)
        let cosDiff = max(abs(actual.cosine - expected.cosine)).item(Float.self)
        let sinDiff = max(abs(actual.sine - expected.sine)).item(Float.self)
        XCTAssertLessThan(cosDiff, 1e-6)
        XCTAssertLessThan(sinDiff, 1e-6)

        let sparseCoords = [
            SparseCoordinate(batch: 0, x: 0, y: 5, z: 31),
            SparseCoordinate(batch: 0, x: 63, y: 12, z: 7),
        ]
        let sparseRotation = Rotation(coordinates: sparseCoords, headWidth: 8)
        let input = MLXArray(Array(repeating: [Float(1), 0, 1, 0, 1, 0, 1, 0], count: 2)
            .flatMap { $0 }, [1, 2, 1, 8])
        let rotated = sparseRotation.apply(input).asArray(Float.self)
        for (i, coord) in sparseCoords.enumerated() {
            for (j, angle) in [coord.x, coord.y, coord.z, 0].enumerated() {
                XCTAssertEqual(rotated[8 * i + 2 * j], cos(Float(angle)), accuracy: 1e-5)
                XCTAssertEqual(rotated[8 * i + 2 * j + 1], sin(Float(angle)), accuracy: 1e-5)
            }
        }
    }

    func testReducedShapeSLatFlowMatchesIndependentReference() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = Flow(.init(inChannels: 4, outChannels: 4, width: 16, heads: 2, hidden: 32, depth: 1, context: 4))
        _ = try writeDeterministicWeights(for: model, to: url)
        try model.load(from: url)

        let coords = [
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 3),
            SparseCoordinate(batch: 0, x: 4, y: 0, z: 7),
            SparseCoordinate(batch: 0, x: 15, y: 8, z: 2),
            SparseCoordinate(batch: 0, x: 31, y: 17, z: 29),
        ]
        let noiseValues: [Float] = (0..<20).map { (i: Int) -> Float in
            let v: Int = ((i * 5 + 3) % 13) - 6
            return Float(v) / 4.0
        }
        let noise = MLXArray(noiseValues, [1, 5, 4])
        let context = MLXArray([Float(1), 2, 3, 4, -1, 0, 1, 2], [1, 2, 4])
        var p = SamplerParameters.shapeSLat
        p.steps = 4
        let sampled = try model.sample(coordinates: coords, noise: noise, context: context, parameters: p)
        XCTAssertEqual(sampled.shape, [1, 5, 4])
        XCTAssertEqual(sampled.dtype, .float32)
        let values = sampled.asArray(Float.self)
        XCTAssertTrue(values.allSatisfy(\.isFinite))

        let reference: [Float] = [
            -0.238025, -1.174098, -1.701438, -0.653570,
             0.298152, -1.864218, -0.657895,  0.996927,
            -0.024892, -1.016955, -1.494110, -0.453993,
             1.265640, -1.329997, -0.249838, -1.374430,
             0.162330, -0.831581, -1.294805, -0.254438,
        ]
        let mse = zip(values, reference).map { ($0 - $1) * ($0 - $1) }.reduce(0, +) / Float(values.count)
        XCTAssertLessThan(sqrt(mse), 0.05)

        let blank = try model.sample(coordinates: coords, noise: noise, context: .zeros(context.shape), parameters: p)
        XCTAssertNotEqual(values, blank.asArray(Float.self))
    }

    func testConcatConditioningForTextureFlowDimensions() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = Flow(.init(inChannels: 8, outChannels: 4, width: 16, heads: 2, hidden: 32, depth: 1, context: 4))
        _ = try writeDeterministicWeights(for: model, to: url)
        try model.load(from: url)

        let coords = [
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 3),
            SparseCoordinate(batch: 0, x: 4, y: 0, z: 7),
            SparseCoordinate(batch: 0, x: 15, y: 8, z: 2),
            SparseCoordinate(batch: 0, x: 31, y: 17, z: 29),
        ]
        let noiseValues: [Float] = (0..<20).map { (i: Int) -> Float in
            let v: Int = (i % 7) - 3
            return Float(v) / 4.0
        }
        let noise = MLXArray(noiseValues, [1, 5, 4])
        let context = MLXArray([Float(1), 2, 3, 4, -1, 0, 1, 2], [1, 2, 4])
        let concatAValues: [Float] = (0..<20).map { (i: Int) -> Float in
            let v: Int = i % 5
            return Float(v) / 4.0
        }
        let concatA = MLXArray(concatAValues, [1, 5, 4])
        let concatBValues: [Float] = (0..<20).map { (i: Int) -> Float in
            let v: Int = (i + 2) % 5
            return Float(v) / 4.0 - 0.5
        }
        let concatB = MLXArray(concatBValues, [1, 5, 4])
        var p = SamplerParameters.texSLat
        p.steps = 2

        let outA = try model.sample(coordinates: coords, noise: noise, context: context,
                                    concatConditioning: concatA, parameters: p)
        let outB = try model.sample(coordinates: coords, noise: noise, context: context,
                                    concatConditioning: concatB, parameters: p)
        XCTAssertEqual(outA.shape, [1, 5, 4])
        XCTAssertEqual(outA.dtype, .float32)
        XCTAssertTrue(outA.asArray(Float.self).allSatisfy(\.isFinite))
        XCTAssertNotEqual(outA.asArray(Float.self), outB.asArray(Float.self))

        for badConcat: MLXArray? in [nil, MLXArray.zeros([1, 5, 2])] {
            XCTAssertThrowsError(try model.sample(
                coordinates: coords, noise: noise, context: context,
                concatConditioning: badConcat, parameters: p)
            ) { error in
                guard case TRELLIS2Error.invalidConfiguration = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
            }
        }
    }

    func testStrictWeightAndInputValidation() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let model = Flow(.init(inChannels: 4, outChannels: 4, width: 16, heads: 2, hidden: 32, depth: 1, context: 4))
        var weights = try writeDeterministicWeights(for: model, to: url)
        try model.load(from: url)

        let coords = [SparseCoordinate(batch: 0, x: 1, y: 2, z: 3)]
        let noise = MLXArray.zeros([1, 1, 4])
        let context = MLXArray.zeros([1, 2, 4])
        var p = SamplerParameters.shapeSLat
        p.steps = 1

        let invalidCalls: [() throws -> MLXArray] = [
            { try model.sample(coordinates: [], noise: .zeros([1, 0, 4]), context: context, parameters: p) },
            { try model.sample(coordinates: [SparseCoordinate(batch: 1, x: 0, y: 0, z: 0)], noise: noise, context: context, parameters: p) },
            { try model.sample(coordinates: coords, noise: .zeros([1, 2, 4]), context: context, parameters: p) },
            { try model.sample(coordinates: coords, noise: noise, context: .zeros([1, 2, 3]), parameters: p) },
            { try model.sample(coordinates: coords, noise: noise, context: context, concatConditioning: noise, parameters: p) },
        ]
        for call in invalidCalls {
            XCTAssertThrowsError(try call()) { error in
                guard case TRELLIS2Error.invalidConfiguration = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
            }
        }

        for bad: MLXArray? in [nil, .zeros([4], dtype: .float16), .zeros([3], dtype: .bfloat16)] {
            var invalid = weights
            invalid["out_layer.bias"] = bad
            try save(arrays: invalid, url: url)
            XCTAssertThrowsError(try model.load(from: url)) { error in
                guard case TRELLIS2Error.incompatibleWeights = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
            }
        }
        weights["unexpected"] = .zeros([4], dtype: .bfloat16)
        try save(arrays: weights, url: url)
        XCTAssertThrowsError(try model.load(from: url)) { error in
            guard case TRELLIS2Error.incompatibleWeights = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
    }
}
