import MLX
import MLXNN
import XCTest
@testable import TRELLIS2Runtime

final class FlexiDualGridDecoderTests: XCTestCase {
    private let reducedConfig = SparseUnetVaeDecoder.Configuration(
        outChannels: 7,
        modelChannels: [16, 8],
        latentChannels: 4,
        numBlocks: [1, 0],
        predSubdiv: true
    )

    private func writeReducedWeights(
        for decoder: SparseUnetVaeDecoder,
        to url: URL,
        overrideSubdivBias: Bool = true
    ) throws {
        var weights: [String: MLXArray] = [:]
        for (key, value) in decoder.parameters().flattened() {
            let sourceName = decoder.sourceKey(key)
            let data: [Float] = (0..<value.size).map { Float(($0 * 7 + sourceName.count) % 19 - 9) / 32 }
            weights[sourceName] = MLXArray(data, value.shape).asType(.float16)
        }
        if overrideSubdivBias {
            let biasValues: [Float] = [0.4, -0.4, 0.3, -0.5, -0.3, 0.5, -0.2, 0.2]
            weights["blocks.0.1.to_subdiv.bias"] = MLXArray(biasValues, [8]).asType(.float16)
        }
        try save(arrays: weights, url: url)
    }

    private func temporarySafetensorsURL() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension("safetensors")
    }

    func testProductionParameterLayoutMatchesShapeAndTextureHeaders() throws {
        let fixture = try FixtureLoader.data(named: "shape-decoder-shapes.json")
        let template = try JSONDecoder().decode([String: [Int]].self, from: fixture)
        let numBlocks = SparseUnetVaeDecoder.Configuration.shape.numBlocks

        var expectedShape = template
        for (stageIndex, count) in numBlocks.enumerated() where count > 1 {
            let prefix = "blocks.\(stageIndex).0."
            for (key, shape) in template where key.hasPrefix(prefix) {
                for blockIndex in 1..<count {
                    let expanded = key.replacingOccurrences(of: prefix, with: "blocks.\(stageIndex).\(blockIndex).")
                    expectedShape[expanded] = shape
                }
            }
        }

        let shapeDecoder = SparseUnetVaeDecoder(.shape)
        let shapeParams = shapeDecoder.parameters().flattened()
        XCTAssertEqual(shapeParams.count, 292)
        for (key, parameter) in shapeParams {
            let name = shapeDecoder.sourceKey(key)
            XCTAssertEqual(expectedShape.removeValue(forKey: name), parameter.shape, name)
        }
        XCTAssertTrue(expectedShape.isEmpty, "unmatched shape keys: \(expectedShape.keys.sorted())")

        var expectedTexture = template.filter { !$0.key.contains(".to_subdiv.") }
        expectedTexture["output_layer.weight"] = [6, 64]
        expectedTexture["output_layer.bias"] = [6]
        for (stageIndex, count) in numBlocks.enumerated() where count > 1 {
            let prefix = "blocks.\(stageIndex).0."
            for (key, shape) in template where key.hasPrefix(prefix) {
                for blockIndex in 1..<count {
                    let expanded = key.replacingOccurrences(of: prefix, with: "blocks.\(stageIndex).\(blockIndex).")
                    expectedTexture[expanded] = shape
                }
            }
        }

        let textureDecoder = SparseUnetVaeDecoder(.texture)
        let textureParams = textureDecoder.parameters().flattened()
        XCTAssertEqual(textureParams.count, 284)
        for (key, parameter) in textureParams {
            let name = textureDecoder.sourceKey(key)
            XCTAssertEqual(expectedTexture.removeValue(forKey: name), parameter.shape, name)
        }
        XCTAssertTrue(expectedTexture.isEmpty, "unmatched texture keys: \(expectedTexture.keys.sorted())")
    }

    func testReducedDecoderMatchesIndependentPyTorchReference() throws {
        let url = temporarySafetensorsURL()
        defer { try? FileManager.default.removeItem(at: url) }

        let decoder = SparseUnetVaeDecoder(reducedConfig)
        try writeReducedWeights(for: decoder, to: url)
        try decoder.load(from: url)

        let coordinates = [
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 2),
        ]
        let featureValues: [Float] = (0..<(coordinates.count * 4)).map { Float(($0 * 5 + 1) % 11 - 5) / 4 }
        let features = MLXArray(featureValues, [3, 4])

        let decoded = try decoder.decode(coordinates: coordinates, features: features)
        let expectedCoords = [
            SparseCoordinate(batch: 0, x: 3, y: 3, z: 2),
            SparseCoordinate(batch: 0, x: 2, y: 2, z: 3),
            SparseCoordinate(batch: 0, x: 3, y: 2, z: 3),
            SparseCoordinate(batch: 0, x: 2, y: 3, z: 3),
            SparseCoordinate(batch: 0, x: 4, y: 2, z: 2),
            SparseCoordinate(batch: 0, x: 4, y: 3, z: 2),
            SparseCoordinate(batch: 0, x: 4, y: 2, z: 3),
            SparseCoordinate(batch: 0, x: 5, y: 2, z: 3),
            SparseCoordinate(batch: 0, x: 4, y: 3, z: 3),
            SparseCoordinate(batch: 0, x: 2, y: 5, z: 4),
            SparseCoordinate(batch: 0, x: 3, y: 5, z: 4),
            SparseCoordinate(batch: 0, x: 2, y: 4, z: 5),
            SparseCoordinate(batch: 0, x: 3, y: 4, z: 5),
            SparseCoordinate(batch: 0, x: 2, y: 5, z: 5),
        ]
        XCTAssertEqual(decoded.coordinates, expectedCoords)
        XCTAssertEqual(decoded.features.shape, [14, 7])
        XCTAssertEqual(decoded.features.dtype, .float32)
        XCTAssertEqual(decoded.subdivisions.count, 1)
        XCTAssertEqual(decoded.subdivisions[0].shape, [3, 8])

        let reference: [Float] = [
             0.69047,  0.53451,  0.75326,  0.02877,  0.24752,  0.27031, -0.10469,
            -0.09050, -0.51301, -0.29426,  0.01394,  0.23269,  0.36738, -0.00762,
             0.59665,  1.00039,  1.21914,  0.52864,  0.74739,  0.13467, -0.24033,
            -0.22487, -0.83112, -0.61237, -0.28809, -0.06934,  0.06981, -0.30519,
            -0.39645, -0.79547, -0.57672, -0.09891,  0.11984,  0.29830, -0.07670,
             0.25758, -0.97022, -0.75147, -1.52807, -1.30932, -0.02888, -0.40388,
             0.03243, -1.01722, -0.79847, -0.89486, -0.67611,  0.00204, -0.37296,
             0.63023,  0.91345,  1.13220,  0.55168,  0.77043,  0.06303, -0.31197,
            -0.09619, -1.06360, -0.84485, -1.09866, -0.87991,  0.15982, -0.21518,
             0.68095, -0.67280, -0.45405, -1.43204, -1.21329, -0.16419, -0.53919,
             0.95028,  0.93698,  1.15573,  0.40632,  0.62507,  0.18386, -0.19114,
            -0.38045, -1.04945, -0.83070, -0.53417, -0.31542,  0.15547, -0.21953,
             0.79705,  0.93802,  1.15677,  0.48947,  0.70822, -0.12565, -0.50065,
             0.11815, -0.53401, -0.31526, -0.97066, -0.75191, -0.43230, -0.80730,
        ]
        let actual = decoded.features.asArray(Float.self)
        let mse = zip(actual, reference).map { ($0 - $1) * ($0 - $1) }.reduce(0, +) / Float(actual.count)
        XCTAssertLessThan(sqrt(mse), 0.01)
    }

    func testFlexiDualGridPostProcessingUpsampleAndTextureGuideSubdivisions() throws {
        let shapeURL = temporarySafetensorsURL()
        let texURL = temporarySafetensorsURL()
        defer {
            try? FileManager.default.removeItem(at: shapeURL)
            try? FileManager.default.removeItem(at: texURL)
        }

        let fdg = FlexiDualGridDecoder(configuration: reducedConfig, voxelMargin: 0.5)
        try writeReducedWeights(for: fdg.decoder, to: shapeURL)
        try fdg.load(from: shapeURL)

        let coordinates = [
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 2),
        ]
        let featureValues: [Float] = (0..<(coordinates.count * 4)).map { Float(($0 * 5 + 1) % 11 - 5) / 4 }
        let features = MLXArray(featureValues, [3, 4])

        let raw = try fdg.decoder.decode(coordinates: coordinates, features: features)
        let dualGrid = try fdg.decode(coordinates: coordinates, features: features)
        XCTAssertEqual(dualGrid.coordinates, raw.coordinates)
        XCTAssertEqual(dualGrid.vertices.shape, [14, 3])
        XCTAssertEqual(dualGrid.vertices.dtype, .float32)
        XCTAssertEqual(dualGrid.intersected.shape, [14, 3])
        XCTAssertEqual(dualGrid.intersected.dtype, .bool)
        XCTAssertEqual(dualGrid.quadLerp.shape, [14, 1])
        XCTAssertEqual(dualGrid.quadLerp.dtype, .float32)

        let rawValues = raw.features.asArray(Float.self)
        let vertices = dualGrid.vertices.asArray(Float.self)
        let intersected = dualGrid.intersected.asArray(Bool.self)
        let quadLerp = dualGrid.quadLerp.asArray(Float.self)
        for row in 0..<14 {
            for col in 0..<3 {
                let rawV = rawValues[row * 7 + col]
                let expectedV = 2.0 * (1.0 / (1.0 + exp(-rawV))) - 0.5
                XCTAssertEqual(vertices[row * 3 + col], expectedV, accuracy: 1e-5)
                XCTAssertGreaterThanOrEqual(vertices[row * 3 + col], -0.5)
                XCTAssertLessThanOrEqual(vertices[row * 3 + col], 1.5)
                XCTAssertEqual(intersected[row * 3 + col], rawValues[row * 7 + 3 + col] > 0)
            }
            let rawQ = rawValues[row * 7 + 6]
            let expectedQ = log(1.0 + exp(rawQ))
            XCTAssertEqual(quadLerp[row], expectedQ, accuracy: 1e-5)
            XCTAssertGreaterThanOrEqual(quadLerp[row], 0)
        }

        let upsampled = try fdg.upsample(coordinates: coordinates, features: features, upsampleTimes: 1)
        XCTAssertEqual(upsampled, dualGrid.coordinates)
        let identity = try fdg.upsample(coordinates: coordinates, features: features, upsampleTimes: 0)
        XCTAssertEqual(identity, coordinates)

        // Texture decoder consumes guideSubdivisions from the shape decoder.
        let texConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 6,
            modelChannels: [16, 8],
            latentChannels: 4,
            numBlocks: [1, 0],
            predSubdiv: false
        )
        let texDecoder = SparseUnetVaeDecoder(texConfig)
        try writeReducedWeights(for: texDecoder, to: texURL, overrideSubdivBias: false)
        try texDecoder.load(from: texURL)

        let texOutput = try texDecoder.decode(
            coordinates: coordinates,
            features: features,
            guideSubdivisions: dualGrid.subdivisions
        )
        XCTAssertEqual(texOutput.coordinates, dualGrid.coordinates)
        XCTAssertEqual(texOutput.features.shape, [14, 6])
        XCTAssertEqual(texOutput.features.dtype, .float32)
        XCTAssertTrue(texOutput.subdivisions.isEmpty)
        XCTAssertTrue(texOutput.features.asArray(Float.self).allSatisfy(\.isFinite))

        let boolGuide = [dualGrid.subdivisions[0] .> 0]
        let texBoolOutput = try texDecoder.decode(
            coordinates: coordinates,
            features: features,
            guideSubdivisions: boolGuide
        )
        XCTAssertEqual(texBoolOutput.coordinates, texOutput.coordinates)
        XCTAssertEqual(texBoolOutput.features.asArray(Float.self), texOutput.features.asArray(Float.self))
    }

    func testCascadeCoordinateQuantizationAndTokenBudgetStepdown() throws {
        let coords = [
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 1, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 0, y: 1, z: 0),
            SparseCoordinate(batch: 0, x: 15, y: 15, z: 15),
        ]

        // targetResolution 1024, lowResolution 32 -> scale = 64 / 32 = 2.0.
        let basic = try FlexiDualGridDecoder.quantizeCascadeCoordinates(
            coords, lowResolution: 32, targetResolution: 1024, maxNumTokens: 100
        )
        XCTAssertEqual(basic.resolution, 1024)
        XCTAssertEqual(basic.coordinates.coordinates, [
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 1, y: 3, z: 1),
            SparseCoordinate(batch: 0, x: 3, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 31, y: 31, z: 31),
        ])

        // Token budget forces stepdown from 1536 -> 1408 -> ... -> 1024 (stops at 1024).
        let stepped = try FlexiDualGridDecoder.quantizeCascadeCoordinates(
            coords, lowResolution: 32, targetResolution: 1536, maxNumTokens: 3
        )
        XCTAssertEqual(stepped.resolution, 1024)
        XCTAssertEqual(stepped.coordinates.count, 4)

        // Duplicates collapse under deduplication and allow stopping above 1024.
        let dupCoords = [
            SparseCoordinate(batch: 0, x: 2, y: 2, z: 2),
            SparseCoordinate(batch: 0, x: 2, y: 2, z: 2),
            SparseCoordinate(batch: 0, x: 3, y: 3, z: 3),
        ]
        let deduped = try FlexiDualGridDecoder.quantizeCascadeCoordinates(
            dupCoords, lowResolution: 32, targetResolution: 1280, maxNumTokens: 3
        )
        XCTAssertEqual(deduped.resolution, 1280)
        XCTAssertEqual(deduped.coordinates.count, 2)

        XCTAssertThrowsError(
            try FlexiDualGridDecoder.quantizeCascadeCoordinates(
                [], lowResolution: 32, targetResolution: 1024, maxNumTokens: 10
            )
        )
        XCTAssertThrowsError(
            try FlexiDualGridDecoder.quantizeCascadeCoordinates(
                coords, lowResolution: 32, targetResolution: 1020, maxNumTokens: 10
            )
        )
        XCTAssertThrowsError(
            try FlexiDualGridDecoder.quantizeCascadeCoordinates(
                coords, lowResolution: 0, targetResolution: 1024, maxNumTokens: 10
            )
        )
        XCTAssertThrowsError(
            try FlexiDualGridDecoder.quantizeCascadeCoordinates(
                coords, lowResolution: 32, targetResolution: 1024, maxNumTokens: 0
            )
        )
    }

    func testStrictWeightAndInputValidation() throws {
        let url = temporarySafetensorsURL()
        defer { try? FileManager.default.removeItem(at: url) }

        let decoder = SparseUnetVaeDecoder(reducedConfig)

        // Wrong extension.
        XCTAssertThrowsError(try decoder.load(from: URL(fileURLWithPath: "/tmp/not-a-checkpoint.bin")))

        // Valid baseline weights dictionary.
        var baseline: [String: MLXArray] = [:]
        for (key, value) in decoder.parameters().flattened() {
            baseline[decoder.sourceKey(key)] = MLXArray.zeros(value.shape, dtype: .float16)
        }

        // Missing key.
        var missing = baseline
        missing.removeValue(forKey: "from_latent.bias")
        try save(arrays: missing, url: url)
        XCTAssertThrowsError(try decoder.load(from: url))

        // Extra key.
        var extra = baseline
        extra["unexpected.weight"] = MLXArray.zeros([1], dtype: .float16)
        try save(arrays: extra, url: url)
        XCTAssertThrowsError(try decoder.load(from: url))

        // Wrong dtype.
        var wrongDtype = baseline
        wrongDtype["output_layer.bias"] = MLXArray.zeros([7], dtype: .float32)
        try save(arrays: wrongDtype, url: url)
        XCTAssertThrowsError(try decoder.load(from: url))

        // Wrong shape.
        var wrongShape = baseline
        wrongShape["output_layer.bias"] = MLXArray.zeros([6], dtype: .float16)
        try save(arrays: wrongShape, url: url)
        XCTAssertThrowsError(try decoder.load(from: url))

        // Valid load, then input validation.
        try save(arrays: baseline, url: url)
        try decoder.load(from: url)
        let coord = [SparseCoordinate(batch: 0, x: 1, y: 1, z: 1)]
        let validFeatures = MLXArray.zeros([1, 4])

        XCTAssertThrowsError(try decoder.decode(coordinates: [], features: MLXArray.zeros([0, 4])))
        XCTAssertThrowsError(try decoder.decode(
            coordinates: [SparseCoordinate(batch: 1, x: 1, y: 1, z: 1)], features: validFeatures
        ))
        XCTAssertThrowsError(try decoder.decode(coordinates: coord, features: MLXArray.zeros([1, 3])))
        XCTAssertThrowsError(try decoder.decode(
            coordinates: coord, features: MLXArray([Float.nan, 0, 0, 0], [1, 4])
        ))
        XCTAssertThrowsError(try decoder.decode(
            coordinates: coord, features: validFeatures, guideSubdivisions: [MLXArray.zeros([1, 8])]
        ))
        XCTAssertThrowsError(try decoder.upsample(coordinates: coord, features: validFeatures, upsampleTimes: 2))

        // Non-predicting decoder rejects missing guide subdivisions and upsample().
        let texDecoder = SparseUnetVaeDecoder(SparseUnetVaeDecoder.Configuration(
            outChannels: 6, modelChannels: [16, 8], latentChannels: 4, numBlocks: [1, 0], predSubdiv: false
        ))
        XCTAssertThrowsError(try texDecoder.decode(coordinates: coord, features: validFeatures))
        XCTAssertThrowsError(try texDecoder.decode(coordinates: coord, features: validFeatures, guideSubdivisions: []))
        XCTAssertThrowsError(try texDecoder.upsample(coordinates: coord, features: validFeatures, upsampleTimes: 1))
    }

    func testDecodeMeshMatchesExtractorAndUpsampleStopsEarly() throws {
        let url = temporarySafetensorsURL()
        defer { try? FileManager.default.removeItem(at: url) }

        let fdg = FlexiDualGridDecoder(configuration: reducedConfig, voxelMargin: 0.5)
        try writeReducedWeights(for: fdg.decoder, to: url)
        try fdg.load(from: url)

        let coordinates = [
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 2),
        ]
        let featureValues: [Float] = (0..<(coordinates.count * 4)).map { Float(($0 * 5 + 1) % 11 - 5) / 4 }
        let features = MLXArray(featureValues, [3, 4])

        let decoded = try fdg.decode(coordinates: coordinates, features: features)
        let expectedMesh = try DualGridMeshExtractor.extract(
            coordinates: decoded.coordinates,
            dualVertices: decoded.vertices.asArray(Float.self),
            intersected: decoded.intersected.asArray(Bool.self),
            splitWeights: decoded.quadLerp.asArray(Float.self),
            gridSize: 16
        )
        let actual = try fdg.decodeMesh(
            coordinates: coordinates,
            features: features,
            resolution: 16,
            fillHoles: false
        )
        XCTAssertEqual(actual.coordinates, decoded.coordinates)
        XCTAssertEqual(actual.mesh, expectedMesh)
        XCTAssertEqual(actual.subdivisions.count, 1)

        // Early stop at upsampleTimes == 0 returns input coordinates unchanged.
        let untouched = try fdg.upsample(coordinates: coordinates, features: features, upsampleTimes: 0)
        XCTAssertEqual(untouched, coordinates)
    }
}
