import MLX
import MLXNN
import XCTest
@testable import TRELLIS2Runtime

final class QuantizedDecoderTests: XCTestCase {
    private func isQuantizableSourceWeight(_ path: String) -> Bool {
        isQuantizableConvWeight(path) || isQuantizableLinearWeight(path)
    }

    private func isQuantizableConvWeight(_ path: String) -> Bool {
        path.hasPrefix("blocks.")
            && (path.hasSuffix(".conv.weight") || path.hasSuffix(".conv1.weight")
                || path.hasSuffix(".conv2.weight"))
    }

    private func isQuantizableLinearWeight(_ path: String) -> Bool {
        path.hasPrefix("blocks.")
            && (path.hasSuffix(".mlp.0.weight") || path.hasSuffix(".mlp.2.weight")
                || path.hasSuffix(".to_subdiv.weight"))
    }

    private func deterministicFP16Weights(for model: SparseUnetVaeDecoder) -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            let data: [Float] = (0..<value.size).map { (index: Int) -> Float in
                let v: Int = ((index * 17 + key.count * 13) % 41) - 20
                return Float(v) / 64.0
            }
            weights[model.sourceKey(key)] = MLXArray(data, value.shape).asType(.float16)
        }
        return weights
    }

    /// Flattens a FlexGEMM `[Co, 3, 3, 3, Ci]` kernel to `[27 * Co, Ci]` rows in
    /// `(kernelIndex, outChannel)` order, matching the converter and runtime layout.
    private func flattenConvKernel(_ weight: MLXArray) -> MLXArray {
        let co = weight.shape[0], ci = weight.shape[4]
        return weight.reshaped([co, 27, ci]).transposed(1, 0, 2).reshaped([27 * co, ci])
    }

    private func unflattenConvKernel(_ flat: MLXArray, outChannels: Int, inChannels: Int) -> MLXArray {
        flat.reshaped([27, outChannels, inChannels])
            .transposed(1, 0, 2)
            .reshaped([outChannels, 3, 3, 3, inChannels])
    }

    private func quantizeWeights(
        _ weights: [String: MLXArray],
        spec: QuantizationSpec
    ) -> [String: MLXArray] {
        var output: [String: MLXArray] = [:]
        for (name, tensor) in weights {
            if isQuantizableConvWeight(name) {
                let (packed, scales, biases) = MLX.quantized(
                    flattenConvKernel(tensor),
                    groupSize: spec.groupSize, bits: spec.bits, mode: .affine
                )
                let prefix = String(name.dropLast(".weight".count))
                output[name] = packed
                output["\(prefix).scales"] = scales
                output["\(prefix).biases"] = biases!
            } else if isQuantizableLinearWeight(name) {
                let (packed, scales, biases) = MLX.quantized(
                    tensor, groupSize: spec.groupSize, bits: spec.bits, mode: .affine
                )
                let prefix = String(name.dropLast(".weight".count))
                output[name] = packed
                output["\(prefix).scales"] = scales
                output["\(prefix).biases"] = biases!
            } else {
                output[name] = tensor
            }
        }
        return output
    }

    private func dequantizeWeights(
        _ quantized: [String: MLXArray],
        originals: [String: MLXArray],
        spec: QuantizationSpec
    ) -> [String: MLXArray] {
        var output: [String: MLXArray] = [:]
        for (name, tensor) in quantized {
            if name.hasSuffix(".scales") || name.hasSuffix(".biases") {
                continue
            }
            if isQuantizableSourceWeight(name) {
                let prefix = String(name.dropLast(".weight".count))
                let flat = MLX.dequantized(
                    tensor,
                    scales: quantized["\(prefix).scales"]!,
                    biases: quantized["\(prefix).biases"],
                    groupSize: spec.groupSize, bits: spec.bits, mode: .affine
                )
                if isQuantizableConvWeight(name) {
                    let original = originals[name]!
                    output[name] = unflattenConvKernel(
                        flat, outChannels: original.shape[0], inChannels: original.shape[4]
                    ).asType(.float16)
                } else {
                    output[name] = flat.asType(.float16)
                }
            } else {
                output[name] = tensor
            }
        }
        return output
    }

    private func rms(_ a: [Float]) -> Float {
        precondition(!a.isEmpty)
        return sqrt(a.reduce(Float(0)) { $0 + $1 * $1 } / Float(a.count))
    }

    private func rmse(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count && !a.isEmpty)
        let sum = zip(a, b).reduce(Float(0)) { acc, pair in
            let diff = pair.0 - pair.1
            return acc + diff * diff
        }
        return sqrt(sum / Float(a.count))
    }

    func testProductionQuantizedParameterCounts() throws {
        let shape = SparseUnetVaeDecoder(.shape)
        XCTAssertEqual(shape.parameters().flattened().count, 292)
        for stage in shape.stages {
            try stage.applyQuantization(spec: .q4)
        }
        // 292 + (40 convs + 64 MLP + 4 to_subdiv) * 2 scales/biases = 508.
        XCTAssertEqual(shape.parameters().flattened().count, 508)

        let texture = SparseUnetVaeDecoder(.texture)
        XCTAssertEqual(texture.parameters().flattened().count, 284)
        for stage in texture.stages {
            try stage.applyQuantization(spec: .q4)
        }
        // 284 + (40 convs + 64 MLP) * 2 = 492 (texture has no to_subdiv).
        XCTAssertEqual(texture.parameters().flattened().count, 492)
    }

    /// A single quantized SparseConv3d must match a dense convolution holding its
    /// dequantized kernels to FP16 rounding; this pins the flattened
    /// (kernelIndex, outChannel) layout before full-decoder parity is asserted.
    func testQuantizedSparseConvMatchesDequantizedConv() throws {
        let coords = [
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 1, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 0, y: 1, z: 0),
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 3, y: 3, z: 3),
        ]
        let map = SparseConv3d.NeighborMap(coordinates: coords)
        let featureValues: [Float] = (0..<(coords.count * 64)).map { (index: Int) -> Float in
            let v: Int = ((index * 11 + 7) % 29) - 14
            return Float(v) / 16.0
        }
        let features = MLXArray(featureValues, [coords.count, 64]).asType(.float16)
        let weightValues: [Float] = (0..<(64 * 27 * 64)).map { (index: Int) -> Float in
            let v: Int = ((index * 17 + 39) % 41) - 20
            return Float(v) / 64.0
        }
        let weight = MLXArray(weightValues, [64, 3, 3, 3, 64]).asType(.float16)
        let biasValues: [Float] = (0..<64).map { (index: Int) -> Float in
            let v: Int = ((index * 7) % 11) - 5
            return Float(v) / 16.0
        }
        let bias = MLXArray(biasValues, [64]).asType(.float16)

        for spec in [QuantizationSpec.q8, .q4] {
            let (packed, scales, biases) = MLX.quantized(
                flattenConvKernel(weight),
                groupSize: spec.groupSize, bits: spec.bits, mode: .affine
            )
            let quantized = try SparseConv3d.quantized(inChannels: 64, outChannels: 64, spec: spec)
            try quantized.update(
                parameters: ModuleParameters.unflattened([
                    ("weight", packed), ("bias", bias),
                    ("scales", scales), ("quantBiases", biases!),
                ]),
                verify: [.shapeMismatch, .noUnusedKeys, .allModelKeysSet]
            )
            let dequantized = unflattenConvKernel(
                MLX.dequantized(
                    packed, scales: scales, biases: biases,
                    groupSize: spec.groupSize, bits: spec.bits, mode: .affine
                ),
                outChannels: 64, inChannels: 64
            ).asType(.float16)
            let dense = SparseConv3d(inChannels: 64, outChannels: 64)
            try dense.update(
                parameters: ModuleParameters.unflattened([
                    ("weight", dequantized), ("bias", bias),
                ]),
                verify: [.shapeMismatch, .noUnusedKeys, .allModelKeysSet]
            )
            let quantOut = quantized(features, map: map).asType(.float32).asArray(Float.self)
            let denseOut = dense(features, map: map).asType(.float32).asArray(Float.self)
            XCTAssertTrue(quantOut.allSatisfy(\.isFinite))
            XCTAssertLessThan(
                rmse(quantOut, denseOut) / max(rms(denseOut), 1e-6), 0.01,
                "single-conv quantized/dequantized parity q\(spec.bits)"
            )
        }
    }

    func testQuantizedTextureDecoderLoadDecodeAndReload() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-qdec-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        // Guided (texture) decoding keeps coordinates fixed by the guide mask,
        // so feature parity is well-defined across weight variants.
        let config = SparseUnetVaeDecoder.Configuration(
            outChannels: 6, modelChannels: [64, 64], latentChannels: 32,
            numBlocks: [1, 0], predSubdiv: false
        )
        let coords = [
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 1, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 0, y: 1, z: 1),
        ]
        let featureValues: [Float] = (0..<(coords.count * 32)).map { (index: Int) -> Float in
            let v: Int = ((index * 5 + 3) % 13) - 6
            return Float(v) / 8.0
        }
        let features = MLXArray(featureValues, [coords.count, 32])
        let guide = MLXArray(
            [true, false, true, false, false, true, false, false,
             true, true, false, false, false, false, true, false,
             false, true, false, false, true, false, false, false],
            [coords.count, 8]
        )

        let model = SparseUnetVaeDecoder(config)
        let fp16Weights = deterministicFP16Weights(for: model)
        let fp16URL = dir.appendingPathComponent("tex-fp16.safetensors")
        try save(arrays: fp16Weights, url: fp16URL)
        try model.load(from: fp16URL)
        let ref = try model.decode(coordinates: coords, features: features, guideSubdivisions: [guide])
        let refValues = ref.features.asArray(Float.self)
        let refRMS = rms(refValues)

        var q8RMSE: Float = 0
        var q4RMSE: Float = 0
        for spec in [QuantizationSpec.q8, .q4] {
            let quantized = quantizeWeights(fp16Weights, spec: spec)
            let url = dir.appendingPathComponent("tex-q\(spec.bits).safetensors")
            try save(
                arrays: quantized,
                metadata: QuantizedCheckpoint.metadataDictionary(spec: spec, scope: .sparseUnetDecoder),
                url: url
            )
            // Dequantized-weight parity isolates the quantized kernels from weight error.
            let dqURL = dir.appendingPathComponent("tex-dq\(spec.bits).safetensors")
            try save(arrays: dequantizeWeights(quantized, originals: fp16Weights, spec: spec), url: dqURL)
            let dqModel = SparseUnetVaeDecoder(config)
            try dqModel.load(from: dqURL)
            let dq = try dqModel.decode(coordinates: coords, features: features, guideSubdivisions: [guide])
            let dqValues = dq.features.asArray(Float.self)

            try model.load(from: url)
            let decoded = try model.decode(coordinates: coords, features: features, guideSubdivisions: [guide])
            let values = decoded.features.asArray(Float.self)
            XCTAssertEqual(decoded.coordinates, ref.coordinates)
            XCTAssertTrue(values.allSatisfy(\.isFinite))
            XCTAssertLessThan(
                rmse(values, dqValues) / max(rms(dqValues), 1e-6), 0.05,
                "decoder dequant parity q\(spec.bits)"
            )
            XCTAssertLessThan(
                rmse(values, refValues) / max(refRMS, 1e-6), spec.bits == 8 ? 0.2 : 0.8,
                "decoder FP16 parity q\(spec.bits)"
            )
            if spec == .q8 { q8RMSE = rmse(values, refValues) }
            if spec == .q4 { q4RMSE = rmse(values, refValues) }
        }
        XCTAssertLessThan(q8RMSE, q4RMSE)

        // Reload FP16 on the same instance after quantized files.
        try model.load(from: fp16URL)
        let reloaded = try model.decode(coordinates: coords, features: features, guideSubdivisions: [guide])
        XCTAssertEqual(rmse(reloaded.features.asArray(Float.self), refValues), 0, accuracy: 1e-6)
    }

    func testEndToEndGuidedDecodeWithQuantizedDecoders() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-qdec-e2e-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let shapeConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [64, 64], latentChannels: 32,
            numBlocks: [1, 0], predSubdiv: true
        )
        let texConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 6, modelChannels: [64, 64], latentChannels: 32,
            numBlocks: [1, 0], predSubdiv: false
        )
        let meta = QuantizedCheckpoint.metadataDictionary(spec: .q8, scope: .sparseUnetDecoder)
        let shapeURL = dir.appendingPathComponent("shape-q8.safetensors")
        let texURL = dir.appendingPathComponent("tex-q8.safetensors")
        try save(
            arrays: quantizeWeights(
                deterministicFP16Weights(for: SparseUnetVaeDecoder(shapeConfig)), spec: .q8
            ),
            metadata: meta, url: shapeURL
        )
        try save(
            arrays: quantizeWeights(
                deterministicFP16Weights(for: SparseUnetVaeDecoder(texConfig)), spec: .q8
            ),
            metadata: meta, url: texURL
        )

        let coords = [
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 1),
        ]
        let row0: [Float] = (0..<32).map { (i: Int) -> Float in
            let v: Int = (i % 9) - 4
            return Float(v) / 4.0
        }
        let row1: [Float] = (0..<32).map { (i: Int) -> Float in
            let v: Int = ((i * 3) % 9) - 4
            return Float(v) / 4.0
        }
        let shapeSLat = SparseTensor(coordinates: coords, features: [row0, row1])
        let texSLat = SparseTensor(coordinates: coords, features: [row1, row0])

        let result = try TextureSLatStage.decode(
            shapeSLat: shapeSLat, texSLat: texSLat,
            shapeDecoder: shapeURL, texDecoder: texURL,
            resolution: 16, fillHoles: false, maxHolePerimeter: 3e-2,
            shapeConfig: shapeConfig, texConfig: texConfig
        )
        XCTAssertEqual(result.voxelShape, [1, 6, 16, 16, 16])
        XCTAssertEqual(result.coords.count, result.attrs.count)
        XCTAssertFalse(result.coords.isEmpty)
        XCTAssertTrue(result.attrs.flatMap { $0 }.allSatisfy(\.isFinite))
        XCTAssertTrue(result.vertices.flatMap { $0 }.allSatisfy(\.isFinite))
    }

    func testQuantizedShapeDecoderUpsampleAndStrictRejection() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-qdec-reject-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let config = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [64, 64], latentChannels: 32,
            numBlocks: [1, 0], predSubdiv: true
        )
        let model = SparseUnetVaeDecoder(config)
        let fp16Weights = deterministicFP16Weights(for: model)
        let q8Weights = quantizeWeights(fp16Weights, spec: .q8)
        let goodMeta = QuantizedCheckpoint.metadataDictionary(spec: .q8, scope: .sparseUnetDecoder)

        let q8URL = dir.appendingPathComponent("shape-q8.safetensors")
        try save(arrays: q8Weights, metadata: goodMeta, url: q8URL)
        try model.load(from: q8URL)
        let coords = [SparseCoordinate(batch: 0, x: 1, y: 2, z: 3)]
        let featureValues: [Float] = (0..<32).map { (i: Int) -> Float in
            let v: Int = (i % 5) - 2
            return Float(v) / 4.0
        }
        let features = MLXArray(featureValues, [1, 32])
        let upsampled = try model.upsample(coordinates: coords, features: features, upsampleTimes: 1)
        XCTAssertFalse(upsampled.isEmpty)
        XCTAssertTrue(upsampled.allSatisfy { (2...3).contains($0.x) && (4...5).contains($0.y) && (6...7).contains($0.z) })

        func assertRejected(
            _ arrays: [String: MLXArray],
            metadata: [String: String],
            target: SparseUnetVaeDecoder = model,
            promote: Bool = false
        ) throws {
            let url = dir.appendingPathComponent("\(UUID().uuidString).safetensors")
            try save(arrays: arrays, metadata: metadata, url: url)
            XCTAssertThrowsError(try target.load(from: url, promoteForDiagnostics: promote)) { error in
                guard case TRELLIS2Error.incompatibleWeights = error else {
                    return XCTFail("Expected incompatibleWeights, got \(error)")
                }
            }
        }

        // Flow scope is not a decoder scope.
        try assertRejected(
            q8Weights,
            metadata: QuantizedCheckpoint.metadataDictionary(spec: .q8, scope: .transformerBlocks)
        )
        // Partial metadata.
        var partialMeta = goodMeta
        partialMeta.removeValue(forKey: QuantizedCheckpoint.scopeKey)
        try assertRejected(q8Weights, metadata: partialMeta)
        // FP32 diagnostic promotion is forbidden on quantized weights.
        try assertRejected(q8Weights, metadata: goodMeta, promote: true)
        // Wrong packed weight dtype (int32).
        var badWeightDtype = q8Weights
        badWeightDtype["blocks.0.0.conv.weight"] = badWeightDtype["blocks.0.0.conv.weight"]!.asType(.int32)
        try assertRejected(badWeightDtype, metadata: goodMeta)
        // Wrong scale dtype (BF16 where FP16 is stored).
        var badScaleDtype = q8Weights
        badScaleDtype["blocks.0.0.conv.scales"] = badScaleDtype["blocks.0.0.conv.scales"]!.asType(.bfloat16)
        try assertRejected(badScaleDtype, metadata: goodMeta)
        // Missing quantization biases tensor.
        var missingBiases = q8Weights
        missingBiases.removeValue(forKey: "blocks.0.0.conv.biases")
        try assertRejected(missingBiases, metadata: goodMeta)
        // Stray .scales without quantization metadata.
        var strayScales = fp16Weights
        strayScales["blocks.0.0.conv.scales"] = q8Weights["blocks.0.0.conv.scales"]!
        try assertRejected(strayScales, metadata: ["format": "mlx"])
        // Non-divisible channel width for groupSize 64.
        let oddConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [48, 48], latentChannels: 32,
            numBlocks: [1, 0], predSubdiv: true
        )
        let oddModel = SparseUnetVaeDecoder(oddConfig)
        try assertRejected(deterministicFP16Weights(for: oddModel), metadata: goodMeta, target: oddModel)
        // A quantized flow checkpoint must reject the decoder scope too.
        let flowDims = SparseStructureFlowModel.Dimensions(
            resolution: 4, width: 64, heads: 4, hidden: 128, depth: 1, context: 64
        )
        let flowModel = SparseStructureFlowModel(flowDims)
        let flowURL = dir.appendingPathComponent("flow-decoder-scope.safetensors")
        try save(arrays: [:], metadata: goodMeta, url: flowURL)
        XCTAssertThrowsError(try flowModel.load(from: flowURL)) { error in
            guard case TRELLIS2Error.incompatibleWeights = error else {
                return XCTFail("Expected incompatibleWeights, got \(error)")
            }
        }
    }
}
