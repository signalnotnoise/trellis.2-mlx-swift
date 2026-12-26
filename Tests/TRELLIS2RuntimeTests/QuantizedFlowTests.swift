import CoreGraphics
import FLiToRuntime
import MLX
import MLXNN
import XCTest
@testable import TRELLIS2Runtime

final class QuantizedFlowTests: XCTestCase {
    private static let quantizedSuffixes = [
        ".self_attn.to_qkv.weight",
        ".self_attn.to_out.weight",
        ".cross_attn.to_q.weight",
        ".cross_attn.to_kv.weight",
        ".cross_attn.to_out.weight",
        ".mlp.mlp.0.weight",
        ".mlp.mlp.2.weight",
    ]

    private func isQuantizableWeight(_ path: String) -> Bool {
        path.hasPrefix("blocks.") && Self.quantizedSuffixes.contains(where: { path.hasSuffix($0) })
    }

    private func deterministicBF16Weights(
        for model: Module,
        sourceKey: (String) -> String
    ) -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            let data: [Float] = (0..<value.size).map { (index: Int) -> Float in
                let v: Int = ((index * 17 + key.count * 13) % 41) - 20
                return Float(v) / 64.0
            }
            weights[sourceKey(key)] = MLXArray(data, value.shape).asType(.bfloat16)
        }
        return weights
    }

    private func quantizeWeights(
        _ weights: [String: MLXArray],
        spec: QuantizationSpec
    ) -> [String: MLXArray] {
        var output: [String: MLXArray] = [:]
        for (name, tensor) in weights {
            if isQuantizableWeight(name) {
                let (packed, scales, biases) = MLX.quantized(
                    tensor,
                    groupSize: spec.groupSize,
                    bits: spec.bits,
                    mode: .affine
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
        spec: QuantizationSpec
    ) -> [String: MLXArray] {
        var output: [String: MLXArray] = [:]
        for (name, tensor) in quantized {
            if name.hasSuffix(".scales") || name.hasSuffix(".biases") {
                continue
            }
            if isQuantizableWeight(name) {
                let prefix = String(name.dropLast(".weight".count))
                let scales = quantized["\(prefix).scales"]!
                let biases = quantized["\(prefix).biases"]
                output[name] = MLX.dequantized(
                    tensor,
                    scales: scales,
                    biases: biases,
                    groupSize: spec.groupSize,
                    bits: spec.bits,
                    mode: .affine
                ).asType(.bfloat16)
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

    /// A single QuantizedLinear must match a Linear holding its dequantized
    /// weights to BF16 rounding; this pins kernel equivalence before the
    /// full-model parity checks below allow for cross-layer amplification.
    func testQuantizedLinearMatchesDequantizedLinear() throws {
        let input = 64, output = 192
        let weightValues: [Float] = (0..<(output * input)).map { (index: Int) -> Float in
            let v: Int = ((index * 17 + 39) % 41) - 20
            return Float(v) / 64.0
        }
        let weight = MLXArray(weightValues, [output, input]).asType(.bfloat16)
        let biasValues: [Float] = (0..<output).map { (index: Int) -> Float in
            let v: Int = ((index * 7) % 11) - 5
            return Float(v) / 16.0
        }
        let bias = MLXArray(biasValues, [output]).asType(.bfloat16)
        let xValues: [Float] = (0..<(2 * 3 * input)).map { (index: Int) -> Float in
            let v: Int = ((index * 5 + 3) % 13) - 6
            return Float(v) / 8.0
        }
        let x = MLXArray(xValues, [2, 3, input]).asType(.bfloat16)

        for spec in [QuantizationSpec.q8, .q4] {
            let (packed, scales, biases) = MLX.quantized(
                weight, groupSize: spec.groupSize, bits: spec.bits, mode: .affine
            )
            let quantized = QuantizedLinear(
                weight: packed, bias: bias, scales: scales, biases: biases,
                groupSize: spec.groupSize, bits: spec.bits, mode: .affine
            )
            let dequantized = MLX.dequantized(
                packed, scales: scales, biases: biases,
                groupSize: spec.groupSize, bits: spec.bits, mode: .affine
            ).asType(.bfloat16)
            let dense = Linear(weight: dequantized, bias: bias)
            let quantOut = quantized(x).asType(.float32).asArray(Float.self)
            let denseOut = dense(x).asType(.float32).asArray(Float.self)
            XCTAssertTrue(quantOut.allSatisfy(\.isFinite))
            XCTAssertLessThan(
                rmse(quantOut, denseOut) / max(rms(denseOut), 1e-6), 0.01,
                "single-layer quantized/dequantized parity q\(spec.bits)"
            )
        }
    }

    func testProduction30BlockQuantizedParameterCount() throws {
        let model = SparseStructureFlowModel(.init())
        for block in model.blocks {
            try block.applyQuantization(model.dimensions, spec: .q4)
        }
        // 640 baseline tensors + 30 blocks * 7 projections * 2 (scales + biases) = 1060.
        XCTAssertEqual(model.parameters().flattened().count, 1060)
    }

    func testSparseStructureFlowQuantizedMatchesBF16AndReloads() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-qflow-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let dims = SparseStructureFlowModel.Dimensions(
            resolution: 4, width: 64, heads: 4, hidden: 128, depth: 1, context: 64
        )
        let bf16Model = SparseStructureFlowModel(dims)
        let bf16Weights = deterministicBF16Weights(for: bf16Model, sourceKey: SparseStructureFlowModel.sourceKey)
        let bf16URL = dir.appendingPathComponent("bf16.safetensors")
        try save(arrays: bf16Weights, url: bf16URL)
        try bf16Model.load(from: bf16URL)

        let noiseCount = 4 * 4 * 4 * 8
        let noiseValues: [Float] = (0..<noiseCount).map { (i: Int) -> Float in
            let v: Int = ((i * 5 + 3) % 13) - 6
            return Float(v) / 8.0
        }
        let noise = MLXArray(noiseValues, [1, 4, 4, 4, 8])
        let contextCount = 2 * 64
        let contextValues: [Float] = (0..<contextCount).map { (i: Int) -> Float in
            let v: Int = ((i * 7) % 11) - 5
            return Float(v) / 8.0
        }
        let context = MLXArray(contextValues, [1, 2, 64])
        var params = SamplerParameters.sparseStructure
        params.steps = 2
        let unguided = SamplerParameters(
            steps: 1, guidanceStrength: 1.0, guidanceRescale: 0.0,
            guidanceInterval: 0.0...1.0, rescaleT: params.rescaleT
        )
        let ref = try bf16Model.sample(noise: noise, context: context, parameters: params).asArray(Float.self)

        let specs: [QuantizationSpec] = [
            .q8,
            .q4,
            QuantizationSpec(bits: 4, groupSize: 32, mode: "affine"),
        ]
        let refRMS = rms(ref)
        let reusable = SparseStructureFlowModel(dims)
        var q8RMSE: Float = 0
        var q4RMSE: Float = 0
        for spec in specs {
            let quantized = quantizeWeights(bf16Weights, spec: spec)
            let url = dir.appendingPathComponent("q\(spec.bits)g\(spec.groupSize).safetensors")
            try save(
                arrays: quantized,
                metadata: QuantizedCheckpoint.metadataDictionary(spec: spec),
                url: url
            )
            // Dequantized-weight parity on a single unguided step (isolates kernel vs CFG).
            // Relative to the dequantized output RMS: per-layer BF16 accumulation-order
            // differences amplify through attention/MLP to ~1-3% on these synthetic
            // weights, while a wrong tensor or scale would give O(1) relative error.
            let dqURL = dir.appendingPathComponent("dq\(spec.bits)g\(spec.groupSize).safetensors")
            try save(arrays: dequantizeWeights(quantized, spec: spec), url: dqURL)
            let dqModel = SparseStructureFlowModel(dims)
            try dqModel.load(from: dqURL)
            let unguidedDQ = try dqModel.sample(noise: noise, context: context, parameters: unguided).asArray(Float.self)

            try reusable.load(from: url)
            let unguidedQ = try reusable.sample(noise: noise, context: context, parameters: unguided).asArray(Float.self)
            XCTAssertTrue(unguidedQ.allSatisfy(\.isFinite))
            XCTAssertLessThan(rmse(unguidedQ, unguidedDQ) / max(rms(unguidedDQ), 1e-6), 0.05, "unguided dequant parity q\(spec.bits)g\(spec.groupSize)")

            let sampled = try reusable.sample(noise: noise, context: context, parameters: params)
            let values = sampled.asArray(Float.self)
            XCTAssertTrue(values.allSatisfy(\.isFinite))
            let relRMSE = rmse(values, ref) / max(refRMS, 1e-6)
            XCTAssertLessThan(relRMSE, spec.bits == 8 ? 0.15 : 0.65, "q\(spec.bits)g\(spec.groupSize) relRMSE")
            if spec == .q8 { q8RMSE = rmse(values, ref) }
            if spec == .q4 { q4RMSE = rmse(values, ref) }
        }
        XCTAssertLessThan(q8RMSE, q4RMSE)

        // Reload BF16 after quantized, then back to Q4 on the same instance.
        try reusable.load(from: bf16URL)
        let reloadedBF16 = try reusable.sample(noise: noise, context: context, parameters: params).asArray(Float.self)
        XCTAssertEqual(rmse(reloadedBF16, ref), 0, accuracy: 1e-6)

        let q4URL = dir.appendingPathComponent("q4g64.safetensors")
        try reusable.load(from: q4URL)
        let reloadedQ4 = try reusable.sample(noise: noise, context: context, parameters: params).asArray(Float.self)
        XCTAssertEqual(rmse(reloadedQ4, ref), q4RMSE, accuracy: 1e-5)
    }

    func testSLatShapeAndTextureQuantizedLoadAndSample() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-qslat-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let coords = [
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 3),
            SparseCoordinate(batch: 0, x: 3, y: 1, z: 2),
        ]
        let noiseValues: [Float] = (0..<12).map { (i: Int) -> Float in
            let v: Int = ((i * 5 + 1) % 9) - 4
            return Float(v) / 4.0
        }
        let noise = MLXArray(noiseValues, [1, 3, 4])
        let contextValues: [Float] = (0..<128).map { (i: Int) -> Float in
            let v: Int = ((i * 3) % 7) - 3
            return Float(v) / 6.0
        }
        let context = MLXArray(contextValues, [1, 2, 64])
        let concatValues: [Float] = (0..<12).map { (i: Int) -> Float in
            let v: Int = ((i * 7) % 11) - 5
            return Float(v) / 8.0
        }
        let concat = MLXArray(concatValues, [1, 3, 4])

        // Shape SLat (inChannels == outChannels)
        let shapeDims = SLatFlowModel.Dimensions(
            inChannels: 4, outChannels: 4, width: 64, heads: 4, hidden: 128, depth: 1, context: 64
        )
        let shapeModel = SLatFlowModel(shapeDims)
        let shapeWeights = deterministicBF16Weights(for: shapeModel, sourceKey: SLatFlowModel.sourceKey)
        let shapeBF16URL = dir.appendingPathComponent("shape-bf16.safetensors")
        try save(arrays: shapeWeights, url: shapeBF16URL)
        try shapeModel.load(from: shapeBF16URL)
        var shapeParams = SamplerParameters.shapeSLat
        shapeParams.steps = 2
        let shapeUnguided = SamplerParameters(
            steps: 1, guidanceStrength: 1.0, guidanceRescale: 0.0,
            guidanceInterval: 0.0...1.0, rescaleT: shapeParams.rescaleT
        )
        let shapeRef = try shapeModel.sample(
            coordinates: coords, noise: noise, context: context, parameters: shapeParams
        ).asArray(Float.self)

        let shapeRefRMS = rms(shapeRef)
        var shapeQ8RMSE: Float = 0
        var shapeQ4RMSE: Float = 0
        for spec in [QuantizationSpec.q8, .q4] {
            let quantized = quantizeWeights(shapeWeights, spec: spec)
            let url = dir.appendingPathComponent("shape-q\(spec.bits).safetensors")
            try save(
                arrays: quantized,
                metadata: QuantizedCheckpoint.metadataDictionary(spec: spec),
                url: url
            )
            let dqURL = dir.appendingPathComponent("shape-dq\(spec.bits).safetensors")
            try save(arrays: dequantizeWeights(quantized, spec: spec), url: dqURL)
            let dqModel = SLatFlowModel(shapeDims)
            try dqModel.load(from: dqURL)
            let unguidedDQ = try dqModel.sample(
                coordinates: coords, noise: noise, context: context, parameters: shapeUnguided
            ).asArray(Float.self)

            try shapeModel.load(from: url)
            let unguidedQ = try shapeModel.sample(
                coordinates: coords, noise: noise, context: context, parameters: shapeUnguided
            ).asArray(Float.self)
            XCTAssertTrue(unguidedQ.allSatisfy(\.isFinite))
            XCTAssertLessThan(rmse(unguidedQ, unguidedDQ) / max(rms(unguidedDQ), 1e-6), 0.05, "shape unguided dequant parity q\(spec.bits)")

            let values = try shapeModel.sample(
                coordinates: coords, noise: noise, context: context, parameters: shapeParams
            ).asArray(Float.self)
            XCTAssertTrue(values.allSatisfy(\.isFinite))
            XCTAssertLessThan(rmse(values, shapeRef) / max(shapeRefRMS, 1e-6), spec.bits == 8 ? 0.15 : 0.65)
            if spec == .q8 { shapeQ8RMSE = rmse(values, shapeRef) }
            if spec == .q4 { shapeQ4RMSE = rmse(values, shapeRef) }
        }
        XCTAssertLessThan(shapeQ8RMSE, shapeQ4RMSE)

        // Texture SLat (inChannels == 2 * outChannels with concatConditioning)
        let texDims = SLatFlowModel.Dimensions(
            inChannels: 8, outChannels: 4, width: 64, heads: 4, hidden: 128, depth: 1, context: 64
        )
        let texModel = SLatFlowModel(texDims)
        let texWeights = deterministicBF16Weights(for: texModel, sourceKey: SLatFlowModel.sourceKey)
        let texBF16URL = dir.appendingPathComponent("tex-bf16.safetensors")
        try save(arrays: texWeights, url: texBF16URL)
        try texModel.load(from: texBF16URL)
        var texParams = SamplerParameters.texSLat
        texParams.steps = 2
        let texUnguided = SamplerParameters(
            steps: 1, guidanceStrength: 1.0, guidanceRescale: 0.0,
            guidanceInterval: 0.0...1.0, rescaleT: texParams.rescaleT
        )
        let texRef = try texModel.sample(
            coordinates: coords, noise: noise, context: context,
            concatConditioning: concat, parameters: texParams
        ).asArray(Float.self)

        let texRefRMS = rms(texRef)
        var texQ8RMSE: Float = 0
        var texQ4RMSE: Float = 0
        for spec in [QuantizationSpec.q8, .q4] {
            let quantized = quantizeWeights(texWeights, spec: spec)
            let url = dir.appendingPathComponent("tex-q\(spec.bits).safetensors")
            try save(
                arrays: quantized,
                metadata: QuantizedCheckpoint.metadataDictionary(spec: spec),
                url: url
            )
            let dqURL = dir.appendingPathComponent("tex-dq\(spec.bits).safetensors")
            try save(arrays: dequantizeWeights(quantized, spec: spec), url: dqURL)
            let dqModel = SLatFlowModel(texDims)
            try dqModel.load(from: dqURL)
            let unguidedDQ = try dqModel.sample(
                coordinates: coords, noise: noise, context: context,
                concatConditioning: concat, parameters: texUnguided
            ).asArray(Float.self)

            try texModel.load(from: url)
            let unguidedQ = try texModel.sample(
                coordinates: coords, noise: noise, context: context,
                concatConditioning: concat, parameters: texUnguided
            ).asArray(Float.self)
            XCTAssertTrue(unguidedQ.allSatisfy(\.isFinite))
            XCTAssertLessThan(rmse(unguidedQ, unguidedDQ) / max(rms(unguidedDQ), 1e-6), 0.05, "tex unguided dequant parity q\(spec.bits)")

            let values = try texModel.sample(
                coordinates: coords, noise: noise, context: context,
                concatConditioning: concat, parameters: texParams
            ).asArray(Float.self)
            XCTAssertTrue(values.allSatisfy(\.isFinite))
            XCTAssertLessThan(rmse(values, texRef) / max(texRefRMS, 1e-6), spec.bits == 8 ? 0.15 : 0.65)
            if spec == .q8 { texQ8RMSE = rmse(values, texRef) }
            if spec == .q4 { texQ4RMSE = rmse(values, texRef) }
        }
        XCTAssertLessThan(texQ8RMSE, texQ4RMSE)
    }

    func testStrictRejectionOfInvalidQuantizedCheckpoints() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-qreject-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let dims = SparseStructureFlowModel.Dimensions(
            resolution: 4, width: 64, heads: 4, hidden: 128, depth: 1, context: 64
        )
        let model = SparseStructureFlowModel(dims)
        let bf16Weights = deterministicBF16Weights(for: model, sourceKey: SparseStructureFlowModel.sourceKey)
        let q4Weights = quantizeWeights(bf16Weights, spec: .q4)
        let goodMeta = QuantizedCheckpoint.metadataDictionary(spec: .q4)

        func assertRejected(_ arrays: [String: MLXArray], metadata: [String: String], target: SparseStructureFlowModel = model, promote: Bool = false) throws {
            let url = dir.appendingPathComponent("\(UUID().uuidString).safetensors")
            try save(arrays: arrays, metadata: metadata, url: url)
            XCTAssertThrowsError(try target.load(from: url, promoteForDiagnostics: promote)) { error in
                guard case TRELLIS2Error.incompatibleWeights = error else {
                    return XCTFail("Expected incompatibleWeights, got \(error)")
                }
            }
        }

        // Partial metadata
        var partialMeta = goodMeta
        partialMeta.removeValue(forKey: QuantizedCheckpoint.groupSizeKey)
        try assertRejected(q4Weights, metadata: partialMeta)

        // Invalid bits / groupSize / mode / scope
        for (key, value) in [
            (QuantizedCheckpoint.bitsKey, "3"),
            (QuantizedCheckpoint.groupSizeKey, "16"),
            (QuantizedCheckpoint.modeKey, "mxfp4"),
            (QuantizedCheckpoint.scopeKey, "all_layers"),
        ] {
            var badMeta = goodMeta
            badMeta[key] = value
            try assertRejected(q4Weights, metadata: badMeta)
        }

        // FP32 diagnostic promotion forbidden on quantized weights
        try assertRejected(q4Weights, metadata: goodMeta, promote: true)

        // Non-divisible layer width for groupSize
        let oddDims = SparseStructureFlowModel.Dimensions(
            resolution: 4, width: 16, heads: 2, hidden: 32, depth: 1, context: 16
        )
        let oddModel = SparseStructureFlowModel(oddDims)
        let oddWeights = deterministicBF16Weights(for: oddModel, sourceKey: SparseStructureFlowModel.sourceKey)
        try assertRejected(oddWeights, metadata: goodMeta, target: oddModel)

        // Wrong scale dtype (float16)
        var badScale = q4Weights
        badScale["blocks.0.self_attn.to_qkv.scales"] = badScale["blocks.0.self_attn.to_qkv.scales"]!.asType(.float16)
        try assertRejected(badScale, metadata: goodMeta)

        // Wrong packed weight dtype (int32)
        var badWeightDtype = q4Weights
        badWeightDtype["blocks.0.self_attn.to_qkv.weight"] = badWeightDtype["blocks.0.self_attn.to_qkv.weight"]!.asType(.int32)
        try assertRejected(badWeightDtype, metadata: goodMeta)

        // Missing .biases tensor
        var missingBias = q4Weights
        missingBias.removeValue(forKey: "blocks.0.self_attn.to_qkv.biases")
        try assertRejected(missingBias, metadata: goodMeta)

        // Stray .scales without quantization metadata
        var strayScales = bf16Weights
        strayScales["blocks.0.self_attn.to_qkv.scales"] = q4Weights["blocks.0.self_attn.to_qkv.scales"]!
        try assertRejected(strayScales, metadata: ["format": "mlx"])
    }

    func testEndToEndQuantizedBundleV2GeneratesMeshWithVoxel() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-qbundle-\(UUID().uuidString)")
        let weightsDir = dir.appendingPathComponent("weights")
        try FileManager.default.createDirectory(at: weightsDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let visionDims = DINOv3Conditioner.Dimensions(width: 64, depth: 1, heads: 4, patch: 32, registers: 1)
        let sparseFlowDims = SparseStructureFlowModel.Dimensions(
            resolution: 4, width: 64, heads: 4, hidden: 128, depth: 1, context: 64
        )
        let sparseDecoderConfig = SparseStructureDecoderConfiguration(
            numResBlocks: 0, numResBlocksMiddle: 0, channels: [2, 2, 2, 2, 2]
        )
        let shapeFlowDims = SLatFlowModel.Dimensions(
            inChannels: 32, outChannels: 32, width: 64, heads: 4, hidden: 128, depth: 1, context: 64
        )
        let texFlowDims = SLatFlowModel.Dimensions(
            inChannels: 64, outChannels: 32, width: 64, heads: 4, hidden: 128, depth: 1, context: 64
        )
        let shapeDecoderConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: true
        )
        let texDecoderConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 6, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: false
        )

        // External DINOv3 (unquantized FP32)
        let dino = DINOv3Conditioner(visionDims)
        var dinoWeights: [String: MLXArray] = [:]
        for (key, value) in dino.parameters().flattened() {
            let shape = key == "patch.proj.weight"
                ? [visionDims.width, 3, visionDims.patch, visionDims.patch]
                : value.shape
            dinoWeights[DINOv3Conditioner.sourceKey(key)] = .zeros(shape)
        }
        let dinoURL = dir.appendingPathComponent("dino.safetensors")
        try save(arrays: dinoWeights, url: dinoURL)

        // Bundle v2 with Q4 flows and unquantized decoders
        let q4Meta = QuantizedCheckpoint.metadataDictionary(spec: .q4)
        func saveQuantizedFlow(_ module: Module, key: String, sourceKey: (String) -> String) throws {
            let entry = BundleManifest.requiredModels.first { $0.key == key }!
            let base = deterministicBF16Weights(for: module, sourceKey: sourceKey)
            try save(
                arrays: quantizeWeights(base, spec: .q4),
                metadata: q4Meta,
                url: dir.appendingPathComponent(entry.file)
            )
        }
        try saveQuantizedFlow(
            SparseStructureFlowModel(sparseFlowDims),
            key: "sparse_structure_flow_model",
            sourceKey: SparseStructureFlowModel.sourceKey
        )
        try saveQuantizedFlow(
            SLatFlowModel(shapeFlowDims),
            key: "shape_slat_flow_model_512",
            sourceKey: SLatFlowModel.sourceKey
        )
        try saveQuantizedFlow(
            SLatFlowModel(shapeFlowDims),
            key: "shape_slat_flow_model_1024",
            sourceKey: SLatFlowModel.sourceKey
        )
        try saveQuantizedFlow(
            SLatFlowModel(texFlowDims),
            key: "tex_slat_flow_model_512",
            sourceKey: SLatFlowModel.sourceKey
        )
        try saveQuantizedFlow(
            SLatFlowModel(texFlowDims),
            key: "tex_slat_flow_model_1024",
            sourceKey: SLatFlowModel.sourceKey
        )

        // Sparse structure decoder (guaranteed occupied grid)
        let ssDecoder = SparseStructureDecoder(config: sparseDecoderConfig)
        var ssDecWeights: [String: MLXArray] = [:]
        for (key, value) in ssDecoder.parameters().flattened() {
            let fullPrecision = key.hasPrefix("input_layer.") || key.hasPrefix("out_")
                || key.contains(".norm1.") || key.contains(".norm2.")
            ssDecWeights[key] = .zeros(value.shape, dtype: fullPrecision ? .float32 : .float16)
        }
        var inputWeight = [Float](repeating: 0, count: 2 * 27 * sparseDecoderConfig.latentChannels)
        inputWeight[13 * sparseDecoderConfig.latentChannels] = 1.0
        ssDecWeights["input_layer.weight"] = MLXArray(
            inputWeight, [2, 3, 3, 3, sparseDecoderConfig.latentChannels]
        )
        for index in 0..<4 {
            var upWeight = [Float](repeating: 0, count: 16 * 27 * 2)
            upWeight[13 * 2] = 1.0
            ssDecWeights["blocks.\(index).conv.weight"] = MLXArray(upWeight, [16, 3, 3, 3, 2]).asType(.float16)
        }
        ssDecWeights["out_norm.weight"] = MLXArray([Float(1), 0], [2])
        ssDecWeights["out_norm.bias"] = MLXArray([Float(0), 0], [2])
        var outWeight = [Float](repeating: 0, count: 1 * 27 * 2)
        outWeight[13 * 2] = 2.0
        ssDecWeights["out_conv.weight"] = MLXArray(outWeight, [1, 3, 3, 3, 2])
        ssDecWeights["out_conv.bias"] = MLXArray([Float(-0.5)], [1])
        let ssDecEntry = BundleManifest.requiredModels.first { $0.key == "sparse_structure_decoder" }!
        try save(arrays: ssDecWeights, url: dir.appendingPathComponent(ssDecEntry.file))

        // Shape & texture sparse U-Net decoders (FP16)
        func saveSparseDecoder(_ cfg: SparseUnetVaeDecoder.Configuration, key: String) throws {
            let dec = SparseUnetVaeDecoder(cfg)
            var weights: [String: MLXArray] = [:]
            for (paramKey, value) in dec.parameters().flattened() {
                let name = dec.sourceKey(paramKey)
                let data: [Float] = (0..<value.size).map { (i: Int) -> Float in
                    let v: Int = ((i * 7 + name.count) % 19) - 9
                    return Float(v) / 64.0
                }
                weights[name] = MLXArray(data, value.shape).asType(.float16)
            }
            if cfg.predSubdiv {
                let subdivBias: [Float] = [0.6, 0.4, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5]
                weights["blocks.0.1.to_subdiv.bias"] = MLXArray(subdivBias, [8]).asType(.float16)
            }
            let entry = BundleManifest.requiredModels.first { $0.key == key }!
            try save(arrays: weights, url: dir.appendingPathComponent(entry.file))
        }
        try saveSparseDecoder(shapeDecoderConfig, key: "shape_slat_decoder")
        try saveSparseDecoder(texDecoderConfig, key: "tex_slat_decoder")

        let flowKeys: Set<String> = [
            "sparse_structure_flow_model",
            "shape_slat_flow_model_512",
            "shape_slat_flow_model_1024",
            "tex_slat_flow_model_512",
            "tex_slat_flow_model_1024",
        ]
        let manifestModels = BundleManifest.requiredModels.map { entry -> BundleModelEntry in
            var copy = entry
            if flowKeys.contains(entry.key) { copy.quantization = .q4 }
            return copy
        }
        let manifest = BundleManifest(formatVersion: 2, package: "TRELLIS2", models: manifestModels, quantization: .q4)
        try JSONEncoder().encode(manifest).write(to: dir.appendingPathComponent("manifest.json"))

        var config = TRELLIS2Configuration.upstreamDefault
        config.pipelineType = .resolution512
        config.sparseStructureSampler.steps = 1
        config.shapeSLatSampler.steps = 1
        config.texSLatSampler.steps = 1
        let runtime = try TRELLIS2Runtime(bundleURL: dir, conditionerURL: dinoURL, configuration: config)
        XCTAssertEqual(runtime.manifest.formatVersion, 2)

        let bytes: [UInt8] = [
            255, 0, 0, 255, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0,
        ]
        let image = try bytes.withUnsafeBytes { raw in
            let provider = try XCTUnwrap(CGDataProvider(data: Data(raw) as CFData))
            return try XCTUnwrap(CGImage(
                width: 2, height: 2, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 8,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
            ))
        }
        let result = try runtime.generate(
            image: image,
            removeBackground: nil,
            visionDimensions: visionDims,
            sparseFlowDimensions: sparseFlowDims,
            sparseDecoderConfig: sparseDecoderConfig,
            shapeFlowDimensions: shapeFlowDims,
            texFlowDimensions: texFlowDims,
            shapeDecoderConfig: shapeDecoderConfig,
            texDecoderConfig: texDecoderConfig,
            sparseGridResolutionOverride: nil,
            cascadeUpsampleTimes: 1,
            cascadeLowResolution: 512
        )
        XCTAssertEqual(result.voxelShape[1], 6)
        XCTAssertFalse(result.coords.isEmpty)
        XCTAssertEqual(result.coords.count, result.attrs.count)
    }
}
