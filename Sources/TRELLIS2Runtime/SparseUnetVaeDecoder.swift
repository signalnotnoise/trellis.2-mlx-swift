import Foundation
import MLX
import MLXNN

/// Synchronous, call-local sparse U-Net VAE decoder matching upstream
/// `trellis2.models.sparse_unet_vae.SparseUnetVaeDecoder`.
///
/// Loads original FP16 `FlexGEMM`-layout checkpoints directly with zero weight
/// conversion, or converted affine Q4/Q8 checkpoints in the
/// `sparse_unet_decoder` scope. Shared by both shape (`predSubdiv: true`,
/// 7 output channels, 292 FP16 / 508 quantized tensors) and texture
/// (`predSubdiv: false`, 6 output channels, 284 / 492 tensors) decoders.
/// Layer norms and the final output projection execute in FP32;
/// convolution and MLP activations keep the loaded tensor dtype (FP16 by default).
final class SparseUnetVaeDecoder: Module {
    struct Configuration: Equatable, Sendable {
        var outChannels: Int
        var modelChannels: [Int]
        var latentChannels: Int
        var numBlocks: [Int]
        var predSubdiv: Bool

        /// Upstream `shape_dec_next_dc_f16c32_fp16.json` (`FlexiDualGridVaeDecoder`).
        static let shape = Configuration(
            outChannels: 7,
            modelChannels: [1024, 512, 256, 128, 64],
            latentChannels: 32,
            numBlocks: [4, 16, 8, 4, 0],
            predSubdiv: true
        )

        /// Upstream `tex_dec_next_dc_f16c32_fp16.json` (`SparseUnetVaeDecoder`).
        static let texture = Configuration(
            outChannels: 6,
            modelChannels: [1024, 512, 256, 128, 64],
            latentChannels: 32,
            numBlocks: [4, 16, 8, 4, 0],
            predSubdiv: false
        )
    }

    struct DecodedOutput {
        let coordinates: [SparseCoordinate]
        let features: MLXArray
        let subdivisions: [MLXArray]
    }

    /// Shape-only lazy FP16 Linear placeholder to avoid random initialization.
    static func linear(_ input: Int, _ output: Int) -> Linear {
        Linear(weight: .zeros([output, input], dtype: .float16),
               bias: .zeros([output], dtype: .float16))
    }

    final class ConvNeXtBlock: Module {
        let channels: Int
        @ModuleInfo var conv: SparseConv3d
        @ParameterInfo var normWeight: MLXArray
        @ParameterInfo var normBias: MLXArray
        @ModuleInfo var mlpIn: Linear
        @ModuleInfo var mlpOut: Linear

        init(channels: Int) {
            self.channels = channels
            _conv.wrappedValue = SparseConv3d(inChannels: channels, outChannels: channels)
            _normWeight.wrappedValue = .ones([channels], dtype: .float16)
            _normBias.wrappedValue = .zeros([channels], dtype: .float16)
            _mlpIn.wrappedValue = SparseUnetVaeDecoder.linear(channels, channels * 4)
            _mlpOut.wrappedValue = SparseUnetVaeDecoder.linear(channels * 4, channels)
            super.init()
        }

        func applyQuantization(spec: QuantizationSpec) throws {
            let updates: [(String, Module)] = [
                ("conv", try SparseConv3d.quantized(inChannels: channels, outChannels: channels, spec: spec)),
                ("mlpIn", try QuantizedCheckpoint.quantizedLinear(channels, channels * 4, spec: spec, dtype: .float16)),
                ("mlpOut", try QuantizedCheckpoint.quantizedLinear(channels * 4, channels, spec: spec, dtype: .float16)),
            ]
            update(modules: ModuleChildren.unflattened(updates))
        }

        func resetToFullPrecision() {
            guard conv.quantization != nil || mlpIn is Quantized else { return }
            let updates: [(String, Module)] = [
                ("conv", SparseConv3d(inChannels: channels, outChannels: channels)),
                ("mlpIn", SparseUnetVaeDecoder.linear(channels, channels * 4)),
                ("mlpOut", SparseUnetVaeDecoder.linear(channels * 4, channels)),
            ]
            update(modules: ModuleChildren.unflattened(updates))
        }

        func callAsFunction(_ x: MLXArray, map: SparseConv3d.NeighborMap) -> MLXArray {
            let c = conv(x, map: map)
            let n = MLXFast.layerNorm(
                c.asType(.float32),
                weight: normWeight.asType(.float32),
                bias: normBias.asType(.float32),
                eps: 1e-6
            ).asType(x.dtype)
            return x + mlpOut(silu(mlpIn(n)))
        }
    }

    final class UpBlock: Module {
        let inChannels: Int
        let outChannels: Int
        let predSubdiv: Bool
        @ParameterInfo var norm1Weight: MLXArray
        @ParameterInfo var norm1Bias: MLXArray
        @ModuleInfo var conv1: SparseConv3d
        @ModuleInfo var conv2: SparseConv3d
        @ModuleInfo var toSubdiv: Linear?

        init(inChannels: Int, outChannels: Int, predSubdiv: Bool) {
            precondition(inChannels % 8 == 0 && outChannels % (inChannels / 8) == 0,
                         "UpBlock channels must be compatible with 8-way channel-to-spatial upsampling")
            self.inChannels = inChannels
            self.outChannels = outChannels
            self.predSubdiv = predSubdiv
            _norm1Weight.wrappedValue = .ones([inChannels], dtype: .float16)
            _norm1Bias.wrappedValue = .zeros([inChannels], dtype: .float16)
            _conv1.wrappedValue = SparseConv3d(inChannels: inChannels, outChannels: outChannels * 8)
            _conv2.wrappedValue = SparseConv3d(inChannels: outChannels, outChannels: outChannels)
            _toSubdiv.wrappedValue = predSubdiv ? SparseUnetVaeDecoder.linear(inChannels, 8) : nil
            super.init()
        }

        func applyQuantization(spec: QuantizationSpec) throws {
            var updates: [(String, Module)] = [
                ("conv1", try SparseConv3d.quantized(inChannels: inChannels, outChannels: outChannels * 8, spec: spec)),
                ("conv2", try SparseConv3d.quantized(inChannels: outChannels, outChannels: outChannels, spec: spec)),
            ]
            if predSubdiv {
                updates.append((
                    "toSubdiv",
                    try QuantizedCheckpoint.quantizedLinear(inChannels, 8, spec: spec, dtype: .float16)
                ))
            }
            update(modules: ModuleChildren.unflattened(updates))
        }

        func resetToFullPrecision() {
            guard conv1.quantization != nil || conv2.quantization != nil || toSubdiv is Quantized else { return }
            var updates: [(String, Module)] = [
                ("conv1", SparseConv3d(inChannels: inChannels, outChannels: outChannels * 8)),
                ("conv2", SparseConv3d(inChannels: outChannels, outChannels: outChannels)),
            ]
            if predSubdiv {
                updates.append(("toSubdiv", SparseUnetVaeDecoder.linear(inChannels, 8)))
            }
            update(modules: ModuleChildren.unflattened(updates))
        }

        func callAsFunction(
            _ x: MLXArray,
            coordinates: [SparseCoordinate],
            map: SparseConv3d.NeighborMap,
            guideSubdivision: MLXArray?
        ) throws -> (
            coordinates: [SparseCoordinate],
            map: SparseConv3d.NeighborMap,
            features: MLXArray,
            subdivision: MLXArray?
        ) {
            let predicted: MLXArray?
            let mask: MLXArray
            if let toSubdiv {
                let logits = toSubdiv(x).asType(.float32)
                predicted = logits
                mask = logits .> 0
            } else {
                guard let guideSubdivision else {
                    throw TRELLIS2Error.invalidConfiguration(
                        reason: "missing guide subdivision tensor for non-predicting decoder stage"
                    )
                }
                predicted = nil
                mask = guideSubdivision.dtype == .bool ? guideSubdivision : (guideSubdivision .> 0)
            }
            let n1 = MLXFast.layerNorm(
                x.asType(.float32),
                weight: norm1Weight.asType(.float32),
                bias: norm1Bias.asType(.float32),
                eps: 1e-6
            ).asType(x.dtype)
            let h1 = conv1(silu(n1), map: map)
            let up = try SparseConv3d.NeighborMap.upsample(coordinates: coordinates, mask: mask)
            let hUp = SparseConv3d.NeighborMap.channelToSpatial(h1, gatherIndices: up.gatherIndices)
            let xUp = SparseConv3d.NeighborMap.channelToSpatial(x, gatherIndices: up.gatherIndices)
            let upMap = SparseConv3d.NeighborMap(coordinates: up.coordinates)
            let n2 = MLXFast.layerNorm(hUp.asType(.float32), eps: 1e-6).asType(x.dtype)
            let h2 = conv2(silu(n2), map: upMap)
            let skipRepeat = outChannels / (inChannels / 8)
            let skip = repeated(xUp, count: skipRepeat, axis: 1)
            return (up.coordinates, upMap, h2 + skip, predicted)
        }
    }

    final class Stage: Module {
        let convBlocks: [ConvNeXtBlock]
        let upBlock: UpBlock?

        init(inChannels: Int, outChannels: Int?, numBlocks: Int, predSubdiv: Bool) {
            convBlocks = (0..<numBlocks).map { _ in ConvNeXtBlock(channels: inChannels) }
            upBlock = outChannels.map { UpBlock(inChannels: inChannels, outChannels: $0, predSubdiv: predSubdiv) }
            super.init()
        }

        func applyQuantization(spec: QuantizationSpec) throws {
            for block in convBlocks {
                try block.applyQuantization(spec: spec)
            }
            try upBlock?.applyQuantization(spec: spec)
        }

        func resetToFullPrecision() {
            for block in convBlocks {
                block.resetToFullPrecision()
            }
            upBlock?.resetToFullPrecision()
        }
    }

    let configuration: Configuration
    let fromLatent: Linear
    let stages: [Stage]
    let outputLayer: Linear

    init(_ configuration: Configuration = .shape) {
        precondition(!configuration.modelChannels.isEmpty
                     && configuration.modelChannels.count == configuration.numBlocks.count
                     && configuration.latentChannels > 0
                     && configuration.outChannels > 0)
        self.configuration = configuration
        fromLatent = Self.linear(configuration.latentChannels, configuration.modelChannels[0])
        stages = configuration.modelChannels.enumerated().map { index, channels in
            let nextChannels = index + 1 < configuration.modelChannels.count
                ? configuration.modelChannels[index + 1]
                : nil
            return Stage(
                inChannels: channels,
                outChannels: nextChannels,
                numBlocks: configuration.numBlocks[index],
                predSubdiv: configuration.predSubdiv
            )
        }
        outputLayer = Self.linear(configuration.modelChannels.last!, configuration.outChannels)
        super.init()
    }

    /// Maps an MLXNN parameter path to its upstream safetensors key.
    func sourceKey(_ name: String) -> String {
        let parts = name.components(separatedBy: ".")
        guard parts.count >= 2 else { return name }
        if parts[0] == "fromLatent" {
            return (["from_latent"] + parts.dropFirst()).joined(separator: ".")
        }
        if parts[0] == "outputLayer" {
            return (["output_layer"] + parts.dropFirst()).joined(separator: ".")
        }
        if parts[0] == "stages", parts.count >= 4, let stageIndex = Int(parts[1]) {
            if parts[2] == "convBlocks", parts.count >= 5 {
                let blockIndex = parts[3]
                let suffix = Array(parts.dropFirst(4))
                let translated: [String]
                switch suffix {
                case ["normWeight"]: translated = ["norm", "weight"]
                case ["normBias"]: translated = ["norm", "bias"]
                case ["conv", "quantBiases"]: translated = ["conv", "biases"]
                case ["mlpIn", "weight"]: translated = ["mlp", "0", "weight"]
                case ["mlpIn", "bias"]: translated = ["mlp", "0", "bias"]
                case ["mlpIn", "scales"]: translated = ["mlp", "0", "scales"]
                case ["mlpIn", "biases"]: translated = ["mlp", "0", "biases"]
                case ["mlpOut", "weight"]: translated = ["mlp", "2", "weight"]
                case ["mlpOut", "bias"]: translated = ["mlp", "2", "bias"]
                case ["mlpOut", "scales"]: translated = ["mlp", "2", "scales"]
                case ["mlpOut", "biases"]: translated = ["mlp", "2", "biases"]
                default: translated = suffix
                }
                return (["blocks", String(stageIndex), blockIndex] + translated).joined(separator: ".")
            }
            if parts[2] == "upBlock" {
                let blockIndex = String(configuration.numBlocks[stageIndex])
                let suffix = Array(parts.dropFirst(3))
                let translated: [String]
                switch suffix {
                case ["norm1Weight"]: translated = ["norm1", "weight"]
                case ["norm1Bias"]: translated = ["norm1", "bias"]
                case ["conv1", "quantBiases"]: translated = ["conv1", "biases"]
                case ["conv2", "quantBiases"]: translated = ["conv2", "biases"]
                case ["toSubdiv", "weight"]: translated = ["to_subdiv", "weight"]
                case ["toSubdiv", "bias"]: translated = ["to_subdiv", "bias"]
                case ["toSubdiv", "scales"]: translated = ["to_subdiv", "scales"]
                case ["toSubdiv", "biases"]: translated = ["to_subdiv", "biases"]
                default: translated = suffix
                }
                return (["blocks", String(stageIndex), blockIndex] + translated).joined(separator: ".")
            }
        }
        return name
    }

    /// Strictly loads an original FP16 or self-describing affine quantized
    /// (`sparse_unet_decoder` scope) sparse U-Net decoder safetensors checkpoint.
    /// Every parameter key must exist with exact shape and dtype; extra keys fail.
    func load(from url: URL, promoteForDiagnostics: Bool = false) throws {
        guard url.isFileURL, url.pathExtension == "safetensors" else {
            throw TRELLIS2Error.incompatibleWeights(
                reason: "expected a local sparse decoder safetensors file"
            )
        }
        do {
            var (source, metadata) = try loadArraysAndMetadata(url: url, stream: .cpu)
            let quantization = try QuantizedCheckpoint.parse(metadata: metadata)
            if let quantization {
                guard !promoteForDiagnostics else {
                    throw TRELLIS2Error.incompatibleWeights(
                        reason: "FP32 diagnostic promotion is not supported for quantized sparse decoder checkpoints"
                    )
                }
                guard quantization.scope == .sparseUnetDecoder else {
                    throw TRELLIS2Error.incompatibleWeights(
                        reason: "unsupported quantization scope '\(quantization.scope.rawValue)' for sparse decoder"
                    )
                }
                for stage in stages {
                    try stage.applyQuantization(spec: quantization.spec)
                }
            } else {
                for stage in stages {
                    stage.resetToFullPrecision()
                }
            }
            var mapped: [String: MLXArray] = [:]
            for (key, expected) in parameters().flattened() {
                let path = sourceKey(key)
                let expectedDtype: DType = expected.dtype == .uint32 ? .uint32 : .float16
                guard let value = source.removeValue(forKey: path),
                      value.shape == expected.shape, value.dtype == expectedDtype else {
                    throw TRELLIS2Error.incompatibleWeights(
                        reason: "expected \(expectedDtype) \(path) \(expected.shape)"
                    )
                }
                mapped[key] = (promoteForDiagnostics && expectedDtype == .float16)
                    ? value.asType(.float32)
                    : value
            }
            if let extra = source.keys.sorted().first {
                throw TRELLIS2Error.incompatibleWeights(
                    reason: "unexpected sparse decoder tensor \(extra)"
                )
            }
            try update(
                parameters: ModuleParameters.unflattened(mapped),
                verify: [.shapeMismatch, .noUnusedKeys, .allModelKeysSet]
            )
            eval(parameters())
        } catch let error as TRELLIS2Error {
            throw error
        } catch {
            throw TRELLIS2Error.incompatibleWeights(reason: String(describing: error))
        }
    }

    /// Runs the full decoder and returns FP32 output features aligned with the final
    /// upsampled coordinates.
    func decode(
        coordinates: [SparseCoordinate],
        features: MLXArray,
        guideSubdivisions: [MLXArray]? = nil,
        onStage: ((Int, Int) -> Void)? = nil
    ) throws -> DecodedOutput {
        let upStageCount = stages.compactMap(\.upBlock).count
        if configuration.predSubdiv {
            guard guideSubdivisions == nil else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "unexpected guideSubdivisions for subdivision-predicting decoder"
                )
            }
        } else {
            guard let guideSubdivisions, guideSubdivisions.count == upStageCount else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "expected \(upStageCount) guide subdivision tensors"
                )
            }
        }
        let result = try runStages(
            coordinates: coordinates,
            features: features,
            guideSubdivisions: guideSubdivisions,
            upsampleLimit: upStageCount,
            stopAtUpsampleLimit: false,
            onStage: onStage
        )
        let normed = MLXFast.layerNorm(result.features.asType(.float32), eps: 1e-5)
        let projectedWeight = outputLayer.weight.asType(.float32).transposed()
        let raw: MLXArray
        if let bias = outputLayer.bias {
            raw = matmul(normed, projectedWeight) + bias.asType(.float32)
        } else {
            raw = matmul(normed, projectedWeight)
        }
        eval(raw)
        return DecodedOutput(
            coordinates: result.coordinates,
            features: raw,
            subdivisions: result.subdivisions
        )
    }

    /// Predicts upsampled sparse voxel coordinates without running the final output layer.
    func upsample(
        coordinates: [SparseCoordinate],
        features: MLXArray,
        upsampleTimes: Int = 4
    ) throws -> [SparseCoordinate] {
        let upStageCount = stages.compactMap(\.upBlock).count
        guard configuration.predSubdiv else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "upsample requires a decoder with predSubdiv enabled"
            )
        }
        guard (0...upStageCount).contains(upsampleTimes) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "upsampleTimes must be in 0...\(upStageCount), got \(upsampleTimes)"
            )
        }
        return try runStages(
            coordinates: coordinates,
            features: features,
            guideSubdivisions: nil,
            upsampleLimit: upsampleTimes,
            stopAtUpsampleLimit: true
        ).coordinates
    }

    private func runStages(
        coordinates: [SparseCoordinate],
        features: MLXArray,
        guideSubdivisions: [MLXArray]?,
        upsampleLimit: Int,
        stopAtUpsampleLimit: Bool,
        onStage: ((Int, Int) -> Void)? = nil
    ) throws -> DecodedOutput {
        guard !coordinates.isEmpty, coordinates.allSatisfy({ $0.batch == 0 }) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected nonempty batch-zero sparse decoder coordinates"
            )
        }
        guard features.shape == [coordinates.count, configuration.latentChannels] else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected features shape [\(coordinates.count), \(configuration.latentChannels)], got \(features.shape)"
            )
        }
        guard all(abs(features.asType(.float32)) .< Float.infinity).item(Bool.self) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "sparse decoder input features contain non-finite values"
            )
        }

        let computeDtype = fromLatent.weight.dtype
        var currentCoords = coordinates
        var currentMap = SparseConv3d.NeighborMap(coordinates: currentCoords)
        var h = fromLatent(features.asType(computeDtype))
        eval(h)
        try Task.checkCancellation()

        var subdivisions: [MLXArray] = []
        var upsampledCount = 0
        var completedStages = 0
        for stage in stages {
            if stopAtUpsampleLimit && upsampledCount == upsampleLimit { break }
            for block in stage.convBlocks {
                h = block(h, map: currentMap)
                eval(h)
                try Task.checkCancellation()
            }
            if let upBlock = stage.upBlock, upsampledCount < upsampleLimit {
                let guide = guideSubdivisions?[upsampledCount]
                let step = try upBlock(h, coordinates: currentCoords, map: currentMap, guideSubdivision: guide)
                currentCoords = step.coordinates
                currentMap = step.map
                h = step.features
                if let predicted = step.subdivision {
                    eval(h, predicted)
                    subdivisions.append(predicted)
                } else {
                    eval(h)
                }
                upsampledCount += 1
                try Task.checkCancellation()
            }
            completedStages += 1
            onStage?(completedStages, stages.count)
        }
        return DecodedOutput(coordinates: currentCoords, features: h, subdivisions: subdivisions)
    }
}
