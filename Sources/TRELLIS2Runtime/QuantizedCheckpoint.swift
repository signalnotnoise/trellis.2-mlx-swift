import Foundation
import MLX
import MLXNN

/// Scope of weight quantization recorded in a safetensors checkpoint header.
enum QuantizedCheckpointScope: String, Equatable, Sendable {
    /// Only the 7 linear projections inside each transformer block are quantized;
    /// norms, biases, embeddings, `t_embedder`, `adaLN_modulation`, and boundary
    /// layers stay in BF16.
    case transformerBlocks = "transformer_blocks"
    /// Sparse U-Net decoder scope: every `SparseConv3d` kernel and the MLP /
    /// `to_subdiv` linears are quantized; norms, biases, `from_latent`, and the
    /// FP32-projected `output_layer` stay in FP16.
    case sparseUnetDecoder = "sparse_unet_decoder"
}

/// Parsed self-describing quantization metadata from a safetensors header.
struct QuantizedCheckpointMetadata: Equatable, Sendable {
    let spec: QuantizationSpec
    let scope: QuantizedCheckpointScope
}

/// Helpers for reading, validating, and constructing self-describing affine
/// quantized flow checkpoints (MLX `QuantizedLinear` layout).
enum QuantizedCheckpoint {
    static let modeKey = "quantization_mode"
    static let bitsKey = "quantization_bits"
    static let groupSizeKey = "quantization_group_size"
    static let scopeKey = "quantization_scope"

    /// Builds the safetensors `__metadata__` dictionary matching `scripts/convert_weights.py`.
    static func metadataDictionary(
        spec: QuantizationSpec,
        scope: QuantizedCheckpointScope = .transformerBlocks
    ) -> [String: String] {
        [
            "format": "mlx",
            modeKey: spec.mode,
            bitsKey: String(spec.bits),
            groupSizeKey: String(spec.groupSize),
            scopeKey: scope.rawValue,
        ]
    }

    /// Parses quantization metadata from a safetensors `__metadata__` dictionary.
    /// Returns `nil` when no `quantization_*` keys are present.
    ///
    /// - Throws: ``TRELLIS2Error/incompatibleWeights(reason:)`` when metadata is
    ///   partial, malformed, or specifies unsupported parameters.
    static func parse(metadata: [String: String]) throws -> QuantizedCheckpointMetadata? {
        guard metadata.keys.contains(where: { $0.hasPrefix("quantization_") }) else {
            return nil
        }
        guard let mode = metadata[modeKey],
              let bitsRaw = metadata[bitsKey], let bits = Int(bitsRaw),
              let groupSizeRaw = metadata[groupSizeKey], let groupSize = Int(groupSizeRaw),
              let scopeRaw = metadata[scopeKey],
              let scope = QuantizedCheckpointScope(rawValue: scopeRaw) else {
            throw TRELLIS2Error.incompatibleWeights(
                reason: "incomplete or invalid quantization metadata in checkpoint header"
            )
        }
        let spec = QuantizationSpec(bits: bits, groupSize: groupSize, mode: mode)
        do {
            try spec.validate()
        } catch let error as TRELLIS2Error {
            throw TRELLIS2Error.incompatibleWeights(reason: String(describing: error))
        }
        return QuantizedCheckpointMetadata(spec: spec, scope: scope)
    }

    /// Creates a shape-only lazy `QuantizedLinear` placeholder matching affine
    /// packed-`uint32` weights and `dtype` scales, biases, and layer bias.
    static func quantizedLinear(
        _ input: Int,
        _ output: Int,
        spec: QuantizationSpec,
        dtype: DType = .bfloat16
    ) throws -> QuantizedLinear {
        do {
            try spec.validate()
        } catch let error as TRELLIS2Error {
            throw TRELLIS2Error.incompatibleWeights(reason: String(describing: error))
        }
        guard input > 0, output > 0,
              input.isMultiple(of: spec.groupSize),
              (input * spec.bits).isMultiple(of: 32) else {
            throw TRELLIS2Error.incompatibleWeights(
                reason: "layer dimensions [\(output), \(input)] are incompatible with q\(spec.bits)g\(spec.groupSize)"
            )
        }
        let packedWidth = (input * spec.bits) / 32
        let groupCount = input / spec.groupSize
        return QuantizedLinear(
            weight: .zeros([output, packedWidth], dtype: .uint32),
            bias: .zeros([output], dtype: dtype),
            scales: .zeros([output, groupCount], dtype: dtype),
            biases: .zeros([output, groupCount], dtype: dtype),
            groupSize: spec.groupSize,
            bits: spec.bits,
            mode: .affine
        )
    }

    /// Strictly loads either a BF16 or self-describing affine quantized flow
    /// checkpoint into `model`, swapping `blocks` between `Linear` and
    /// `QuantizedLinear` to match the safetensors header metadata.
    static func loadFlowWeights(
        into model: Module,
        blocks: [SparseStructureFlowModel.Block],
        blockDimensions: SparseStructureFlowModel.Dimensions,
        from url: URL,
        label: String,
        sourceKey: (String) -> String,
        promoteForDiagnostics: Bool
    ) throws {
        guard url.isFileURL, url.pathExtension == "safetensors" else {
            throw TRELLIS2Error.incompatibleWeights(reason: "expected a local \(label) safetensors file")
        }
        do {
            var (source, metadata) = try loadArraysAndMetadata(url: url, stream: .cpu)
            let quantization = try parse(metadata: metadata)
            if let quantization {
                guard !promoteForDiagnostics else {
                    throw TRELLIS2Error.incompatibleWeights(
                        reason: "FP32 diagnostic promotion is not supported for quantized \(label) checkpoints"
                    )
                }
                guard quantization.scope == .transformerBlocks else {
                    throw TRELLIS2Error.incompatibleWeights(
                        reason: "unsupported quantization scope '\(quantization.scope.rawValue)' for \(label)"
                    )
                }
                for block in blocks {
                    try block.applyQuantization(blockDimensions, spec: quantization.spec)
                }
            } else {
                for block in blocks {
                    block.resetToLinear(blockDimensions)
                }
            }

            var mapped: [String: MLXArray] = [:]
            for (key, expected) in model.parameters().flattened() {
                let path = sourceKey(key)
                let expectedDtype: DType = expected.dtype == .uint32 ? .uint32 : .bfloat16
                guard let value = source.removeValue(forKey: path),
                      value.shape == expected.shape,
                      value.dtype == expectedDtype else {
                    throw TRELLIS2Error.incompatibleWeights(
                        reason: "expected \(expectedDtype) \(path) \(expected.shape)"
                    )
                }
                mapped[key] = (promoteForDiagnostics && expectedDtype == .bfloat16)
                    ? value.asType(.float32)
                    : value
            }
            if let extra = source.keys.sorted().first {
                throw TRELLIS2Error.incompatibleWeights(reason: "unexpected \(label) tensor \(extra)")
            }
            try model.update(
                parameters: ModuleParameters.unflattened(mapped),
                verify: [.shapeMismatch, .noUnusedKeys, .allModelKeysSet]
            )
            eval(model.parameters())
        } catch let error as TRELLIS2Error {
            throw error
        } catch {
            throw TRELLIS2Error.incompatibleWeights(reason: String(describing: error))
        }
    }
}
