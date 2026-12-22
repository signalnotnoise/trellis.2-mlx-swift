import FLiToRuntime
import Foundation
import MLX
import MLXNN

/// Standalone sparse-structure decoding for a single sampled flow latent.
/// Each call owns its MLX module and releases it after extracting coordinates.
public enum SparseStructureStage {
    /// Samples one latent from caller-supplied image tokens and initial noise.
    ///
    /// Pass contiguous [tokenCount,1024] DINOv3 features and [16,16,16,8]
    /// XYZ-channel noise. Reads the original BF16 sparse flow safetensors.
    /// Returns float32 values in the same order as the noise for decode().
    /// Throws TRELLIS2Error for bad input or weights and CancellationError
    /// when cancelled between Euler steps. No model is cached.
    public static func sample(
        noise: [Float], conditioning: [Float], checkpoint: URL,
        parameters: SamplerParameters = .sparseStructure
    ) throws -> [Float] {
        try parameters.validate()
        guard noise.count == 16 * 16 * 16 * 8, noise.allSatisfy(\.isFinite),
              !conditioning.isEmpty, conditioning.count.isMultiple(of: 1024),
              conditioning.allSatisfy(\.isFinite) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected finite flow noise and 1024-wide image tokens")
        }
        try Task.checkCancellation()
        let flow = SparseStructureFlowModel()
        try flow.load(from: checkpoint)
        let latent = try flow.sample(noise: MLXArray(noise, [1, 16, 16, 16, 8]),
                                     context: MLXArray(conditioning, [1, -1, 1024]),
                                     parameters: parameters)
        return latent.asArray(Float.self)
    }

    /// Reads a converted ss_dec_conv3d_16l8_fp16 checkpoint and decodes one
    /// contiguous [16,16,16,8] XYZ-channel latent into batch-zero coordinates.
    /// The pipeline selects a 32³ or 64³ grid. Throws TRELLIS2Error for
    /// invalid input, incompatible weights or nonfinite decoder output.
    public static func decode(
        latent: [Float], checkpoint: URL, pipeline: TRELLIS2PipelineType = .default
    ) throws -> SparseTensor {
        guard latent.count == 16 * 16 * 16 * 8,
              latent.allSatisfy({ Float16($0).isFinite }) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected a finite FP16 [16,16,16,8] latent")
        }
        let decoder = try load(checkpoint: checkpoint)
        let input = MLXArray(latent, [1, 16, 16, 16, 8])
        return try coordinates(logits: forward(decoder, input: input), resolution: pipeline.sparseStructureResolution)
    }

    // Mirror upstream's explicit casts around the FP16 torso. FLiTo's
    // single-dtype forward would promote the residual stream to FP32.
    static func forward(_ decoder: SparseStructureDecoder, input: MLXArray) -> MLXArray {
        let boundary = decoder.inputLayer.weight.dtype
        var h = decoder.inputLayer(input.asType(boundary)).asType(.float16)
        for block in decoder.middleBlock { h = block(h) }
        for block in decoder.blocks { h = block(h) }
        return decoder.outConv(MLXNN.silu(decoder.outNorm(h.asType(boundary))))
    }

    static func load(
        checkpoint: URL, config: SparseStructureDecoderConfiguration = .init()
    ) throws -> SparseStructureDecoder {
        guard checkpoint.isFileURL, checkpoint.pathExtension == "safetensors" else {
            throw TRELLIS2Error.incompatibleWeights(reason: "expected a local safetensors file")
        }
        do {
            let weights = try loadArrays(url: checkpoint, stream: .cpu)
            let decoder = SparseStructureDecoder(config: config)
            let expected = decoder.parameters().flattened()
            guard weights.count == expected.count else {
                throw TRELLIS2Error.incompatibleWeights(reason: "unexpected decoder tensor count")
            }
            // The first converter emitted uniformly FP16 files. Require one
            // complete schema, rejecting partially converted checkpoints.
            let legacy = weights["input_layer.weight"]?.dtype == .float16
            for (key, parameter) in expected {
                let fullPrecision = key.hasPrefix("input_layer.") || key.hasPrefix("out_")
                    || key.contains(".norm1.") || key.contains(".norm2.")
                let dtype: DType = fullPrecision && !legacy ? .float32 : .float16
                guard let tensor = weights[key], tensor.shape == parameter.shape, tensor.dtype == dtype else {
                    throw TRELLIS2Error.incompatibleWeights(reason: "expected \(dtype) \(key) with shape \(parameter.shape)")
                }
            }
            try decoder.update(parameters: ModuleParameters.unflattened(weights),
                               verify: [.shapeMismatch, .noUnusedKeys, .allModelKeysSet])
            eval(decoder.parameters())
            return decoder
        } catch let error as TRELLIS2Error {
            throw error
        } catch {
            throw TRELLIS2Error.incompatibleWeights(reason: String(describing: error))
        }
    }

    static func coordinates(logits: MLXArray, resolution: Int) throws -> SparseTensor {
        guard logits.shape == [1, 64, 64, 64, 1], resolution == 32 || resolution == 64 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected 64³ logits and a 32³ or 64³ grid")
        }
        // TRELLIS keeps spatial axes in source order. Pool positive occupancy
        // before the single host transfer, with no MLX scalar subscripting.
        let values = logits.asType(.float32)
        let occupied = (values .> 0).asType(.float32)
        let grid = resolution == 64 ? occupied : MaxPool3d(kernelSize: 2, stride: 2)(occupied)
        let finite = MLX.all(isFinite(values))
        eval(grid, finite)
        guard finite.item(Bool.self) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "nonfinite decoder logits")
        }
        var coordinates: [SparseCoordinate] = []
        for (i, value) in grid.asArray(Float.self).enumerated() where value > 0 {
            coordinates.append(SparseCoordinate(
                batch: 0, x: Int32(i / (resolution * resolution)),
                y: Int32(i / resolution % resolution), z: Int32(i % resolution)))
        }
        return SparseTensor(coordinates: coordinates)
    }
}
