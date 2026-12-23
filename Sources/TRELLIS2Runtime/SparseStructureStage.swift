import CoreGraphics
import FLiToRuntime
import Foundation
import MLX
import MLXNN

/// Standalone image conditioning, sparse flow sampling and occupancy decoding.
/// Each call owns its MLX modules and evaluates results between stages.
public enum SparseStructureStage {
    /// Produces integer voxel coordinates for one upright image. Reads local
    /// Transformers DINOv3 ViT-L/16, original BF16 flow and converted decoder
    /// safetensors in sequence. The configuration supplies seed, sampler and grid.
    /// For opaque input, provide a same-size transparent cutout callback. It
    /// receives an sRGB image capped at 1024 pixels on its longest side.
    /// Throws TRELLIS2Error for invalid images, missing removal, configuration
    /// or weights, and CancellationError on cancellation between stages.
    public static func coordinates(
        image: CGImage, conditioner: URL, flow: URL, decoder: URL,
        configuration: TRELLIS2Configuration = .upstreamDefault,
        removeBackground: ((CGImage) throws -> CGImage)? = nil
    ) throws -> SparseTensor {
        try coordinates(image: image, conditioner: conditioner, flow: flow, decoder: decoder,
                        configuration: configuration, removeBackground: removeBackground,
                        visionDimensions: .init(), flowDimensions: .init(), decoderConfig: .init())
    }

    static func coordinates(
        image: CGImage, conditioner: URL, flow: URL, decoder: URL,
        configuration: TRELLIS2Configuration, removeBackground: ((CGImage) throws -> CGImage)?,
        visionDimensions: DINOv3Conditioner.Dimensions,
        flowDimensions: SparseStructureFlowModel.Dimensions,
        decoderConfig: SparseStructureDecoderConfiguration
    ) throws -> SparseTensor {
        try configuration.validate()
        try Task.checkCancellation()
        let tokens = try condition(image: image, checkpoint: conditioner, dimensions: visionDimensions,
                                   removeBackground: removeBackground).tokens
        Memory.clearCache()
        let latent: MLXArray = try {
            try Task.checkCancellation()
            let model = SparseStructureFlowModel(flowDimensions)
            try model.load(from: flow)
            let noise = initialNoise(seed: configuration.seed, resolution: flowDimensions.resolution)
            return try model.sample(noise: noise, context: tokens, parameters: configuration.sparseStructureSampler)
        }()
        Memory.clearCache()
        try Task.checkCancellation()
        let model = try load(checkpoint: decoder, config: decoderConfig)
        return try coordinates(logits: forward(model, input: latent),
                               resolution: configuration.pipelineType.sparseStructureResolution)
    }

    static func initialNoise(seed: UInt64, resolution r: Int) -> MLXArray {
        MLXRandom.normal([1, r, r, r, 8], key: MLXRandom.key(seed))
    }

    // Share the exact preprocessing and unlearned normalization with CLI diagnostics.
    static func condition(
        image: CGImage, checkpoint: URL, dimensions: DINOv3Conditioner.Dimensions,
        imageSize: Int = 512, removeBackground: ((CGImage) throws -> CGImage)?
    ) throws -> (pixels: MLXArray, tokens: MLXArray) {
        let pixels = try ConditioningImage.prepare(image, imageSize: imageSize, removeBackground: removeBackground)
        try Task.checkCancellation()
        let model = DINOv3Conditioner(dimensions)
        try model.load(from: checkpoint)
        let tokens = model.features(pixels)
        eval(tokens)
        guard MLX.all(isFinite(tokens)).item(Bool.self) else {
            throw TRELLIS2Error.invalidImage(reason: "nonfinite image features")
        }
        return (pixels, tokens)
    }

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
        try sample(noise: noise, conditioning: conditioning, checkpoint: checkpoint,
                   parameters: parameters, onStep: nil).asArray(Float.self)
    }

    static func sample(
        noise: [Float], conditioning: [Float], checkpoint: URL,
        parameters: SamplerParameters, completedSteps: Int = 0, onStep: ((MLXArray) -> Void)?
    ) throws -> MLXArray {
        try parameters.validate()
        let inputs = try flowInputs(noise: noise, conditioning: conditioning)
        try Task.checkCancellation()
        let flow = SparseStructureFlowModel()
        try flow.load(from: checkpoint)
        return try flow.sample(noise: inputs.noise, context: inputs.context, parameters: parameters,
                               completedSteps: completedSteps, onStep: onStep)
    }

    static func flowInputs(noise: [Float], conditioning: [Float]) throws -> (noise: MLXArray, context: MLXArray) {
        guard noise.count == 16 * 16 * 16 * 8, noise.allSatisfy(\.isFinite),
              !conditioning.isEmpty, conditioning.count.isMultiple(of: 1024),
              conditioning.allSatisfy(\.isFinite) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected finite flow noise and 1024-wide image tokens")
        }
        // MLXArray's host initializer requires concrete dimensions.
        let tokenCount = conditioning.count / 1024
        return (MLXArray(noise, [1, 16, 16, 16, 8]), MLXArray(conditioning, [1, tokenCount, 1024]))
    }

    /// Reads a converted ss_dec_conv3d_16l8_fp16 checkpoint and decodes one
    /// contiguous [16,16,16,8] XYZ-channel latent into batch-zero coordinates.
    /// The pipeline selects a 32³ or 64³ grid. Throws TRELLIS2Error for
    /// invalid input, incompatible weights or nonfinite decoder output.
    public static func decode(
        latent: [Float], checkpoint: URL, pipeline: TRELLIS2PipelineType = .default
    ) throws -> SparseTensor {
        let logits = try decoderLogits(latent: latent, checkpoint: checkpoint)
        return try coordinates(logits: logits, resolution: pipeline.sparseStructureResolution)
    }

    static func decoderLogits(latent: [Float], checkpoint: URL) throws -> MLXArray {
        guard latent.count == 16 * 16 * 16 * 8,
              latent.allSatisfy({ Float16($0).isFinite }) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected a finite FP16 [16,16,16,8] latent")
        }
        let decoder = try load(checkpoint: checkpoint)
        let input = MLXArray(latent, [1, 16, 16, 16, 8])
        return forward(decoder, input: input).asType(.float32)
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
