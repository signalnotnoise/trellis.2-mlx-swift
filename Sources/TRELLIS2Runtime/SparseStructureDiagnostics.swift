import Foundation
import ImageIO
import MLX

/// Local safetensors interchange for comparing sparse flow and decoder stages.
package enum SparseStructureDiagnostics {
    private static func inputs(_ input: URL) throws -> [String: MLXArray] {
        guard input.isFileURL, input.pathExtension == "safetensors" else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected local input safetensors")
        }
        return try loadArrays(url: input, stream: .cpu)
    }

    private static func cutout(_ input: URL) throws -> CGImage {
        guard input.isFileURL, let source = CGImageSourceCreateWithURL(input as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw TRELLIS2Error.invalidImage(reason: "expected a local upright image with transparency")
        }
        return image
    }

    package static func coordinates(
        conditioner: URL, flow: URL, decoder: URL, input: URL, configuration: TRELLIS2Configuration
    ) throws -> Data {
        let grid = try SparseStructureStage.coordinates(
            image: cutout(input), conditioner: conditioner, flow: flow, decoder: decoder,
            configuration: configuration)
        return try coordinateData(grid, pipeline: configuration.pipelineType)
    }

    static func coordinateData(_ grid: SparseTensor, pipeline: TRELLIS2PipelineType) throws -> Data {
        let side = pipeline.sparseStructureResolution
        return try saveToData(arrays: ["coords_\(side)": coordinateRows(grid)])
    }

    package static func condition(
        checkpoint: URL, input: URL, trace: Bool, seed: UInt64 = TRELLIS2Configuration.upstreamDefault.seed,
        imageSize: Int = 512
    ) throws -> Data {
        try condition(checkpoint: checkpoint, input: input, trace: trace, dimensions: .init(),
                      seed: seed, imageSize: imageSize)
    }

    static func condition(
        checkpoint: URL, input: URL, trace: Bool, dimensions: DINOv3Conditioner.Dimensions,
        seed: UInt64 = TRELLIS2Configuration.upstreamDefault.seed, imageSize: Int = 512
    ) throws -> Data {
        let image = try cutout(input)
        let result = try SparseStructureStage.condition(
            image: image, checkpoint: checkpoint, dimensions: dimensions,
            imageSize: imageSize, removeBackground: nil)
        var arrays = ["conditioning": result.tokens]
        if trace {
            arrays["pixels"] = result.pixels
        } else {
            arrays["noise"] = SparseStructureStage.initialNoise(
                seed: seed, resolution: SparseStructureFlowModel.Dimensions().resolution)
        }
        return try saveToData(arrays: arrays)
    }

    private static func flowInputs(_ input: URL) throws -> (MLXArray, MLXArray) {
        let arrays = try inputs(input)
        guard arrays.count == 2, let noise = arrays["noise"], let tokens = arrays["conditioning"],
              noise.shape == [1, 16, 16, 16, 8], noise.dtype == .float32,
              tokens.ndim == 3, tokens.shape[0] == 1, tokens.shape[1] > 0,
              tokens.shape[2] == 1024, tokens.dtype == .float32 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected FP32 noise [1,16,16,16,8] and conditioning [1,N,1024]")
        }
        return (noise, tokens)
    }

    package static func blocks(checkpoint: URL, input: URL, float32: Bool) throws -> Data {
        let (state, tokens) = try flowInputs(input)
        guard MLX.all(isFinite(state)).item(Bool.self), MLX.all(isFinite(tokens)).item(Bool.self) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected finite state and tokens")
        }
        let model = SparseStructureFlowModel()
        try model.load(from: checkpoint, promoteForDiagnostics: float32)
        return try saveToData(arrays: model.finalBlockTrace(state: state, context: tokens))
    }

    package static func sample(
        checkpoint: URL, input: URL, trace: Bool = false, completedSteps: Int = 0
    ) throws -> Data {
        guard (0..<SamplerParameters.sparseStructure.steps).contains(completedSteps),
              !trace || completedSteps == 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "invalid sparse restart or partial trace")
        }
        let (noise, tokens) = try flowInputs(input)
        var states: [MLXArray] = []
        let record: (MLXArray) -> Void = { states.append($0) }
        let latent = try SparseStructureStage.sample(
            noise: noise.asArray(Float.self), conditioning: tokens.asArray(Float.self),
            checkpoint: checkpoint, parameters: .sparseStructure, completedSteps: completedSteps, onStep: trace ? record : nil)
        return try saveToData(arrays: trace ? ["states": stacked(states, axis: 0)] : ["latent": latent])
    }

    package static func decode(checkpoint: URL, input: URL) throws -> Data {
        let arrays = try inputs(input)
        guard arrays.count == 1, let latent = arrays["latent"], latent.shape == [1, 16, 16, 16, 8],
              latent.dtype == .float32 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected only FP32 latent [1,16,16,16,8]")
        }
        let logits = try SparseStructureStage.decoderLogits(
            latent: latent.asArray(Float.self), checkpoint: checkpoint)
        return try results(logits: logits)
    }

    private static func coordinateRows(_ grid: SparseTensor) -> MLXArray {
        let rows = grid.coordinates.flatMap { [$0.batch, $0.x, $0.y, $0.z] }
        return MLXArray(rows, [grid.count, 4])
    }

    static func results(logits: MLXArray) throws -> Data {
        var arrays = ["logits": logits.asType(.float32)]
        for side in [32, 64] {
            let grid = try SparseStructureStage.coordinates(logits: logits, resolution: side)
            arrays["coords_\(side)"] = coordinateRows(grid)
        }
        return try saveToData(arrays: arrays)
    }
}
