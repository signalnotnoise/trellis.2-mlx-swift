import Foundation
import MLX
import MLXNN

/// Synchronous, call-local TRELLIS.2 structured-latent (SLat) velocity predictor.
/// Mirrors upstream `SLatFlowModel` (`attn_mode='full'`, sparse 3D RoPE, BF16 torso
/// with float32 norms, RoPE, GELU, and boundary layers).
///
/// The same 640-tensor layout covers both shape SLat (32ch in/out) and texture SLat
/// (64ch in with 32ch `concatConditioning`, 32ch out).
final class SLatFlowModel: Module {
    struct Dimensions: Equatable {
        var inChannels = 32
        var outChannels = 32
        var width = 1536
        var heads = 12
        var hidden = 8192
        var depth = 30
        var context = 1024
        var headWidth: Int { width / heads }

        /// Upstream `slat_flow_img2shape_dit_1_3B_{512,1024}_bf16` dimensions.
        static let shape = Dimensions(inChannels: 32, outChannels: 32)
        /// Upstream `slat_flow_imgshape2tex_dit_1_3B_{512,1024}_bf16` dimensions.
        static let texture = Dimensions(inChannels: 64, outChannels: 32)
    }

    let dimensions: Dimensions
    let input: Linear
    let timeIn: Linear
    let timeOut: Linear
    let shared: Linear
    let blocks: [SparseStructureFlowModel.Block]
    let output: Linear

    init(_ d: Dimensions = .shape) {
        dimensions = d
        input = SparseStructureFlowModel.linear(d.inChannels, d.width)
        timeIn = SparseStructureFlowModel.linear(256, d.width)
        timeOut = SparseStructureFlowModel.linear(d.width, d.width)
        shared = SparseStructureFlowModel.linear(d.width, 6 * d.width)
        let blockDims = SparseStructureFlowModel.Dimensions(
            width: d.width, heads: d.heads, hidden: d.hidden, depth: d.depth, context: d.context)
        blocks = (0..<d.depth).map { _ in SparseStructureFlowModel.Block(blockDims) }
        output = SparseStructureFlowModel.linear(d.width, d.outChannels)
        super.init()
    }

    static func sourceKey(_ name: String) -> String {
        SparseStructureFlowModel.sourceKey(name)
    }

    /// Strictly loads an original BF16 SLat flow safetensors checkpoint.
    /// Every parameter key must exist with exact shape and BF16 dtype; extra keys fail.
    func load(from url: URL, promoteForDiagnostics: Bool = false) throws {
        guard url.isFileURL, url.pathExtension == "safetensors" else {
            throw TRELLIS2Error.incompatibleWeights(reason: "expected a local SLat flow safetensors file")
        }
        do {
            var source = try loadArrays(url: url, stream: .cpu)
            var mapped: [String: MLXArray] = [:]
            for (key, expected) in parameters().flattened() {
                let path = Self.sourceKey(key)
                guard let value = source.removeValue(forKey: path),
                      value.shape == expected.shape, value.dtype == .bfloat16 else {
                    throw TRELLIS2Error.incompatibleWeights(reason: "expected BF16 \(path) \(expected.shape)")
                }
                mapped[key] = promoteForDiagnostics ? value.asType(.float32) : value
            }
            if let extra = source.keys.sorted().first {
                throw TRELLIS2Error.incompatibleWeights(reason: "unexpected SLat flow tensor \(extra)")
            }
            try update(parameters: ModuleParameters.unflattened(mapped),
                       verify: [.shapeMismatch, .noUnusedKeys, .allModelKeysSet])
            eval(parameters())
        } catch let error as TRELLIS2Error {
            throw error
        } catch {
            throw TRELLIS2Error.incompatibleWeights(reason: String(describing: error))
        }
    }

    /// Samples a sparse latent tensor `[1, N, outChannels]` in float32 using
    /// global self-attention, sparse 3D RoPE over `coordinates`, and population
    /// std (`ddof = 0`) CFG rescaling to match upstream `VarLenTensor.std`.
    func sample(
        coordinates: [SparseCoordinate], noise: MLXArray, context: MLXArray,
        concatConditioning: MLXArray? = nil, parameters: SamplerParameters = .shapeSLat,
        completedSteps: Int = 0, onStep: ((MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        let d = dimensions
        let extraChannels = d.inChannels - d.outChannels
        guard !coordinates.isEmpty, coordinates.allSatisfy({ $0.batch == 0 }) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected nonempty batch-zero SLat coordinates")
        }
        guard noise.shape == [1, coordinates.count, d.outChannels],
              context.ndim == 3, context.shape[0] == 1,
              context.shape[1] > 0, context.shape[2] == d.context else {
            throw TRELLIS2Error.invalidConfiguration(reason: "invalid SLat flow noise or conditioning shape")
        }
        if extraChannels == 0 {
            guard concatConditioning == nil else {
                throw TRELLIS2Error.invalidConfiguration(reason: "unexpected concat conditioning for SLat flow")
            }
        } else if extraChannels > 0 {
            guard let concat = concatConditioning, concat.shape == [1, coordinates.count, extraChannels] else {
                throw TRELLIS2Error.invalidConfiguration(reason: "invalid concat conditioning shape for SLat flow")
            }
        } else {
            throw TRELLIS2Error.invalidConfiguration(reason: "SLat flow input channels must be >= output channels")
        }
        let rotation = SparseStructureFlowModel.Rotation(coordinates: coordinates, headWidth: d.headWidth)
        let positive = context.asType(.bfloat16)
        let negative = MLXArray.zeros(context.shape, dtype: .bfloat16)
        let concatFP32 = concatConditioning?.asType(.float32)
        let frequencies = SparseStructureFlowModel.timeFrequencies()
        return try MLXFlowEulerSampler.sample(
            noise: noise, parameters: parameters, completedSteps: completedSteps,
            stdDegreesOfFreedom: 0, onStep: onStep
        ) { state, time, branch in
            let modelInput = concatFP32.map { concatenated([state, $0], axis: -1) } ?? state
            return self.predict(modelInput, time: time, context: branch == .positive ? positive : negative,
                                rotation: rotation, frequencies: frequencies)
        }
    }

    private func predict(
        _ modelInput: MLXArray, time: MLXArray, context: MLXArray,
        rotation: SparseStructureFlowModel.Rotation, frequencies: MLXArray
    ) -> MLXArray {
        let phase = time.expandedDimensions(axis: 1) * frequencies
        let embedding = concatenated([cos(phase), sin(phase)], axis: -1)
        let t = timeOut(silu(timeIn(embedding)))
        let mod = shared(silu(t)).asType(context.dtype)
        var h = input(modelInput).asType(context.dtype)
        for block in blocks {
            h = block(h, context: context, mod: mod, rotation: rotation)
        }
        return output(MLXFast.layerNorm(h.asType(.float32), eps: 1e-5))
    }
}
