import Foundation
import MLX
import MLXNN

/// Synchronous, call-local TRELLIS.2 velocity predictor. Tokens are ordered
/// XYZ with the last spatial axis varying fastest, matching the decoder.
final class SparseStructureFlowModel: Module {
    struct Dimensions {
        var resolution = 16
        var width = 1536
        var heads = 12
        var hidden = 8192
        var depth = 30
        var context = 1024
        var headWidth: Int { width / heads }
    }

    let dimensions: Dimensions
    let input: Linear
    let timeIn: Linear
    let timeOut: Linear
    let shared: Linear
    let blocks: [Block]
    let output: Linear

    // Shape-only lazy placeholders avoid initializing a second random model.
    static func linear(_ input: Int, _ output: Int) -> Linear {
        Linear(weight: .zeros([output, input], dtype: .bfloat16),
               bias: .zeros([output], dtype: .bfloat16))
    }

    init(_ d: Dimensions = .init()) {
        dimensions = d
        input = Self.linear(8, d.width)
        timeIn = Self.linear(256, d.width)
        timeOut = Self.linear(d.width, d.width)
        shared = Self.linear(d.width, 6 * d.width)
        blocks = (0..<d.depth).map { _ in Block(d) }
        output = Self.linear(d.width, 8)
        super.init()
    }

    // Translate only known module paths. Numeric PyTorch Sequential indices
    // need not become sparse arrays in MLXNN's parameter tree.
    static func sourceKey(_ name: String) -> String {
        let paths = [
            "input": "input_layer", "output": "out_layer", "shared": "adaLN_modulation.1",
            "timeIn": "t_embedder.mlp.0", "timeOut": "t_embedder.mlp.2",
            "qkv": "self_attn.to_qkv", "selfOut": "self_attn.to_out",
            "query": "cross_attn.to_q", "kv": "cross_attn.to_kv", "crossOut": "cross_attn.to_out",
            "expand": "mlp.mlp.0", "contract": "mlp.mlp.2",
            "selfQ": "self_attn.q_rms_norm.gamma", "selfK": "self_attn.k_rms_norm.gamma",
            "crossQ": "cross_attn.q_rms_norm.gamma", "crossK": "cross_attn.k_rms_norm.gamma",
            "normWeight": "norm2.weight", "normBias": "norm2.bias",
        ]
        return name.components(separatedBy: ".").map { paths[$0] ?? $0 }.joined(separator: ".")
    }

    func load(from url: URL, promoteForDiagnostics: Bool = false) throws {
        try QuantizedCheckpoint.loadFlowWeights(
            into: self,
            blocks: blocks,
            blockDimensions: dimensions,
            from: url,
            label: "flow",
            sourceKey: Self.sourceKey,
            promoteForDiagnostics: promoteForDiagnostics
        )
    }

    struct Rotation {
        let cosine: MLXArray
        let sine: MLXArray

        init(_ d: Dimensions) {
            let r = d.resolution
            let bands = d.headWidth / 6
            let frequencies = (0..<bands).map { pow(Float(10000), -Float($0) / Float(bands)) }
            var angles: [Float] = []
            angles.reserveCapacity(r * r * r * d.headWidth / 2)
            for i in 0..<(r * r * r) {
                for coordinate in [i / (r * r), i / r % r, i % r] {
                    for frequency in frequencies { angles.append(Float(coordinate) * frequency) }
                }
                // Unpaired bands at the end have identity rotation.
                angles.append(contentsOf: repeatElement(0, count: d.headWidth / 2 - 3 * bands))
            }
            let phase = MLXArray(angles, [1, r * r * r, 1, d.headWidth / 2])
            cosine = cos(phase)
            sine = sin(phase)
        }

        /// Sparse 3D rotary phases matching upstream `SparseRotaryPositionEmbedder`.
        /// Coordinates are ordered `(x, y, z)`; trailing unpaired bands use identity rotation.
        init(coordinates: [SparseCoordinate], headWidth: Int) {
            let bands = headWidth / 6
            let frequencies = (0..<bands).map { pow(Float(10000), -Float($0) / Float(bands)) }
            let pad = headWidth / 2 - 3 * bands
            var angles: [Float] = []
            angles.reserveCapacity(coordinates.count * (headWidth / 2))
            for coord in coordinates {
                for axis in [coord.x, coord.y, coord.z] {
                    let value = Float(axis)
                    for frequency in frequencies { angles.append(value * frequency) }
                }
                angles.append(contentsOf: repeatElement(0, count: pad))
            }
            let phase = MLXArray(angles, [1, coordinates.count, 1, headWidth / 2])
            cosine = cos(phase)
            sine = sin(phase)
        }

        func apply(_ x: MLXArray) -> MLXArray {
            let pairs = x.asType(.float32).reshaped(Array(x.shape.dropLast()) + [-1, 2])
            let (a, b) = pairs.split(axis: -1)
            let real = a.squeezed(axis: -1)
            let imag = b.squeezed(axis: -1)
            return stacked([real * cosine - imag * sine, real * sine + imag * cosine], axis: -1)
                .reshaped(x.shape).asType(x.dtype)
        }
    }

    final class Block: Module {
        @ModuleInfo var qkv: Linear
        @ModuleInfo var selfOut: Linear
        @ModuleInfo var query: Linear
        @ModuleInfo var kv: Linear
        @ModuleInfo var crossOut: Linear
        @ModuleInfo var expand: Linear
        @ModuleInfo var contract: Linear
        @ParameterInfo var selfQ: MLXArray
        @ParameterInfo var selfK: MLXArray
        @ParameterInfo var crossQ: MLXArray
        @ParameterInfo var crossK: MLXArray
        @ParameterInfo var normWeight: MLXArray
        @ParameterInfo var normBias: MLXArray
        @ParameterInfo var modulation: MLXArray

        init(_ d: Dimensions) {
            let w = d.width
            _qkv.wrappedValue = linear(w, 3 * w)
            _selfOut.wrappedValue = linear(w, w)
            _query.wrappedValue = linear(w, w)
            _kv.wrappedValue = linear(d.context, 2 * w)
            _crossOut.wrappedValue = linear(w, w)
            _expand.wrappedValue = linear(w, d.hidden)
            _contract.wrappedValue = linear(d.hidden, w)
            let shape = [d.heads, d.headWidth]
            _selfQ.wrappedValue = .ones(shape, dtype: .bfloat16)
            _selfK.wrappedValue = .ones(shape, dtype: .bfloat16)
            _crossQ.wrappedValue = .ones(shape, dtype: .bfloat16)
            _crossK.wrappedValue = .ones(shape, dtype: .bfloat16)
            _normWeight.wrappedValue = .ones([w], dtype: .bfloat16)
            _normBias.wrappedValue = .zeros([w], dtype: .bfloat16)
            _modulation.wrappedValue = .zeros([6 * w], dtype: .bfloat16)
            super.init()
        }

        func applyQuantization(_ d: Dimensions, spec: QuantizationSpec) throws {
            let w = d.width
            let updates: [(String, Module)] = [
                ("qkv", try QuantizedCheckpoint.quantizedLinear(w, 3 * w, spec: spec)),
                ("selfOut", try QuantizedCheckpoint.quantizedLinear(w, w, spec: spec)),
                ("query", try QuantizedCheckpoint.quantizedLinear(w, w, spec: spec)),
                ("kv", try QuantizedCheckpoint.quantizedLinear(d.context, 2 * w, spec: spec)),
                ("crossOut", try QuantizedCheckpoint.quantizedLinear(w, w, spec: spec)),
                ("expand", try QuantizedCheckpoint.quantizedLinear(w, d.hidden, spec: spec)),
                ("contract", try QuantizedCheckpoint.quantizedLinear(d.hidden, w, spec: spec)),
            ]
            update(modules: ModuleChildren.unflattened(updates))
        }

        func resetToLinear(_ d: Dimensions) {
            guard qkv is Quantized else { return }
            let w = d.width
            let updates: [(String, Module)] = [
                ("qkv", linear(w, 3 * w)),
                ("selfOut", linear(w, w)),
                ("query", linear(w, w)),
                ("kv", linear(d.context, 2 * w)),
                ("crossOut", linear(w, w)),
                ("expand", linear(w, d.hidden)),
                ("contract", linear(d.hidden, w)),
            ]
            update(modules: ModuleChildren.unflattened(updates))
        }

        private func attention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, rotation: Rotation?) -> MLXArray {
            let heads = selfQ.shape[0], width = selfQ.shape[1]
            func grouped(_ x: MLXArray) -> MLXArray {
                x.reshaped([x.shape[0], x.shape[1], heads, width])
            }
            func normalized(_ x: MLXArray, _ gamma: MLXArray) -> MLXArray {
                let f = grouped(x).asType(.float32)
                let length = sqrt((f * f).sum(axis: -1, keepDims: true))
                let unit = f / maximum(length, Float(1e-12))
                let scaled = (unit * gamma.asType(.float32) * sqrt(Float(width))).asType(x.dtype)
                return (rotation?.apply(scaled) ?? scaled).transposed(0, 2, 1, 3)
            }
            let result = MLXFast.scaledDotProductAttention(
                queries: normalized(q, rotation == nil ? crossQ : selfQ),
                keys: normalized(k, rotation == nil ? crossK : selfK),
                values: grouped(v).transposed(0, 2, 1, 3), scale: 1 / sqrt(Float(width)), mask: nil)
            return result.transposed(0, 2, 1, 3).reshaped(q.shape)
        }

        // Round once after the tanh approximation. BF16 intermediate rounding
        // is amplified by the gated feed-forward residual.
        static func activation(_ hidden: MLXArray) -> MLXArray {
            geluApproximate(hidden.asType(.float32)).asType(hidden.dtype)
        }

        func callAsFunction(
            _ input: MLXArray, context: MLXArray, mod: MLXArray, rotation: Rotation,
            record: ((String, MLXArray) -> Void)? = nil
        ) -> MLXArray {
            let parts = (mod + modulation).expandedDimensions(axis: 1).split(parts: 6, axis: -1)
            func norm(_ x: MLXArray, affine: Bool = false) -> MLXArray {
                MLXFast.layerNorm(x.asType(.float32), weight: affine ? normWeight.asType(.float32) : nil,
                                  bias: affine ? normBias.asType(.float32) : nil, eps: 1e-6).asType(x.dtype)
            }
            let projections = qkv(norm(input) * (1 + parts[1]) + parts[0]).split(parts: 3, axis: -1)
            let attended = attention(projections[0], projections[1], projections[2], rotation: rotation)
            var x = input + selfOut(attended) * parts[2]
            record?("block_0_self", x)
            let (keys, values) = kv(context).split(axis: -1)
            x = x + crossOut(attention(query(norm(x, affine: true)), keys, values, rotation: nil))
            record?("block_0_cross", x)
            let hidden = expand(norm(x) * (1 + parts[4]) + parts[3])
            return x + contract(Self.activation(hidden)) * parts[5]
        }
    }

    func sample(
        noise: MLXArray, context: MLXArray, parameters: SamplerParameters,
        completedSteps: Int = 0, onStep: ((MLXArray) -> Void)? = nil
    ) throws -> MLXArray {
        let d = dimensions
        let r = d.resolution
        guard noise.shape == [1, r, r, r, 8], context.ndim == 3, context.shape[0] == 1,
              context.shape[1] > 0, context.shape[2] == d.context else {
            throw TRELLIS2Error.invalidConfiguration(reason: "invalid flow noise or conditioning shape")
        }
        let rotation = Rotation(d)
        let positive = context.asType(.bfloat16)
        let negative = MLXArray.zeros(context.shape, dtype: .bfloat16)
        let frequencies = Self.timeFrequencies()
        return try MLXFlowEulerSampler.sample(
            noise: noise, parameters: parameters, completedSteps: completedSteps, onStep: onStep
        ) { state, time, branch in
            self.predict(state, time: time, context: branch == .positive ? positive : negative,
                         rotation: rotation, frequencies: frequencies)
        }
    }

    private func predict(
        _ state: MLXArray, time: MLXArray, context: MLXArray, rotation: Rotation,
        frequencies: MLXArray, record: ((String, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        let phase = time.expandedDimensions(axis: 1) * frequencies
        let embedding = concatenated([cos(phase), sin(phase)], axis: -1)
        let t = timeOut(silu(timeIn(embedding)))
        let mod = shared(silu(t)).asType(context.dtype)
        var h = input(state.reshaped([1, -1, 8])).asType(context.dtype)
        record?("modulation", mod)
        record?("input", h)
        for (index, block) in blocks.enumerated() {
            h = block(h, context: context, mod: mod, rotation: rotation, record: index == 0 ? record : nil)
            record?("block_\(index)", h)
        }
        return output(MLXFast.layerNorm(h.asType(.float32), eps: 1e-5)).reshaped(state.shape)
    }

    /// Positive velocity at the final sparse preset time. The caller supplies
    /// the post-step-11 state. Only this diagnostic retains block activations.
    func finalBlockTrace(state: MLXArray, context: MLXArray) -> [String: MLXArray] {
        let p = SamplerParameters.sparseStructure
        let t = FlowEulerSampler.timestep(p.steps - 1, steps: p.steps, rescaleT: p.rescaleT)
        var trace: [String: MLXArray] = [:]
        let velocity = predict(state, time: MLXArray([Float(1000 * t)]),
                               context: context.asType(input.weight.dtype), rotation: Rotation(dimensions),
                               frequencies: Self.timeFrequencies()) { name, value in
            eval(value)
            trace[name] = value.asType(.float32)
        }
        trace["velocity"] = velocity
        return trace
    }

    static func timeFrequencies() -> MLXArray {
        MLXArray((0..<128).map { pow(Float(10000), -Float($0) / 128) })
    }
}
