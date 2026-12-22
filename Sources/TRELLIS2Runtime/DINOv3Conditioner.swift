import FLiToRuntime
import Foundation
import MLX
import MLXNN

/// Call-local ViT-L/16 feature extractor for the Transformers 4.57 DINOv3
/// state dictionary. Inference and normalization use float32 throughout.
final class DINOv3Conditioner: Module {
    struct Dimensions {
        var width = 1024
        var depth = 24
        var heads = 16
        var patch = 16
        var registers = 4
    }

    let patch: DINOv2PatchEmbed
    let layer: [Block]
    let norm: LayerNorm
    @ParameterInfo var cls: MLXArray
    @ParameterInfo var registers: MLXArray
    @ParameterInfo var mask: MLXArray

    init(_ d: Dimensions = .init()) {
        patch = DINOv2PatchEmbed(embedDim: d.width, patchSize: d.patch)
        layer = (0..<d.depth).map { _ in Block(d) }
        norm = LayerNorm(dimensions: d.width)
        _cls.wrappedValue = .zeros([1, 1, d.width])
        _registers.wrappedValue = .zeros([1, d.registers, d.width])
        _mask.wrappedValue = .zeros([1, 1, d.width])
        super.init()
    }

    static func sourceKey(_ key: String) -> String {
        let paths = [
            "cls": "embeddings.cls_token", "mask": "embeddings.mask_token",
            "registers": "embeddings.register_tokens",
            "query": "attention.q_proj", "key": "attention.k_proj",
            "value": "attention.v_proj", "output": "attention.o_proj",
            "fc1": "up_proj", "fc2": "down_proj", "gamma": "lambda1",
        ]
        if key.hasPrefix("patch.proj.") {
            return key.replacingOccurrences(of: "patch.proj.", with: "embeddings.patch_embeddings.")
        }
        return key.components(separatedBy: ".").map { paths[$0] ?? $0 }.joined(separator: ".")
    }

    func load(from url: URL) throws {
        guard url.isFileURL, url.pathExtension == "safetensors" else {
            throw TRELLIS2Error.incompatibleWeights(reason: "expected local DINOv3 safetensors")
        }
        do {
            var source = try loadArrays(url: url, stream: .cpu)
            var mapped: [String: MLXArray] = [:]
            for (key, expected) in parameters().flattened() {
                let path = Self.sourceKey(key)
                guard let raw = source.removeValue(forKey: path),
                      [.float32, .float16, .bfloat16].contains(raw.dtype) else {
                    throw TRELLIS2Error.incompatibleWeights(reason: "expected floating-point \(path)")
                }
                let value = key == "patch.proj.weight" && raw.ndim == 4
                    ? raw.transposed(0, 2, 3, 1) : raw
                guard value.shape == expected.shape else {
                    throw TRELLIS2Error.incompatibleWeights(reason: "invalid shape for \(path)")
                }
                mapped[key] = value.asType(.float32)
            }
            if let extra = source.keys.sorted().first {
                throw TRELLIS2Error.incompatibleWeights(reason: "unexpected DINOv3 tensor \(extra)")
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

    /// Patch-center 2D RoPE. Zero phase leaves class and register tokens unchanged.
    struct Rotation {
        let cosine: MLXArray
        let sine: MLXArray

        init(rows: Int, columns: Int, prefix: Int, headWidth: Int) {
            let bands = headWidth / 4
            let frequencies = (0..<bands).map { 2 * Float.pi * pow(100, -Float($0) / Float(bands)) }
            var angles = [Float](repeating: 0, count: prefix * headWidth / 2)
            for row in 0..<rows {
                let y = (2 * Float(row) + 1) / Float(rows) - 1
                for column in 0..<columns {
                    let x = (2 * Float(column) + 1) / Float(columns) - 1
                    for frequency in frequencies { angles.append(y * frequency) }
                    for frequency in frequencies { angles.append(x * frequency) }
                }
            }
            let phase = MLXArray(angles, [1, 1, prefix + rows * columns, headWidth / 2])
            cosine = cos(phase)
            sine = sin(phase)
        }

        func apply(_ x: MLXArray) -> MLXArray {
            let (a, b) = x.split(axis: -1)
            return concatenated([a * cosine - b * sine, a * sine + b * cosine], axis: -1)
        }
    }

    final class Block: Module {
        let norm1, norm2: LayerNorm
        let query, key, value, output: Linear
        let layer_scale1, layer_scale2: LayerScale
        let mlp: GELUMLP
        let heads: Int

        init(_ d: Dimensions) {
            heads = d.heads
            norm1 = LayerNorm(dimensions: d.width, eps: 1e-5)
            norm2 = LayerNorm(dimensions: d.width, eps: 1e-5)
            query = Linear(d.width, d.width)
            key = Linear(d.width, d.width, bias: false)
            value = Linear(d.width, d.width)
            output = Linear(d.width, d.width)
            layer_scale1 = LayerScale(dimensions: d.width)
            layer_scale2 = LayerScale(dimensions: d.width)
            mlp = GELUMLP(inFeatures: d.width, hiddenFeatures: 4 * d.width, approximate: false)
            super.init()
        }

        func callAsFunction(_ input: MLXArray, rotation: Rotation) -> MLXArray {
            let normalized = norm1(input)
            let width = input.shape[2] / heads
            func project(_ linear: Linear) -> MLXArray {
                linear(normalized).reshaped([1, input.shape[1], heads, width]).transposed(0, 2, 1, 3)
            }
            let attention = MLXFast.scaledDotProductAttention(
                queries: rotation.apply(project(query)), keys: rotation.apply(project(key)),
                values: project(value), scale: 1 / sqrt(Float(width)), mask: nil)
            let x = input + layer_scale1(output(attention.transposed(0, 2, 1, 3).reshaped(input.shape)))
            return x + layer_scale2(mlp(norm2(x)))
        }
    }

    func features(_ pixels: MLXArray) -> MLXArray {
        let patches = patch(pixels)
        var x = concatenated([cls, registers, patches.tokens], axis: 1)
        let rotation = Rotation(rows: patches.ph, columns: patches.pw, prefix: 1 + registers.shape[1],
                                headWidth: x.shape[2] / layer[0].heads)
        for block in layer { x = block(x, rotation: rotation) }
        // TRELLIS consumes all unmasked tokens before the learned final norm.
        // Mask and learned norm parameters are still verified on load.
        return MLXFast.layerNorm(x, eps: 1e-5)
    }
}
