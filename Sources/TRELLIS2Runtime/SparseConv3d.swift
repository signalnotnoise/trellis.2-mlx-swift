import Foundation
import MLX
import MLXNN

/// Submanifold 3×3×3 sparse 3D convolution matching upstream `FlexGEMM` layout
/// (`weight: [outChannels, 3, 3, 3, inChannels]`, `bias: [outChannels]`).
///
/// Instead of materializing a 27× `im2col` tensor, forward passes accumulate each
/// active neighbor offset directly via `take` and `at[].add`, keeping memory
/// proportional to the active voxel count. Dot products run in the tensor dtype
/// (FP16 in production, FP32 under diagnostics) and cross-offset sums accumulate
/// in FP32 before returning to `features.dtype`.
///
/// In quantized mode (`sparse_unet_decoder` scope) `weight` instead holds affine
/// packed `uint32` kernels flattened to `[27 * outChannels, inChannels * bits / 32]`
/// in `(kernelIndex, outChannel)` row order, with FP16 `scales` / `quantBiases`
/// of shape `[27 * outChannels, inChannels / groupSize]`. Each offset then runs
/// through `quantizedMM`; accumulation and bias handling are unchanged.
final class SparseConv3d: Module {
    struct NeighborMap {
        struct Offset {
            let kernelIndex: Int
            let sourceIndices: MLXArray
            let destinationIndices: MLXArray
        }

        let count: Int
        let offsets: [Offset]

        /// Builds active-neighbor scatter/gather pairs for a 3×3×3 stencil.
        ///
        /// Matches `FlexGEMM`: offsets iterate `dx, dy, dz` in `(-1, 0, 1)`,
        /// `kernelIndex = (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)`, and neighbors
        /// are looked up at `(batch, x + dx, y + dy, z + dz)`. The center tap
        /// (`kernelIndex == 13`) is applied directly without indexing.
        init(coordinates: [SparseCoordinate]) {
            count = coordinates.count
            guard !coordinates.isEmpty else {
                offsets = []
                return
            }
            var lookup: [SparseCoordinate: Int32] = [:]
            lookup.reserveCapacity(coordinates.count)
            for (index, coordinate) in coordinates.enumerated() {
                if lookup[coordinate] == nil {
                    lookup[coordinate] = Int32(index)
                }
            }
            var built: [Offset] = []
            built.reserveCapacity(26)
            for dx in Int32(-1)...1 {
                for dy in Int32(-1)...1 {
                    for dz in Int32(-1)...1 {
                        let kernelIndex = Int((dx + 1) * 9 + (dy + 1) * 3 + (dz + 1))
                        if kernelIndex == 13 { continue }
                        var sources: [Int32] = []
                        var destinations: [Int32] = []
                        for (destination, coordinate) in coordinates.enumerated() {
                            let neighbor = SparseCoordinate(
                                batch: coordinate.batch,
                                x: coordinate.x + dx,
                                y: coordinate.y + dy,
                                z: coordinate.z + dz
                            )
                            if let source = lookup[neighbor] {
                                sources.append(source)
                                destinations.append(Int32(destination))
                            }
                        }
                        if !sources.isEmpty {
                            built.append(Offset(
                                kernelIndex: kernelIndex,
                                sourceIndices: MLXArray(sources),
                                destinationIndices: MLXArray(destinations)
                            ))
                        }
                    }
                }
            }
            offsets = built
        }

        /// Expands coarse coordinates by 2× using an `[N, 8]` subdivision mask.
        ///
        /// Matches upstream `SparseChannel2Spatial(2)` bit ordering:
        /// `dx = subidx & 1` (LSB), `dy = (subidx >> 1) & 1`, `dz = (subidx >> 2) & 1` (MSB).
        /// Preserves `(parentIndex, subidx)` ordering so gathered features stay aligned
        /// with the child coordinates.
        static func upsample(
            coordinates: [SparseCoordinate],
            mask: MLXArray
        ) throws -> (coordinates: [SparseCoordinate], gatherIndices: MLXArray, parentIndices: MLXArray) {
            guard mask.shape == [coordinates.count, 8] else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "expected subdivision mask shape [\(coordinates.count), 8], got \(mask.shape)"
                )
            }
            let active = mask.asType(.bool).asArray(Bool.self)
            var outCoordinates: [SparseCoordinate] = []
            var gatherIndices: [Int32] = []
            var parentIndices: [Int32] = []
            for (parent, coordinate) in coordinates.enumerated() {
                for subidx in 0..<8 {
                    let flatIndex = parent * 8 + subidx
                    guard active[flatIndex] else { continue }
                    let dx = Int32(subidx & 1)
                    let dy = Int32((subidx >> 1) & 1)
                    let dz = Int32((subidx >> 2) & 1)
                    outCoordinates.append(SparseCoordinate(
                        batch: coordinate.batch,
                        x: 2 * coordinate.x + dx,
                        y: 2 * coordinate.y + dy,
                        z: 2 * coordinate.z + dz
                    ))
                    gatherIndices.append(Int32(flatIndex))
                    parentIndices.append(Int32(parent))
                }
            }
            guard !outCoordinates.isEmpty else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "subdivision mask produced zero active voxels"
                )
            }
            return (
                coordinates: outCoordinates,
                gatherIndices: MLXArray(gatherIndices),
                parentIndices: MLXArray(parentIndices)
            )
        }

        /// Rearranges `[N, C_out * 8]` features into active child rows `[M, C_out]`
        /// using the `gatherIndices` returned by ``upsample(coordinates:mask:)``.
        static func channelToSpatial(_ features: MLXArray, gatherIndices: MLXArray) -> MLXArray {
            precondition(features.ndim == 2 && features.shape[1] % 8 == 0,
                         "channelToSpatial expects [N, C * 8] features")
            let outChannels = features.shape[1] / 8
            return features
                .reshaped([features.shape[0] * 8, outChannels])
                .take(gatherIndices, axis: 0)
        }
    }

    let inChannels: Int
    let outChannels: Int
    /// Affine quantization spec when this convolution was built for a quantized
    /// checkpoint; `nil` for the original FP16 layout.
    let quantization: QuantizationSpec?
    @ParameterInfo var weight: MLXArray
    @ParameterInfo var bias: MLXArray
    @ParameterInfo var scales: MLXArray?
    @ParameterInfo var quantBiases: MLXArray?

    init(inChannels: Int, outChannels: Int, quantization: QuantizationSpec? = nil) {
        precondition(inChannels > 0 && outChannels > 0)
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.quantization = quantization
        if let quantization {
            precondition(inChannels.isMultiple(of: quantization.groupSize)
                         && (inChannels * quantization.bits).isMultiple(of: 32),
                         "quantized conv dimensions [\(outChannels), \(inChannels)] "
                         + "are incompatible with q\(quantization.bits)g\(quantization.groupSize)")
            let packedWidth = (inChannels * quantization.bits) / 32
            let groupCount = inChannels / quantization.groupSize
            _weight.wrappedValue = .zeros([27 * outChannels, packedWidth], dtype: .uint32)
            _scales.wrappedValue = .zeros([27 * outChannels, groupCount], dtype: .float16)
            _quantBiases.wrappedValue = .zeros([27 * outChannels, groupCount], dtype: .float16)
        } else {
            _weight.wrappedValue = .zeros([outChannels, 3, 3, 3, inChannels], dtype: .float16)
        }
        _bias.wrappedValue = .zeros([outChannels], dtype: .float16)
        super.init()
    }

    /// Builds a quantized convolution after validating `spec` and channel divisibility.
    static func quantized(inChannels: Int, outChannels: Int, spec: QuantizationSpec) throws -> SparseConv3d {
        do {
            try spec.validate()
        } catch let error as TRELLIS2Error {
            throw TRELLIS2Error.incompatibleWeights(reason: String(describing: error))
        }
        guard inChannels > 0, outChannels > 0,
              inChannels.isMultiple(of: spec.groupSize),
              (inChannels * spec.bits).isMultiple(of: 32) else {
            throw TRELLIS2Error.incompatibleWeights(
                reason: "conv dimensions [\(outChannels), \(inChannels)] are incompatible with q\(spec.bits)g\(spec.groupSize)"
            )
        }
        return SparseConv3d(inChannels: inChannels, outChannels: outChannels, quantization: spec)
    }

    func callAsFunction(_ features: MLXArray, map: NeighborMap) -> MLXArray {
        precondition(features.shape == [map.count, inChannels],
                     "expected [\(map.count), \(inChannels)] sparse features, got \(features.shape)")
        guard map.count > 0 else {
            return .zeros([0, outChannels], dtype: features.dtype)
        }
        if let quantization, let scales, let quantBiases {
            return quantizedForward(features, map: map, spec: quantization, scales: scales, quantBiases: quantBiases)
        }
        let kernels = weight
            .reshaped([outChannels, 27, inChannels])
            .transposed(1, 2, 0)
            .split(parts: 27, axis: 0)
        var acc = matmul(features, kernels[13].squeezed(axis: 0)).asType(.float32) + bias.asType(.float32)
        for offset in map.offsets {
            let gathered = features.take(offset.sourceIndices, axis: 0)
            let contribution = matmul(gathered, kernels[offset.kernelIndex].squeezed(axis: 0)).asType(.float32)
            acc = acc.at[offset.destinationIndices].add(contribution)
        }
        return acc.asType(features.dtype)
    }

    private func quantizedForward(
        _ features: MLXArray,
        map: NeighborMap,
        spec: QuantizationSpec,
        scales: MLXArray,
        quantBiases: MLXArray
    ) -> MLXArray {
        let packedKernels = weight.split(parts: 27, axis: 0)
        let scaleKernels = scales.split(parts: 27, axis: 0)
        let biasKernels = quantBiases.split(parts: 27, axis: 0)
        func apply(_ rows: MLXArray, kernelIndex: Int) -> MLXArray {
            quantizedMM(
                rows, packedKernels[kernelIndex],
                scales: scaleKernels[kernelIndex], biases: biasKernels[kernelIndex],
                transpose: true, groupSize: spec.groupSize, bits: spec.bits, mode: .affine
            ).asType(.float32)
        }
        var acc = apply(features, kernelIndex: 13) + bias.asType(.float32)
        for offset in map.offsets {
            let gathered = features.take(offset.sourceIndices, axis: 0)
            acc = acc.at[offset.destinationIndices].add(apply(gathered, kernelIndex: offset.kernelIndex))
        }
        return acc.asType(features.dtype)
    }
}
