import Foundation
import MLX
import MLXNN

/// Wrapper around ``SparseUnetVaeDecoder`` implementing upstream
/// `FlexiDualGridVaeDecoder` post-processing and cascade coordinate quantization.
///
/// The 7 FP32 raw decoder channels are split into dual-grid vertex offsets
/// (`[0..<3]`), edge-intersection flags (`[3..<6]`), and quad interpolation
/// weights (`[6..<7]`). Mesh extraction itself is handled in a later milestone.
final class FlexiDualGridDecoder {
    struct DualGridOutput {
        let coordinates: [SparseCoordinate]
        let vertices: MLXArray
        let intersected: MLXArray
        let quadLerp: MLXArray
        let subdivisions: [MLXArray]
    }

    struct DecodedMesh {
        let mesh: Mesh
        let coordinates: [SparseCoordinate]
        let subdivisions: [MLXArray]
    }

    let decoder: SparseUnetVaeDecoder
    let voxelMargin: Float

    init(
        configuration: SparseUnetVaeDecoder.Configuration = .shape,
        voxelMargin: Float = 0.5
    ) {
        precondition(configuration.predSubdiv && configuration.outChannels == 7,
                     "FlexiDualGridDecoder requires predSubdiv and 7 output channels")
        precondition(voxelMargin.isFinite && voxelMargin >= 0,
                     "voxelMargin must be finite and non-negative")
        decoder = SparseUnetVaeDecoder(configuration)
        self.voxelMargin = voxelMargin
    }

    func load(from url: URL, promoteForDiagnostics: Bool = false) throws {
        try decoder.load(from: url, promoteForDiagnostics: promoteForDiagnostics)
    }

    /// Decodes a shape SLat into FlexiDualGrid fields in FP32/Bool.
    ///
    /// - Throws: ``TRELLIS2Error/invalidConfiguration(reason:)`` if inputs or
    ///   decoded outputs are non-finite or malformed.
    func decode(
        coordinates: [SparseCoordinate], features: MLXArray,
        onStage: ((Int, Int) -> Void)? = nil
    ) throws -> DualGridOutput {
        let decoded = try decoder.decode(coordinates: coordinates, features: features, onStage: onStage)
        let raw = decoded.features.asType(.float32)
        guard all(abs(raw) .< Float.infinity).item(Bool.self) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "FlexiDualGrid decoder produced non-finite logits"
            )
        }
        let vertices = (1 + 2 * voxelMargin) * sigmoid(raw[0..., 0..<3]) - voxelMargin
        let intersected = raw[0..., 3..<6] .> 0
        let quadLerp = softplus(raw[0..., 6..<7])
        eval(vertices, intersected, quadLerp)
        guard all(abs(vertices) .< Float.infinity).item(Bool.self),
              all(abs(quadLerp) .< Float.infinity).item(Bool.self) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "FlexiDualGrid post-processing produced non-finite values"
            )
        }
        return DualGridOutput(
            coordinates: decoded.coordinates,
            vertices: vertices,
            intersected: intersected,
            quadLerp: quadLerp,
            subdivisions: decoded.subdivisions
        )
    }

    func upsample(
        coordinates: [SparseCoordinate],
        features: MLXArray,
        upsampleTimes: Int = 4
    ) throws -> [SparseCoordinate] {
        try decoder.upsample(
            coordinates: coordinates,
            features: features,
            upsampleTimes: upsampleTimes
        )
    }

    /// Decodes a shape SLat directly into a triangle mesh via ``DualGridMeshExtractor``.
    ///
    /// Performs bulk host readback with zero scalar MLX indexing. Optionally caps
    /// small manifold boundary loops via ``DualGridMeshExtractor/fillHoles(_:maxHolePerimeter:)``.
    func decodeMesh(
        coordinates: [SparseCoordinate],
        features: MLXArray,
        resolution: Int,
        aabb: DualGridMeshExtractor.AABB = .unitCentered,
        fillHoles: Bool = false,
        maxHolePerimeter: Float = 3e-2,
        progress: TRELLIS2ProgressHandler? = nil
    ) throws -> DecodedMesh {
        TRELLIS2GenerationProgress.emit(
            progress, phase: "shape-decode", step: 0, totalSteps: decoder.stages.count
        )
        let output = try decode(coordinates: coordinates, features: features) { completed, total in
            TRELLIS2GenerationProgress.emit(
                progress, phase: "shape-decode", step: completed, totalSteps: total
            )
        }
        TRELLIS2GenerationProgress.emit(progress, phase: "mesh-extraction", step: 0, totalSteps: 1)
        let vertices = output.vertices.asArray(Float.self)
        let intersected = output.intersected.asArray(Bool.self)
        let splitWeights = output.quadLerp.asArray(Float.self)
        var mesh = try DualGridMeshExtractor.extract(
            coordinates: output.coordinates,
            dualVertices: vertices,
            intersected: intersected,
            splitWeights: splitWeights,
            gridSize: resolution,
            aabb: aabb
        )
        if fillHoles {
            mesh = try DualGridMeshExtractor.fillHoles(mesh, maxHolePerimeter: maxHolePerimeter)
        }
        TRELLIS2GenerationProgress.emit(progress, phase: "mesh-extraction", step: 1, totalSteps: 1)
        return DecodedMesh(
            mesh: mesh,
            coordinates: output.coordinates,
            subdivisions: output.subdivisions
        )
    }

    /// Quantizes low-resolution coordinates onto the high-resolution cascade grid,
    /// stepping `hrResolution` down by 128 until the unique voxel count is strictly
    /// below `maxNumTokens` or `hrResolution <= 1024`.
    static func quantizeCascadeCoordinates(
        _ coordinates: [SparseCoordinate],
        lowResolution: Int,
        targetResolution: Int,
        maxNumTokens: Int
    ) throws -> (coordinates: SparseTensor, resolution: Int) {
        guard !coordinates.isEmpty else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "cascade quantization requires nonempty coordinates"
            )
        }
        guard lowResolution > 0, targetResolution >= 16, targetResolution % 16 == 0,
              maxNumTokens > 0 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "invalid cascade quantization resolution or token budget"
            )
        }
        var hrResolution = targetResolution
        while true {
            let scale = Double(hrResolution / 16) / Double(lowResolution)
            let quantized = coordinates.map { coordinate in
                SparseCoordinate(
                    batch: coordinate.batch,
                    x: Int32((Double(coordinate.x) + 0.5) * scale),
                    y: Int32((Double(coordinate.y) + 0.5) * scale),
                    z: Int32((Double(coordinate.z) + 0.5) * scale)
                )
            }
            let unique = SparseTensor(coordinates: quantized)
            if unique.count < maxNumTokens || hrResolution <= 1024 {
                return (unique, hrResolution)
            }
            hrResolution -= 128
        }
    }
}
