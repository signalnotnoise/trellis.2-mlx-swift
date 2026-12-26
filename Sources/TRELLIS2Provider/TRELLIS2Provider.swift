import struct MLX3DRuntime.Mesh
import MLX3DRuntime
import TRELLIS2Runtime

/// Per-request TRELLIS.2 settings, passed as
/// `MLX3DImageMeshOptions.custom(TRELLIS2GenerationOptions(...))`.
/// Defaults match the upstream pipeline (`1024_cascade`, seed 42).
public struct TRELLIS2GenerationOptions: Sendable, Equatable {
    public var pipelineType: TRELLIS2PipelineType
    public var seed: UInt64

    public init(pipelineType: TRELLIS2PipelineType = .default, seed: UInt64 = 42) {
        self.pipelineType = pipelineType
        self.seed = seed
    }

    /// The runtime configuration for these options (upstream defaults with
    /// pipeline type and seed overridden).
    public var configuration: TRELLIS2Configuration {
        var config = TRELLIS2Configuration.upstreamDefault
        config.pipelineType = pipelineType
        config.seed = seed
        return config
    }
}

/// Opt-in TRELLIS.2 provider. Register explicitly with an MLX3DSession.
/// Pass the external DINOv3 ViT-L/16 checkpoint as `key.auxiliaryURLs[0]`.
public struct TRELLIS2Provider: MLX3DLoadableProvider {
    public static let descriptor = MLX3DProviderDescriptor(
        id: "trellis2", displayName: "TRELLIS.2 (experimental)", capabilities: [.imageToMesh]
    )

    private let runtime: TRELLIS2Runtime

    /// Validates a local TRELLIS2 bundle and optional single external DINOv3
    /// checkpoint in `key.auxiliaryURLs`. Throws a provider error for unsupported
    /// key options or a TRELLIS2Error for an invalid bundle. Reads no tensors.
    public static func load(from key: MLX3DProviderKey) async throws -> Self {
        guard key.id == descriptor.id, key.bpeVocabularyURL == nil,
              key.auxiliaryURLs.count <= 1, key.precision == .float32 else {
            throw MLX3DProviderError.incompatibleOptions(key.id)
        }
        return try Self(
            runtime: TRELLIS2Runtime(
                bundleURL: key.bundleURL,
                conditionerURL: key.auxiliaryURLs.first
            )
        )
    }

    /// Decodes one image with the session's first-frame semantics and runs
    /// `TRELLIS2Runtime.generate(image:)`. Accepts `.automatic` options
    /// (upstream defaults from load time) or
    /// `.custom(TRELLIS2GenerationOptions)` for per-request pipeline type
    /// and seed. Runtime stage ticks are forwarded to `progress` verbatim
    /// (phase name, step, totalSteps; see `TRELLIS2GenerationProgress` for
    /// the ordered phase list). Invalid requests, missing DINOv3
    /// checkpoints, and unreadable files fail before inference.
    public func generate(
        _ request: MLX3DRequest, progress: MLX3DProgressHandler?
    ) async throws -> MLX3DOutput {
        let id = Self.descriptor.id
        guard case let .imageToMesh(input, count, options) = request else {
            throw MLX3DProviderError.unsupportedRequest(id, request.capability)
        }
        guard (count ?? 1) == 1 else {
            throw MLX3DProviderError.incompatibleOptions(id)
        }
        let effectiveRuntime: TRELLIS2Runtime
        switch options {
        case .automatic:
            effectiveRuntime = runtime
        case .custom(let value):
            guard let custom = value as? TRELLIS2GenerationOptions else {
                throw MLX3DProviderError.incompatibleOptions(id)
            }
            effectiveRuntime = try TRELLIS2Runtime(
                bundleURL: runtime.bundleURL,
                conditionerURL: runtime.conditionerURL,
                configuration: custom.configuration
            )
        default:
            throw MLX3DProviderError.incompatibleOptions(id)
        }
        try Task.checkCancellation()
        let image = try input.decoded()
        try Task.checkCancellation()
        let generated = try effectiveRuntime.generate(
            image: image,
            progress: { tick in
                progress?(
                    MLX3DGenerationEvent(
                        phase: tick.phase, step: tick.step, totalSteps: tick.totalSteps
                    )
                )
            }
        )
        return try Self.geometry(generated)
    }

    /// Converts a runtime `MeshWithVoxel` into the shared MLX3D `Mesh`.
    ///
    /// Positions pass through unchanged in TRELLIS.2's native Z-up space:
    /// the shared runtime contract stores meshes in generator coordinates
    /// and converts to Y-up only at export, so converting here would
    /// double-convert on export and break Z-up consumers.
    ///
    /// When voxel attributes are present, base color is sampled at the
    /// native vertices (trilinear, mirroring upstream `query_vertex_attrs`)
    /// and stored once as packed sRGB `vertexColors` in `[0, 1]`; metallic,
    /// roughness, and opacity attach as linear per-vertex `MeshPBR`
    /// channels under one `.blend` material. Sampling uses the flat
    /// sampler, so peak extra memory is 12 floats per vertex (one packed
    /// 6-channel buffer plus the split output channels) with no per-vertex
    /// row allocations. Meshes without voxel attributes stay geometry-only
    /// (`vertexColors` and `pbr` both nil) for existing consumers.
    /// Flattens 3-element vertex rows by bulk-copying each contiguous row.
    ///
    /// - Precondition: Every row has exactly 3 elements. `geometry(_:)`
    ///   validates this on public input and throws before calling here; the
    ///   precondition rechecks each row immediately before its unsafe copy
    ///   so no other caller can over-read a short row.
    static func flattenRows3(_ rows: [[Float]]) -> [Float] {
        [Float](unsafeUninitializedCapacity: rows.count * 3) { buffer, initializedCount in
            guard let base = buffer.baseAddress else { return }
            for (index, row) in rows.enumerated() {
                precondition(row.count == 3, "flattenRows3 requires 3-element rows")
                row.withUnsafeBufferPointer { source in
                    if let sourceBase = source.baseAddress {
                        (base + index * 3).initialize(from: sourceBase, count: 3)
                    }
                }
            }
            initializedCount = rows.count * 3
        }
    }

    /// Flattens 3-element face rows by bulk-copying each contiguous row.
    ///
    /// - Precondition: Every row has exactly 3 elements (see the `Float`
    ///   overload; `geometry(_:)` throws on malformed public input first).
    static func flattenRows3(_ rows: [[Int32]]) -> [Int32] {
        [Int32](unsafeUninitializedCapacity: rows.count * 3) { buffer, initializedCount in
            guard let base = buffer.baseAddress else { return }
            for (index, row) in rows.enumerated() {
                precondition(row.count == 3, "flattenRows3 requires 3-element rows")
                row.withUnsafeBufferPointer { source in
                    if let sourceBase = source.baseAddress {
                        (base + index * 3).initialize(from: sourceBase, count: 3)
                    }
                }
            }
            initializedCount = rows.count * 3
        }
    }

    static func geometry(_ mesh: MeshWithVoxel) throws -> MLX3DOutput {
        guard !mesh.faces.isEmpty,
              mesh.vertices.allSatisfy({ $0.count == 3 && $0.allSatisfy(\.isFinite) }),
              mesh.faces.allSatisfy({ $0.count == 3 }) else {
            throw MLX3DProviderError.invalidOutput(descriptor.id)
        }
        let positions = flattenRows3(mesh.vertices)
        let faces = flattenRows3(mesh.faces)
        let plain = Mesh(positions: positions, faces: faces)
        guard plain.invalidFaceCount == 0 else {
            throw MLX3DProviderError.invalidOutput(descriptor.id)
        }
        guard !mesh.coords.isEmpty, !mesh.attrs.isEmpty else {
            return .meshes([plain])
        }
        let channels = PBRAttributeLayout.upstream.channelCount
        let vertexCount = mesh.vertices.count
        let flat: [Float]
        do {
            flat = try mesh.queryVertexAttributesFlat(mode: .trilinear)
        } catch {
            throw MLX3DProviderError.invalidOutput(descriptor.id)
        }
        guard flat.count == vertexCount * channels else {
            throw MLX3DProviderError.invalidOutput(descriptor.id)
        }
        // Deinterleave the packed 6-channel samples with direct pointer writes.
        func deinterleaved(offset: Int, stride: Int) -> [Float] {
            [Float](unsafeUninitializedCapacity: vertexCount * stride) { buffer, initializedCount in
                guard let base = buffer.baseAddress else { return }
                flat.withUnsafeBufferPointer { source in
                    guard let sourceBase = source.baseAddress else { return }
                    for vertex in 0..<vertexCount {
                        for component in 0..<stride {
                            (base + vertex * stride + component).initialize(
                                to: clamp01(sourceBase[vertex * channels + offset + component])
                            )
                        }
                    }
                }
                initializedCount = vertexCount * stride
            }
        }
        let rgb = deinterleaved(offset: 0, stride: 3)
        let metallic = deinterleaved(offset: 3, stride: 1)
        let roughness = deinterleaved(offset: 4, stride: 1)
        let opacity = deinterleaved(offset: 5, stride: 1)
        let result = Mesh(
            positions: positions,
            faces: faces,
            vertexColors: rgb,
            pbr: MeshPBR(
                materials: [PBRMaterial(alphaMode: .blend)],
                metallic: metallic,
                roughness: roughness,
                opacity: opacity
            )
        )
        do {
            try result.validatePBR()
        } catch {
            throw MLX3DProviderError.invalidOutput(descriptor.id)
        }
        return .meshes([result])
    }

    private static func clamp01(_ value: Float) -> Float {
        min(max(value, 0), 1)
    }
}
