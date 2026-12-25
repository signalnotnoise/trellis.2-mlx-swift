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
    /// and seed. Invalid requests, missing DINOv3 checkpoints, and
    /// unreadable files fail before inference. Emits no progress yet.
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
        return try Self.geometry(effectiveRuntime.generate(image: image))
    }

    // O-Voxel material rows are per voxel. They cannot be used as vertex RGB.
    static func geometry(_ mesh: MeshWithVoxel) throws -> MLX3DOutput {
        guard !mesh.faces.isEmpty,
              mesh.vertices.allSatisfy({ $0.count == 3 && $0.allSatisfy(\.isFinite) }),
              mesh.faces.allSatisfy({ $0.count == 3 }) else {
            throw MLX3DProviderError.invalidOutput(descriptor.id)
        }
        let result = Mesh(
            positions: mesh.vertices.flatMap { $0 }, faces: mesh.faces.flatMap { $0 }
        )
        guard result.invalidFaceCount == 0 else {
            throw MLX3DProviderError.invalidOutput(descriptor.id)
        }
        return .meshes([result])
    }
}
