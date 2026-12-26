import CoreGraphics
import FLiToRuntime
import Foundation
import ImageIO

/// One stage tick emitted during TRELLIS.2 generation.
///
/// `phase` is a stable lowercase stage name. Generation emits, in order:
/// `conditioning`, `sparse-structure`, `sparse-decode`, `shape`,
/// `cascade-upsample` and `cascade-shape` (cascade pipelines only),
/// `texture`, `shape-decode`, `mesh-extraction`, and `texture-decode`
/// (the shape mesh is extracted before texture decoding so its
/// subdivision masks can guide the texture decoder).
/// Every phase emits `step` 0 when it starts and `step == totalSteps`
/// when it completes; steps never decrease within a phase and phases
/// never repeat, so consumers can map ticks onto a monotonic bar.
/// Flow phases count Euler steps; decoder phases count U-Net stages;
/// single-shot phases report `totalSteps == 1`.
public struct TRELLIS2GenerationProgress: Equatable, Sendable {
    /// Stable stage name (see type documentation for the ordered list).
    public var phase: String
    /// Units completed within `phase`, from 0 through `totalSteps`.
    public var step: Int
    /// Total units in `phase`; always at least 1.
    public var totalSteps: Int

    public init(phase: String, step: Int, totalSteps: Int) {
        self.phase = phase
        self.step = step
        self.totalSteps = totalSteps
    }

    /// Emits one tick to `handler` when non-nil, clamping `totalSteps` to at least 1.
    static func emit(
        _ handler: TRELLIS2ProgressHandler?, phase: String, step: Int, totalSteps: Int
    ) {
        handler?(TRELLIS2GenerationProgress(phase: phase, step: step, totalSteps: max(totalSteps, 1)))
    }
}

/// Synchronous progress sink for TRELLIS.2 generation. Called on the
/// generation thread between evaluated stages and sampler steps; keep
/// handlers cheap and hop to another actor for UI work.
public typealias TRELLIS2ProgressHandler = @Sendable (TRELLIS2GenerationProgress) -> Void

/// Facade for the TRELLIS.2 MLX runtime.
///
/// Initializing a runtime validates a converted bundle (manifest presence,
/// decodability, and presence of all eight required checkpoints) without loading
/// any tensors. Supply the separately licensed DINOv3 ViT-L/16 checkpoint via
/// `conditionerURL` to run full image-to-``MeshWithVoxel`` generation.
public struct TRELLIS2Runtime: Sendable {
    /// Package version string.
    public static var version: String { "0.1.0" }

    /// The bundle this runtime was validated against.
    public let bundleURL: URL
    /// Optional local DINOv3 ViT-L/16 safetensors file kept outside the bundle.
    public let conditionerURL: URL?
    /// The decoded bundle manifest.
    public let manifest: BundleManifest
    /// The pipeline configuration used for generation calls.
    public let configuration: TRELLIS2Configuration

    /// Creates a runtime after validating the bundle at `bundleURL`.
    ///
    /// - Parameters:
    ///   - bundleURL: Directory containing `manifest.json` and the 8 required checkpoints.
    ///   - conditionerURL: Optional external DINOv3 ViT-L/16 safetensors checkpoint.
    ///     Required when calling ``generate(imageData:removeBackground:)`` or
    ///     ``generate(image:removeBackground:)``.
    ///   - configuration: Pipeline preset, sampler settings, normalization, and seed.
    /// - Throws: ``TRELLIS2Error/bundleNotFound(path:)``,
    ///   ``TRELLIS2Error/manifestMissing(path:)``, or
    ///   ``TRELLIS2Error/manifestDecodingFailed(reason:)`` when the bundle
    ///   or its manifest is unusable,
    ///   ``TRELLIS2Error/missingCheckpoint(stem:)`` for the first required
    ///   checkpoint file that is absent, and
    ///   ``TRELLIS2Error/invalidConfiguration(reason:)`` before file access.
    public init(
        bundleURL: URL,
        conditionerURL: URL? = nil,
        configuration: TRELLIS2Configuration = .upstreamDefault
    ) throws {
        try configuration.validate()
        let manifest = try BundleManifest.load(from: bundleURL)
        let check = manifest.checkFiles(in: bundleURL)
        if let firstMissing = check.missingStems.first {
            throw TRELLIS2Error.missingCheckpoint(stem: firstMissing)
        }
        self.bundleURL = bundleURL
        self.conditionerURL = conditionerURL
        self.manifest = manifest
        self.configuration = configuration
    }

    /// Generates a PBR ``MeshWithVoxel`` from encoded image bytes.
    ///
    /// Decodes the first frame with ImageIO and delegates to
    /// ``generate(image:removeBackground:progress:)``. For opaque images, supply
    /// `removeBackground` returning a same-size transparent cutout.
    /// `progress` receives ordered ``TRELLIS2GenerationProgress`` stage ticks.
    /// - Throws: ``TRELLIS2Error`` or `CancellationError`.
    public func generate(
        imageData: Data,
        removeBackground: ((CGImage) throws -> CGImage)? = nil,
        progress: TRELLIS2ProgressHandler? = nil
    ) throws -> MeshWithVoxel {
        try generate(
            imageData: imageData,
            removeBackground: removeBackground,
            progress: progress,
            visionDimensions: .init(),
            sparseFlowDimensions: .init(),
            sparseDecoderConfig: .init(),
            shapeFlowDimensions: .shape,
            texFlowDimensions: .texture,
            shapeDecoderConfig: .shape,
            texDecoderConfig: .texture,
            sparseGridResolutionOverride: nil,
            cascadeUpsampleTimes: 4,
            cascadeLowResolution: 512
        )
    }

    /// Generates a PBR ``MeshWithVoxel`` from an upright first-frame `CGImage`.
    ///
    /// Runs the full 8-checkpoint pipeline with call-local `low_vram` scoping.
    /// For opaque images, supply `removeBackground` returning a same-size cutout.
    /// `progress` receives ordered ``TRELLIS2GenerationProgress`` stage ticks
    /// synchronously on the generation thread; cancellation is checked between
    /// stages and sampler steps and surfaces as `CancellationError`.
    /// - Throws: ``TRELLIS2Error/missingCheckpoint(stem:)`` when `conditionerURL`
    ///   is `nil`, or any ``TRELLIS2Error`` / `CancellationError` from the pipeline.
    public func generate(
        image: CGImage,
        removeBackground: ((CGImage) throws -> CGImage)? = nil,
        progress: TRELLIS2ProgressHandler? = nil
    ) throws -> MeshWithVoxel {
        try generate(
            image: image,
            removeBackground: removeBackground,
            progress: progress,
            visionDimensions: .init(),
            sparseFlowDimensions: .init(),
            sparseDecoderConfig: .init(),
            shapeFlowDimensions: .shape,
            texFlowDimensions: .texture,
            shapeDecoderConfig: .shape,
            texDecoderConfig: .texture,
            sparseGridResolutionOverride: nil,
            cascadeUpsampleTimes: 4,
            cascadeLowResolution: 512
        )
    }

    func generate(
        imageData: Data,
        removeBackground: ((CGImage) throws -> CGImage)?,
        progress: TRELLIS2ProgressHandler? = nil,
        visionDimensions: DINOv3Conditioner.Dimensions,
        sparseFlowDimensions: SparseStructureFlowModel.Dimensions,
        sparseDecoderConfig: SparseStructureDecoderConfiguration,
        shapeFlowDimensions: SLatFlowModel.Dimensions,
        texFlowDimensions: SLatFlowModel.Dimensions,
        shapeDecoderConfig: SparseUnetVaeDecoder.Configuration,
        texDecoderConfig: SparseUnetVaeDecoder.Configuration,
        sparseGridResolutionOverride: Int?,
        cascadeUpsampleTimes: Int,
        cascadeLowResolution: Int
    ) throws -> MeshWithVoxel {
        guard let source = CGImageSourceCreateWithData(imageData as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw TRELLIS2Error.invalidImage(reason: "could not decode image data")
        }
        return try generate(
            image: image,
            removeBackground: removeBackground,
            progress: progress,
            visionDimensions: visionDimensions,
            sparseFlowDimensions: sparseFlowDimensions,
            sparseDecoderConfig: sparseDecoderConfig,
            shapeFlowDimensions: shapeFlowDimensions,
            texFlowDimensions: texFlowDimensions,
            shapeDecoderConfig: shapeDecoderConfig,
            texDecoderConfig: texDecoderConfig,
            sparseGridResolutionOverride: sparseGridResolutionOverride,
            cascadeUpsampleTimes: cascadeUpsampleTimes,
            cascadeLowResolution: cascadeLowResolution
        )
    }

    func generate(
        image: CGImage,
        removeBackground: ((CGImage) throws -> CGImage)?,
        progress: TRELLIS2ProgressHandler? = nil,
        visionDimensions: DINOv3Conditioner.Dimensions,
        sparseFlowDimensions: SparseStructureFlowModel.Dimensions,
        sparseDecoderConfig: SparseStructureDecoderConfiguration,
        shapeFlowDimensions: SLatFlowModel.Dimensions,
        texFlowDimensions: SLatFlowModel.Dimensions,
        shapeDecoderConfig: SparseUnetVaeDecoder.Configuration,
        texDecoderConfig: SparseUnetVaeDecoder.Configuration,
        sparseGridResolutionOverride: Int?,
        cascadeUpsampleTimes: Int,
        cascadeLowResolution: Int
    ) throws -> MeshWithVoxel {
        guard let conditionerURL else {
            throw TRELLIS2Error.missingCheckpoint(stem: "dinov3-vitl16-pretrain-lvd1689m")
        }
        let checkpoints = try PipelineCheckpoints(bundleURL: bundleURL, conditioner: conditionerURL)
        return try TextureSLatStage.generate(
            image: image,
            checkpoints: checkpoints,
            configuration: configuration,
            fillHoles: true,
            maxHolePerimeter: 3e-2,
            removeBackground: removeBackground,
            progress: progress,
            visionDimensions: visionDimensions,
            sparseFlowDimensions: sparseFlowDimensions,
            sparseDecoderConfig: sparseDecoderConfig,
            shapeFlowDimensions: shapeFlowDimensions,
            texFlowDimensions: texFlowDimensions,
            shapeDecoderConfig: shapeDecoderConfig,
            texDecoderConfig: texDecoderConfig,
            sparseGridResolutionOverride: sparseGridResolutionOverride,
            cascadeUpsampleTimes: cascadeUpsampleTimes,
            cascadeLowResolution: cascadeLowResolution
        )
    }
}
