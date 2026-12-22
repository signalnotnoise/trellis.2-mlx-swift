import CoreGraphics
import FLiToRuntime
import Foundation
import ImageIO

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
    /// ``generate(image:removeBackground:)``. For opaque images, supply
    /// `removeBackground` returning a same-size transparent cutout.
    /// - Throws: ``TRELLIS2Error`` or `CancellationError`.
    public func generate(
        imageData: Data,
        removeBackground: ((CGImage) throws -> CGImage)? = nil
    ) throws -> MeshWithVoxel {
        try generate(
            imageData: imageData,
            removeBackground: removeBackground,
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
    /// - Throws: ``TRELLIS2Error/missingCheckpoint(stem:)`` when `conditionerURL`
    ///   is `nil`, or any ``TRELLIS2Error`` / `CancellationError` from the pipeline.
    public func generate(
        image: CGImage,
        removeBackground: ((CGImage) throws -> CGImage)? = nil
    ) throws -> MeshWithVoxel {
        try generate(
            image: image,
            removeBackground: removeBackground,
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
