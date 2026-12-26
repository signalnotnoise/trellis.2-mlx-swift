import CoreGraphics
import FLiToRuntime
import Foundation
import MLX

/// Local checkpoint URLs needed for full image-to-PBR-`MeshWithVoxel` generation.
///
/// The separately licensed DINOv3 conditioner remains outside the eight-checkpoint
/// bundle. Only the flow checkpoints required by the chosen pipeline mode must be
/// non-nil (`512` flows for `.resolution512`, `1024` flows for `.resolution1024`,
/// and both shape flows plus `texSLatFlow1024` for `.cascade1024` / `.cascade1536`).
public struct PipelineCheckpoints: Equatable, Sendable {
    public var conditioner: URL
    public var sparseStructureFlow: URL
    public var sparseStructureDecoder: URL
    public var shapeSLatFlow512: URL?
    public var shapeSLatFlow1024: URL?
    public var shapeSLatDecoder: URL
    public var texSLatFlow512: URL?
    public var texSLatFlow1024: URL?
    public var texSLatDecoder: URL

    public init(
        conditioner: URL,
        sparseStructureFlow: URL,
        sparseStructureDecoder: URL,
        shapeSLatFlow512: URL? = nil,
        shapeSLatFlow1024: URL? = nil,
        shapeSLatDecoder: URL,
        texSLatFlow512: URL? = nil,
        texSLatFlow1024: URL? = nil,
        texSLatDecoder: URL
    ) {
        self.conditioner = conditioner
        self.sparseStructureFlow = sparseStructureFlow
        self.sparseStructureDecoder = sparseStructureDecoder
        self.shapeSLatFlow512 = shapeSLatFlow512
        self.shapeSLatFlow1024 = shapeSLatFlow1024
        self.shapeSLatDecoder = shapeSLatDecoder
        self.texSLatFlow512 = texSLatFlow512
        self.texSLatFlow1024 = texSLatFlow1024
        self.texSLatDecoder = texSLatDecoder
    }

    /// Subset of checkpoints consumed by ``ShapeSLatStage``.
    public var shapeCheckpoints: ShapePipelineCheckpoints {
        ShapePipelineCheckpoints(
            conditioner: conditioner,
            sparseStructureFlow: sparseStructureFlow,
            sparseStructureDecoder: sparseStructureDecoder,
            shapeSLatFlow512: shapeSLatFlow512,
            shapeSLatFlow1024: shapeSLatFlow1024,
            shapeSLatDecoder: shapeSLatDecoder
        )
    }

    /// Resolves all eight required checkpoints from a validated TRELLIS2 bundle
    /// directory while keeping `conditioner` (DINOv3) outside the bundle.
    ///
    /// - Throws: ``TRELLIS2Error`` if the manifest is invalid or any required
    ///   checkpoint file is absent or escapes the bundle directory.
    public init(bundleURL: URL, conditioner: URL) throws {
        let manifest = try BundleManifest.load(from: bundleURL)
        let root = bundleURL.resolvingSymlinksInPath().standardizedFileURL
        func resolve(key: String) throws -> URL {
            guard let required = BundleManifest.requiredModels.first(where: { $0.key == key }) else {
                throw TRELLIS2Error.missingCheckpoint(stem: key)
            }
            let file = root.appendingPathComponent(required.file)
            guard manifest.models.contains(where: { $0.matchesIdentity(required) }),
                  file.resolvingSymlinksInPath().pathComponents.starts(with: root.pathComponents),
                  (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else {
                throw TRELLIS2Error.missingCheckpoint(stem: required.sourceStem)
            }
            return file
        }
        self.init(
            conditioner: conditioner,
            sparseStructureFlow: try resolve(key: "sparse_structure_flow_model"),
            sparseStructureDecoder: try resolve(key: "sparse_structure_decoder"),
            shapeSLatFlow512: try resolve(key: "shape_slat_flow_model_512"),
            shapeSLatFlow1024: try resolve(key: "shape_slat_flow_model_1024"),
            shapeSLatDecoder: try resolve(key: "shape_slat_decoder"),
            texSLatFlow512: try resolve(key: "tex_slat_flow_model_512"),
            texSLatFlow1024: try resolve(key: "tex_slat_flow_model_1024"),
            texSLatDecoder: try resolve(key: "tex_slat_decoder")
        )
    }
}

/// Standalone texture SLat sampling, guided PBR decoding, and full 8-checkpoint
/// image-to-`MeshWithVoxel` orchestration.
///
/// Mirrors upstream `sample_tex_slat`, `decode_tex_slat`, and `decode_latent`.
/// Each stage owns its MLX module, evaluates outputs, and releases weights
/// before loading the next checkpoint (`low_vram` scoping).
public enum TextureSLatStage {
    /// Samples and denormalizes a 32-channel texture SLat conditioned on a
    /// denormalized 32-channel shape SLat, caller-supplied noise, and image tokens.
    ///
    /// `shapeSLat` is normalized with `shapeNormalization` in float32 and passed
    /// as the extra 32 channels of the 64-channel texture flow input. The sampled
    /// output is denormalized with `texNormalization` in float32.
    ///
    /// - Throws: ``TRELLIS2Error`` for invalid inputs, configuration, or weights,
    ///   and `CancellationError` on cancellation.
    public static func sample(
        shapeSLat: SparseTensor,
        noise: [Float],
        conditioning: [Float],
        checkpoint: URL,
        parameters: SamplerParameters = .texSLat,
        shapeNormalization: SLatNormalization = .shape,
        texNormalization: SLatNormalization = .tex
    ) throws -> SparseTensor {
        try sample(
            shapeSLat: shapeSLat,
            noise: noise,
            conditioning: conditioning,
            checkpoint: checkpoint,
            parameters: parameters,
            shapeNormalization: shapeNormalization,
            texNormalization: texNormalization,
            dimensions: .texture
        )
    }

    /// Encodes an upright image with DINOv3 at 512² or 1024² and samples a
    /// 32-channel texture SLat conditioned on `shapeSLat`.
    ///
    /// For opaque images, supply `removeBackground` returning a same-size cutout.
    /// - Throws: ``TRELLIS2Error`` or `CancellationError`.
    public static func sample(
        shapeSLat: SparseTensor,
        image: CGImage,
        conditioner: URL,
        flow: URL,
        configuration: TRELLIS2Configuration = .upstreamDefault,
        conditioningResolution: Int = 512,
        removeBackground: ((CGImage) throws -> CGImage)? = nil
    ) throws -> SparseTensor {
        guard conditioningResolution == 512 || conditioningResolution == 1024 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "texture SLat conditioning resolution must be 512 or 1024"
            )
        }
        return try sample(
            shapeSLat: shapeSLat,
            image: image,
            conditioner: conditioner,
            flow: flow,
            configuration: configuration,
            conditioningResolution: conditioningResolution,
            removeBackground: removeBackground,
            visionDimensions: .init(),
            flowDimensions: .texture
        )
    }

    /// Decodes aligned shape and texture SLats into a PBR `MeshWithVoxel`.
    ///
    /// `shapeDecoder` runs first to emit the triangle mesh and subdivision masks;
    /// it is released before `texDecoder` runs with those masks as
    /// `guideSubdivisions`. Raw 6-channel PBR logits are mapped via
    /// `raw * 0.5 + 0.5` in float32, matching upstream `decode_tex_slat`.
    ///
    /// - Throws: ``TRELLIS2Error`` for invalid inputs, misaligned coordinates,
    ///   non-finite outputs, or incompatible weights, and `CancellationError`.
    public static func decode(
        shapeSLat: SparseTensor,
        texSLat: SparseTensor,
        shapeDecoder: URL,
        texDecoder: URL,
        resolution: Int = 1024,
        fillHoles: Bool = true,
        maxHolePerimeter: Float = 3e-2
    ) throws -> MeshWithVoxel {
        try decode(
            shapeSLat: shapeSLat,
            texSLat: texSLat,
            shapeDecoder: shapeDecoder,
            texDecoder: texDecoder,
            resolution: resolution,
            fillHoles: fillHoles,
            maxHolePerimeter: maxHolePerimeter,
            shapeConfig: .shape,
            texConfig: .texture
        )
    }

    /// Runs the full 8-checkpoint image-to-`MeshWithVoxel` pipeline across
    /// `512`, `1024`, `1024_cascade`, or `1536_cascade` with call-local
    /// `low_vram` scoping.
    ///
    /// - Throws: ``TRELLIS2Error`` for invalid configuration, missing required
    ///   flow checkpoints, malformed inputs, or incompatible weights, and
    ///   `CancellationError` between stages.
    public static func generate(
        image: CGImage,
        checkpoints: PipelineCheckpoints,
        configuration: TRELLIS2Configuration = .upstreamDefault,
        fillHoles: Bool = true,
        maxHolePerimeter: Float = 3e-2,
        removeBackground: ((CGImage) throws -> CGImage)? = nil,
        progress: TRELLIS2ProgressHandler? = nil
    ) throws -> MeshWithVoxel {
        try generate(
            image: image,
            checkpoints: checkpoints,
            configuration: configuration,
            fillHoles: fillHoles,
            maxHolePerimeter: maxHolePerimeter,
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

    // MARK: - Internal test-injectable overloads

    static func sample(
        shapeSLat: SparseTensor,
        noise: [Float],
        conditioning: [Float],
        checkpoint: URL,
        parameters: SamplerParameters,
        shapeNormalization: SLatNormalization,
        texNormalization: SLatNormalization,
        dimensions: SLatFlowModel.Dimensions
    ) throws -> SparseTensor {
        try parameters.validate()
        try SLatNormalization.validate(mean: shapeNormalization.mean, std: shapeNormalization.std)
        try SLatNormalization.validate(mean: texNormalization.mean, std: texNormalization.std)
        let channels = dimensions.outChannels
        guard dimensions.inChannels == channels * 2 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "texture SLat flow requires inChannels == 2 * outChannels"
            )
        }
        let coords = shapeSLat.coordinates
        let shapeFlat = try validatedFlatFeatures(shapeSLat, channels: channels, label: "shape SLat")
        guard noise.count == coords.count * channels, noise.allSatisfy(\.isFinite),
              !conditioning.isEmpty, conditioning.count.isMultiple(of: dimensions.context),
              conditioning.allSatisfy(\.isFinite) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected finite texture SLat noise and \(dimensions.context)-wide image tokens"
            )
        }
        try Task.checkCancellation()
        let flow = SLatFlowModel(dimensions)
        try flow.load(from: checkpoint)
        let shapeFeats = MLXArray(shapeFlat, [1, coords.count, channels])
        let shapeNorm = ShapeSLatStage.normalize(shapeFeats, normalization: shapeNormalization)
        let noiseArray = MLXArray(noise, [1, coords.count, channels])
        let tokenCount = conditioning.count / dimensions.context
        let contextArray = MLXArray(conditioning, [1, tokenCount, dimensions.context])
        let latent = try flow.sample(
            coordinates: coords,
            noise: noiseArray,
            context: contextArray,
            concatConditioning: shapeNorm,
            parameters: parameters
        )
        let denorm = ShapeSLatStage.denormalize(latent, normalization: texNormalization)
        return try ShapeSLatStage.pack(coordinates: coords, denormalized: denorm, channels: channels)
    }

    static func sample(
        shapeSLat: SparseTensor,
        image: CGImage,
        conditioner: URL,
        flow: URL,
        configuration: TRELLIS2Configuration,
        conditioningResolution: Int,
        removeBackground: ((CGImage) throws -> CGImage)?,
        visionDimensions: DINOv3Conditioner.Dimensions,
        flowDimensions: SLatFlowModel.Dimensions
    ) throws -> SparseTensor {
        try configuration.validate()
        guard conditioningResolution > 0, conditioningResolution.isMultiple(of: 16) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "conditioning resolution must be a positive multiple of 16"
            )
        }
        let channels = flowDimensions.outChannels
        guard flowDimensions.inChannels == channels * 2 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "texture SLat flow requires inChannels == 2 * outChannels"
            )
        }
        let coords = shapeSLat.coordinates
        let shapeFlat = try validatedFlatFeatures(shapeSLat, channels: channels, label: "shape SLat")
        try Task.checkCancellation()
        let tokens = try SparseStructureStage.condition(
            image: image,
            checkpoint: conditioner,
            dimensions: visionDimensions,
            imageSize: conditioningResolution,
            removeBackground: removeBackground
        ).tokens
        try Task.checkCancellation()
        let model = SLatFlowModel(flowDimensions)
        try model.load(from: flow)
        let shapeFeats = MLXArray(shapeFlat, [1, coords.count, channels])
        let shapeNorm = ShapeSLatStage.normalize(shapeFeats, normalization: configuration.shapeSLatNormalization)
        let noise = ShapeSLatStage.initialNoise(
            seed: configuration.seed,
            tokenCount: coords.count,
            channels: channels
        )
        let latent = try model.sample(
            coordinates: coords,
            noise: noise,
            context: tokens,
            concatConditioning: shapeNorm,
            parameters: configuration.texSLatSampler
        )
        let denorm = ShapeSLatStage.denormalize(latent, normalization: configuration.texSLatNormalization)
        return try ShapeSLatStage.pack(coordinates: coords, denormalized: denorm, channels: channels)
    }

    static func decode(
        shapeSLat: SparseTensor,
        texSLat: SparseTensor,
        shapeDecoder: URL,
        texDecoder: URL,
        resolution: Int,
        fillHoles: Bool,
        maxHolePerimeter: Float,
        shapeConfig: SparseUnetVaeDecoder.Configuration,
        texConfig: SparseUnetVaeDecoder.Configuration
    ) throws -> MeshWithVoxel {
        guard resolution > 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "texture decode resolution must be positive")
        }
        guard maxHolePerimeter.isFinite, maxHolePerimeter >= 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "maxHolePerimeter must be finite and non-negative")
        }
        guard !texConfig.predSubdiv, texConfig.outChannels == PBRAttributeLayout.upstream.channelCount else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "texture decoder must have predSubdiv == false and 6 output channels"
            )
        }
        guard shapeSLat.coordinates == texSLat.coordinates else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "shape SLat and texture SLat coordinates must match identically"
            )
        }
        let shapeFlat = try validatedFlatFeatures(
            shapeSLat, channels: shapeConfig.latentChannels, label: "shape SLat"
        )
        let texFlat = try validatedFlatFeatures(
            texSLat, channels: texConfig.latentChannels, label: "texture SLat"
        )
        let shapeFeatures = MLXArray(shapeFlat, [shapeSLat.count, shapeConfig.latentChannels])
        let texFeatures = MLXArray(texFlat, [texSLat.count, texConfig.latentChannels])
        return try decodeLoaded(
            coordinates: shapeSLat.coordinates,
            shapeFeatures: shapeFeatures,
            texFeatures: texFeatures,
            shapeDecoderURL: shapeDecoder,
            texDecoderURL: texDecoder,
            resolution: resolution,
            fillHoles: fillHoles,
            maxHolePerimeter: maxHolePerimeter,
            shapeConfig: shapeConfig,
            texConfig: texConfig
        )
    }

    static func generate(
        image: CGImage,
        checkpoints: PipelineCheckpoints,
        configuration: TRELLIS2Configuration,
        fillHoles: Bool,
        maxHolePerimeter: Float,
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
        try configuration.validate()
        guard maxHolePerimeter.isFinite, maxHolePerimeter >= 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "maxHolePerimeter must be finite and non-negative")
        }
        guard texFlowDimensions.inChannels == texFlowDimensions.outChannels * 2,
              shapeFlowDimensions.outChannels == shapeDecoderConfig.latentChannels,
              shapeFlowDimensions.outChannels == texFlowDimensions.outChannels,
              texFlowDimensions.outChannels == texDecoderConfig.latentChannels,
              !texDecoderConfig.predSubdiv,
              texDecoderConfig.outChannels == PBRAttributeLayout.upstream.channelCount else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "incompatible flow/decoder channel dimensions for texture stage"
            )
        }

        // Validate required texture flow checkpoint before loading any model.
        let texFlowURL: URL
        switch configuration.pipelineType {
        case .resolution512:
            guard checkpoints.shapeSLatFlow512 != nil else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_img2shape_dit_1_3B_512_bf16")
            }
            guard let url = checkpoints.texSLatFlow512 else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_imgshape2tex_dit_1_3B_512_bf16")
            }
            texFlowURL = url
        case .resolution1024:
            guard checkpoints.shapeSLatFlow1024 != nil else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_img2shape_dit_1_3B_1024_bf16")
            }
            guard let url = checkpoints.texSLatFlow1024 else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_imgshape2tex_dit_1_3B_1024_bf16")
            }
            texFlowURL = url
        case .cascade1024, .cascade1536:
            guard checkpoints.shapeSLatFlow512 != nil else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_img2shape_dit_1_3B_512_bf16")
            }
            guard checkpoints.shapeSLatFlow1024 != nil else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_img2shape_dit_1_3B_1024_bf16")
            }
            guard let url = checkpoints.texSLatFlow1024 else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_imgshape2tex_dit_1_3B_1024_bf16")
            }
            texFlowURL = url
        }

        let shape = try ShapeSLatStage.runConditioningAndShape(
            image: image,
            checkpoints: checkpoints.shapeCheckpoints,
            configuration: configuration,
            removeBackground: removeBackground,
            progress: progress,
            visionDimensions: visionDimensions,
            sparseFlowDimensions: sparseFlowDimensions,
            sparseDecoderConfig: sparseDecoderConfig,
            slatFlowDimensions: shapeFlowDimensions,
            shapeDecoderConfig: shapeDecoderConfig,
            sparseGridResolutionOverride: sparseGridResolutionOverride,
            cascadeUpsampleTimes: cascadeUpsampleTimes,
            cascadeLowResolution: cascadeLowResolution
        )

        // Texture SLat flow scope (reuses conditioning tokens already evaluated).
        TRELLIS2GenerationProgress.emit(progress, phase: "texture", step: 0, totalSteps: configuration.texSLatSampler.steps)
        let texFeatures: MLXArray = try {
            try Task.checkCancellation()
            let texFlow = SLatFlowModel(texFlowDimensions)
            try texFlow.load(from: texFlowURL)
            let shapeNorm = ShapeSLatStage.normalize(
                shape.features.expandedDimensions(axis: 0),
                normalization: configuration.shapeSLatNormalization
            )
            let context = configuration.pipelineType == .resolution512 ? shape.cond512 : shape.cond1024!
            let noise = ShapeSLatStage.initialNoise(
                seed: configuration.seed &+ 2,
                tokenCount: shape.shapeSLat.count,
                channels: texFlowDimensions.outChannels
            )
            var textureStep = 0
            let latent = try texFlow.sample(
                coordinates: shape.shapeSLat.coordinates,
                noise: noise,
                context: context,
                concatConditioning: shapeNorm,
                parameters: configuration.texSLatSampler,
                onStep: { _ in
                    textureStep += 1
                    TRELLIS2GenerationProgress.emit(
                        progress, phase: "texture", step: textureStep,
                        totalSteps: configuration.texSLatSampler.steps
                    )
                }
            )
            let denorm = ShapeSLatStage.denormalize(
                latent,
                normalization: configuration.texSLatNormalization
            ).squeezed(axis: 0)
            eval(denorm)
            return denorm
        }()
        Memory.clearCache()

        return try decodeLoaded(
            coordinates: shape.shapeSLat.coordinates,
            shapeFeatures: shape.features,
            texFeatures: texFeatures,
            shapeDecoderURL: checkpoints.shapeSLatDecoder,
            texDecoderURL: checkpoints.texSLatDecoder,
            resolution: shape.resolution,
            fillHoles: fillHoles,
            maxHolePerimeter: maxHolePerimeter,
            shapeConfig: shapeDecoderConfig,
            texConfig: texDecoderConfig,
            progress: progress
        )
    }

    // MARK: - Helpers

    private static func decodeLoaded(
        coordinates: [SparseCoordinate],
        shapeFeatures: MLXArray,
        texFeatures: MLXArray,
        shapeDecoderURL: URL,
        texDecoderURL: URL,
        resolution: Int,
        fillHoles: Bool,
        maxHolePerimeter: Float,
        shapeConfig: SparseUnetVaeDecoder.Configuration,
        texConfig: SparseUnetVaeDecoder.Configuration,
        progress: TRELLIS2ProgressHandler? = nil
    ) throws -> MeshWithVoxel {
        // Scope A: shape decoder emits mesh and subdivision masks, then releases.
        try Task.checkCancellation()
        let shapeDecoded: FlexiDualGridDecoder.DecodedMesh = try {
            let decoder = FlexiDualGridDecoder(configuration: shapeConfig)
            try decoder.load(from: shapeDecoderURL)
            return try decoder.decodeMesh(
                coordinates: coordinates,
                features: shapeFeatures,
                resolution: resolution,
                fillHoles: fillHoles,
                maxHolePerimeter: maxHolePerimeter,
                progress: progress
            )
        }()
        Memory.clearCache()

        // Scope B: texture decoder consumes shape subdivisions and scales raw * 0.5 + 0.5 in FP32.
        try Task.checkCancellation()
        let channels = texConfig.outChannels
        let (voxelCoords, attrRows): ([SparseCoordinate], [[Float]]) = try {
            let decoder = SparseUnetVaeDecoder(texConfig)
            try decoder.load(from: texDecoderURL)
            TRELLIS2GenerationProgress.emit(
                progress, phase: "texture-decode", step: 0, totalSteps: decoder.stages.count
            )
            let decoded = try decoder.decode(
                coordinates: coordinates,
                features: texFeatures,
                guideSubdivisions: shapeDecoded.subdivisions,
                onStage: { completed, total in
                    TRELLIS2GenerationProgress.emit(
                        progress, phase: "texture-decode", step: completed, totalSteps: total
                    )
                }
            )
            let scaled = decoded.features.asType(.float32) * Float(0.5) + Float(0.5)
            let finite = MLX.all(isFinite(scaled))
            eval(scaled, finite)
            guard finite.item(Bool.self) else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "texture decoder produced non-finite PBR attributes"
                )
            }
            let rows = Self.packAttributeRows(flat: scaled.asArray(Float.self), channels: channels)
            return (decoded.coordinates, rows)
        }()
        Memory.clearCache()

        return MeshWithVoxel(
            vertices: shapeDecoded.mesh.vertices,
            faces: shapeDecoded.mesh.faces,
            origin: [-0.5, -0.5, -0.5],
            voxelSize: 1.0 / Float(resolution),
            coords: voxelCoords,
            attrs: attrRows,
            voxelShape: [1, channels, resolution, resolution, resolution],
            layout: .upstream
        )
    }

    /// Splits a flat row-major attribute buffer into per-voxel rows.
    ///
    /// Each row is bulk-copied from the contiguous source buffer, avoiding
    /// per-element `Sequence` copies when packing millions of voxels.
    static func packAttributeRows(flat: [Float], channels: Int) -> [[Float]] {
        let rowCount = flat.count / channels
        var rows: [[Float]] = []
        rows.reserveCapacity(rowCount)
        flat.withUnsafeBufferPointer { source in
            guard let sourceBase = source.baseAddress else { return }
            for index in 0..<rowCount {
                rows.append(Array(unsafeUninitializedCapacity: channels) { buffer, initializedCount in
                    buffer.baseAddress?.initialize(from: sourceBase + index * channels, count: channels)
                    initializedCount = channels
                })
            }
        }
        return rows
    }

    private static func validatedFlatFeatures(
        _ tensor: SparseTensor,
        channels: Int,
        label: String
    ) throws -> [Float] {
        let coords = tensor.coordinates
        guard !coords.isEmpty, coords.allSatisfy({ $0.batch == 0 }),
              let rows = tensor.features, rows.count == coords.count else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected nonempty batch-zero \(label) coordinates with aligned features"
            )
        }
        var flat: [Float] = []
        flat.reserveCapacity(coords.count * channels)
        for row in rows {
            guard row.count == channels, row.allSatisfy(\.isFinite) else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "expected finite \(channels)-channel \(label) feature rows"
                )
            }
            flat.append(contentsOf: row)
        }
        return flat
    }
}
