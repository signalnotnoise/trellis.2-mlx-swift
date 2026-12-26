import CoreGraphics
import FLiToRuntime
import Foundation
import MLX

/// Output of end-to-end shape generation: extracted triangle mesh, final
/// denormalized 32-channel shape SLat, and resolved output grid resolution.
public struct ShapeGenerationResult: Equatable, Sendable {
    public var mesh: Mesh
    public var shapeSLat: SparseTensor
    public var resolution: Int

    public init(mesh: Mesh, shapeSLat: SparseTensor, resolution: Int) {
        self.mesh = mesh
        self.shapeSLat = shapeSLat
        self.resolution = resolution
    }
}

/// Local checkpoint URLs needed by ``ShapeSLatStage/generateMesh(image:checkpoints:configuration:fillHoles:maxHolePerimeter:removeBackground:)``.
///
/// The separately licensed DINOv3 conditioner stays outside the eight-checkpoint
/// bundle. Only the shape flow checkpoints required by the selected pipeline mode
/// must be non-nil (`512` for `.resolution512`, `1024` for `.resolution1024`,
/// and both for `.cascade1024` / `.cascade1536`).
public struct ShapePipelineCheckpoints: Equatable, Sendable {
    public var conditioner: URL
    public var sparseStructureFlow: URL
    public var sparseStructureDecoder: URL
    public var shapeSLatFlow512: URL?
    public var shapeSLatFlow1024: URL?
    public var shapeSLatDecoder: URL

    public init(
        conditioner: URL,
        sparseStructureFlow: URL,
        sparseStructureDecoder: URL,
        shapeSLatFlow512: URL? = nil,
        shapeSLatFlow1024: URL? = nil,
        shapeSLatDecoder: URL
    ) {
        self.conditioner = conditioner
        self.sparseStructureFlow = sparseStructureFlow
        self.sparseStructureDecoder = sparseStructureDecoder
        self.shapeSLatFlow512 = shapeSLatFlow512
        self.shapeSLatFlow1024 = shapeSLatFlow1024
        self.shapeSLatDecoder = shapeSLatDecoder
    }

    /// Resolves the five shape-pipeline checkpoints from a validated TRELLIS2 bundle
    /// directory while keeping `conditioner` (DINOv3) outside the bundle.
    ///
    /// - Throws: ``TRELLIS2Error`` if the bundle manifest is invalid or any of the
    ///   five required shape-pipeline checkpoint files is absent or escapes the bundle.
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
            shapeSLatDecoder: try resolve(key: "shape_slat_decoder")
        )
    }
}

/// Standalone shape SLat flow sampling, decoding, float32 denormalization, and
/// end-to-end image-to-shape-mesh orchestration.
/// Each stage owns its MLX module and evaluates outputs before releasing it.
public enum ShapeSLatStage {
    /// Samples and denormalizes a 32-channel shape structured latent (SLat)
    /// over canonical batch-zero voxel coordinates using an original BF16
    /// `slat_flow_img2shape_dit_1_3B_{512,1024}_bf16.safetensors` checkpoint.
    ///
    /// Pass contiguous `[coordinates.count * 32]` float32 noise aligned 1:1
    /// with `coordinates.coordinates` and `[tokenCount * 1024]` DINOv3 features
    /// (1,029 tokens at 512² or 4,101 tokens at 1024²). Returns a `SparseTensor`
    /// carrying the same canonical coordinates and float32 denormalized 32-channel
    /// feature rows (`slat * std + mean`). Throws `TRELLIS2Error` for invalid
    /// inputs, configuration, or weights and `CancellationError` on cancellation.
    public static func sample(
        coordinates: SparseTensor, noise: [Float], conditioning: [Float],
        checkpoint: URL, parameters: SamplerParameters = .shapeSLat,
        normalization: SLatNormalization = .shape
    ) throws -> SparseTensor {
        try sample(coordinates: coordinates, noise: noise, conditioning: conditioning,
                   checkpoint: checkpoint, parameters: parameters, normalization: normalization,
                   dimensions: .shape)
    }

    /// Encodes one upright image with DINOv3 at 512² or 1024², samples a
    /// 32-channel shape SLat over `coordinates`, and denormalizes in float32.
    ///
    /// Matches upstream `sample_shape_slat` (pass `conditioningResolution: 512`
    /// for the 512 flow model and `1024` for the 1024 flow model). For opaque
    /// images, supply `removeBackground` returning a same-size transparent cutout.
    /// Each stage owns its MLX module and evaluates outputs before releasing it.
    public static func sample(
        coordinates: SparseTensor, image: CGImage, conditioner: URL, flow: URL,
        configuration: TRELLIS2Configuration = .upstreamDefault,
        conditioningResolution: Int = 512,
        removeBackground: ((CGImage) throws -> CGImage)? = nil
    ) throws -> SparseTensor {
        guard conditioningResolution == 512 || conditioningResolution == 1024 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "shape SLat conditioning resolution must be 512 or 1024")
        }
        return try sample(coordinates: coordinates, image: image, conditioner: conditioner, flow: flow,
                          configuration: configuration, conditioningResolution: conditioningResolution,
                          removeBackground: removeBackground, visionDimensions: .init(), flowDimensions: .shape)
    }

    /// Decodes a denormalized 32-channel shape SLat into a triangle mesh using an
    /// original FP16 `shape_dec_next_dc_f16c32_fp16.safetensors` checkpoint.
    ///
    /// - Parameters:
    ///   - shapeSLat: Canonical batch-zero sparse tensor carrying 32-channel float32 features.
    ///   - checkpoint: Local FP16 FlexiDualGrid decoder safetensors file.
    ///   - resolution: Output voxel grid resolution used to scale mesh coordinates (default `1024`).
    ///   - fillHoles: Whether to cap small manifold boundary loops via ``DualGridMeshExtractor/fillHoles(_:maxHolePerimeter:)``.
    ///   - maxHolePerimeter: Strict perimeter cutoff when `fillHoles` is enabled.
    /// - Returns: Extracted triangle mesh in `[-0.5, 0.5]³`.
    /// - Throws: ``TRELLIS2Error`` for invalid inputs, configuration, or weights,
    ///   and `CancellationError` on cancellation.
    public static func decode(
        shapeSLat: SparseTensor,
        checkpoint: URL,
        resolution: Int = 1024,
        fillHoles: Bool = true,
        maxHolePerimeter: Float = 3e-2
    ) throws -> Mesh {
        try decode(
            shapeSLat: shapeSLat,
            checkpoint: checkpoint,
            resolution: resolution,
            fillHoles: fillHoles,
            maxHolePerimeter: maxHolePerimeter,
            decoderConfiguration: .shape
        )
    }

    /// Runs the full M2 image-to-shape-mesh pipeline (`512`, `1024`, `1024_cascade`,
    /// or `1536_cascade`) with strict call-local `low_vram` stage scoping.
    ///
    /// Each model is loaded inside a local scope, evaluated, and released before
    /// the next checkpoint loads. DINOv3 loads once per call (producing 512² tokens
    /// always and 1024² tokens for non-`512` modes). For opaque images, supply
    /// `removeBackground` returning a same-size transparent cutout.
    ///
    /// - Throws: ``TRELLIS2Error`` for invalid configuration, missing required flow
    ///   checkpoints, empty sparse structure, malformed inputs, or incompatible weights,
    ///   and `CancellationError` between stages.
    public static func generateMesh(
        image: CGImage,
        checkpoints: ShapePipelineCheckpoints,
        configuration: TRELLIS2Configuration = .upstreamDefault,
        fillHoles: Bool = true,
        maxHolePerimeter: Float = 3e-2,
        removeBackground: ((CGImage) throws -> CGImage)? = nil,
        progress: TRELLIS2ProgressHandler? = nil
    ) throws -> ShapeGenerationResult {
        try generateMesh(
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
            slatFlowDimensions: .shape,
            shapeDecoderConfig: .shape,
            sparseGridResolutionOverride: nil,
            cascadeUpsampleTimes: 4,
            cascadeLowResolution: 512
        )
    }

    static func decode(
        shapeSLat: SparseTensor,
        checkpoint: URL,
        resolution: Int,
        fillHoles: Bool,
        maxHolePerimeter: Float,
        decoderConfiguration: SparseUnetVaeDecoder.Configuration
    ) throws -> Mesh {
        guard resolution > 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "shape decode resolution must be positive")
        }
        guard maxHolePerimeter.isFinite, maxHolePerimeter >= 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "maxHolePerimeter must be finite and non-negative")
        }
        let coords = shapeSLat.coordinates
        guard !coords.isEmpty, coords.allSatisfy({ $0.batch == 0 }),
              let featureRows = shapeSLat.features,
              featureRows.count == coords.count else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected nonempty batch-zero shape SLat coordinates with aligned features"
            )
        }
        let channels = decoderConfiguration.latentChannels
        var flat: [Float] = []
        flat.reserveCapacity(coords.count * channels)
        for row in featureRows {
            guard row.count == channels, row.allSatisfy(\.isFinite) else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "expected finite \(channels)-channel shape SLat feature rows"
                )
            }
            flat.append(contentsOf: row)
        }
        try Task.checkCancellation()
        let decoder = FlexiDualGridDecoder(configuration: decoderConfiguration)
        try decoder.load(from: checkpoint)
        let features = MLXArray(flat, [coords.count, channels])
        return try decoder.decodeMesh(
            coordinates: coords,
            features: features,
            resolution: resolution,
            fillHoles: fillHoles,
            maxHolePerimeter: maxHolePerimeter
        ).mesh
    }

    struct ConditionedShapeSLat {
        let cond512: MLXArray
        let cond1024: MLXArray?
        let shapeSLat: SparseTensor
        let features: MLXArray
        let resolution: Int
    }

    static func runConditioningAndShape(
        image: CGImage,
        checkpoints: ShapePipelineCheckpoints,
        configuration: TRELLIS2Configuration,
        removeBackground: ((CGImage) throws -> CGImage)?,
        progress: TRELLIS2ProgressHandler? = nil,
        visionDimensions: DINOv3Conditioner.Dimensions,
        sparseFlowDimensions: SparseStructureFlowModel.Dimensions,
        sparseDecoderConfig: SparseStructureDecoderConfiguration,
        slatFlowDimensions: SLatFlowModel.Dimensions,
        shapeDecoderConfig: SparseUnetVaeDecoder.Configuration,
        sparseGridResolutionOverride: Int?,
        cascadeUpsampleTimes: Int,
        cascadeLowResolution: Int
    ) throws -> ConditionedShapeSLat {
        try configuration.validate()
        guard slatFlowDimensions.outChannels == shapeDecoderConfig.latentChannels else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "SLat flow output channels must match shape decoder latent channels"
            )
        }
        guard cascadeLowResolution > 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "cascadeLowResolution must be positive")
        }

        let pipelineType = configuration.pipelineType
        let flow512URL: URL?
        let flow1024URL: URL?
        switch pipelineType {
        case .resolution512:
            guard let url512 = checkpoints.shapeSLatFlow512 else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_img2shape_dit_1_3B_512_bf16")
            }
            flow512URL = url512
            flow1024URL = nil
        case .resolution1024:
            guard let url1024 = checkpoints.shapeSLatFlow1024 else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_img2shape_dit_1_3B_1024_bf16")
            }
            flow512URL = nil
            flow1024URL = url1024
        case .cascade1024, .cascade1536:
            guard let url512 = checkpoints.shapeSLatFlow512 else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_img2shape_dit_1_3B_512_bf16")
            }
            guard let url1024 = checkpoints.shapeSLatFlow1024 else {
                throw TRELLIS2Error.missingCheckpoint(stem: "slat_flow_img2shape_dit_1_3B_1024_bf16")
            }
            flow512URL = url512
            flow1024URL = url1024
        }

        // 1. Conditioning: load DINOv3 once inside a local scope.
        let conditioningPasses = pipelineType == .resolution512 ? 1 : 2
        TRELLIS2GenerationProgress.emit(progress, phase: "conditioning", step: 0, totalSteps: conditioningPasses)
        try Task.checkCancellation()
        let (cond512, cond1024): (MLXArray, MLXArray?) = try {
            let pixels512 = try ConditioningImage.prepare(image, imageSize: 512, removeBackground: removeBackground)
            let pixels1024: MLXArray? = pipelineType == .resolution512
                ? nil
                : try ConditioningImage.prepare(image, imageSize: 1024, removeBackground: removeBackground)
            try Task.checkCancellation()
            let vision = DINOv3Conditioner(visionDimensions)
            try vision.load(from: checkpoints.conditioner)
            let tokens512 = vision.features(pixels512)
            let tokens1024 = pixels1024.map { vision.features($0) }
            if let tokens1024 {
                eval(tokens512, tokens1024)
                guard MLX.all(isFinite(tokens512)).item(Bool.self),
                      MLX.all(isFinite(tokens1024)).item(Bool.self) else {
                    throw TRELLIS2Error.invalidImage(reason: "nonfinite image features")
                }
            } else {
                eval(tokens512)
                guard MLX.all(isFinite(tokens512)).item(Bool.self) else {
                    throw TRELLIS2Error.invalidImage(reason: "nonfinite image features")
                }
            }
            return (tokens512, tokens1024)
        }()
        TRELLIS2GenerationProgress.emit(
            progress, phase: "conditioning", step: conditioningPasses, totalSteps: conditioningPasses
        )
        Memory.clearCache()

        // 2. Sparse structure: flow and decoder run in separate scopes.
        try Task.checkCancellation()
        TRELLIS2GenerationProgress.emit(
            progress, phase: "sparse-structure", step: 0,
            totalSteps: configuration.sparseStructureSampler.steps
        )
        let sparseLatent: MLXArray = try {
            let model = SparseStructureFlowModel(sparseFlowDimensions)
            try model.load(from: checkpoints.sparseStructureFlow)
            let noise = SparseStructureStage.initialNoise(
                seed: configuration.seed, resolution: sparseFlowDimensions.resolution
            )
            var sparseStep = 0
            return try model.sample(
                noise: noise, context: cond512, parameters: configuration.sparseStructureSampler,
                onStep: { _ in
                    sparseStep += 1
                    TRELLIS2GenerationProgress.emit(
                        progress, phase: "sparse-structure", step: sparseStep,
                        totalSteps: configuration.sparseStructureSampler.steps
                    )
                }
            )
        }()
        Memory.clearCache()
        try Task.checkCancellation()
        let ssRes = sparseGridResolutionOverride ?? pipelineType.sparseStructureResolution
        TRELLIS2GenerationProgress.emit(progress, phase: "sparse-decode", step: 0, totalSteps: 1)
        let ssCoords: SparseTensor = try {
            let model = try SparseStructureStage.load(
                checkpoint: checkpoints.sparseStructureDecoder, config: sparseDecoderConfig
            )
            return try SparseStructureStage.coordinates(
                logits: SparseStructureStage.forward(model, input: sparseLatent), resolution: ssRes
            )
        }()
        TRELLIS2GenerationProgress.emit(progress, phase: "sparse-decode", step: 1, totalSteps: 1)
        Memory.clearCache()
        guard !ssCoords.coordinates.isEmpty else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "sparse structure decoded zero occupied coordinates"
            )
        }

        // 3. Shape SLat sampling (single-stage or cascade).
        func sampleSLat(
            flowURL: URL,
            coordinates: [SparseCoordinate],
            context: MLXArray,
            seed: UInt64,
            phase: String
        ) throws -> MLXArray {
            try Task.checkCancellation()
            TRELLIS2GenerationProgress.emit(
                progress, phase: phase, step: 0, totalSteps: configuration.shapeSLatSampler.steps
            )
            let denorm: MLXArray = try {
                let flow = SLatFlowModel(slatFlowDimensions)
                try flow.load(from: flowURL)
                let noise = initialNoise(
                    seed: seed, tokenCount: coordinates.count, channels: slatFlowDimensions.outChannels
                )
                var shapeStep = 0
                let latent = try flow.sample(
                    coordinates: coordinates,
                    noise: noise,
                    context: context,
                    parameters: configuration.shapeSLatSampler,
                    onStep: { _ in
                        shapeStep += 1
                        TRELLIS2GenerationProgress.emit(
                            progress, phase: phase, step: shapeStep,
                            totalSteps: configuration.shapeSLatSampler.steps
                        )
                    }
                )
                let output = denormalize(latent, normalization: configuration.shapeSLatNormalization)
                    .squeezed(axis: 0)
                eval(output)
                return output
            }()
            Memory.clearCache()
            return denorm
        }

        let finalCoords: [SparseCoordinate]
        let finalFeats: MLXArray
        let finalResolution: Int
        switch pipelineType {
        case .resolution512:
            finalCoords = ssCoords.coordinates
            finalFeats = try sampleSLat(
                flowURL: flow512URL!, coordinates: finalCoords, context: cond512, seed: configuration.seed,
                phase: "shape"
            )
            finalResolution = 512
        case .resolution1024:
            finalCoords = ssCoords.coordinates
            finalFeats = try sampleSLat(
                flowURL: flow1024URL!, coordinates: finalCoords, context: cond1024!, seed: configuration.seed,
                phase: "shape"
            )
            finalResolution = 1024
        case .cascade1024, .cascade1536:
            let lrFeats = try sampleSLat(
                flowURL: flow512URL!,
                coordinates: ssCoords.coordinates,
                context: cond512,
                seed: configuration.seed,
                phase: "shape"
            )
            try Task.checkCancellation()
            TRELLIS2GenerationProgress.emit(progress, phase: "cascade-upsample", step: 0, totalSteps: 1)
            let hrCoords: [SparseCoordinate] = try {
                let decoder = FlexiDualGridDecoder(configuration: shapeDecoderConfig)
                try decoder.load(from: checkpoints.shapeSLatDecoder)
                return try decoder.upsample(
                    coordinates: ssCoords.coordinates,
                    features: lrFeats,
                    upsampleTimes: cascadeUpsampleTimes
                )
            }()
            Memory.clearCache()
            let targetRes = pipelineType == .cascade1536 ? 1536 : 1024
            let quantized = try FlexiDualGridDecoder.quantizeCascadeCoordinates(
                hrCoords,
                lowResolution: cascadeLowResolution,
                targetResolution: targetRes,
                maxNumTokens: configuration.maxNumTokens
            )
            finalCoords = quantized.coordinates.coordinates
            finalResolution = quantized.resolution
            TRELLIS2GenerationProgress.emit(progress, phase: "cascade-upsample", step: 1, totalSteps: 1)
            finalFeats = try sampleSLat(
                flowURL: flow1024URL!,
                coordinates: finalCoords,
                context: cond1024!,
                seed: configuration.seed &+ 1,
                phase: "cascade-shape"
            )
        }

        let shapeSLat = try pack(
            coordinates: finalCoords,
            denormalized: finalFeats,
            channels: slatFlowDimensions.outChannels
        )
        return ConditionedShapeSLat(
            cond512: cond512,
            cond1024: cond1024,
            shapeSLat: shapeSLat,
            features: finalFeats,
            resolution: finalResolution
        )
    }

    static func generateMesh(
        image: CGImage,
        checkpoints: ShapePipelineCheckpoints,
        configuration: TRELLIS2Configuration,
        fillHoles: Bool,
        maxHolePerimeter: Float,
        removeBackground: ((CGImage) throws -> CGImage)?,
        progress: TRELLIS2ProgressHandler? = nil,
        visionDimensions: DINOv3Conditioner.Dimensions,
        sparseFlowDimensions: SparseStructureFlowModel.Dimensions,
        sparseDecoderConfig: SparseStructureDecoderConfiguration,
        slatFlowDimensions: SLatFlowModel.Dimensions,
        shapeDecoderConfig: SparseUnetVaeDecoder.Configuration,
        sparseGridResolutionOverride: Int?,
        cascadeUpsampleTimes: Int,
        cascadeLowResolution: Int
    ) throws -> ShapeGenerationResult {
        guard maxHolePerimeter.isFinite, maxHolePerimeter >= 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "maxHolePerimeter must be finite and non-negative")
        }
        let shape = try runConditioningAndShape(
            image: image,
            checkpoints: checkpoints,
            configuration: configuration,
            removeBackground: removeBackground,
            progress: progress,
            visionDimensions: visionDimensions,
            sparseFlowDimensions: sparseFlowDimensions,
            sparseDecoderConfig: sparseDecoderConfig,
            slatFlowDimensions: slatFlowDimensions,
            shapeDecoderConfig: shapeDecoderConfig,
            sparseGridResolutionOverride: sparseGridResolutionOverride,
            cascadeUpsampleTimes: cascadeUpsampleTimes,
            cascadeLowResolution: cascadeLowResolution
        )

        // 4. Decode shape SLat into triangle mesh.
        try Task.checkCancellation()
        let decoded: FlexiDualGridDecoder.DecodedMesh = try {
            let decoder = FlexiDualGridDecoder(configuration: shapeDecoderConfig)
            try decoder.load(from: checkpoints.shapeSLatDecoder)
            return try decoder.decodeMesh(
                coordinates: shape.shapeSLat.coordinates,
                features: shape.features,
                resolution: shape.resolution,
                fillHoles: fillHoles,
                maxHolePerimeter: maxHolePerimeter,
                progress: progress
            )
        }()
        Memory.clearCache()
        return ShapeGenerationResult(mesh: decoded.mesh, shapeSLat: shape.shapeSLat, resolution: shape.resolution)
    }

    static func sample(
        coordinates: SparseTensor, noise: [Float], conditioning: [Float],
        checkpoint: URL, parameters: SamplerParameters, normalization: SLatNormalization,
        dimensions: SLatFlowModel.Dimensions, completedSteps: Int = 0,
        onStep: ((MLXArray) -> Void)? = nil
    ) throws -> SparseTensor {
        try parameters.validate()
        try SLatNormalization.validate(mean: normalization.mean, std: normalization.std)
        let coords = coordinates.coordinates
        guard !coords.isEmpty, coords.allSatisfy({ $0.batch == 0 }) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected nonempty batch-zero coordinates")
        }
        let channels = dimensions.outChannels
        guard noise.count == coords.count * channels, noise.allSatisfy(\.isFinite),
              !conditioning.isEmpty, conditioning.count.isMultiple(of: dimensions.context),
              conditioning.allSatisfy(\.isFinite) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected finite SLat noise and \(dimensions.context)-wide image tokens")
        }
        try Task.checkCancellation()
        let flow = SLatFlowModel(dimensions)
        try flow.load(from: checkpoint)
        let tokenCount = conditioning.count / dimensions.context
        let noiseArray = MLXArray(noise, [1, coords.count, channels])
        let contextArray = MLXArray(conditioning, [1, tokenCount, dimensions.context])
        let latent = try flow.sample(coordinates: coords, noise: noiseArray, context: contextArray,
                                     parameters: parameters, completedSteps: completedSteps, onStep: onStep)
        return try pack(coordinates: coords, denormalized: denormalize(latent, normalization: normalization),
                        channels: channels)
    }

    static func sample(
        coordinates: SparseTensor, image: CGImage, conditioner: URL, flow: URL,
        configuration: TRELLIS2Configuration, conditioningResolution: Int,
        removeBackground: ((CGImage) throws -> CGImage)?,
        visionDimensions: DINOv3Conditioner.Dimensions, flowDimensions: SLatFlowModel.Dimensions
    ) throws -> SparseTensor {
        try configuration.validate()
        guard conditioningResolution > 0, conditioningResolution.isMultiple(of: 16) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "conditioning resolution must be a positive multiple of 16")
        }
        let coords = coordinates.coordinates
        guard !coords.isEmpty, coords.allSatisfy({ $0.batch == 0 }) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected nonempty batch-zero coordinates")
        }
        try Task.checkCancellation()
        let tokens = try SparseStructureStage.condition(
            image: image, checkpoint: conditioner, dimensions: visionDimensions,
            imageSize: conditioningResolution, removeBackground: removeBackground).tokens
        try Task.checkCancellation()
        let model = SLatFlowModel(flowDimensions)
        try model.load(from: flow)
        let noise = initialNoise(seed: configuration.seed, tokenCount: coords.count,
                                 channels: flowDimensions.outChannels)
        let latent = try model.sample(coordinates: coords, noise: noise, context: tokens,
                                      parameters: configuration.shapeSLatSampler)
        return try pack(coordinates: coords,
                        denormalized: denormalize(latent, normalization: configuration.shapeSLatNormalization),
                        channels: flowDimensions.outChannels)
    }

    static func initialNoise(
        seed: UInt64, tokenCount: Int, channels: Int = SLatNormalization.channelCount
    ) -> MLXArray {
        MLXRandom.normal([1, tokenCount, channels], key: MLXRandom.key(seed))
    }

    /// Denormalizes a `[1, N, 32]` SLat tensor in float32: `x * std + mean`.
    static func denormalize(_ latent: MLXArray, normalization: SLatNormalization) -> MLXArray {
        let count = SLatNormalization.channelCount
        let std = MLXArray(normalization.std, [1, 1, count])
        let mean = MLXArray(normalization.mean, [1, 1, count])
        return latent.asType(.float32) * std + mean
    }

    /// Normalizes a `[1, N, 32]` SLat tensor in float32: `(x - mean) / std`.
    static func normalize(_ latent: MLXArray, normalization: SLatNormalization) -> MLXArray {
        let count = SLatNormalization.channelCount
        let std = MLXArray(normalization.std, [1, 1, count])
        let mean = MLXArray(normalization.mean, [1, 1, count])
        return (latent.asType(.float32) - mean) / std
    }

    static func pack(
        coordinates: [SparseCoordinate], denormalized: MLXArray, channels: Int
    ) throws -> SparseTensor {
        let finite = MLX.all(isFinite(denormalized))
        eval(denormalized, finite)
        guard finite.item(Bool.self) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "nonfinite shape SLat sample")
        }
        let flat = denormalized.asType(.float32).asArray(Float.self)
        let rows = (0..<coordinates.count).map { index in
            let start = index * channels
            return Array(flat[start..<(start + channels)])
        }
        return SparseTensor(coordinates: coordinates, features: rows)
    }
}
