import Foundation

// MARK: - Upstream pipeline.json

/// A sampler entry in upstream `pipeline.json`:
/// `{ "name": ..., "args": { "sigma_min": ... }, "params": { ... } }`.
public struct PipelineSamplerSpec: Codable, Sendable {
    public var name: String
    public var sigmaMin: Double
    public var params: SamplerParameters

    private enum CodingKeys: String, CodingKey { case name, args, params }
    private enum ArgsKeys: String, CodingKey { case sigmaMin = "sigma_min" }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        name = try container.decode(String.self, forKey: .name)
        let args = try container.nestedContainer(keyedBy: ArgsKeys.self, forKey: .args)
        sigmaMin = try args.decode(Double.self, forKey: .sigmaMin)
        var params = try container.decode(SamplerParameters.self, forKey: .params)
        params.sigmaMin = sigmaMin
        try params.validate()
        self.params = params
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(name, forKey: .name)
        var args = container.nestedContainer(keyedBy: ArgsKeys.self, forKey: .args)
        try args.encode(sigmaMin, forKey: .sigmaMin)
        try container.encode(params, forKey: .params)
    }
}

/// A `{ "mean": [...], "std": [...] }` normalization block in `pipeline.json`.
public struct PipelineNormalization: Codable, Equatable, Sendable {
    public var mean: [Double]
    public var std: [Double]
}

/// A named model reference such as the image conditioner or rembg model:
/// `{ "name": ..., "args": { "model_name": ... } }`.
public struct PipelineModelReference: Codable, Equatable, Sendable {
    public var name: String
    public var modelName: String

    private enum CodingKeys: String, CodingKey { case name, args }
    private enum ArgsKeys: String, CodingKey { case modelName = "model_name" }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        name = try container.decode(String.self, forKey: .name)
        let args = try container.nestedContainer(keyedBy: ArgsKeys.self, forKey: .args)
        modelName = try args.decode(String.self, forKey: .modelName)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(name, forKey: .name)
        var args = container.nestedContainer(keyedBy: ArgsKeys.self, forKey: .args)
        try args.encode(modelName, forKey: .modelName)
    }
}

/// Decodable mirror of upstream `microsoft/TRELLIS.2-4B` `pipeline.json`.
///
/// The upstream file has the shape
/// `{ "name": "Trellis2ImageTo3DPipeline", "args": { ... } }`, where `args`
/// holds the checkpoint map, the three samplers, the two SLat
/// normalizations, the image conditioner and rembg references, and the
/// default pipeline type.
public struct PipelineManifest: Codable, Sendable {
    public var name: String
    public var models: [String: String]
    public var sparseStructureSampler: PipelineSamplerSpec
    public var shapeSLatSampler: PipelineSamplerSpec
    public var texSLatSampler: PipelineSamplerSpec
    public var shapeSLatNormalization: PipelineNormalization
    public var texSLatNormalization: PipelineNormalization
    public var imageCondModel: PipelineModelReference
    public var rembgModel: PipelineModelReference
    public var defaultPipelineType: TRELLIS2PipelineType

    private enum CodingKeys: String, CodingKey { case name, args }
    private enum ArgsKeys: String, CodingKey {
        case models
        case sparseStructureSampler = "sparse_structure_sampler"
        case shapeSLatSampler = "shape_slat_sampler"
        case texSLatSampler = "tex_slat_sampler"
        case shapeSLatNormalization = "shape_slat_normalization"
        case texSLatNormalization = "tex_slat_normalization"
        case imageCondModel = "image_cond_model"
        case rembgModel = "rembg_model"
        case defaultPipelineType = "default_pipeline_type"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        name = try container.decode(String.self, forKey: .name)
        let args = try container.nestedContainer(keyedBy: ArgsKeys.self, forKey: .args)
        models = try args.decode([String: String].self, forKey: .models)
        sparseStructureSampler = try args.decode(PipelineSamplerSpec.self, forKey: .sparseStructureSampler)
        shapeSLatSampler = try args.decode(PipelineSamplerSpec.self, forKey: .shapeSLatSampler)
        texSLatSampler = try args.decode(PipelineSamplerSpec.self, forKey: .texSLatSampler)
        shapeSLatNormalization = try args.decode(PipelineNormalization.self, forKey: .shapeSLatNormalization)
        texSLatNormalization = try args.decode(PipelineNormalization.self, forKey: .texSLatNormalization)
        for vector in [shapeSLatNormalization, texSLatNormalization] {
            try SLatNormalization.validate(mean: vector.mean, std: vector.std)
        }
        imageCondModel = try args.decode(PipelineModelReference.self, forKey: .imageCondModel)
        rembgModel = try args.decode(PipelineModelReference.self, forKey: .rembgModel)
        defaultPipelineType = try args.decode(TRELLIS2PipelineType.self, forKey: .defaultPipelineType)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(name, forKey: .name)
        var args = container.nestedContainer(keyedBy: ArgsKeys.self, forKey: .args)
        try args.encode(models, forKey: .models)
        try args.encode(sparseStructureSampler, forKey: .sparseStructureSampler)
        try args.encode(shapeSLatSampler, forKey: .shapeSLatSampler)
        try args.encode(texSLatSampler, forKey: .texSLatSampler)
        try args.encode(shapeSLatNormalization, forKey: .shapeSLatNormalization)
        try args.encode(texSLatNormalization, forKey: .texSLatNormalization)
        try args.encode(imageCondModel, forKey: .imageCondModel)
        try args.encode(rembgModel, forKey: .rembgModel)
        try args.encode(defaultPipelineType, forKey: .defaultPipelineType)
    }

    /// Decodes upstream JSON. Throws TRELLIS2Error for malformed JSON,
    /// invalid sampler parameters or unusable normalization vectors.
    public static func decode(from data: Data) throws -> PipelineManifest {
        do {
            return try JSONDecoder().decode(PipelineManifest.self, from: data)
        } catch let error as TRELLIS2Error {
            throw error
        } catch {
            throw TRELLIS2Error.manifestDecodingFailed(reason: String(describing: error))
        }
    }
}

// MARK: - Quantization specification

/// Affine weight quantization metadata stored in bundle v2 manifests and
/// self-describing quantized checkpoint safetensors headers.
public struct QuantizationSpec: Codable, Equatable, Hashable, Sendable {
    /// Bit width per packed weight (`4` or `8`).
    public var bits: Int
    /// Elements per quantization group (`32`, `64`, or `128`).
    public var groupSize: Int
    /// Quantization mode; currently only `"affine"` is supported.
    public var mode: String

    public init(bits: Int, groupSize: Int = 64, mode: String = "affine") {
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode
    }

    /// Affine 4-bit quantization with group size 64.
    public static let q4 = QuantizationSpec(bits: 4, groupSize: 64, mode: "affine")

    /// Affine 8-bit quantization with group size 64.
    public static let q8 = QuantizationSpec(bits: 8, groupSize: 64, mode: "affine")

    /// Validates that `bits`, `groupSize`, and `mode` match supported MLX kernels.
    ///
    /// - Throws: ``TRELLIS2Error/invalidConfiguration(reason:)`` if unsupported.
    public func validate() throws {
        guard bits == 4 || bits == 8 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "quantization bits must be 4 or 8, got \(bits)"
            )
        }
        guard groupSize == 32 || groupSize == 64 || groupSize == 128 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "quantization groupSize must be 32, 64, or 128, got \(groupSize)"
            )
        }
        guard mode == "affine" else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "quantization mode must be 'affine', got '\(mode)'"
            )
        }
    }
}

// MARK: - Converted bundle manifest

/// One checkpoint entry in a converted bundle's `manifest.json`.
public struct BundleModelEntry: Codable, Equatable, Sendable {
    /// Pipeline model key, e.g. `shape_slat_flow_model_1024`.
    public var key: String
    /// File inside the bundle, e.g. `weights/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors`.
    public var file: String
    /// Hugging Face repository the checkpoint came from.
    public var sourceRepository: String
    /// Upstream checkpoint stem (file name without extension).
    public var sourceStem: String
    /// Optional per-checkpoint quantization metadata (bundle format version 2 only).
    public var quantization: QuantizationSpec?

    public init(
        key: String,
        file: String,
        sourceRepository: String,
        sourceStem: String,
        quantization: QuantizationSpec? = nil
    ) {
        self.key = key
        self.file = file
        self.sourceRepository = sourceRepository
        self.sourceStem = sourceStem
        self.quantization = quantization
    }

    func matchesIdentity(_ other: BundleModelEntry) -> Bool {
        key == other.key
            && file == other.file
            && sourceRepository == other.sourceRepository
            && sourceStem == other.sourceStem
    }
}

/// The `manifest.json` written by `scripts/convert_weights.py` at the root
/// of a converted TRELLIS2 bundle. This format is a compatibility contract:
/// changing it is a breaking change.
public struct BundleManifest: Codable, Equatable, Sendable {
    public var formatVersion: Int
    public var package: String
    public var models: [BundleModelEntry]
    /// Optional bundle-wide quantization specification (format version 2 only).
    public var quantization: QuantizationSpec?

    public init(
        formatVersion: Int,
        package: String,
        models: [BundleModelEntry],
        quantization: QuantizationSpec? = nil
    ) {
        self.formatVersion = formatVersion
        self.package = package
        self.models = models
        self.quantization = quantization
    }

    /// The eight checkpoints a complete TRELLIS.2-4B bundle must contain,
    /// in upstream `model_names_to_load` order. The sparse-structure
    /// decoder comes from `microsoft/TRELLIS-image-large`; the other seven
    /// come from `microsoft/TRELLIS.2-4B`.
    public static var requiredModels: [BundleModelEntry] {
        [
            BundleModelEntry(
                key: "sparse_structure_flow_model",
                file: "weights/ss_flow_img_dit_1_3B_64_bf16.safetensors",
                sourceRepository: "microsoft/TRELLIS.2-4B",
                sourceStem: "ss_flow_img_dit_1_3B_64_bf16"
            ),
            BundleModelEntry(
                key: "sparse_structure_decoder",
                file: "weights/ss_dec_conv3d_16l8_fp16.safetensors",
                sourceRepository: "microsoft/TRELLIS-image-large",
                sourceStem: "ss_dec_conv3d_16l8_fp16"
            ),
            BundleModelEntry(
                key: "shape_slat_flow_model_512",
                file: "weights/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
                sourceRepository: "microsoft/TRELLIS.2-4B",
                sourceStem: "slat_flow_img2shape_dit_1_3B_512_bf16"
            ),
            BundleModelEntry(
                key: "shape_slat_flow_model_1024",
                file: "weights/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
                sourceRepository: "microsoft/TRELLIS.2-4B",
                sourceStem: "slat_flow_img2shape_dit_1_3B_1024_bf16"
            ),
            BundleModelEntry(
                key: "shape_slat_decoder",
                file: "weights/shape_dec_next_dc_f16c32_fp16.safetensors",
                sourceRepository: "microsoft/TRELLIS.2-4B",
                sourceStem: "shape_dec_next_dc_f16c32_fp16"
            ),
            BundleModelEntry(
                key: "tex_slat_flow_model_512",
                file: "weights/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
                sourceRepository: "microsoft/TRELLIS.2-4B",
                sourceStem: "slat_flow_imgshape2tex_dit_1_3B_512_bf16"
            ),
            BundleModelEntry(
                key: "tex_slat_flow_model_1024",
                file: "weights/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
                sourceRepository: "microsoft/TRELLIS.2-4B",
                sourceStem: "slat_flow_imgshape2tex_dit_1_3B_1024_bf16"
            ),
            BundleModelEntry(
                key: "tex_slat_decoder",
                file: "weights/tex_dec_next_dc_f16c32_fp16.safetensors",
                sourceRepository: "microsoft/TRELLIS.2-4B",
                sourceStem: "tex_dec_next_dc_f16c32_fp16"
            ),
        ]
    }

    /// The required checkpoint stems, in ``requiredModels`` order.
    public static var requiredCheckpointStems: [String] {
        requiredModels.map(\.sourceStem)
    }
}

/// The result of checking a bundle directory against ``BundleManifest``'s
/// required checkpoint list.
public struct BundleCheckResult: Equatable, Sendable {
    /// True when the manifest decoded and every required file is present.
    public var isValid: Bool
    /// Required checkpoint stems whose files were found.
    public var presentStems: [String]
    /// Required checkpoint stems whose files were not found.
    public var missingStems: [String]
    /// Human-readable problems (missing manifest, decode failure, ...).
    public var problems: [String]
}

extension BundleManifest {
    /// Loads and decodes `manifest.json` inside `bundleURL`.
    ///
    /// - Throws: ``TRELLIS2Error/bundleNotFound(path:)`` when the directory
    ///   does not exist, ``TRELLIS2Error/manifestMissing(path:)`` when it has
    ///   no `manifest.json`, and
    ///   ``TRELLIS2Error/manifestDecodingFailed(reason:)`` when the file
    ///   cannot be decoded or violates the TRELLIS2 v1 contract.
    public static func load(from bundleURL: URL) throws -> BundleManifest {
        var isDirectory: ObjCBool = false
        guard bundleURL.isFileURL, FileManager.default.fileExists(atPath: bundleURL.path, isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw TRELLIS2Error.bundleNotFound(path: bundleURL.path)
        }
        let manifestURL = bundleURL.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw TRELLIS2Error.manifestMissing(path: manifestURL.path)
        }
        do {
            let data = try Data(contentsOf: manifestURL)
            let manifest = try JSONDecoder().decode(BundleManifest.self, from: data)
            guard manifest.package == "TRELLIS2",
                  manifest.formatVersion == 1 || manifest.formatVersion == 2 else {
                throw TRELLIS2Error.manifestDecodingFailed(
                    reason: "expected TRELLIS2 format version 1 or 2"
                )
            }
            if manifest.formatVersion == 1 {
                guard manifest.quantization == nil,
                      manifest.models.allSatisfy({ $0.quantization == nil }) else {
                    throw TRELLIS2Error.manifestDecodingFailed(
                        reason: "format version 1 does not support quantization metadata"
                    )
                }
            } else {
                do {
                    try manifest.quantization?.validate()
                    for entry in manifest.models {
                        try entry.quantization?.validate()
                    }
                } catch let error as TRELLIS2Error {
                    throw TRELLIS2Error.manifestDecodingFailed(reason: String(describing: error))
                }
            }
            var keys = Set<String>()
            for entry in manifest.models {
                guard keys.insert(entry.key).inserted else {
                    throw TRELLIS2Error.manifestDecodingFailed(reason: "duplicate model key '\(entry.key)'")
                }
                guard requiredModels.contains(where: { $0.matchesIdentity(entry) }) else {
                    throw TRELLIS2Error.manifestDecodingFailed(reason: "unexpected model entry '\(entry.key)'")
                }
            }
            return manifest
        } catch let error as TRELLIS2Error {
            throw error
        } catch {
            throw TRELLIS2Error.manifestDecodingFailed(reason: String(describing: error))
        }
    }

    /// Checks a bundle directory: manifest presence and decodability, plus
    /// presence of every required checkpoint file. Never throws; all
    /// failures are reported in the returned ``BundleCheckResult``.
    public static func check(bundleURL: URL) -> BundleCheckResult {
        do {
            return try load(from: bundleURL).checkFiles(in: bundleURL)
        } catch {
            return BundleCheckResult(isValid: false, presentStems: [],
                                     missingStems: requiredCheckpointStems, problems: [String(describing: error)])
        }
    }

    func checkFiles(in bundleURL: URL) -> BundleCheckResult {
        var present: [String] = []
        var missing: [String] = []
        var problems: [String] = []
        let root = bundleURL.resolvingSymlinksInPath().standardizedFileURL
        for required in Self.requiredModels {
            let file = root.appendingPathComponent(required.file)
            if !models.contains(where: { $0.matchesIdentity(required) }) {
                problems.append("manifest has no entry for '\(required.key)'")
            } else if file.resolvingSymlinksInPath().pathComponents.starts(with: root.pathComponents),
                      (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true {
                present.append(required.sourceStem)
                continue
            } else {
                problems.append("missing or invalid file '\(required.file)' for '\(required.key)'")
            }
            missing.append(required.sourceStem)
        }
        return BundleCheckResult(isValid: problems.isEmpty, presentStems: present,
                                 missingStems: missing, problems: problems)
    }
}
