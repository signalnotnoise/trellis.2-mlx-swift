import Foundation

// MARK: - Pipeline type

/// The pipeline modes accepted by upstream `Trellis2ImageTo3DPipeline.run()`.
///
/// Raw values are the exact upstream strings. Upstream also accepts
/// `1536_cascade`; the TRELLIS.2-4B `pipeline.json` ships no 1536-specific
/// checkpoints, so that mode reuses the 1024 flow models and is recorded
/// here for parity, not as an M0-supported generation path.
public enum TRELLIS2PipelineType: String, CaseIterable, Codable, Sendable {
    case resolution512 = "512"
    case resolution1024 = "1024"
    case cascade1024 = "1024_cascade"
    case cascade1536 = "1536_cascade"

    /// The default pipeline type in upstream `pipeline.json`.
    public static var `default`: TRELLIS2PipelineType { .cascade1024 }

    /// Output resolution associated with this pipeline type.
    public var outputResolution: TRELLIS2Resolution {
        switch self {
        case .resolution512: return .r512
        case .resolution1024, .cascade1024: return .r1024
        case .cascade1536: return .r1536
        }
    }

    /// Sparse-structure grid resolution used by upstream `run()`
    /// (`ss_res = {'512': 32, '1024': 64, '1024_cascade': 32, '1536_cascade': 32}`).
    public var sparseStructureResolution: Int {
        switch self {
        case .resolution1024: return 64
        case .resolution512, .cascade1024, .cascade1536: return 32
        }
    }
}

/// An output resolution supported by the TRELLIS.2 pipeline.
public enum TRELLIS2Resolution: Int, CaseIterable, Codable, Sendable {
    case r512 = 512
    case r1024 = 1024
    case r1536 = 1536
}

// MARK: - Sampler parameters

/// Parameters for upstream `FlowEulerGuidanceIntervalSampler`.
///
/// Mirrors the `params` dictionaries in `pipeline.json`. Guidance is only
/// applied while the current timestep lies inside `guidanceInterval`
/// (inclusive on both ends); outside the interval upstream forces the
/// guidance strength to 1.
public struct SamplerParameters: Equatable, Codable, Sendable {
    /// Number of Euler steps.
    public var steps: Int
    /// Classifier-free guidance strength inside the guidance interval.
    public var guidanceStrength: Double
    /// CFG rescale factor (`guidance_rescale` upstream).
    public var guidanceRescale: Double
    /// Inclusive timestep interval in which guidance is applied.
    public var guidanceInterval: ClosedRange<Double>
    /// Timestep rescaling factor used by the Euler schedule.
    public var rescaleT: Double
    /// Minimum noise scale (`sigma_min` upstream).
    public var sigmaMin: Double

    public init(
        steps: Int,
        guidanceStrength: Double,
        guidanceRescale: Double,
        guidanceInterval: ClosedRange<Double>,
        rescaleT: Double,
        sigmaMin: Double = 1e-5
    ) {
        self.steps = steps
        self.guidanceStrength = guidanceStrength
        self.guidanceRescale = guidanceRescale
        self.guidanceInterval = guidanceInterval
        self.rescaleT = rescaleT
        self.sigmaMin = sigmaMin
    }

    private enum CodingKeys: String, CodingKey {
        case steps
        case guidanceStrength = "guidance_strength"
        case guidanceRescale = "guidance_rescale"
        case guidanceInterval = "guidance_interval"
        case rescaleT = "rescale_t"
        case sigmaMin = "sigma_min"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        steps = try container.decode(Int.self, forKey: .steps)
        guidanceStrength = try container.decode(Double.self, forKey: .guidanceStrength)
        guidanceRescale = try container.decode(Double.self, forKey: .guidanceRescale)
        let interval = try container.decode([Double].self, forKey: .guidanceInterval)
        guard interval.count == 2, interval[0] <= interval[1] else {
            throw TRELLIS2Error.invalidConfiguration(reason: "guidance_interval must be an increasing pair")
        }
        guidanceInterval = interval[0]...interval[1]
        rescaleT = try container.decode(Double.self, forKey: .rescaleT)
        sigmaMin = try container.decodeIfPresent(Double.self, forKey: .sigmaMin) ?? 1e-5
        try validate()
    }

    func validate() throws {
        guard steps > 0, steps < Int.max, rescaleT.isFinite, rescaleT > 0,
              (0...1).contains(sigmaMin), guidanceStrength.isFinite,
              (0...1).contains(guidanceRescale),
              guidanceInterval.lowerBound >= 0, guidanceInterval.upperBound <= 1 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "invalid Flow-Euler schedule or guidance")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(steps, forKey: .steps)
        try container.encode(guidanceStrength, forKey: .guidanceStrength)
        try container.encode(guidanceRescale, forKey: .guidanceRescale)
        try container.encode([guidanceInterval.lowerBound, guidanceInterval.upperBound], forKey: .guidanceInterval)
        try container.encode(rescaleT, forKey: .rescaleT)
        try container.encode(sigmaMin, forKey: .sigmaMin)
    }

    /// Upstream preset for the sparse-structure flow model.
    public static let sparseStructure = SamplerParameters(
        steps: 12, guidanceStrength: 7.5, guidanceRescale: 0.7,
        guidanceInterval: 0.6...1.0, rescaleT: 5.0
    )

    /// Upstream preset for the shape SLat flow models.
    public static let shapeSLat = SamplerParameters(
        steps: 12, guidanceStrength: 7.5, guidanceRescale: 0.5,
        guidanceInterval: 0.6...1.0, rescaleT: 3.0
    )

    /// Upstream preset for the texture SLat flow models.
    public static let texSLat = SamplerParameters(
        steps: 12, guidanceStrength: 1.0, guidanceRescale: 0.0,
        guidanceInterval: 0.6...0.9, rescaleT: 3.0
    )
}

// MARK: - SLat normalization

/// Per-channel mean/std normalization for a 32-channel structured latent.
///
/// Values are copied exactly from `microsoft/TRELLIS.2-4B` `pipeline.json`
/// (`shape_slat_normalization` / `tex_slat_normalization`).
public struct SLatNormalization: Equatable, Codable, Sendable {
    /// Per-channel means; always ``channelCount`` elements.
    public var mean: [Float]
    /// Per-channel standard deviations; always ``channelCount`` elements.
    public var std: [Float]

    /// Number of latent channels normalized by this type.
    public static var channelCount: Int { 32 }

    public init(mean: [Float], std: [Float]) {
        precondition(mean.count == Self.channelCount && std.count == Self.channelCount,
                     "SLat normalization requires exactly 32 channels")
        self.mean = mean
        self.std = std
    }

    /// Decodes 32 finite means and positive scales, throwing invalidConfiguration
    /// for vectors that cannot be used for Float32 normalization.
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        mean = try container.decode([Float].self, forKey: .mean)
        std = try container.decode([Float].self, forKey: .std)
        try Self.validate(mean: mean, std: std)
    }

    static func validate<T: BinaryFloatingPoint>(mean: [T], std: [T]) throws {
        guard mean.count == channelCount, std.count == channelCount,
              mean.allSatisfy({ Float($0).isFinite }),
              std.allSatisfy({ Float($0).isFinite && Float($0) > 0 }) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected 32 finite SLat means and 32 positive finite scales")
        }
    }

    /// Normalizes one latent vector: `(x - mean) / std`, channel by channel.
    public func normalize(_ values: [Float]) -> [Float] {
        precondition(values.count == Self.channelCount)
        return zip(values, zip(mean, std)).map { value, pair in (value - pair.0) / pair.1 }
    }

    /// Inverse of ``normalize(_:)``: `x * std + mean`, channel by channel.
    public func denormalize(_ values: [Float]) -> [Float] {
        precondition(values.count == Self.channelCount)
        return zip(values, zip(mean, std)).map { value, pair in value * pair.1 + pair.0 }
    }

    /// Upstream shape SLat normalization.
    public static let shape = SLatNormalization(
        mean: [
        0.781296, 0.018091, -0.495192, -0.558457,
        1.06053, 0.093252, 1.518149, -0.933218,
        -0.732996, 2.604095, -0.118341, -2.143904,
        0.495076, -2.179512, -2.130751, -0.996944,
        0.261421, -2.217463, 1.260067, -0.150213,
        3.790713, 1.481266, -1.046058, -1.523667,
        -0.059621, 2.22078, 1.621212, 0.87723,
        0.567247, -3.175944, -3.186688, 1.578665,
        ],
        std: [
        5.972266, 4.706852, 5.44501, 5.209927,
        5.32022, 4.547237, 5.020802, 5.444004,
        5.226681, 5.683095, 4.831436, 5.286469,
        5.652043, 5.367606, 5.525084, 4.730578,
        4.805265, 5.124013, 5.530808, 5.619001,
        5.10393, 5.41767, 5.269677, 5.547194,
        5.634698, 5.235274, 6.110351, 5.511298,
        6.237273, 4.879207, 5.347008, 5.405691,
        ]
    )

    /// Upstream texture (PBR) SLat normalization.
    public static let tex = SLatNormalization(
        mean: [
        3.501659, 2.212398, 2.226094, 0.251093,
        -0.026248, -0.687364, 0.439898, -0.928075,
        0.029398, -0.339596, -0.869527, 1.038479,
        -0.972385, 0.126042, -1.129303, 0.455149,
        -1.209521, 2.069067, 0.544735, 2.569128,
        -0.323407, 2.293, -1.925608, -1.217717,
        1.213905, 0.971588, -0.023631, 0.10675,
        2.021786, 0.250524, -0.662387, -0.768862,
        ],
        std: [
        2.665652, 2.743913, 2.765121, 2.595319,
        3.037293, 2.291316, 2.144656, 2.911822,
        2.969419, 2.501689, 2.154811, 3.163343,
        2.621215, 2.381943, 3.186697, 3.021588,
        2.295916, 3.234985, 3.233086, 2.26014,
        2.874801, 2.810596, 3.29272, 2.674999,
        2.680878, 2.372054, 2.451546, 2.353556,
        2.995195, 2.379849, 2.786195, 2.77519,
        ]
    )
}

// MARK: - Configuration

/// A pipeline stage, used by ``TRELLIS2Error/notYetImplemented(stage:)``.
public enum TRELLIS2Stage: String, CaseIterable, Codable, Sendable {
    case rembg
    case imageConditioning
    case sparseStructure
    case shapeSLat
    case texSLat
    case decode
}

/// The full M0 configuration for a TRELLIS.2 run.
public struct TRELLIS2Configuration: Equatable, Sendable {
    public var pipelineType: TRELLIS2PipelineType
    public var sparseStructureSampler: SamplerParameters
    public var shapeSLatSampler: SamplerParameters
    public var texSLatSampler: SamplerParameters
    public var shapeSLatNormalization: SLatNormalization
    public var texSLatNormalization: SLatNormalization
    /// Random seed; upstream defaults to 42.
    public var seed: UInt64
    /// Maximum sparse token count; upstream defaults to 49152.
    public var maxNumTokens: Int

    public init(
        pipelineType: TRELLIS2PipelineType = .default,
        sparseStructureSampler: SamplerParameters = .sparseStructure,
        shapeSLatSampler: SamplerParameters = .shapeSLat,
        texSLatSampler: SamplerParameters = .texSLat,
        shapeSLatNormalization: SLatNormalization = .shape,
        texSLatNormalization: SLatNormalization = .tex,
        seed: UInt64 = 42,
        maxNumTokens: Int = 49152
    ) {
        self.pipelineType = pipelineType
        self.sparseStructureSampler = sparseStructureSampler
        self.shapeSLatSampler = shapeSLatSampler
        self.texSLatSampler = texSLatSampler
        self.shapeSLatNormalization = shapeSLatNormalization
        self.texSLatNormalization = texSLatNormalization
        self.seed = seed
        self.maxNumTokens = maxNumTokens
    }

    func validate() throws {
        guard maxNumTokens > 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "maxNumTokens must be positive")
        }
        for sampler in [sparseStructureSampler, shapeSLatSampler, texSLatSampler] {
            try sampler.validate()
        }
        for vector in [shapeSLatNormalization, texSLatNormalization] {
            try SLatNormalization.validate(mean: vector.mean, std: vector.std)
        }
    }

    /// The configuration described by upstream `pipeline.json`.
    public static var upstreamDefault: TRELLIS2Configuration { TRELLIS2Configuration() }
}

// MARK: - Errors

/// Typed errors thrown by TRELLIS2Runtime.
public enum TRELLIS2Error: Error, Equatable, Sendable {
    /// The requested pipeline stage is not implemented yet (M1+ work).
    case notYetImplemented(stage: TRELLIS2Stage)
    /// No bundle exists at the supplied URL.
    case bundleNotFound(path: String)
    /// The bundle has no readable `manifest.json`.
    case manifestMissing(path: String)
    /// The bundle manifest could not be decoded.
    case manifestDecodingFailed(reason: String)
    /// A required checkpoint file is absent from the bundle.
    case missingCheckpoint(stem: String)
    /// A checkpoint could not be read or did not match the model.
    case incompatibleWeights(reason: String)
    /// Image or foreground preparation failed.
    case invalidImage(reason: String)
    /// A configuration value is outside its valid range.
    case invalidConfiguration(reason: String)
}

extension TRELLIS2Error: CustomStringConvertible {
    public var description: String {
        switch self {
        case .notYetImplemented(let stage):
            return "TRELLIS2 stage '\(stage.rawValue)' is not implemented yet (planned for M1+)"
        case .bundleNotFound(let path):
            return "No TRELLIS2 bundle at \(path)"
        case .manifestMissing(let path):
            return "TRELLIS2 bundle manifest is missing at \(path)"
        case .manifestDecodingFailed(let reason):
            return "TRELLIS2 bundle manifest could not be decoded: \(reason)"
        case .missingCheckpoint(let stem):
            return "TRELLIS2 bundle is missing required checkpoint '\(stem)'"
        case .incompatibleWeights(let reason):
            return "Incompatible TRELLIS2 checkpoint: \(reason)"
        case .invalidImage(let reason):
            return "Invalid TRELLIS2 image: \(reason)"
        case .invalidConfiguration(let reason):
            return "Invalid TRELLIS2 configuration: \(reason)"
        }
    }
}
