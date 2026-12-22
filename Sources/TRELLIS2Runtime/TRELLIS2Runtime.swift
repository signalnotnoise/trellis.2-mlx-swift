import CoreGraphics
import Foundation

/// Facade for the TRELLIS.2 MLX runtime.
///
/// M0 status: this is an honest scaffold. Initializing a runtime validates
/// a converted bundle (manifest presence, decodability, and presence of all
/// eight required checkpoints), but generation is **not** implemented:
/// ``generate(imageData:)`` always throws
/// ``TRELLIS2Error/notYetImplemented(stage:)``. The pipeline stages land in
/// M1 (sparse structure), M2 (shape SLat), and M3 (texture SLat + decode).
public struct TRELLIS2Runtime: Sendable {
    /// Package version string.
    public static var version: String { "0.1.0" }

    /// The bundle this runtime was validated against.
    public let bundleURL: URL
    /// The decoded bundle manifest.
    public let manifest: BundleManifest
    /// The pipeline configuration for future generation calls.
    public let configuration: TRELLIS2Configuration

    /// Creates a runtime after validating the bundle at `bundleURL`.
    ///
    /// - Throws: ``TRELLIS2Error/bundleNotFound(path:)``,
    ///   ``TRELLIS2Error/manifestMissing(path:)``, or
    ///   ``TRELLIS2Error/manifestDecodingFailed(reason:)`` when the bundle
    ///   or its manifest is unusable, and
    ///   ``TRELLIS2Error/missingCheckpoint(stem:)`` for the first required
    ///   checkpoint file that is absent. Invalid sampler, token or normalization
    ///   settings throw TRELLIS2Error.invalidConfiguration before file access.
    public init(bundleURL: URL, configuration: TRELLIS2Configuration = .upstreamDefault) throws {
        try configuration.validate()
        let manifest = try BundleManifest.load(from: bundleURL)
        let check = manifest.checkFiles(in: bundleURL)
        if let firstMissing = check.missingStems.first {
            throw TRELLIS2Error.missingCheckpoint(stem: firstMissing)
        }
        self.bundleURL = bundleURL
        self.manifest = manifest
        self.configuration = configuration
    }

    /// Generates a PBR mesh from image data.
    ///
    /// Not implemented in M0. Always throws
    /// ``TRELLIS2Error/notYetImplemented(stage:)`` naming the first stage
    /// that has no implementation (sparse structure, M1).
    public func generate(imageData: Data) throws -> MeshWithVoxel {
        throw TRELLIS2Error.notYetImplemented(stage: .sparseStructure)
    }

    /// Accepts an upright first frame from a host decoder without re-encoding.
    /// Always throws ``TRELLIS2Error/notYetImplemented(stage:)`` at M0.
    public func generate(image: CGImage) throws -> MeshWithVoxel {
        throw TRELLIS2Error.notYetImplemented(stage: .sparseStructure)
    }
}
