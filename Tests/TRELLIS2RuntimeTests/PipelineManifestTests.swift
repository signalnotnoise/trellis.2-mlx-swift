import XCTest
@testable import TRELLIS2Runtime

final class PipelineManifestTests: XCTestCase {
    private func decodeFixture() throws -> PipelineManifest {
        try PipelineManifest.decode(from: FixtureLoader.data(named: "pipeline.json"))
    }

    func testDecodesUpstreamPipelineJSON() throws {
        let manifest = try decodeFixture()
        XCTAssertEqual(manifest.name, "Trellis2ImageTo3DPipeline")
        XCTAssertEqual(manifest.defaultPipelineType, .cascade1024)
        XCTAssertEqual(manifest.models.count, 8)
        XCTAssertEqual(manifest.imageCondModel.name, "DinoV3FeatureExtractor")
        XCTAssertEqual(manifest.imageCondModel.modelName, "facebook/dinov3-vitl16-pretrain-lvd1689m")
        XCTAssertEqual(manifest.rembgModel.name, "BiRefNet")
        XCTAssertEqual(manifest.rembgModel.modelName, "briaai/RMBG-2.0")
    }

    func testDecodedSamplersMatchPresets() throws {
        let manifest = try decodeFixture()
        XCTAssertEqual(manifest.sparseStructureSampler.name, "FlowEulerGuidanceIntervalSampler")
        XCTAssertEqual(manifest.shapeSLatSampler.name, "FlowEulerGuidanceIntervalSampler")
        XCTAssertEqual(manifest.texSLatSampler.name, "FlowEulerGuidanceIntervalSampler")
        XCTAssertEqual(manifest.sparseStructureSampler.params, .sparseStructure)
        XCTAssertEqual(manifest.shapeSLatSampler.params, .shapeSLat)
        XCTAssertEqual(manifest.texSLatSampler.params, .texSLat)
    }

    func testDecodedNormalizationsMatchSwiftVectors() throws {
        let manifest = try decodeFixture()
        for channel in 0..<32 {
            XCTAssertEqual(Double(SLatNormalization.shape.mean[channel]),
                           manifest.shapeSLatNormalization.mean[channel], accuracy: 1e-6)
            XCTAssertEqual(Double(SLatNormalization.shape.std[channel]),
                           manifest.shapeSLatNormalization.std[channel], accuracy: 1e-6)
            XCTAssertEqual(Double(SLatNormalization.tex.mean[channel]),
                           manifest.texSLatNormalization.mean[channel], accuracy: 1e-6)
            XCTAssertEqual(Double(SLatNormalization.tex.std[channel]),
                           manifest.texSLatNormalization.std[channel], accuracy: 1e-6)
        }
    }

    func testRequiredCheckpointStems() {
        XCTAssertEqual(BundleManifest.requiredCheckpointStems, [
            "ss_flow_img_dit_1_3B_64_bf16",
            "ss_dec_conv3d_16l8_fp16",
            "slat_flow_img2shape_dit_1_3B_512_bf16",
            "slat_flow_img2shape_dit_1_3B_1024_bf16",
            "shape_dec_next_dc_f16c32_fp16",
            "slat_flow_imgshape2tex_dit_1_3B_512_bf16",
            "slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
            "tex_dec_next_dc_f16c32_fp16",
        ])
        XCTAssertEqual(Set(BundleManifest.requiredCheckpointStems).count, 8)
        let ssDecoder = BundleManifest.requiredModels.first { $0.key == "sparse_structure_decoder" }
        XCTAssertEqual(ssDecoder?.sourceRepository, "microsoft/TRELLIS-image-large")
    }

    func testBundleCheckReportsMissingBundle() {
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-no-such-bundle-\(UUID().uuidString)")
        let result = BundleManifest.check(bundleURL: missing)
        XCTAssertFalse(result.isValid)
        XCTAssertEqual(result.missingStems, BundleManifest.requiredCheckpointStems)
        XCTAssertFalse(result.problems.isEmpty)
    }

    func testBundleCheckAcceptsCompleteBundle() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-bundle-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("weights"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let manifest = BundleManifest(
            formatVersion: 1, package: "TRELLIS2", models: BundleManifest.requiredModels)
        let data = try JSONEncoder().encode(manifest)
        try data.write(to: root.appendingPathComponent("manifest.json"))
        for model in BundleManifest.requiredModels {
            try Data().write(to: root.appendingPathComponent(model.file))
        }

        let result = BundleManifest.check(bundleURL: root)
        XCTAssertTrue(result.isValid, "problems: \(result.problems)")
        XCTAssertEqual(result.presentStems.count, 8)
        XCTAssertTrue(result.missingStems.isEmpty)

        let runtime = try TRELLIS2Runtime(bundleURL: root)
        XCTAssertThrowsError(try runtime.generate(imageData: Data())) { error in
            XCTAssertEqual(error as? TRELLIS2Error, .notYetImplemented(stage: .sparseStructure))
        }
    }

    func testRuntimeInitThrowsOnIncompleteBundle() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-incomplete-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        XCTAssertThrowsError(try TRELLIS2Runtime(bundleURL: root)) { error in
            XCTAssertEqual(error as? TRELLIS2Error, .manifestMissing(path: root.appendingPathComponent("manifest.json").path))
        }
    }
}
