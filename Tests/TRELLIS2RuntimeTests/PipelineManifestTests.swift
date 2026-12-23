import CoreGraphics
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

    func testRejectsInvalidPipelineParameters() throws {
        var pipeline = try decodeFixture()
        pipeline.shapeSLatNormalization.std[0] = 0
        let invalidScale = try JSONEncoder().encode(pipeline)
        pipeline = try decodeFixture()
        pipeline.texSLatSampler.params.steps = 0
        let invalidSteps = try JSONEncoder().encode(pipeline)
        for data in [invalidScale, invalidSteps, Data()] {
            XCTAssertThrowsError(try PipelineManifest.decode(from: data)) { error in
                XCTAssertTrue(error is TRELLIS2Error)
            }
        }
    }

    func testRuntimeRechecksMutableConfigurationBeforeLoading() {
        var configuration = TRELLIS2Configuration.upstreamDefault
        configuration.texSLatNormalization.mean = []
        XCTAssertThrowsError(try TRELLIS2Runtime(
            bundleURL: FileManager.default.temporaryDirectory, configuration: configuration)
        ) { error in
            guard case TRELLIS2Error.invalidConfiguration = error else {
                return XCTFail("Unexpected error: \(error)")
            }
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
            guard case TRELLIS2Error.invalidImage = error else {
                return XCTFail("Expected invalidImage, got \(error)")
            }
        }
        let context = try XCTUnwrap(CGContext(
            data: nil, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let pixel = try XCTUnwrap(context.makeImage())
        XCTAssertThrowsError(try runtime.generate(image: pixel)) { error in
            XCTAssertEqual(error as? TRELLIS2Error, .missingCheckpoint(stem: "dinov3-vitl16-pretrain-lvd1689m"))
        }
    }

    func testRejectsDirectoryAndEscapingCheckpointLink() throws {
        let fm = FileManager.default
        let parent = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let root = parent.appendingPathComponent("bundle")
        let models = BundleManifest.requiredModels
        let directory = root.appendingPathComponent(models[0].file)
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: parent) }
        let outside = parent.appendingPathComponent("outside")
        try Data().write(to: outside)
        try fm.createSymbolicLink(at: root.appendingPathComponent(models[1].file),
                                  withDestinationURL: outside)
        let manifest = BundleManifest(formatVersion: 1, package: "TRELLIS2", models: models)
        try JSONEncoder().encode(manifest).write(to: root.appendingPathComponent("manifest.json"))
        for model in models.dropFirst(2) {
            try Data().write(to: root.appendingPathComponent(model.file))
        }
        let check = BundleManifest.check(bundleURL: root)
        XCTAssertEqual(check.missingStems, models.prefix(2).map(\.sourceStem))
        XCTAssertThrowsError(try TRELLIS2Runtime(bundleURL: root)) { error in
            XCTAssertEqual(error as? TRELLIS2Error, .missingCheckpoint(stem: models[0].sourceStem))
        }
    }

    func testInvalidManifestEntriesFailWithoutTrapping() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let models = BundleManifest.requiredModels
        var escaped = models
        escaped[0].file = "../outside.safetensors"
        var quantizedV1Models = models
        quantizedV1Models[0].quantization = .q4
        for manifest in [
            BundleManifest(formatVersion: 1, package: "TRELLIS2", models: models + [models[0]]),
            BundleManifest(formatVersion: 0, package: "TRELLIS2", models: models),
            BundleManifest(formatVersion: 3, package: "TRELLIS2", models: models),
            BundleManifest(formatVersion: 1, package: "other", models: models),
            BundleManifest(formatVersion: 1, package: "TRELLIS2", models: escaped),
            BundleManifest(formatVersion: 1, package: "TRELLIS2", models: models, quantization: .q4),
            BundleManifest(formatVersion: 1, package: "TRELLIS2", models: quantizedV1Models),
            BundleManifest(formatVersion: 2, package: "TRELLIS2", models: models,
                           quantization: QuantizationSpec(bits: 3, groupSize: 64, mode: "affine")),
            BundleManifest(formatVersion: 2, package: "TRELLIS2", models: models,
                           quantization: QuantizationSpec(bits: 4, groupSize: 16, mode: "affine")),
            BundleManifest(formatVersion: 2, package: "TRELLIS2", models: models,
                           quantization: QuantizationSpec(bits: 4, groupSize: 64, mode: "mxfp4")),
        ] {
            try JSONEncoder().encode(manifest).write(to: root.appendingPathComponent("manifest.json"))
            XCTAssertFalse(BundleManifest.check(bundleURL: root).isValid)
            XCTAssertThrowsError(try TRELLIS2Runtime(bundleURL: root)) { error in
                guard case TRELLIS2Error.manifestDecodingFailed = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
            }
        }
    }

    func testBundleV2QuantizedManifestAndCheckpoints() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("trellis2-v2-bundle-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("weights"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let flowKeys: Set<String> = [
            "sparse_structure_flow_model",
            "shape_slat_flow_model_512",
            "shape_slat_flow_model_1024",
            "tex_slat_flow_model_512",
            "tex_slat_flow_model_1024",
        ]
        let models = BundleManifest.requiredModels.map { entry -> BundleModelEntry in
            var copy = entry
            if flowKeys.contains(entry.key) {
                copy.quantization = .q4
            }
            return copy
        }
        let manifest = BundleManifest(
            formatVersion: 2,
            package: "TRELLIS2",
            models: models,
            quantization: .q4
        )
        try JSONEncoder().encode(manifest).write(to: root.appendingPathComponent("manifest.json"))
        for model in models {
            try Data().write(to: root.appendingPathComponent(model.file))
        }

        let loaded = try BundleManifest.load(from: root)
        XCTAssertEqual(loaded.formatVersion, 2)
        XCTAssertEqual(loaded.quantization, .q4)
        XCTAssertEqual(loaded.models.compactMap(\.quantization).count, 5)

        let check = BundleManifest.check(bundleURL: root)
        XCTAssertTrue(check.isValid, "problems: \(check.problems)")
        XCTAssertEqual(check.presentStems.count, 8)

        let dino = root.appendingPathComponent("dino.safetensors")
        try Data().write(to: dino)
        let runtime = try TRELLIS2Runtime(bundleURL: root, conditionerURL: dino)
        XCTAssertEqual(runtime.manifest.formatVersion, 2)
        let shapeCheckpoints = try ShapePipelineCheckpoints(bundleURL: root, conditioner: dino)
        XCTAssertEqual(shapeCheckpoints.conditioner, dino)
        let fullCheckpoints = try PipelineCheckpoints(bundleURL: root, conditioner: dino)
        XCTAssertEqual(fullCheckpoints.conditioner, dino)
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
