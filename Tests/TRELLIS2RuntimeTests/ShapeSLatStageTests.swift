import CoreGraphics
import FLiToRuntime
import MLX
import XCTest
@testable import TRELLIS2Runtime

final class ShapeSLatStageTests: XCTestCase {
    private func image(width: Int = 8, height: Int = 8, alpha: CGFloat = 1,
                       rect: CGRect? = nil) throws -> CGImage {
        let context = try XCTUnwrap(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 4 * width,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(red: 1, green: 0, blue: 0, alpha: alpha)
        context.fill(rect ?? CGRect(x: 0, y: 0, width: width, height: height))
        return try XCTUnwrap(context.makeImage())
    }

    private func saveVision(_ d: DINOv3Conditioner.Dimensions, to url: URL) throws {
        var tensors: [String: MLXArray] = [:]
        for (name, value) in DINOv3Conditioner(d).parameters().flattened() {
            let shape = name == "patch.proj.weight" ? [d.width, 3, d.patch, d.patch] : value.shape
            tensors[DINOv3Conditioner.sourceKey(name)] = .zeros(shape)
        }
        try save(arrays: tensors, url: url)
    }

    private func saveFlow(_ d: SLatFlowModel.Dimensions, to url: URL) throws {
        var tensors: [String: MLXArray] = [:]
        for (name, value) in SLatFlowModel(d).parameters().flattened() {
            let data: [Float] = (0..<value.size).map { (i: Int) -> Float in
                let v: Int = ((i * 3 + name.count) % 11) - 5
                return Float(v) / 64.0
            }
            tensors[SLatFlowModel.sourceKey(name)] = MLXArray(data, value.shape).asType(.bfloat16)
        }
        try save(arrays: tensors, url: url)
    }

    func testDenormalizeAndNormalizeRoundTripInFloat32() {
        let values: [Float] = (0..<(3 * 32)).map { (i: Int) -> Float in
            let v: Int = (i % 17) - 8
            return Float(v) / 5.0
        }
        let input = MLXArray(values, [1, 3, 32])
        let denormalized = ShapeSLatStage.denormalize(input, normalization: .shape)
        XCTAssertEqual(denormalized.dtype, .float32)
        XCTAssertEqual(denormalized.shape, [1, 3, 32])
        let actual = denormalized.asArray(Float.self)
        for row in 0..<3 {
            let start = row * 32
            let expected = SLatNormalization.shape.denormalize(Array(values[start..<(start + 32)]))
            for (got, want) in zip(actual[start..<(start + 32)], expected) {
                XCTAssertEqual(got, want, accuracy: 1e-4)
            }
        }
        let roundTrip = ShapeSLatStage.normalize(denormalized, normalization: .shape).asArray(Float.self)
        for (got, want) in zip(roundTrip, values) {
            XCTAssertEqual(got, want, accuracy: 1e-4)
        }
    }

    func testConditioningSupports1024ResolutionAndRejectsInvalidSize() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let visionURL = root.appendingPathComponent("vision.safetensors")
        let d = DINOv3Conditioner.Dimensions(width: 8, depth: 1, heads: 2, patch: 32, registers: 1)
        try saveVision(d, to: visionURL)
        let cutout = try image(rect: CGRect(x: 1, y: 1, width: 5, height: 5))

        let pixels = try ConditioningImage.prepare(cutout, imageSize: 1024, removeBackground: nil)
        XCTAssertEqual(pixels.shape, [1, 1024, 1024, 3])
        XCTAssertEqual(pixels.dtype, .float32)

        let result = try SparseStructureStage.condition(
            image: cutout, checkpoint: visionURL, dimensions: d, imageSize: 1024, removeBackground: nil)
        XCTAssertEqual(result.pixels.shape, [1, 1024, 1024, 3])
        // 1 CLS + 1 register + (1024 / 32)^2 = 1026 tokens
        XCTAssertEqual(result.tokens.shape, [1, 1026, 8])

        for badSize in [0, 500] {
            XCTAssertThrowsError(try ConditioningImage.prepare(cutout, imageSize: badSize, removeBackground: nil)) { error in
                guard case TRELLIS2Error.invalidConfiguration = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
            }
        }
    }

    func testEndToEndReducedImageToShapeSLat() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let visionURL = root.appendingPathComponent("vision.safetensors")
        let flowURL = root.appendingPathComponent("slat.safetensors")
        let vision = DINOv3Conditioner.Dimensions(width: 8, depth: 1, heads: 2, patch: 32, registers: 1)
        let flow = SLatFlowModel.Dimensions(
            inChannels: 32, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        try saveVision(vision, to: visionURL)
        try saveFlow(flow, to: flowURL)

        let coords = SparseTensor(coordinates: [
            SparseCoordinate(batch: 0, x: 0, y: 1, z: 2),
            SparseCoordinate(batch: 0, x: 5, y: 6, z: 7),
            SparseCoordinate(batch: 0, x: 10, y: 11, z: 12),
        ])
        let cutout = try image(rect: CGRect(x: 1, y: 1, width: 5, height: 5))
        var config = TRELLIS2Configuration.upstreamDefault
        config.shapeSLatSampler.steps = 1

        var outputs: [Int: SparseTensor] = [:]
        for resolution in [512, 1024] {
            let result = try ShapeSLatStage.sample(
                coordinates: coords, image: cutout, conditioner: visionURL, flow: flowURL,
                configuration: config, conditioningResolution: resolution, removeBackground: nil,
                visionDimensions: vision, flowDimensions: flow)
            XCTAssertEqual(result.coordinates, coords.coordinates)
            let features = try XCTUnwrap(result.features)
            XCTAssertEqual(features.count, 3)
            for row in features {
                XCTAssertEqual(row.count, 32)
                XCTAssertTrue(row.allSatisfy(\.isFinite))
            }
            outputs[resolution] = result
        }

        let repeated = try ShapeSLatStage.sample(
            coordinates: coords, image: cutout, conditioner: visionURL, flow: flowURL,
            configuration: config, conditioningResolution: 512, removeBackground: nil,
            visionDimensions: vision, flowDimensions: flow)
        XCTAssertEqual(repeated.features, outputs[512]?.features)

        config.seed = 99
        let alternate = try ShapeSLatStage.sample(
            coordinates: coords, image: cutout, conditioner: visionURL, flow: flowURL,
            configuration: config, conditioningResolution: 512, removeBackground: nil,
            visionDimensions: vision, flowDimensions: flow)
        XCTAssertNotEqual(alternate.features, outputs[512]?.features)

        XCTAssertThrowsError(try ShapeSLatStage.sample(
            coordinates: coords, image: cutout, conditioner: visionURL, flow: flowURL,
            configuration: config, conditioningResolution: 256, removeBackground: nil)
        ) { error in
            guard case TRELLIS2Error.invalidConfiguration = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
    }

    func testShapeSLatDiagnosticsRoundTripAndRejectsNonCanonicalCoords() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let flowURL = root.appendingPathComponent("slat.safetensors")
        let inputURL = root.appendingPathComponent("input.safetensors")
        let flow = SLatFlowModel.Dimensions(
            inChannels: 32, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        try saveFlow(flow, to: flowURL)

        let canonical = MLXArray([Int32(0), 0, 1, 2, 0, 3, 4, 5], [2, 4])
        let noiseValues: [Float] = (0..<64).map { (i: Int) -> Float in
            let v: Int = (i % 9) - 4
            return Float(v) / 4.0
        }
        let noise = MLXArray(noiseValues, [1, 2, 32])
        let conditioningValues: [Float] = (0..<16).map { (i: Int) -> Float in
            let v: Int = (i % 5) - 2
            return Float(v) / 2.0
        }
        let conditioning = MLXArray(conditioningValues, [1, 2, 8])
        var params = SamplerParameters.shapeSLat
        params.steps = 1

        try save(arrays: ["coords": canonical, "noise": noise, "conditioning": conditioning], url: inputURL)
        let data = try ShapeSLatDiagnostics.sample(
            checkpoint: flowURL, input: inputURL, parameters: params,
            normalization: .shape, dimensions: flow)
        let output = try loadArrays(data: data)
        XCTAssertEqual(Set(output.keys), ["coords", "feats"])
        XCTAssertEqual(output["coords"]?.dtype, .int32)
        XCTAssertEqual(output["coords"]?.shape, [2, 4])
        XCTAssertEqual(output["coords"]?.asArray(Int32.self), [0, 0, 1, 2, 0, 3, 4, 5])
        XCTAssertEqual(output["feats"]?.dtype, .float32)
        XCTAssertEqual(output["feats"]?.shape, [2, 32])
        XCTAssertTrue(try XCTUnwrap(output["feats"]).asArray(Float.self).allSatisfy(\.isFinite))

        let badInputs: [[String: MLXArray]] = [
            // Unsorted coordinates
            ["coords": MLXArray([Int32(0), 3, 4, 5, 0, 0, 1, 2], [2, 4]), "noise": noise, "conditioning": conditioning],
            // Duplicate coordinates
            ["coords": MLXArray([Int32(0), 1, 1, 1, 0, 1, 1, 1], [2, 4]), "noise": noise, "conditioning": conditioning],
            // Non-zero batch coordinate
            ["coords": MLXArray([Int32(0), 0, 1, 2, 1, 3, 4, 5], [2, 4]), "noise": noise, "conditioning": conditioning],
            // Missing key
            ["coords": canonical, "noise": noise],
            // Extra key
            ["coords": canonical, "noise": noise, "conditioning": conditioning, "extra": canonical],
            // Wrong dtypes
            ["coords": canonical.asType(.float32), "noise": noise, "conditioning": conditioning],
            ["coords": canonical, "noise": noise.asType(.float16), "conditioning": conditioning],
            ["coords": canonical, "noise": noise, "conditioning": conditioning.asType(.bfloat16)],
        ]
        for arrays in badInputs {
            try save(arrays: arrays, url: inputURL)
            XCTAssertThrowsError(try ShapeSLatDiagnostics.sample(
                checkpoint: flowURL, input: inputURL, parameters: params,
                normalization: .shape, dimensions: flow)
            ) { error in
                guard case TRELLIS2Error.invalidConfiguration = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
            }
        }
    }

    private func saveSparseFlow(_ d: SparseStructureFlowModel.Dimensions, to url: URL) throws {
        var tensors: [String: MLXArray] = [:]
        for (name, value) in SparseStructureFlowModel(d).parameters().flattened() {
            tensors[SparseStructureFlowModel.sourceKey(name)] = .zeros(value.shape, dtype: .bfloat16)
        }
        try save(arrays: tensors, url: url)
    }

    private func saveSparseDecoder(_ d: SparseStructureDecoderConfiguration, to url: URL) throws {
        var tensors: [String: MLXArray] = [:]
        for (name, value) in SparseStructureDecoder(config: d).parameters().flattened() {
            let fullPrecision = name.hasPrefix("input_layer.") || name.hasPrefix("out_")
                || name.contains(".norm1.") || name.contains(".norm2.")
            tensors[name] = .zeros(value.shape, dtype: fullPrecision ? .float32 : .float16)
        }
        // Pass latent channel 0 strictly through subvoxel (0,0,0) of each upsample so only
        // ~32 of 64 coarse cells are active, keeping SLat attention small and deterministic.
        var inputWeight = [Float](repeating: 0, count: 2 * 27 * d.latentChannels)
        inputWeight[13 * d.latentChannels] = 1.0
        tensors["input_layer.weight"] = MLXArray(inputWeight, [2, 3, 3, 3, d.latentChannels])
        for index in 0..<4 {
            var upWeight = [Float](repeating: 0, count: 16 * 27 * 2)
            upWeight[13 * 2] = 1.0
            tensors["blocks.\(index).conv.weight"] = MLXArray(upWeight, [16, 3, 3, 3, 2]).asType(.float16)
        }
        tensors["out_norm.weight"] = MLXArray([Float(1), 0], [2])
        tensors["out_norm.bias"] = MLXArray([Float(0), 0], [2])
        var outWeight = [Float](repeating: 0, count: 1 * 27 * 2)
        outWeight[13 * 2] = 2.0
        tensors["out_conv.weight"] = MLXArray(outWeight, [1, 3, 3, 3, 2])
        tensors["out_conv.bias"] = MLXArray([Float(-0.5)], [1])
        try save(arrays: tensors, url: url)
    }

    private func saveShapeDecoder(_ config: SparseUnetVaeDecoder.Configuration, to url: URL) throws {
        let decoder = SparseUnetVaeDecoder(config)
        var tensors: [String: MLXArray] = [:]
        for (name, value) in decoder.parameters().flattened() {
            let sourceName = decoder.sourceKey(name)
            let data: [Float] = (0..<value.size).map { (i: Int) -> Float in
                let v: Int = ((i * 7 + sourceName.count) % 19) - 9
                return Float(v) / 64.0
            }
            tensors[sourceName] = MLXArray(data, value.shape).asType(.float16)
        }
        let subdivBias: [Float] = [0.6, 0.4, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5]
        tensors["blocks.0.1.to_subdiv.bias"] = MLXArray(subdivBias, [8]).asType(.float16)
        try save(arrays: tensors, url: url)
    }

    func testEndToEndReducedShapeMeshAcrossPipelineModes() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let visionURL = root.appendingPathComponent("vision.safetensors")
        let sparseFlowURL = root.appendingPathComponent("ss_flow.safetensors")
        let sparseDecoderURL = root.appendingPathComponent("ss_dec.safetensors")
        let slat512URL = root.appendingPathComponent("slat_512.safetensors")
        let slat1024URL = root.appendingPathComponent("slat_1024.safetensors")
        let shapeDecoderURL = root.appendingPathComponent("shape_dec.safetensors")

        let vision = DINOv3Conditioner.Dimensions(width: 8, depth: 1, heads: 2, patch: 32, registers: 1)
        let sparseFlow = SparseStructureFlowModel.Dimensions(
            resolution: 4, width: 8, heads: 1, hidden: 16, depth: 1, context: 8)
        let sparseDecoder = SparseStructureDecoderConfiguration(
            numResBlocks: 0, numResBlocksMiddle: 0, channels: [2, 2, 2, 2, 2])
        let slatFlow = SLatFlowModel.Dimensions(
            inChannels: 32, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        let shapeDecoder = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: true)

        try saveVision(vision, to: visionURL)
        try saveSparseFlow(sparseFlow, to: sparseFlowURL)
        try saveSparseDecoder(sparseDecoder, to: sparseDecoderURL)
        try saveFlow(slatFlow, to: slat512URL)
        try saveFlow(slatFlow, to: slat1024URL)
        try saveShapeDecoder(shapeDecoder, to: shapeDecoderURL)

        let checkpoints = ShapePipelineCheckpoints(
            conditioner: visionURL,
            sparseStructureFlow: sparseFlowURL,
            sparseStructureDecoder: sparseDecoderURL,
            shapeSLatFlow512: slat512URL,
            shapeSLatFlow1024: slat1024URL,
            shapeSLatDecoder: shapeDecoderURL
        )
        let cutout = try image(rect: CGRect(x: 1, y: 1, width: 5, height: 5))

        let expectedModes: [(TRELLIS2PipelineType, Int, Int)] = [
            (.resolution512, 49152, 512),
            (.resolution1024, 49152, 1024),
            (.cascade1024, 49152, 1024),
            (.cascade1536, 49152, 1536),
            (.cascade1536, 1, 1024), // token budget forces step-down to 1024
        ]
        var cascade1024Result: ShapeGenerationResult?
        for (mode, maxTokens, expectedRes) in expectedModes {
            var config = TRELLIS2Configuration.upstreamDefault
            config.pipelineType = mode
            config.maxNumTokens = maxTokens
            config.sparseStructureSampler.steps = 1
            config.shapeSLatSampler.steps = 1

            let result = try ShapeSLatStage.generateMesh(
                image: cutout,
                checkpoints: checkpoints,
                configuration: config,
                fillHoles: true,
                maxHolePerimeter: 3e-2,
                removeBackground: nil,
                visionDimensions: vision,
                sparseFlowDimensions: sparseFlow,
                sparseDecoderConfig: sparseDecoder,
                slatFlowDimensions: slatFlow,
                shapeDecoderConfig: shapeDecoder,
                sparseGridResolutionOverride: nil,
                cascadeUpsampleTimes: 1,
                cascadeLowResolution: 512
            )
            XCTAssertEqual(result.resolution, expectedRes, "mode=\(mode.rawValue) maxTokens=\(maxTokens)")
            XCTAssertFalse(result.shapeSLat.coordinates.isEmpty)
            XCTAssertGreaterThan(result.mesh.vertexCount, 0)
            for vertex in result.mesh.vertices {
                XCTAssertEqual(vertex.count, 3)
                XCTAssertTrue(vertex.allSatisfy(\.isFinite))
            }
            for face in result.mesh.faces {
                XCTAssertEqual(face.count, 3)
                XCTAssertTrue(face.allSatisfy { $0 >= 0 && Int($0) < result.mesh.vertexCount })
            }
            if mode == .cascade1024 {
                cascade1024Result = result
            }
        }

        // Deterministic reproducibility for identical seed and mode.
        var repeatConfig = TRELLIS2Configuration.upstreamDefault
        repeatConfig.pipelineType = .cascade1024
        repeatConfig.sparseStructureSampler.steps = 1
        repeatConfig.shapeSLatSampler.steps = 1
        let repeated = try ShapeSLatStage.generateMesh(
            image: cutout,
            checkpoints: checkpoints,
            configuration: repeatConfig,
            fillHoles: true,
            maxHolePerimeter: 3e-2,
            removeBackground: nil,
            visionDimensions: vision,
            sparseFlowDimensions: sparseFlow,
            sparseDecoderConfig: sparseDecoder,
            slatFlowDimensions: slatFlow,
            shapeDecoderConfig: shapeDecoder,
            sparseGridResolutionOverride: nil,
            cascadeUpsampleTimes: 1,
            cascadeLowResolution: 512
        )
        XCTAssertEqual(repeated, cascade1024Result)

        // Missing required flow checkpoint throws missingCheckpoint before loading models.
        let missingHR = ShapePipelineCheckpoints(
            conditioner: visionURL,
            sparseStructureFlow: sparseFlowURL,
            sparseStructureDecoder: sparseDecoderURL,
            shapeSLatFlow512: slat512URL,
            shapeSLatFlow1024: nil,
            shapeSLatDecoder: shapeDecoderURL
        )
        XCTAssertThrowsError(try ShapeSLatStage.generateMesh(
            image: cutout, checkpoints: missingHR, configuration: repeatConfig
        )) { error in
            XCTAssertEqual(error as? TRELLIS2Error, .missingCheckpoint(stem: "slat_flow_img2shape_dit_1_3B_1024_bf16"))
        }

        // Bundle convenience initializer resolves all 5 shape checkpoints and rejects missing files.
        let bundleRoot = root.appendingPathComponent("bundle")
        try FileManager.default.createDirectory(
            at: bundleRoot.appendingPathComponent("weights"), withIntermediateDirectories: true)
        let manifest = BundleManifest(
            formatVersion: 1, package: "TRELLIS2", models: BundleManifest.requiredModels)
        try JSONEncoder().encode(manifest).write(to: bundleRoot.appendingPathComponent("manifest.json"))
        for model in BundleManifest.requiredModels {
            try Data().write(to: bundleRoot.appendingPathComponent(model.file))
        }
        let resolved = try ShapePipelineCheckpoints(bundleURL: bundleRoot, conditioner: visionURL)
        XCTAssertEqual(resolved.conditioner, visionURL)
        XCTAssertEqual(resolved.shapeSLatDecoder.lastPathComponent, "shape_dec_next_dc_f16c32_fp16.safetensors")

        try FileManager.default.removeItem(at: resolved.shapeSLatDecoder)
        XCTAssertThrowsError(try ShapePipelineCheckpoints(bundleURL: bundleRoot, conditioner: visionURL)) { error in
            XCTAssertEqual(error as? TRELLIS2Error, .missingCheckpoint(stem: "shape_dec_next_dc_f16c32_fp16"))
        }
    }

    func testShapeSLatDecodeAndDiagnosticsRoundTrip() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let flowURL = root.appendingPathComponent("slat.safetensors")
        let inputURL = root.appendingPathComponent("input.safetensors")
        let slatURL = root.appendingPathComponent("slat_out.safetensors")
        let flow = SLatFlowModel.Dimensions(
            inChannels: 32, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        let shapeDecoder = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: true)
        try saveFlow(flow, to: flowURL)
        try saveShapeDecoder(shapeDecoder, to: root.appendingPathComponent("shape_dec.safetensors"))
        let decoderURL = root.appendingPathComponent("shape_dec.safetensors")

        let coords = MLXArray([Int32(0), 1, 1, 1, 0, 2, 1, 1], [2, 4])
        let noiseValues: [Float] = (0..<64).map { (i: Int) -> Float in
            let v: Int = (i % 9) - 4
            return Float(v) / 4.0
        }
        let condValues: [Float] = (0..<16).map { (i: Int) -> Float in
            let v: Int = (i % 5) - 2
            return Float(v) / 2.0
        }
        var params = SamplerParameters.shapeSLat
        params.steps = 1
        try save(arrays: [
            "coords": coords,
            "noise": MLXArray(noiseValues, [1, 2, 32]),
            "conditioning": MLXArray(condValues, [1, 2, 8]),
        ], url: inputURL)

        let slatData = try ShapeSLatDiagnostics.sample(
            checkpoint: flowURL, input: inputURL, parameters: params, normalization: .shape, dimensions: flow)
        try slatData.write(to: slatURL)

        let meshData = try ShapeSLatDiagnostics.decode(
            checkpoint: decoderURL, input: slatURL, resolution: 16, fillHoles: false, configuration: shapeDecoder)
        let output = try loadArrays(data: meshData)
        XCTAssertEqual(Set(output.keys), ["vertices", "faces"])
        XCTAssertEqual(output["vertices"]?.dtype, .float32)
        XCTAssertEqual(output["vertices"]?.ndim, 2)
        XCTAssertEqual(output["vertices"]?.shape[1], 3)
        XCTAssertGreaterThan(output["vertices"]?.shape[0] ?? 0, 0)
        XCTAssertEqual(output["faces"]?.dtype, .int32)
        XCTAssertEqual(output["faces"]?.ndim, 2)
        XCTAssertEqual(output["faces"]?.shape[1], 3)

        // Direct ShapeSLatStage.decode matches diagnostics output.
        let loadedSLat = try loadArrays(url: slatURL, stream: .cpu)
        let rawFeats = try XCTUnwrap(loadedSLat["feats"]).asArray(Float.self)
        let rows = (0..<2).map { Array(rawFeats[($0 * 32)..<(($0 + 1) * 32)]) }
        let tensor = SparseTensor(
            coordinates: [SparseCoordinate(batch: 0, x: 1, y: 1, z: 1), SparseCoordinate(batch: 0, x: 2, y: 1, z: 1)],
            features: rows
        )
        let directMesh = try ShapeSLatStage.decode(
            shapeSLat: tensor, checkpoint: decoderURL, resolution: 16,
            fillHoles: false, maxHolePerimeter: 3e-2, decoderConfiguration: shapeDecoder)
        XCTAssertEqual(directMesh.vertexCount, output["vertices"]?.shape[0])
        XCTAssertEqual(directMesh.faceCount, output["faces"]?.shape[0])

        // Rejects invalid resolution, non-canonical coords, missing keys, and wrong dtypes.
        XCTAssertThrowsError(try ShapeSLatDiagnostics.decode(
            checkpoint: decoderURL, input: slatURL, resolution: 0, fillHoles: false, configuration: shapeDecoder))
        let badSLat = root.appendingPathComponent("bad.safetensors")
        try save(arrays: [
            "coords": MLXArray([Int32(0), 2, 1, 1, 0, 1, 1, 1], [2, 4]),
            "feats": try XCTUnwrap(loadedSLat["feats"]),
        ], url: badSLat)
        XCTAssertThrowsError(try ShapeSLatDiagnostics.decode(
            checkpoint: decoderURL, input: badSLat, resolution: 16, fillHoles: false, configuration: shapeDecoder))
        try save(arrays: ["coords": coords], url: badSLat)
        XCTAssertThrowsError(try ShapeSLatDiagnostics.decode(
            checkpoint: decoderURL, input: badSLat, resolution: 16, fillHoles: false, configuration: shapeDecoder))
        try save(arrays: ["coords": coords, "feats": try XCTUnwrap(loadedSLat["feats"]).asType(.float16)], url: badSLat)
        XCTAssertThrowsError(try ShapeSLatDiagnostics.decode(
            checkpoint: decoderURL, input: badSLat, resolution: 16, fillHoles: false, configuration: shapeDecoder))
    }
}
