import CoreGraphics
import FLiToRuntime
import MLX
import XCTest
@testable import TRELLIS2Runtime

final class TextureSLatStageTests: XCTestCase {
    private func image(width: Int = 8, height: Int = 8, rect: CGRect? = nil) throws -> CGImage {
        let context = try XCTUnwrap(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 4 * width,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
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

    private func saveSLatFlow(_ d: SLatFlowModel.Dimensions, to url: URL, seedOffset: Int = 0) throws {
        var tensors: [String: MLXArray] = [:]
        for (name, value) in SLatFlowModel(d).parameters().flattened() {
            let data: [Float] = (0..<value.size).map { (i: Int) -> Float in
                let v: Int = ((i * 3 + name.count + seedOffset) % 13) - 6
                return Float(v) / 64.0
            }
            tensors[SLatFlowModel.sourceKey(name)] = MLXArray(data, value.shape).asType(.bfloat16)
        }
        try save(arrays: tensors, url: url)
    }

    private func saveSparseDecoder(_ config: SparseUnetVaeDecoder.Configuration, to url: URL) throws {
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
        if config.predSubdiv {
            let subdivBias: [Float] = [0.6, 0.4, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5]
            tensors["blocks.0.1.to_subdiv.bias"] = MLXArray(subdivBias, [8]).asType(.float16)
        }
        try save(arrays: tensors, url: url)
    }

    func testTexSLatFlowHeaderMatches640Tensors() throws {
        let fixture = try FixtureLoader.data(named: "tex-slat-flow-shapes.json")
        let template = try JSONDecoder().decode([String: [Int]].self, from: fixture)
        var expected = template
        for (key, shape) in template where key.hasPrefix("blocks.0.") {
            for index in 1..<30 {
                expected[key.replacingOccurrences(of: "blocks.0.", with: "blocks.\(index).")] = shape
            }
        }
        let texParams = SLatFlowModel(.texture).parameters().flattened()
        XCTAssertEqual(texParams.count, 640)
        for (key, parameter) in texParams {
            let name = SLatFlowModel.sourceKey(key)
            XCTAssertEqual(expected.removeValue(forKey: name), parameter.shape, name)
        }
        XCTAssertTrue(expected.isEmpty, "unmatched texture flow keys: \(expected.keys.sorted())")
    }

    func testTexSLatSampleUsesShapeConditioningAndTexNormalization() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let flowURL = root.appendingPathComponent("tex_flow.safetensors")
        let flowDims = SLatFlowModel.Dimensions(
            inChannels: 64, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        try saveSLatFlow(flowDims, to: flowURL)

        let coords = [
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 1),
        ]
        let shapeRowA: [Float] = (0..<32).map { (i: Int) -> Float in
            let v: Int = (i % 7) - 3
            return Float(v) / 2.0
        }
        let shapeRowB: [Float] = (0..<32).map { (i: Int) -> Float in
            let v: Int = ((i + 2) % 9) - 4
            return Float(v) / 2.0
        }
        let shapeA = SparseTensor(coordinates: coords, features: [shapeRowA, shapeRowB])
        let shapeB = SparseTensor(coordinates: coords, features: [shapeRowB, shapeRowA])
        let noise: [Float] = (0..<64).map { (i: Int) -> Float in
            let v: Int = (i % 11) - 5
            return Float(v) / 4.0
        }
        let context: [Float] = (0..<16).map { (i: Int) -> Float in
            let v: Int = (i % 5) - 2
            return Float(v) / 2.0
        }
        var params = SamplerParameters.texSLat
        params.steps = 1

        let first = try TextureSLatStage.sample(
            shapeSLat: shapeA, noise: noise, conditioning: context, checkpoint: flowURL,
            parameters: params, shapeNormalization: .shape, texNormalization: .tex, dimensions: flowDims)
        let repeated = try TextureSLatStage.sample(
            shapeSLat: shapeA, noise: noise, conditioning: context, checkpoint: flowURL,
            parameters: params, shapeNormalization: .shape, texNormalization: .tex, dimensions: flowDims)
        let shifted = try TextureSLatStage.sample(
            shapeSLat: shapeB, noise: noise, conditioning: context, checkpoint: flowURL,
            parameters: params, shapeNormalization: .shape, texNormalization: .tex, dimensions: flowDims)

        XCTAssertEqual(first.coordinates, coords)
        let firstFeats = try XCTUnwrap(first.features)
        XCTAssertEqual(firstFeats.count, 2)
        for row in firstFeats {
            XCTAssertEqual(row.count, 32)
            XCTAssertTrue(row.allSatisfy(\.isFinite))
        }
        XCTAssertEqual(firstFeats, repeated.features)
        XCTAssertNotEqual(firstFeats, shifted.features)

        // Rejects invalid inputs cleanly.
        let badShape = SparseTensor(coordinates: coords, features: [[1, 2], [3, 4]])
        XCTAssertThrowsError(try TextureSLatStage.sample(
            shapeSLat: badShape, noise: noise, conditioning: context, checkpoint: flowURL,
            parameters: params, shapeNormalization: .shape, texNormalization: .tex, dimensions: flowDims))
        XCTAssertThrowsError(try TextureSLatStage.sample(
            shapeSLat: shapeA, noise: [0], conditioning: context, checkpoint: flowURL,
            parameters: params, shapeNormalization: .shape, texNormalization: .tex, dimensions: flowDims))
        XCTAssertThrowsError(try TextureSLatStage.sample(
            shapeSLat: shapeA, image: try image(), conditioner: flowURL, flow: flowURL,
            conditioningResolution: 256))
    }

    func testDecodeProducesMeshWithVoxelAndAlignedPBRAttrs() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let shapeConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: true)
        let texConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 6, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: false)
        let shapeDecURL = root.appendingPathComponent("shape_dec.safetensors")
        let texDecURL = root.appendingPathComponent("tex_dec.safetensors")
        try saveSparseDecoder(shapeConfig, to: shapeDecURL)
        try saveSparseDecoder(texConfig, to: texDecURL)

        let coords = [
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 1),
        ]
        let row0: [Float] = (0..<32).map { (i: Int) -> Float in
            let v: Int = (i % 9) - 4
            return Float(v) / 4.0
        }
        let row1: [Float] = (0..<32).map { (i: Int) -> Float in
            let v: Int = ((i * 3) % 9) - 4
            return Float(v) / 4.0
        }
        let shapeSLat = SparseTensor(coordinates: coords, features: [row0, row1])
        let texSLat = SparseTensor(coordinates: coords, features: [row1, row0])

        let result = try TextureSLatStage.decode(
            shapeSLat: shapeSLat, texSLat: texSLat,
            shapeDecoder: shapeDecURL, texDecoder: texDecURL,
            resolution: 16, fillHoles: false, maxHolePerimeter: 3e-2,
            shapeConfig: shapeConfig, texConfig: texConfig)

        XCTAssertEqual(result.origin, [-0.5, -0.5, -0.5])
        XCTAssertEqual(result.voxelSize, 1.0 / 16.0, accuracy: 1e-6)
        XCTAssertEqual(result.voxelShape, [1, 6, 16, 16, 16])
        XCTAssertEqual(result.layout, .upstream)
        XCTAssertEqual(result.coords.count, result.attrs.count)
        XCTAssertFalse(result.coords.isEmpty)

        // Compare directly against raw FlexiDualGridDecoder + SparseUnetVaeDecoder * 0.5 + 0.5.
        let shapeDec = FlexiDualGridDecoder(configuration: shapeConfig)
        try shapeDec.load(from: shapeDecURL)
        let rawShape = try shapeDec.decode(coordinates: coords, features: MLXArray(row0 + row1, [2, 32]))
        let texDec = SparseUnetVaeDecoder(texConfig)
        try texDec.load(from: texDecURL)
        let rawTex = try texDec.decode(
            coordinates: coords, features: MLXArray(row1 + row0, [2, 32]), guideSubdivisions: rawShape.subdivisions)
        XCTAssertEqual(result.coords, rawTex.coordinates)
        let expectedRaw = rawTex.features.asArray(Float.self)
        let actualFlat = result.attrs.flatMap { $0 }
        XCTAssertEqual(actualFlat.count, expectedRaw.count)
        for (got, raw) in zip(actualFlat, expectedRaw) {
            XCTAssertEqual(got, raw * 0.5 + 0.5, accuracy: 1e-5)
        }

        let vertexAttrs = try result.queryVertexAttributes()
        XCTAssertEqual(vertexAttrs.count, result.vertices.count)
        for row in vertexAttrs {
            XCTAssertEqual(row.count, 6)
            XCTAssertTrue(row.allSatisfy(\.isFinite))
        }

        // Rejects misaligned coordinates.
        let otherTex = SparseTensor(
            coordinates: [SparseCoordinate(batch: 0, x: 0, y: 0, z: 0), coords[1]],
            features: [row1, row0]
        )
        XCTAssertThrowsError(try TextureSLatStage.decode(
            shapeSLat: shapeSLat, texSLat: otherTex,
            shapeDecoder: shapeDecURL, texDecoder: texDecURL,
            resolution: 16, fillHoles: false, maxHolePerimeter: 3e-2,
            shapeConfig: shapeConfig, texConfig: texConfig))
    }

    func testEndToEndReducedGenerateAcrossPipelineModes() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let visionURL = root.appendingPathComponent("vision.safetensors")
        let sparseFlowURL = root.appendingPathComponent("ss_flow.safetensors")
        let sparseDecURL = root.appendingPathComponent("ss_dec.safetensors")
        let shape512URL = root.appendingPathComponent("shape_512.safetensors")
        let shape1024URL = root.appendingPathComponent("shape_1024.safetensors")
        let shapeDecURL = root.appendingPathComponent("shape_dec.safetensors")
        let tex512URL = root.appendingPathComponent("tex_512.safetensors")
        let tex1024URL = root.appendingPathComponent("tex_1024.safetensors")
        let texDecURL = root.appendingPathComponent("tex_dec.safetensors")

        let vision = DINOv3Conditioner.Dimensions(width: 8, depth: 1, heads: 2, patch: 32, registers: 1)
        let sparseFlow = SparseStructureFlowModel.Dimensions(
            resolution: 4, width: 8, heads: 1, hidden: 16, depth: 1, context: 8)
        let sparseDecoder = SparseStructureDecoderConfiguration(
            numResBlocks: 0, numResBlocksMiddle: 0, channels: [2, 2, 2, 2, 2])
        let shapeFlow = SLatFlowModel.Dimensions(
            inChannels: 32, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        let texFlow = SLatFlowModel.Dimensions(
            inChannels: 64, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        let shapeConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: true)
        let texConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 6, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: false)

        try saveVision(vision, to: visionURL)
        try saveSparseFlow(sparseFlow, to: sparseFlowURL)
        try saveSparseDecoder(sparseDecoder, to: sparseDecURL)
        try saveSLatFlow(shapeFlow, to: shape512URL, seedOffset: 1)
        try saveSLatFlow(shapeFlow, to: shape1024URL, seedOffset: 2)
        try saveSparseDecoder(shapeConfig, to: shapeDecURL)
        try saveSLatFlow(texFlow, to: tex512URL, seedOffset: 3)
        try saveSLatFlow(texFlow, to: tex1024URL, seedOffset: 4)
        try saveSparseDecoder(texConfig, to: texDecURL)

        let checkpoints = PipelineCheckpoints(
            conditioner: visionURL,
            sparseStructureFlow: sparseFlowURL,
            sparseStructureDecoder: sparseDecURL,
            shapeSLatFlow512: shape512URL,
            shapeSLatFlow1024: shape1024URL,
            shapeSLatDecoder: shapeDecURL,
            texSLatFlow512: tex512URL,
            texSLatFlow1024: tex1024URL,
            texSLatDecoder: texDecURL
        )
        let cutout = try image(rect: CGRect(x: 1, y: 1, width: 5, height: 5))
        let cases: [(TRELLIS2PipelineType, Int, Int)] = [
            (.resolution512, 49152, 512),
            (.resolution1024, 49152, 1024),
            (.cascade1024, 49152, 1024),
            (.cascade1536, 49152, 1536),
            (.cascade1536, 1, 1024),
        ]
        var cascadeResult: MeshWithVoxel?
        for (mode, maxTokens, expectedRes) in cases {
            var config = TRELLIS2Configuration.upstreamDefault
            config.pipelineType = mode
            config.maxNumTokens = maxTokens
            config.sparseStructureSampler.steps = 1
            config.shapeSLatSampler.steps = 1
            config.texSLatSampler.steps = 1

            let result = try TextureSLatStage.generate(
                image: cutout, checkpoints: checkpoints, configuration: config,
                fillHoles: true, maxHolePerimeter: 3e-2, removeBackground: nil,
                visionDimensions: vision, sparseFlowDimensions: sparseFlow,
                sparseDecoderConfig: sparseDecoder, shapeFlowDimensions: shapeFlow,
                texFlowDimensions: texFlow, shapeDecoderConfig: shapeConfig,
                texDecoderConfig: texConfig, sparseGridResolutionOverride: nil,
                cascadeUpsampleTimes: 1, cascadeLowResolution: 512)

            XCTAssertEqual(result.voxelShape, [1, 6, expectedRes, expectedRes, expectedRes])
            XCTAssertEqual(result.voxelSize, 1.0 / Float(expectedRes), accuracy: 1e-7)
            XCTAssertEqual(result.origin, [-0.5, -0.5, -0.5])
            XCTAssertFalse(result.coords.isEmpty)
            XCTAssertEqual(result.coords.count, result.attrs.count)
            XCTAssertGreaterThan(result.vertices.count, 0)
            for row in result.attrs {
                XCTAssertEqual(row.count, 6)
                XCTAssertTrue(row.allSatisfy(\.isFinite))
            }
            for face in result.faces {
                XCTAssertEqual(face.count, 3)
                XCTAssertTrue(face.allSatisfy { $0 >= 0 && Int($0) < result.vertices.count })
            }
            if mode == .cascade1024 {
                cascadeResult = result
            }
        }

        // Deterministic reproducibility.
        var repeatConfig = TRELLIS2Configuration.upstreamDefault
        repeatConfig.pipelineType = .cascade1024
        repeatConfig.sparseStructureSampler.steps = 1
        repeatConfig.shapeSLatSampler.steps = 1
        repeatConfig.texSLatSampler.steps = 1
        let repeated = try TextureSLatStage.generate(
            image: cutout, checkpoints: checkpoints, configuration: repeatConfig,
            fillHoles: true, maxHolePerimeter: 3e-2, removeBackground: nil,
            visionDimensions: vision, sparseFlowDimensions: sparseFlow,
            sparseDecoderConfig: sparseDecoder, shapeFlowDimensions: shapeFlow,
            texFlowDimensions: texFlow, shapeDecoderConfig: shapeConfig,
            texDecoderConfig: texConfig, sparseGridResolutionOverride: nil,
            cascadeUpsampleTimes: 1, cascadeLowResolution: 512)
        XCTAssertEqual(repeated, cascadeResult)

        // Missing texture flow checkpoint rejected up front.
        var missingTex512 = checkpoints
        missingTex512.texSLatFlow512 = nil
        var config512 = repeatConfig
        config512.pipelineType = .resolution512
        XCTAssertThrowsError(try TextureSLatStage.generate(
            image: cutout, checkpoints: missingTex512, configuration: config512)) { error in
            XCTAssertEqual(error as? TRELLIS2Error, .missingCheckpoint(stem: "slat_flow_imgshape2tex_dit_1_3B_512_bf16"))
        }

        var missingTex1024 = checkpoints
        missingTex1024.texSLatFlow1024 = nil
        XCTAssertThrowsError(try TextureSLatStage.generate(
            image: cutout, checkpoints: missingTex1024, configuration: repeatConfig)) { error in
            XCTAssertEqual(error as? TRELLIS2Error, .missingCheckpoint(stem: "slat_flow_imgshape2tex_dit_1_3B_1024_bf16"))
        }

        // Bundle initializer resolves all 8 checkpoints and rejects missing files.
        let bundleRoot = root.appendingPathComponent("bundle")
        try FileManager.default.createDirectory(
            at: bundleRoot.appendingPathComponent("weights"), withIntermediateDirectories: true)
        let manifest = BundleManifest(
            formatVersion: 1, package: "TRELLIS2", models: BundleManifest.requiredModels)
        try JSONEncoder().encode(manifest).write(to: bundleRoot.appendingPathComponent("manifest.json"))
        for model in BundleManifest.requiredModels {
            try Data().write(to: bundleRoot.appendingPathComponent(model.file))
        }
        let resolved = try PipelineCheckpoints(bundleURL: bundleRoot, conditioner: visionURL)
        XCTAssertEqual(resolved.texSLatDecoder.lastPathComponent, "tex_dec_next_dc_f16c32_fp16.safetensors")
        try FileManager.default.removeItem(at: resolved.texSLatDecoder)
        XCTAssertThrowsError(try PipelineCheckpoints(bundleURL: bundleRoot, conditioner: visionURL)) { error in
            XCTAssertEqual(error as? TRELLIS2Error, .missingCheckpoint(stem: "tex_dec_next_dc_f16c32_fp16"))
        }
    }

    private struct ReducedPipeline {
        let checkpoints: PipelineCheckpoints
        let vision: DINOv3Conditioner.Dimensions
        let sparseFlow: SparseStructureFlowModel.Dimensions
        let sparseDecoder: SparseStructureDecoderConfiguration
        let shapeFlow: SLatFlowModel.Dimensions
        let texFlow: SLatFlowModel.Dimensions
        let shapeConfig: SparseUnetVaeDecoder.Configuration
        let texConfig: SparseUnetVaeDecoder.Configuration
    }

    private func makeReducedPipeline(root: URL) throws -> ReducedPipeline {
        let vision = DINOv3Conditioner.Dimensions(width: 8, depth: 1, heads: 2, patch: 32, registers: 1)
        let sparseFlow = SparseStructureFlowModel.Dimensions(
            resolution: 4, width: 8, heads: 1, hidden: 16, depth: 1, context: 8)
        let sparseDecoder = SparseStructureDecoderConfiguration(
            numResBlocks: 0, numResBlocksMiddle: 0, channels: [2, 2, 2, 2, 2])
        let shapeFlow = SLatFlowModel.Dimensions(
            inChannels: 32, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        let texFlow = SLatFlowModel.Dimensions(
            inChannels: 64, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        let shapeConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: true)
        let texConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 6, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: false)

        let urls = Dictionary(uniqueKeysWithValues: [
            "vision", "ss_flow", "ss_dec", "shape_512", "shape_1024",
            "shape_dec", "tex_512", "tex_1024", "tex_dec",
        ].map { ($0, root.appendingPathComponent("\($0).safetensors")) })
        try saveVision(vision, to: urls["vision"]!)
        try saveSparseFlow(sparseFlow, to: urls["ss_flow"]!)
        try saveSparseDecoder(sparseDecoder, to: urls["ss_dec"]!)
        try saveSLatFlow(shapeFlow, to: urls["shape_512"]!, seedOffset: 1)
        try saveSLatFlow(shapeFlow, to: urls["shape_1024"]!, seedOffset: 2)
        try saveSparseDecoder(shapeConfig, to: urls["shape_dec"]!)
        try saveSLatFlow(texFlow, to: urls["tex_512"]!, seedOffset: 3)
        try saveSLatFlow(texFlow, to: urls["tex_1024"]!, seedOffset: 4)
        try saveSparseDecoder(texConfig, to: urls["tex_dec"]!)

        return ReducedPipeline(
            checkpoints: PipelineCheckpoints(
                conditioner: urls["vision"]!,
                sparseStructureFlow: urls["ss_flow"]!,
                sparseStructureDecoder: urls["ss_dec"]!,
                shapeSLatFlow512: urls["shape_512"]!,
                shapeSLatFlow1024: urls["shape_1024"]!,
                shapeSLatDecoder: urls["shape_dec"]!,
                texSLatFlow512: urls["tex_512"]!,
                texSLatFlow1024: urls["tex_1024"]!,
                texSLatDecoder: urls["tex_dec"]!
            ),
            vision: vision,
            sparseFlow: sparseFlow,
            sparseDecoder: sparseDecoder,
            shapeFlow: shapeFlow,
            texFlow: texFlow,
            shapeConfig: shapeConfig,
            texConfig: texConfig
        )
    }

    private func assertProgressWellFormed(
        _ events: [TRELLIS2GenerationProgress], phases expected: [String],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        var order: [String] = []
        for event in events where order.last != event.phase {
            order.append(event.phase)
        }
        XCTAssertEqual(order, expected, file: file, line: line)
        for phase in expected {
            let ticks = events.filter { $0.phase == phase }
            XCTAssertFalse(ticks.isEmpty, phase, file: file, line: line)
            XCTAssertEqual(ticks.first?.step, 0, phase, file: file, line: line)
            XCTAssertEqual(ticks.last?.step, ticks.last?.totalSteps, phase, file: file, line: line)
            XCTAssertEqual(
                ticks.map(\.step), ticks.map(\.step).sorted(), "monotonic \(phase)", file: file, line: line)
            XCTAssertTrue(
                ticks.allSatisfy { $0.totalSteps >= 1 && $0.step >= 0 && $0.step <= $0.totalSteps },
                phase, file: file, line: line)
        }
    }

    private final class ProgressLog: @unchecked Sendable {
        private let lock = NSLock()
        private(set) var events: [TRELLIS2GenerationProgress] = []

        func record(_ tick: TRELLIS2GenerationProgress) {
            lock.withLock { events.append(tick) }
        }
    }

    func testGenerateEmitsOrderedPerStageProgress() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let pipeline = try makeReducedPipeline(root: root)
        let cutout = try image(rect: CGRect(x: 1, y: 1, width: 5, height: 5))

        var config = TRELLIS2Configuration.upstreamDefault
        config.pipelineType = .cascade1024
        config.sparseStructureSampler.steps = 2
        config.shapeSLatSampler.steps = 2
        config.texSLatSampler.steps = 2

        let log = ProgressLog()
        let result = try TextureSLatStage.generate(
            image: cutout, checkpoints: pipeline.checkpoints, configuration: config,
            fillHoles: true, maxHolePerimeter: 3e-2, removeBackground: nil,
            progress: { log.record($0) },
            visionDimensions: pipeline.vision, sparseFlowDimensions: pipeline.sparseFlow,
            sparseDecoderConfig: pipeline.sparseDecoder, shapeFlowDimensions: pipeline.shapeFlow,
            texFlowDimensions: pipeline.texFlow, shapeDecoderConfig: pipeline.shapeConfig,
            texDecoderConfig: pipeline.texConfig, sparseGridResolutionOverride: nil,
            cascadeUpsampleTimes: 1, cascadeLowResolution: 512)
        XCTAssertFalse(result.vertices.isEmpty)

        let events = log.events
        assertProgressWellFormed(events, phases: [
            "conditioning", "sparse-structure", "sparse-decode", "shape",
            "cascade-upsample", "cascade-shape", "texture",
            "shape-decode", "mesh-extraction", "texture-decode",
        ])
        func total(_ phase: String) -> Int? {
            events.last { $0.phase == phase }?.totalSteps
        }
        XCTAssertEqual(total("conditioning"), 2)
        XCTAssertEqual(total("sparse-structure"), 2)
        XCTAssertEqual(total("sparse-decode"), 1)
        XCTAssertEqual(total("shape"), 2)
        XCTAssertEqual(total("cascade-upsample"), 1)
        XCTAssertEqual(total("cascade-shape"), 2)
        XCTAssertEqual(total("texture"), 2)
        XCTAssertEqual(total("shape-decode"), 2)
        XCTAssertEqual(total("mesh-extraction"), 1)
        XCTAssertEqual(total("texture-decode"), 2)
        XCTAssertEqual(events.last?.phase, "texture-decode")
        XCTAssertEqual(events.last?.step, events.last?.totalSteps)
    }

    private final class CancellationBox: @unchecked Sendable {
        private let lock = NSLock()
        private var storedTask: Task<MeshWithVoxel, Error>?
        private(set) var phases: [String] = []

        func store(_ task: Task<MeshWithVoxel, Error>) {
            lock.withLock { storedTask = task }
        }

        func recordAndCancelAfterSamplingStarts(_ tick: TRELLIS2GenerationProgress) {
            let task = lock.withLock { () -> Task<MeshWithVoxel, Error>? in
                if phases.last != tick.phase {
                    phases.append(tick.phase)
                }
                return tick.phase == "sparse-structure" && tick.step >= 1 ? storedTask : nil
            }
            task?.cancel()
        }
    }

    func testGenerateCancellationStopsDuringSampling() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let pipeline = try makeReducedPipeline(root: root)
        let cutout = try image(rect: CGRect(x: 1, y: 1, width: 5, height: 5))

        var config = TRELLIS2Configuration.upstreamDefault
        config.pipelineType = .resolution512
        config.sparseStructureSampler.steps = 4
        config.shapeSLatSampler.steps = 4
        config.texSLatSampler.steps = 4

        let box = CancellationBox()
        let checkpoints = pipeline.checkpoints
        let task = Task.detached { () throws -> MeshWithVoxel in
            try TextureSLatStage.generate(
                image: cutout, checkpoints: checkpoints, configuration: config,
                fillHoles: true, maxHolePerimeter: 3e-2, removeBackground: nil,
                progress: { box.recordAndCancelAfterSamplingStarts($0) },
                visionDimensions: pipeline.vision, sparseFlowDimensions: pipeline.sparseFlow,
                sparseDecoderConfig: pipeline.sparseDecoder, shapeFlowDimensions: pipeline.shapeFlow,
                texFlowDimensions: pipeline.texFlow, shapeDecoderConfig: pipeline.shapeConfig,
                texDecoderConfig: pipeline.texConfig, sparseGridResolutionOverride: nil,
                cascadeUpsampleTimes: 1, cascadeLowResolution: 512)
        }
        box.store(task)
        do {
            _ = try await task.value
            XCTFail("cancelled generation must throw")
        } catch is CancellationError {
            // Expected: cancellation surfaces as CancellationError, not a partial mesh.
        }
        XCTAssertTrue(box.phases.contains("sparse-structure"))
        XCTAssertFalse(box.phases.contains("texture-decode"))
    }

    func testTextureSLatDiagnosticsSampleAndDecodeRoundTrip() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let texFlowDims = SLatFlowModel.Dimensions(
            inChannels: 64, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        let shapeConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: true)
        let texConfig = SparseUnetVaeDecoder.Configuration(
            outChannels: 6, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: false)

        let texFlowURL = root.appendingPathComponent("tex_flow.safetensors")
        let shapeDecURL = root.appendingPathComponent("shape_dec.safetensors")
        let texDecURL = root.appendingPathComponent("tex_dec.safetensors")
        try saveSLatFlow(texFlowDims, to: texFlowURL)
        try saveSparseDecoder(shapeConfig, to: shapeDecURL)
        try saveSparseDecoder(texConfig, to: texDecURL)

        let coords = MLXArray([Int32(0), 1, 1, 1, 0, 2, 1, 1], [2, 4])
        let shapeFeatsValues: [Float] = (0..<64).map { (i: Int) -> Float in
            let v: Int = (i % 7) - 3
            return Float(v) / 4.0
        }
        let noiseValues: [Float] = (0..<64).map { (i: Int) -> Float in
            let v: Int = (i % 9) - 4
            return Float(v) / 4.0
        }
        let condValues: [Float] = (0..<16).map { (i: Int) -> Float in
            let v: Int = (i % 5) - 2
            return Float(v) / 2.0
        }
        let shapeFeats = MLXArray(shapeFeatsValues, [2, 32])
        let sampleInput = root.appendingPathComponent("sample_in.safetensors")
        try save(arrays: [
            "coords": coords,
            "shape_feats": shapeFeats,
            "noise": MLXArray(noiseValues, [1, 2, 32]),
            "conditioning": MLXArray(condValues, [1, 2, 8]),
        ], url: sampleInput)

        var params = SamplerParameters.texSLat
        params.steps = 1
        let sampledData = try TextureSLatDiagnostics.sample(
            checkpoint: texFlowURL, input: sampleInput, parameters: params,
            shapeNormalization: .shape, texNormalization: .tex, dimensions: texFlowDims)
        let sampled = try loadArrays(data: sampledData)
        XCTAssertEqual(Set(sampled.keys), ["coords", "feats"])
        XCTAssertEqual(sampled["coords"]?.dtype, .int32)
        XCTAssertEqual(sampled["feats"]?.dtype, .float32)
        XCTAssertEqual(sampled["feats"]?.shape, [2, 32])

        let decodeInput = root.appendingPathComponent("decode_in.safetensors")
        let texFeats = try XCTUnwrap(sampled["feats"])
        try save(arrays: [
            "coords": coords,
            "shape_feats": shapeFeats,
            "tex_feats": texFeats,
        ], url: decodeInput)
        let decodedData = try TextureSLatDiagnostics.decode(
            shapeDecoder: shapeDecURL, texDecoder: texDecURL, input: decodeInput,
            resolution: 16, fillHoles: false, shapeConfig: shapeConfig, texConfig: texConfig)
        let decoded = try loadArrays(data: decodedData)
        XCTAssertEqual(Set(decoded.keys), ["vertices", "faces", "voxel_coords", "voxel_attrs"])
        XCTAssertEqual(decoded["vertices"]?.dtype, .float32)
        XCTAssertEqual(decoded["faces"]?.dtype, .int32)
        XCTAssertEqual(decoded["voxel_coords"]?.dtype, .int32)
        XCTAssertEqual(decoded["voxel_coords"]?.shape[1], 4)
        XCTAssertEqual(decoded["voxel_attrs"]?.dtype, .float32)
        XCTAssertEqual(decoded["voxel_attrs"]?.shape[1], 6)
        XCTAssertEqual(decoded["voxel_coords"]?.shape[0], decoded["voxel_attrs"]?.shape[0])

        // Validation failures.
        XCTAssertThrowsError(try TextureSLatDiagnostics.decode(
            shapeDecoder: shapeDecURL, texDecoder: texDecURL, input: decodeInput,
            resolution: 0, fillHoles: false, shapeConfig: shapeConfig, texConfig: texConfig))
        let badInput = root.appendingPathComponent("bad.safetensors")
        let badSampleCases: [[String: MLXArray]] = [
            ["coords": MLXArray([Int32(0), 2, 1, 1, 0, 1, 1, 1], [2, 4]), "shape_feats": shapeFeats,
             "noise": MLXArray(noiseValues, [1, 2, 32]), "conditioning": MLXArray(condValues, [1, 2, 8])],
            ["coords": MLXArray([Int32(0), 1, 1, 1, 0, 1, 1, 1], [2, 4]), "shape_feats": shapeFeats,
             "noise": MLXArray(noiseValues, [1, 2, 32]), "conditioning": MLXArray(condValues, [1, 2, 8])],
            ["coords": MLXArray([Int32(0), 1, 1, 1, 1, 2, 1, 1], [2, 4]), "shape_feats": shapeFeats,
             "noise": MLXArray(noiseValues, [1, 2, 32]), "conditioning": MLXArray(condValues, [1, 2, 8])],
            ["coords": coords, "shape_feats": shapeFeats, "noise": MLXArray(noiseValues, [1, 2, 32])],
            ["coords": coords, "shape_feats": shapeFeats.asType(.float16),
             "noise": MLXArray(noiseValues, [1, 2, 32]), "conditioning": MLXArray(condValues, [1, 2, 8])],
        ]
        for arrays in badSampleCases {
            try save(arrays: arrays, url: badInput)
            XCTAssertThrowsError(try TextureSLatDiagnostics.sample(
                checkpoint: texFlowURL, input: badInput, parameters: params,
                shapeNormalization: .shape, texNormalization: .tex, dimensions: texFlowDims))
        }
    }

    /// Scale guard for the post-texture-decode attribute packing, which runs after
    /// the final `texture-decode` progress tick and builds one row per voxel.
    func testPackAttributeRowsPerformanceAtScale() {
        let rows = 2_000_000
        let channels = 6
        let flat: [Float] = (0..<(rows * channels)).map { (i: Int) -> Float in
            let v: Int = i % 251
            return Float(v) / 251.0
        }
        let start = Date()
        let packed = TextureSLatStage.packAttributeRows(flat: flat, channels: channels)
        let elapsed = Date().timeIntervalSince(start)
        XCTAssertEqual(packed.count, rows)
        XCTAssertEqual(packed[rows - 1], Array(flat[((rows - 1) * channels)..<(rows * channels)]))
        print("PackAttributeRowsPerf rows=\(rows) channels=\(channels) pack=\(elapsed)s")
        XCTAssertLessThan(elapsed, 60, "attribute packing scale guard")
    }
}
