import CoreGraphics
import FLiToRuntime
import ImageIO
import MLX
import XCTest
@testable import TRELLIS2Runtime

final class GLBExporterTests: XCTestCase {
    private struct ParsedGLB {
        let json: [String: Any]
        let bin: Data
    }

    private func readU32(_ data: Data, at offset: Int) -> UInt32 {
        data.subdata(in: offset..<(offset + 4)).withUnsafeBytes {
            $0.loadUnaligned(as: UInt32.self).littleEndian
        }
    }

    private func readFloats(_ data: Data, offset: Int, count: Int) -> [Float] {
        var out: [Float] = []
        out.reserveCapacity(count)
        for i in 0..<count {
            let bits = readU32(data, at: offset + i * 4)
            out.append(Float(bitPattern: bits))
        }
        return out
    }

    private func parseGLB(_ data: Data) throws -> ParsedGLB {
        XCTAssertGreaterThanOrEqual(data.count, 28)
        XCTAssertEqual(readU32(data, at: 0), 0x46546C67)
        XCTAssertEqual(readU32(data, at: 4), 2)
        XCTAssertEqual(Int(readU32(data, at: 8)), data.count)

        let jsonLength = Int(readU32(data, at: 12))
        XCTAssertEqual(readU32(data, at: 16), 0x4E4F534A)
        XCTAssertEqual(jsonLength % 4, 0)
        let jsonData = data.subdata(in: 20..<(20 + jsonLength))
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: jsonData) as? [String: Any])

        let binHeader = 20 + jsonLength
        let binLength = Int(readU32(data, at: binHeader))
        XCTAssertEqual(readU32(data, at: binHeader + 4), 0x004E4942)
        XCTAssertEqual(binLength % 4, 0)
        XCTAssertEqual(binHeader + 8 + binLength, data.count)
        let bin = data.subdata(in: (binHeader + 8)..<(binHeader + 8 + binLength))
        return ParsedGLB(json: json, bin: bin)
    }

    private func expectedLinear(_ c: Float) -> Float {
        c <= 0.04045 ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4)
    }

    func testVertexColorsGLBStructureLinearRGBAndCoordinateTransform() throws {
        let vertices: [[Float]] = [
            [-0.25, -0.25, 0.125],
            [0.25, -0.25, 0.125],
            [0.25, 0.25, 0.125],
            [-0.25, 0.25, 0.125],
        ]
        let faces: [[Int32]] = [[0, 1, 2], [0, 2, 3]]
        let origin: [Float] = [-0.5, -0.5, -0.5]
        let voxelSize: Float = 0.25
        // Place voxel centers exactly at each vertex: (v - (-0.5))/0.25 - 0.5 -> integer coords.
        let coords = [
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 2),
            SparseCoordinate(batch: 0, x: 2, y: 0, z: 2),
            SparseCoordinate(batch: 0, x: 2, y: 2, z: 2),
            SparseCoordinate(batch: 0, x: 0, y: 2, z: 2),
        ]
        let attrs: [[Float]] = [
            [0.5, 0.2, 0.8, 0.2, 0.4, 0.7],
            [0.5, 0.2, 0.8, 0.4, 0.6, 0.7],
            [0.5, 0.2, 0.8, 0.6, 0.8, 0.7],
            [0.5, 0.2, 0.8, 0.8, 1.0, 0.7],
        ]
        let mesh = MeshWithVoxel(
            vertices: vertices, faces: faces, origin: origin, voxelSize: voxelSize,
            coords: coords, attrs: attrs, voxelShape: [1, 6, 4, 4, 4]
        )

        let data1 = try GLBExporter.encode(mesh, options: GLBExportOptions(upAxis: .yUp, materialMode: .vertexColors))
        let data2 = try GLBExporter.encode(mesh, options: GLBExportOptions(upAxis: .yUp, materialMode: .vertexColors))
        XCTAssertEqual(data1, data2, "GLB encoding must be deterministic")

        let parsed = try parseGLB(data1)
        let asset = try XCTUnwrap(parsed.json["asset"] as? [String: Any])
        XCTAssertEqual(asset["version"] as? String, "2.0")

        let meshes = try XCTUnwrap(parsed.json["meshes"] as? [[String: Any]])
        let prim = try XCTUnwrap((meshes[0]["primitives"] as? [[String: Any]])?.first)
        let attributes = try XCTUnwrap(prim["attributes"] as? [String: Int])
        let accessors = try XCTUnwrap(parsed.json["accessors"] as? [[String: Any]])
        let views = try XCTUnwrap(parsed.json["bufferViews"] as? [[String: Any]])

        // Check POSITION transform: (x, y, z) -> (x, z, -y) and min/max.
        let posAcc = accessors[try XCTUnwrap(attributes["POSITION"])]
        let posView = views[try XCTUnwrap(posAcc["bufferView"] as? Int)]
        XCTAssertEqual(posView["target"] as? Int, 34962)
        let posValues = readFloats(parsed.bin, offset: try XCTUnwrap(posView["byteOffset"] as? Int), count: 12)
        XCTAssertEqual(posValues[0], -0.25, accuracy: 1e-6)
        XCTAssertEqual(posValues[1], 0.125, accuracy: 1e-6)
        XCTAssertEqual(posValues[2], 0.25, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(posAcc["min"] as? [Double]), [-0.25, 0.125, -0.25])
        XCTAssertEqual(try XCTUnwrap(posAcc["max"] as? [Double]), [0.25, 0.125, 0.25])

        // Check NORMAL unit length.
        let normAcc = accessors[try XCTUnwrap(attributes["NORMAL"])]
        let normView = views[try XCTUnwrap(normAcc["bufferView"] as? Int)]
        let normValues = readFloats(parsed.bin, offset: try XCTUnwrap(normView["byteOffset"] as? Int), count: 12)
        for v in 0..<4 {
            let nx = normValues[v * 3]
            let ny = normValues[v * 3 + 1]
            let nz = normValues[v * 3 + 2]
            XCTAssertEqual((nx * nx + ny * ny + nz * nz).squareRoot(), 1.0, accuracy: 1e-5)
        }

        // Check COLOR_0 sRGB -> linear RGB conversion with linear alpha.
        let colAcc = accessors[try XCTUnwrap(attributes["COLOR_0"])]
        let colView = views[try XCTUnwrap(colAcc["bufferView"] as? Int)]
        let colValues = readFloats(parsed.bin, offset: try XCTUnwrap(colView["byteOffset"] as? Int), count: 16)
        XCTAssertEqual(colValues[0], expectedLinear(0.5), accuracy: 1e-5)
        XCTAssertEqual(colValues[1], expectedLinear(0.2), accuracy: 1e-5)
        XCTAssertEqual(colValues[2], expectedLinear(0.8), accuracy: 1e-5)
        XCTAssertEqual(colValues[3], 0.7, accuracy: 1e-5)

        // Check mean metallic/roughness factors.
        let materials = try XCTUnwrap(parsed.json["materials"] as? [[String: Any]])
        let pbr = try XCTUnwrap(materials[0]["pbrMetallicRoughness"] as? [String: Any])
        XCTAssertEqual(try XCTUnwrap(pbr["metallicFactor"] as? Double), 0.5, accuracy: 1e-5)
        XCTAssertEqual(try XCTUnwrap(pbr["roughnessFactor"] as? Double), 0.7, accuracy: 1e-5)

        // Native axis preserves Z-up coordinates.
        let nativeParsed = try parseGLB(GLBExporter.encode(mesh, options: GLBExportOptions(upAxis: .native)))
        let nativeViews = try XCTUnwrap(nativeParsed.json["bufferViews"] as? [[String: Any]])
        let nativePos = readFloats(nativeParsed.bin, offset: try XCTUnwrap(nativeViews[0]["byteOffset"] as? Int), count: 3)
        XCTAssertEqual(nativePos, [-0.25, -0.25, 0.125])

        // Plain Mesh with and without vertexAttributes.
        let plain = Mesh(vertices: vertices, faces: faces)
        let plainParsed = try parseGLB(GLBExporter.encode(plain))
        let plainMeshes = try XCTUnwrap(plainParsed.json["meshes"] as? [[String: Any]])
        let plainAttrs = try XCTUnwrap(((plainMeshes[0]["primitives"] as? [[String: Any]])?.first)?["attributes"] as? [String: Int])
        XCTAssertNil(plainAttrs["COLOR_0"])

        let coloredPlain = Mesh(vertices: vertices, faces: faces, vertexAttributes: Array(repeating: [0.5, 0.2, 0.8], count: 4))
        let coloredParsed = try parseGLB(GLBExporter.encode(coloredPlain))
        let coloredMeshes = try XCTUnwrap(coloredParsed.json["meshes"] as? [[String: Any]])
        let coloredAttrs = try XCTUnwrap(((coloredMeshes[0]["primitives"] as? [[String: Any]])?.first)?["attributes"] as? [String: Int])
        XCTAssertNotNil(coloredAttrs["COLOR_0"])
    }

    func testBakedTexturesGLBEmbedsValidBaseColorAndMetallicRoughnessPNGs() throws {
        // Two voxels spanning x=0..1 inside a 2×2×2 grid.
        let vertices: [[Float]] = [
            [-0.25, -0.25, -0.25],
            [0.25, -0.25, -0.25],
            [0.25, 0.25, -0.25],
            [-0.25, 0.25, -0.25],
        ]
        let faces: [[Int32]] = [[0, 1, 2], [0, 2, 3]]
        let coords = [
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 0),
        ]
        let attrs: [[Float]] = [
            [1.0, 0.0, 0.0, 0.25, 0.75, 1.0],
            [0.0, 0.0, 1.0, 0.80, 0.20, 0.9],
        ]
        let mesh = MeshWithVoxel(
            vertices: vertices, faces: faces, origin: [-0.5, -0.5, -0.5], voxelSize: 0.5,
            coords: coords, attrs: attrs, voxelShape: [1, 6, 2, 2, 2]
        )
        let options = GLBExportOptions(
            upAxis: .yUp,
            materialMode: .bakedTextures(textureSize: 32),
            samplingMode: .nearest,
            alphaMode: .mask,
            alphaCutoff: 0.4
        )
        let glb = try GLBExporter.encode(mesh, options: options)
        let parsed = try parseGLB(glb)

        let meshes = try XCTUnwrap(parsed.json["meshes"] as? [[String: Any]])
        let prim = try XCTUnwrap((meshes[0]["primitives"] as? [[String: Any]])?.first)
        let attributes = try XCTUnwrap(prim["attributes"] as? [String: Int])
        XCTAssertNotNil(attributes["TEXCOORD_0"])

        let images = try XCTUnwrap(parsed.json["images"] as? [[String: Any]])
        let textures = try XCTUnwrap(parsed.json["textures"] as? [[String: Any]])
        let samplers = try XCTUnwrap(parsed.json["samplers"] as? [[String: Any]])
        let views = try XCTUnwrap(parsed.json["bufferViews"] as? [[String: Any]])
        let materials = try XCTUnwrap(parsed.json["materials"] as? [[String: Any]])
        XCTAssertEqual(images.count, 2)
        XCTAssertEqual(textures.count, 2)
        XCTAssertEqual(samplers.count, 1)
        XCTAssertEqual(materials[0]["alphaMode"] as? String, "MASK")
        XCTAssertEqual(try XCTUnwrap(materials[0]["alphaCutoff"] as? Double), 0.4, accuracy: 1e-6)

        let pbr = try XCTUnwrap(materials[0]["pbrMetallicRoughness"] as? [String: Any])
        XCTAssertEqual((pbr["baseColorTexture"] as? [String: Any])?["index"] as? Int, 0)
        XCTAssertEqual((pbr["metallicRoughnessTexture"] as? [String: Any])?["index"] as? Int, 1)

        let pngMagic: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
        var decodedImages: [CGImage] = []
        for imageEntry in images {
            XCTAssertEqual(imageEntry["mimeType"] as? String, "image/png")
            let view = views[try XCTUnwrap(imageEntry["bufferView"] as? Int)]
            XCTAssertNil(view["target"], "image bufferViews must omit target")
            let offset = try XCTUnwrap(view["byteOffset"] as? Int)
            let length = try XCTUnwrap(view["byteLength"] as? Int)
            let pngData = parsed.bin.subdata(in: offset..<(offset + length))
            XCTAssertEqual(Array(pngData.prefix(8)), pngMagic)
            let source = try XCTUnwrap(CGImageSourceCreateWithData(pngData as CFData, nil))
            let cgImage = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
            XCTAssertEqual(cgImage.width, 32)
            XCTAssertEqual(cgImage.height, 32)
            decodedImages.append(cgImage)
        }

        // Read metallicRoughness PNG bytes directly (top-down row order) and verify R=0, G=roughness, B=metallic.
        let mrProvider = try XCTUnwrap(decodedImages[1].dataProvider)
        let mrData = try XCTUnwrap(mrProvider.data) as Data
        // Pixel (1, 1) corresponds to corner 0 of triangle 0 -> voxel (0, 0, 0): metallic=0.25 (64), roughness=0.75 (191).
        let idx = (1 * 32 + 1) * 4
        XCTAssertEqual(mrData[idx], 0)
        XCTAssertEqual(Int(mrData[idx + 1]), 191, accuracy: 2)
        XCTAssertEqual(Int(mrData[idx + 2]), 64, accuracy: 2)
    }

    func testGLBExporterRejectsInvalidMeshesAndOptions() {
        let validVerts: [[Float]] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        let validFaces: [[Int32]] = [[0, 1, 2]]
        let valid = MeshWithVoxel(
            vertices: validVerts, faces: validFaces, origin: [-0.5, -0.5, -0.5], voxelSize: 1.0,
            coords: [SparseCoordinate(batch: 0, x: 0, y: 0, z: 0)],
            attrs: [[1, 0, 0, 0, 1, 1]], voxelShape: [1, 6, 1, 1, 1]
        )

        XCTAssertThrowsError(try GLBExporter.encode(Mesh(vertices: [], faces: validFaces)))
        XCTAssertThrowsError(try GLBExporter.encode(Mesh(vertices: validVerts, faces: [])))
        XCTAssertThrowsError(try GLBExporter.encode(Mesh(vertices: validVerts, faces: [[0, 1, 3]])))
        XCTAssertThrowsError(try GLBExporter.encode(Mesh(vertices: [[Float.nan, 0, 0], [1, 0, 0], [0, 1, 0]], faces: validFaces)))
        XCTAssertThrowsError(try GLBExporter.encode(
            Mesh(vertices: validVerts, faces: validFaces),
            options: GLBExportOptions(materialMode: .bakedTextures(textureSize: 32))
        ))
        XCTAssertThrowsError(try GLBExporter.encode(
            valid, options: GLBExportOptions(alphaCutoff: -0.1)
        ))
        XCTAssertThrowsError(try GLBExporter.encode(
            valid, options: GLBExportOptions(alphaCutoff: .nan)
        ))
        // 25 faces require gridDim=5; textureSize=16 yields cellPx=3 < 4.
        let manyFaces = Array(repeating: [Int32(0), 1, 2], count: 25)
        let denseMesh = MeshWithVoxel(
            vertices: validVerts, faces: manyFaces, origin: [-0.5, -0.5, -0.5], voxelSize: 1.0,
            coords: [], attrs: [], voxelShape: [1, 6, 1, 1, 1]
        )
        XCTAssertThrowsError(try GLBExporter.encode(
            denseMesh, options: GLBExportOptions(materialMode: .bakedTextures(textureSize: 16))
        ))
    }

    func testRuntimeEndToEndBundleGenerateAndGLBExport() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let bundleRoot = root.appendingPathComponent("bundle")
        let weightsDir = bundleRoot.appendingPathComponent("weights")
        try FileManager.default.createDirectory(at: weightsDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let manifest = BundleManifest(
            formatVersion: 1, package: "TRELLIS2", models: BundleManifest.requiredModels
        )
        try JSONEncoder().encode(manifest).write(to: bundleRoot.appendingPathComponent("manifest.json"))

        let visionDims = DINOv3Conditioner.Dimensions(width: 8, depth: 1, heads: 2, patch: 32, registers: 1)
        let sparseFlowDims = SparseStructureFlowModel.Dimensions(
            resolution: 4, width: 8, heads: 1, hidden: 16, depth: 1, context: 8)
        let sparseDecCfg = SparseStructureDecoderConfiguration(
            numResBlocks: 0, numResBlocksMiddle: 0, channels: [2, 2, 2, 2, 2])
        let shapeFlowDims = SLatFlowModel.Dimensions(
            inChannels: 32, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        let texFlowDims = SLatFlowModel.Dimensions(
            inChannels: 64, outChannels: 32, width: 16, heads: 2, hidden: 32, depth: 1, context: 8)
        let shapeDecCfg = SparseUnetVaeDecoder.Configuration(
            outChannels: 7, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: true)
        let texDecCfg = SparseUnetVaeDecoder.Configuration(
            outChannels: 6, modelChannels: [16, 8], latentChannels: 32, numBlocks: [1, 0], predSubdiv: false)

        // External DINOv3 checkpoint.
        let visionURL = root.appendingPathComponent("dino.safetensors")
        var visionTensors: [String: MLXArray] = [:]
        for (name, value) in DINOv3Conditioner(visionDims).parameters().flattened() {
            let shape = name == "patch.proj.weight" ? [visionDims.width, 3, visionDims.patch, visionDims.patch] : value.shape
            visionTensors[DINOv3Conditioner.sourceKey(name)] = .zeros(shape)
        }
        try save(arrays: visionTensors, url: visionURL)

        func file(for key: String) -> URL {
            let entry = BundleManifest.requiredModels.first { $0.key == key }!
            return bundleRoot.appendingPathComponent(entry.file)
        }

        // Sparse structure flow & decoder.
        var ssFlowTensors: [String: MLXArray] = [:]
        for (name, value) in SparseStructureFlowModel(sparseFlowDims).parameters().flattened() {
            ssFlowTensors[SparseStructureFlowModel.sourceKey(name)] = .zeros(value.shape, dtype: .bfloat16)
        }
        try save(arrays: ssFlowTensors, url: file(for: "sparse_structure_flow_model"))

        var ssDecTensors: [String: MLXArray] = [:]
        for (name, value) in SparseStructureDecoder(config: sparseDecCfg).parameters().flattened() {
            let fp32 = name.hasPrefix("input_layer.") || name.hasPrefix("out_")
                || name.contains(".norm1.") || name.contains(".norm2.")
            ssDecTensors[name] = .zeros(value.shape, dtype: fp32 ? .float32 : .float16)
        }
        var inputWeight = [Float](repeating: 0, count: 2 * 27 * sparseDecCfg.latentChannels)
        inputWeight[13 * sparseDecCfg.latentChannels] = 1.0
        ssDecTensors["input_layer.weight"] = MLXArray(inputWeight, [2, 3, 3, 3, sparseDecCfg.latentChannels])
        for index in 0..<4 {
            var upWeight = [Float](repeating: 0, count: 16 * 27 * 2)
            upWeight[13 * 2] = 1.0
            ssDecTensors["blocks.\(index).conv.weight"] = MLXArray(upWeight, [16, 3, 3, 3, 2]).asType(.float16)
        }
        ssDecTensors["out_norm.weight"] = MLXArray([Float(1), 0], [2])
        ssDecTensors["out_norm.bias"] = MLXArray([Float(0), 0], [2])
        var outWeight = [Float](repeating: 0, count: 1 * 27 * 2)
        outWeight[13 * 2] = 2.0
        ssDecTensors["out_conv.weight"] = MLXArray(outWeight, [1, 3, 3, 3, 2])
        ssDecTensors["out_conv.bias"] = MLXArray([Float(-0.5)], [1])
        try save(arrays: ssDecTensors, url: file(for: "sparse_structure_decoder"))

        func saveFlow(_ d: SLatFlowModel.Dimensions, key: String, offset: Int) throws {
            var tensors: [String: MLXArray] = [:]
            for (name, value) in SLatFlowModel(d).parameters().flattened() {
                let values: [Float] = (0..<value.size).map { Float(($0 * 3 + name.count + offset) % 13 - 6) / 64 }
                tensors[SLatFlowModel.sourceKey(name)] = MLXArray(values, value.shape).asType(.bfloat16)
            }
            try save(arrays: tensors, url: file(for: key))
        }
        try saveFlow(shapeFlowDims, key: "shape_slat_flow_model_512", offset: 1)
        try saveFlow(shapeFlowDims, key: "shape_slat_flow_model_1024", offset: 2)
        try saveFlow(texFlowDims, key: "tex_slat_flow_model_512", offset: 3)
        try saveFlow(texFlowDims, key: "tex_slat_flow_model_1024", offset: 4)

        func saveUnet(_ cfg: SparseUnetVaeDecoder.Configuration, key: String) throws {
            let dec = SparseUnetVaeDecoder(cfg)
            var tensors: [String: MLXArray] = [:]
            for (name, value) in dec.parameters().flattened() {
                let sourceName = dec.sourceKey(name)
                let values: [Float] = (0..<value.size).map { Float(($0 * 7 + sourceName.count) % 19 - 9) / 64 }
                tensors[sourceName] = MLXArray(values, value.shape).asType(.float16)
            }
            if cfg.predSubdiv {
                let subdivBias: [Float] = [0.6, 0.4, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5]
                tensors["blocks.0.1.to_subdiv.bias"] = MLXArray(subdivBias, [8]).asType(.float16)
            }
            try save(arrays: tensors, url: file(for: key))
        }
        try saveUnet(shapeDecCfg, key: "shape_slat_decoder")
        try saveUnet(texDecCfg, key: "tex_slat_decoder")

        // Encode a small transparent cutout PNG in memory.
        let ctx = try XCTUnwrap(CGContext(
            data: nil, width: 8, height: 8, bitsPerComponent: 8, bytesPerRow: 32,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        ctx.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
        ctx.fill(CGRect(x: 1, y: 1, width: 5, height: 5))
        let cgImage = try XCTUnwrap(ctx.makeImage())
        let pngOut = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(pngOut, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cgImage, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))

        var config = TRELLIS2Configuration.upstreamDefault
        config.sparseStructureSampler.steps = 1
        config.shapeSLatSampler.steps = 1
        config.texSLatSampler.steps = 1

        let runtime = try TRELLIS2Runtime(bundleURL: bundleRoot, conditionerURL: visionURL, configuration: config)
        let generated = try runtime.generate(
            imageData: pngOut as Data, removeBackground: nil,
            visionDimensions: visionDims, sparseFlowDimensions: sparseFlowDims,
            sparseDecoderConfig: sparseDecCfg, shapeFlowDimensions: shapeFlowDims,
            texFlowDimensions: texFlowDims, shapeDecoderConfig: shapeDecCfg,
            texDecoderConfig: texDecCfg, sparseGridResolutionOverride: nil,
            cascadeUpsampleTimes: 1, cascadeLowResolution: 512
        )
        XCTAssertFalse(generated.coords.isEmpty)
        XCTAssertEqual(generated.coords.count, generated.attrs.count)
        XCTAssertGreaterThan(generated.vertices.count, 0)

        // Note: synthetic sparse voxels may produce zero adjacent quads; export a guaranteed quad via exportGLB too.
        let quadURL = root.appendingPathComponent("quad.safetensors")
        try save(arrays: [
            "vertices": MLXArray([Float(-0.25), -0.25, 0, 0.25, -0.25, 0, 0.25, 0.25, 0], [3, 3]),
            "faces": MLXArray([Int32(0), 1, 2], [1, 3]),
            "voxel_coords": MLXArray([Int32(0), 0, 0, 0], [1, 4]),
            "voxel_attrs": MLXArray([Float(0.8), 0.2, 0.4, 0.1, 0.9, 1.0], [1, 6]),
        ], url: quadURL)
        let diagVertex = try TextureSLatDiagnostics.exportGLB(
            input: quadURL, resolution: 2, options: GLBExportOptions(materialMode: .vertexColors))
        let diagTexture = try TextureSLatDiagnostics.exportGLB(
            input: quadURL, resolution: 2, options: GLBExportOptions(materialMode: .bakedTextures(textureSize: 64)))
        _ = try parseGLB(diagVertex)
        _ = try parseGLB(diagTexture)
    }
}
