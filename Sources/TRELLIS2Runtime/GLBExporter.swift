import CoreGraphics
import Foundation
import ImageIO

/// Coordinate-system orientation written into a GLB export.
public enum GLBUpAxis: Equatable, Sendable {
    /// Converts TRELLIS.2 Z-up `(x, y, z)` to glTF 2.0 Y-up `(x, z, -y)`
    /// (right-handed -90° rotation about X; determinant `+1`, preserves winding).
    case yUp
    /// Preserves source Z-up `(x, y, z)` coordinates unchanged.
    case native
}

/// Material encoding strategy for ``GLBExporter``.
public enum GLBMaterialMode: Equatable, Sendable {
    /// Writes per-vertex linear RGBA `COLOR_0` and mean metallic/roughness factors
    /// with zero vertex duplication.
    case vertexColors
    /// Packs every triangle into a square atlas cell with exact simplex edge dilation
    /// and embeds `baseColorTexture` and `metallicRoughnessTexture` PNGs.
    case bakedTextures(textureSize: Int = 1024)
}

/// glTF 2.0 alpha handling mode written to the exported PBR material.
public enum GLBAlphaMode: String, Equatable, Sendable {
    case opaque = "OPAQUE"
    case mask = "MASK"
    case blend = "BLEND"
}

/// Options controlling ``GLBExporter`` geometry orientation and PBR encoding.
public struct GLBExportOptions: Equatable, Sendable {
    public var upAxis: GLBUpAxis
    public var materialMode: GLBMaterialMode
    public var samplingMode: SparseVoxelSampler.Mode
    public var alphaMode: GLBAlphaMode
    public var alphaCutoff: Float
    public var doubleSided: Bool

    public init(
        upAxis: GLBUpAxis = .yUp,
        materialMode: GLBMaterialMode = .vertexColors,
        samplingMode: SparseVoxelSampler.Mode = .trilinear,
        alphaMode: GLBAlphaMode = .opaque,
        alphaCutoff: Float = 0.5,
        doubleSided: Bool = true
    ) {
        self.upAxis = upAxis
        self.materialMode = materialMode
        self.samplingMode = samplingMode
        self.alphaMode = alphaMode
        self.alphaCutoff = alphaCutoff
        self.doubleSided = doubleSided
    }
}

/// Pure-Swift glTF 2.0 binary (`.glb`) exporter for ``MeshWithVoxel`` and ``Mesh``.
///
/// Uses CoreGraphics and ImageIO for PNG texture encoding with zero MLX dependency.
/// Output is deterministic (sorted JSON keys, 4-byte-aligned chunks and buffer views).
public enum GLBExporter {
    private static let glbMagic: UInt32 = 0x46546C67 // "glTF"
    private static let glbVersion: UInt32 = 2
    private static let chunkJSON: UInt32 = 0x4E4F534A // "JSON"
    private static let chunkBIN: UInt32 = 0x004E4942 // "BIN\0"
    private static let targetArrayBuffer = 34962
    private static let targetElementArrayBuffer = 34963
    private static let componentFloat = 5126
    private static let componentUnsignedInt = 5125

    /// Encodes a PBR ``MeshWithVoxel`` as a glTF 2.0 binary (`.glb`) payload.
    ///
    /// - Parameters:
    ///   - mesh: Source mesh backed by sparse 6-channel PBR voxel attributes.
    ///   - options: Orientation, material encoding, sampling, and alpha options.
    /// - Returns: Complete `.glb` file bytes ready to write or transmit.
    /// - Throws: ``TRELLIS2Error/invalidConfiguration(reason:)`` for invalid meshes,
    ///   options, voxel metadata, or insufficient atlas cell resolution.
    public static func encode(
        _ mesh: MeshWithVoxel,
        options: GLBExportOptions = .init()
    ) throws -> Data {
        try validateOptions(options)
        try validateGeometry(vertices: mesh.vertices, faces: mesh.faces)
        let transformedPositions = mesh.vertices.map { transform($0, upAxis: options.upAxis) }
        let vertexNormals = computeVertexNormals(positions: transformedPositions, faces: mesh.faces)

        switch options.materialMode {
        case .vertexColors:
            let attributes = try mesh.queryVertexAttributes(mode: options.samplingMode)
            var colors: [[Float]] = []
            colors.reserveCapacity(attributes.count)
            var metallicSum: Double = 0
            var roughnessSum: Double = 0
            for row in attributes {
                guard row.count >= PBRAttributeLayout.upstream.channelCount else {
                    throw TRELLIS2Error.invalidConfiguration(
                        reason: "expected at least 6 PBR channels per voxel attribute row"
                    )
                }
                let r = srgbToLinear(row[0])
                let g = srgbToLinear(row[1])
                let b = srgbToLinear(row[2])
                let m = clamp01(row[3])
                let rough = clamp01(row[4])
                let a = clamp01(row[5])
                colors.append([r, g, b, a])
                metallicSum += Double(m)
                roughnessSum += Double(rough)
            }
            let count = max(Double(attributes.count), 1.0)
            let metallicFactor: Float = mesh.coords.isEmpty ? 0.0 : Float(metallicSum / count)
            let roughnessFactor: Float = mesh.coords.isEmpty ? 1.0 : Float(roughnessSum / count)
            let flatIndices = mesh.faces.flatMap { [UInt32($0[0]), UInt32($0[1]), UInt32($0[2])] }
            return try assembleGLB(
                positions: transformedPositions,
                normals: vertexNormals,
                indices: flatIndices,
                colors: colors,
                texCoords: nil,
                baseColorPNG: nil,
                metallicRoughnessPNG: nil,
                metallicFactor: metallicFactor,
                roughnessFactor: roughnessFactor,
                options: options
            )

        case .bakedTextures(let textureSize):
            guard (16...8192).contains(textureSize) else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "textureSize must be in 16...8192, got \(textureSize)"
                )
            }
            let faceCount = mesh.faces.count
            let gridDim = Int(ceil(sqrt(Double(faceCount))))
            let cellPx = textureSize / gridDim
            guard cellPx >= 4 else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "textureSize \(textureSize) is too small for \(faceCount) faces (cellPx=\(cellPx) < 4)"
                )
            }

            var splitPositions: [[Float]] = []
            var splitNormals: [[Float]] = []
            var splitUVs: [[Float]] = []
            var splitIndices: [UInt32] = []
            splitPositions.reserveCapacity(faceCount * 3)
            splitNormals.reserveCapacity(faceCount * 3)
            splitUVs.reserveCapacity(faceCount * 3)
            splitIndices.reserveCapacity(faceCount * 3)

            var basePixels = [UInt8](repeating: 0, count: textureSize * textureSize * 4)
            var mrPixels = [UInt8](repeating: 0, count: textureSize * textureSize * 4)
            // Fill background alpha to 255 and roughness default to 255 so empty texels stay sane.
            for pixel in 0..<(textureSize * textureSize) {
                let offset = pixel * 4
                basePixels[offset + 3] = 255
                mrPixels[offset + 1] = 255
                mrPixels[offset + 3] = 255
            }

            let span = Float(cellPx - 3)
            let invTex = 1.0 / Float(textureSize)
            var cellPoints: [[Float]] = []
            cellPoints.reserveCapacity(cellPx * cellPx)

            for (faceIndex, face) in mesh.faces.enumerated() {
                let i0 = Int(face[0])
                let i1 = Int(face[1])
                let i2 = Int(face[2])
                let baseVertex = UInt32(faceIndex * 3)
                splitPositions.append(transformedPositions[i0])
                splitPositions.append(transformedPositions[i1])
                splitPositions.append(transformedPositions[i2])
                splitNormals.append(vertexNormals[i0])
                splitNormals.append(vertexNormals[i1])
                splitNormals.append(vertexNormals[i2])
                splitIndices.append(baseVertex)
                splitIndices.append(baseVertex + 1)
                splitIndices.append(baseVertex + 2)

                let row = faceIndex / gridDim
                let col = faceIndex % gridDim
                let x0 = col * cellPx
                let y0 = row * cellPx
                let u0 = (Float(x0) + 1.5) * invTex
                let v0 = (Float(y0) + 1.5) * invTex
                let u1 = (Float(x0 + cellPx) - 1.5) * invTex
                let v1 = v0
                let u2 = u0
                let v2 = (Float(y0 + cellPx) - 1.5) * invTex
                splitUVs.append([u0, v0])
                splitUVs.append([u1, v1])
                splitUVs.append([u2, v2])

                // Query native (untransformed) positions with exact simplex gutter dilation.
                let p0 = mesh.vertices[i0]
                let p1 = mesh.vertices[i1]
                let p2 = mesh.vertices[i2]
                cellPoints.removeAll(keepingCapacity: true)
                for localY in 0..<cellPx {
                    let tRaw = (Float(localY) - 1.0) / span
                    for localX in 0..<cellPx {
                        let sRaw = (Float(localX) - 1.0) / span
                        let (s, t) = projectOntoSimplex(sRaw, tRaw)
                        let w0 = 1.0 - s - t
                        cellPoints.append([
                            w0 * p0[0] + s * p1[0] + t * p2[0],
                            w0 * p0[1] + s * p1[1] + t * p2[1],
                            w0 * p0[2] + s * p1[2] + t * p2[2],
                        ])
                    }
                }
                let sampled = try mesh.queryAttributes(at: cellPoints, mode: options.samplingMode)
                for localY in 0..<cellPx {
                    let py = y0 + localY
                    for localX in 0..<cellPx {
                        let px = x0 + localX
                        let attr = sampled[localY * cellPx + localX]
                        guard attr.count >= PBRAttributeLayout.upstream.channelCount else {
                            throw TRELLIS2Error.invalidConfiguration(
                                reason: "expected at least 6 PBR channels per voxel attribute row"
                            )
                        }
                        let pixelOffset = (py * textureSize + px) * 4
                        basePixels[pixelOffset] = toByte(attr[0])
                        basePixels[pixelOffset + 1] = toByte(attr[1])
                        basePixels[pixelOffset + 2] = toByte(attr[2])
                        basePixels[pixelOffset + 3] = toByte(attr[5])
                        // glTF 2.0 metallicRoughnessTexture: G = roughness, B = metallic.
                        mrPixels[pixelOffset] = 0
                        mrPixels[pixelOffset + 1] = toByte(attr[4])
                        mrPixels[pixelOffset + 2] = toByte(attr[3])
                        mrPixels[pixelOffset + 3] = 255
                    }
                }
            }

            let basePNG = try encodeRGBAPNG(pixels: basePixels, size: textureSize, sRGB: true)
            let mrPNG = try encodeRGBAPNG(pixels: mrPixels, size: textureSize, sRGB: false)
            return try assembleGLB(
                positions: splitPositions,
                normals: splitNormals,
                indices: splitIndices,
                colors: nil,
                texCoords: splitUVs,
                baseColorPNG: basePNG,
                metallicRoughnessPNG: mrPNG,
                metallicFactor: 1.0,
                roughnessFactor: 1.0,
                options: options
            )
        }
    }

    /// Encodes a PBR ``MeshWithVoxel`` directly to a `.glb` file on disk.
    ///
    /// Creates parent directories if needed and writes atomically.
    public static func write(
        _ mesh: MeshWithVoxel,
        to url: URL,
        options: GLBExportOptions = .init()
    ) throws {
        let data = try encode(mesh, options: options)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try data.write(to: url, options: .atomic)
    }

    /// Encodes a plain ``Mesh`` (without a voxel volume) as a `.glb` payload.
    ///
    /// Rejects ``GLBMaterialMode/bakedTextures(textureSize:)`` because plain meshes
    /// carry no sparse voxel attribute volume. If `vertexAttributes` are present with
    /// 3 or 4 channels, they are exported as linear `COLOR_0`.
    public static func encode(
        _ mesh: Mesh,
        options: GLBExportOptions = .init()
    ) throws -> Data {
        try validateOptions(options)
        if case .bakedTextures = options.materialMode {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "bakedTextures requires a MeshWithVoxel with sparse PBR attributes"
            )
        }
        try validateGeometry(vertices: mesh.vertices, faces: mesh.faces)
        let transformedPositions = mesh.vertices.map { transform($0, upAxis: options.upAxis) }
        let vertexNormals = computeVertexNormals(positions: transformedPositions, faces: mesh.faces)
        let colors: [[Float]]?
        if let attrs = mesh.vertexAttributes {
            guard attrs.count == mesh.vertices.count else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "vertexAttributes count must match vertex count"
                )
            }
            colors = try attrs.map { row in
                guard row.count == 3 || row.count == 4, row.allSatisfy(\.isFinite) else {
                    throw TRELLIS2Error.invalidConfiguration(
                        reason: "plain Mesh vertexAttributes must have 3 or 4 finite channels"
                    )
                }
                return [
                    srgbToLinear(row[0]),
                    srgbToLinear(row[1]),
                    srgbToLinear(row[2]),
                    row.count == 4 ? clamp01(row[3]) : 1.0,
                ]
            }
        } else {
            colors = nil
        }
        let flatIndices = mesh.faces.flatMap { [UInt32($0[0]), UInt32($0[1]), UInt32($0[2])] }
        return try assembleGLB(
            positions: transformedPositions,
            normals: vertexNormals,
            indices: flatIndices,
            colors: colors,
            texCoords: nil,
            baseColorPNG: nil,
            metallicRoughnessPNG: nil,
            metallicFactor: 0.0,
            roughnessFactor: 0.8,
            options: options
        )
    }

    /// Encodes a plain ``Mesh`` directly to a `.glb` file on disk.
    public static func write(
        _ mesh: Mesh,
        to url: URL,
        options: GLBExportOptions = .init()
    ) throws {
        let data = try encode(mesh, options: options)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try data.write(to: url, options: .atomic)
    }

    // MARK: - Validation & math helpers

    private static func validateOptions(_ options: GLBExportOptions) throws {
        guard options.alphaCutoff.isFinite, (0.0...1.0).contains(options.alphaCutoff) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "alphaCutoff must be finite and in 0...1")
        }
    }

    private static func validateGeometry(vertices: [[Float]], faces: [[Int32]]) throws {
        guard !vertices.isEmpty, !faces.isEmpty else {
            throw TRELLIS2Error.invalidConfiguration(reason: "GLB export requires nonempty vertices and faces")
        }
        for vertex in vertices {
            guard vertex.count == 3, vertex.allSatisfy(\.isFinite) else {
                throw TRELLIS2Error.invalidConfiguration(reason: "mesh vertices must have 3 finite coordinates")
            }
        }
        let count = vertices.count
        for face in faces {
            guard face.count == 3, face.allSatisfy({ $0 >= 0 && Int($0) < count }) else {
                throw TRELLIS2Error.invalidConfiguration(reason: "mesh faces must contain 3 valid vertex indices")
            }
        }
    }

    private static func transform(_ v: [Float], upAxis: GLBUpAxis) -> [Float] {
        switch upAxis {
        case .yUp: [v[0], v[2], -v[1]]
        case .native: [v[0], v[1], v[2]]
        }
    }

    private static func computeVertexNormals(positions: [[Float]], faces: [[Int32]]) -> [[Float]] {
        var accum = Array(repeating: (Double(0), Double(0), Double(0)), count: positions.count)
        for face in faces {
            let a = Int(face[0])
            let b = Int(face[1])
            let c = Int(face[2])
            let va = positions[a]
            let vb = positions[b]
            let vc = positions[c]
            let e1x = Double(vb[0]) - Double(va[0])
            let e1y = Double(vb[1]) - Double(va[1])
            let e1z = Double(vb[2]) - Double(va[2])
            let e2x = Double(vc[0]) - Double(va[0])
            let e2y = Double(vc[1]) - Double(va[1])
            let e2z = Double(vc[2]) - Double(va[2])
            let nx = e1y * e2z - e1z * e2y
            let ny = e1z * e2x - e1x * e2z
            let nz = e1x * e2y - e1y * e2x
            for idx in [a, b, c] {
                accum[idx].0 += nx
                accum[idx].1 += ny
                accum[idx].2 += nz
            }
        }
        return accum.map { n in
            let len = (n.0 * n.0 + n.1 * n.1 + n.2 * n.2).squareRoot()
            guard len > 1e-12 else { return [0, 1, 0] }
            return [Float(n.0 / len), Float(n.1 / len), Float(n.2 / len)]
        }
    }

    private static func projectOntoSimplex(_ sRaw: Float, _ tRaw: Float) -> (Float, Float) {
        if sRaw >= 0 && tRaw >= 0 && sRaw + tRaw <= 1 {
            return (sRaw, tRaw)
        }
        if sRaw + tRaw > 1 {
            let u = clamp01(0.5 * (1.0 + sRaw - tRaw))
            return (u, 1.0 - u)
        }
        return (clamp01(sRaw), clamp01(tRaw))
    }

    private static func clamp01(_ x: Float) -> Float {
        min(max(x, 0.0), 1.0)
    }

    private static func srgbToLinear(_ value: Float) -> Float {
        let c = clamp01(value)
        return c <= 0.04045 ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4)
    }

    private static func toByte(_ value: Float) -> UInt8 {
        UInt8((clamp01(value) * 255.0).rounded())
    }

    private static func encodeRGBAPNG(pixels: [UInt8], size: Int, sRGB: Bool) throws -> Data {
        let colorSpace = sRGB
            ? (CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB())
            : CGColorSpaceCreateDeviceRGB()
        let data = Data(pixels) as CFData
        guard let provider = CGDataProvider(data: data),
              let image = CGImage(
                  width: size,
                  height: size,
                  bitsPerComponent: 8,
                  bitsPerPixel: 32,
                  bytesPerRow: size * 4,
                  space: colorSpace,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: false,
                  intent: .defaultIntent
              ) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "failed to construct CGImage for GLB texture")
        }
        let out = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(out, "public.png" as CFString, 1, nil) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "failed to create PNG image destination")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "failed to finalize PNG texture encoding")
        }
        return out as Data
    }

    // MARK: - glTF 2.0 binary assembly

    private static func assembleGLB(
        positions: [[Float]],
        normals: [[Float]],
        indices: [UInt32],
        colors: [[Float]]?,
        texCoords: [[Float]]?,
        baseColorPNG: Data?,
        metallicRoughnessPNG: Data?,
        metallicFactor: Float,
        roughnessFactor: Float,
        options: GLBExportOptions
    ) throws -> Data {
        var bin = Data()
        var bufferViews: [[String: Any]] = []
        var accessors: [[String: Any]] = []

        func align4(_ data: inout Data, pad: UInt8) {
            let rem = data.count % 4
            if rem != 0 {
                data.append(contentsOf: repeatElement(pad, count: 4 - rem))
            }
        }

        func appendBufferView(bytes: Data, target: Int?) -> Int {
            align4(&bin, pad: 0)
            let offset = bin.count
            bin.append(bytes)
            var view: [String: Any] = [
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": bytes.count,
            ]
            if let target {
                view["target"] = target
            }
            let index = bufferViews.count
            bufferViews.append(view)
            return index
        }

        func encodeFloats(_ vectors: [[Float]]) -> Data {
            var data = Data(capacity: vectors.count * (vectors.first?.count ?? 0) * 4)
            for vec in vectors {
                for value in vec {
                    var bits = value.bitPattern.littleEndian
                    withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
                }
            }
            return data
        }

        func encodeUInt32s(_ values: [UInt32]) -> Data {
            var data = Data(capacity: values.count * 4)
            for value in values {
                var le = value.littleEndian
                withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
            }
            return data
        }

        var minPos = positions[0]
        var maxPos = positions[0]
        for p in positions {
            for axis in 0..<3 {
                minPos[axis] = min(minPos[axis], p[axis])
                maxPos[axis] = max(maxPos[axis], p[axis])
            }
        }

        var attributes: [String: Int] = [:]

        let posView = appendBufferView(bytes: encodeFloats(positions), target: targetArrayBuffer)
        attributes["POSITION"] = accessors.count
        accessors.append([
            "bufferView": posView,
            "componentType": componentFloat,
            "count": positions.count,
            "type": "VEC3",
            "min": minPos.map { Double($0) },
            "max": maxPos.map { Double($0) },
        ])

        let normView = appendBufferView(bytes: encodeFloats(normals), target: targetArrayBuffer)
        attributes["NORMAL"] = accessors.count
        accessors.append([
            "bufferView": normView,
            "componentType": componentFloat,
            "count": normals.count,
            "type": "VEC3",
        ])

        if let colors {
            let colorView = appendBufferView(bytes: encodeFloats(colors), target: targetArrayBuffer)
            attributes["COLOR_0"] = accessors.count
            accessors.append([
                "bufferView": colorView,
                "componentType": componentFloat,
                "count": colors.count,
                "type": "VEC4",
            ])
        }

        if let texCoords {
            let uvView = appendBufferView(bytes: encodeFloats(texCoords), target: targetArrayBuffer)
            attributes["TEXCOORD_0"] = accessors.count
            accessors.append([
                "bufferView": uvView,
                "componentType": componentFloat,
                "count": texCoords.count,
                "type": "VEC2",
            ])
        }

        let indexView = appendBufferView(bytes: encodeUInt32s(indices), target: targetElementArrayBuffer)
        let indexAccessor = accessors.count
        accessors.append([
            "bufferView": indexView,
            "componentType": componentUnsignedInt,
            "count": indices.count,
            "type": "SCALAR",
        ])

        var pbr: [String: Any] = [
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": Double(metallicFactor),
            "roughnessFactor": Double(roughnessFactor),
        ]

        var images: [[String: Any]] = []
        var samplers: [[String: Any]] = []
        var textures: [[String: Any]] = []
        if let baseColorPNG, let metallicRoughnessPNG {
            samplers.append([
                "magFilter": 9729,
                "minFilter": 9729,
                "wrapS": 33071,
                "wrapT": 33071,
            ])
            let baseView = appendBufferView(bytes: baseColorPNG, target: nil)
            images.append(["bufferView": baseView, "mimeType": "image/png"])
            textures.append(["sampler": 0, "source": 0])
            pbr["baseColorTexture"] = ["index": 0]

            let mrView = appendBufferView(bytes: metallicRoughnessPNG, target: nil)
            images.append(["bufferView": mrView, "mimeType": "image/png"])
            textures.append(["sampler": 0, "source": 1])
            pbr["metallicRoughnessTexture"] = ["index": 1]
        }

        align4(&bin, pad: 0)

        var material: [String: Any] = [
            "pbrMetallicRoughness": pbr,
            "alphaMode": options.alphaMode.rawValue,
            "doubleSided": options.doubleSided,
        ]
        if options.alphaMode == .mask {
            material["alphaCutoff"] = Double(options.alphaCutoff)
        }

        var gltf: [String: Any] = [
            "asset": [
                "version": "2.0",
                "generator": "trellis.2-mlx-swift",
            ],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [["mesh": 0]],
            "meshes": [[
                "primitives": [[
                    "attributes": attributes,
                    "indices": indexAccessor,
                    "material": 0,
                ]],
            ]],
            "materials": [material],
            "accessors": accessors,
            "bufferViews": bufferViews,
            "buffers": [["byteLength": bin.count]],
        ]
        if !images.isEmpty {
            gltf["images"] = images
            gltf["samplers"] = samplers
            gltf["textures"] = textures
        }

        var jsonData = try JSONSerialization.data(
            withJSONObject: gltf,
            options: [.sortedKeys, .withoutEscapingSlashes]
        )
        align4(&jsonData, pad: 0x20)

        let totalLength = UInt32(12 + 8 + jsonData.count + 8 + bin.count)
        var glb = Data(capacity: Int(totalLength))
        func appendU32(_ value: UInt32) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { glb.append(contentsOf: $0) }
        }
        appendU32(glbMagic)
        appendU32(glbVersion)
        appendU32(totalLength)
        appendU32(UInt32(jsonData.count))
        appendU32(chunkJSON)
        glb.append(jsonData)
        appendU32(UInt32(bin.count))
        appendU32(chunkBIN)
        glb.append(bin)
        return glb
    }
}
