import Foundation
import MLX

/// Local safetensors interchange for standalone texture SLat sampling and PBR decoding.
package enum TextureSLatDiagnostics {
    /// Samples and denormalizes a 32-channel texture SLat from a safetensors file
    /// containing exact keys `coords` (`Int32 [N, 4]`), `shape_feats` (`Float32 [N, 32]`),
    /// `noise` (`Float32 [1, N, 32]`), and `conditioning` (`Float32 [1, T, 1024]`).
    /// Writes `coords` (`Int32 [N, 4]`) and `feats` (`Float32 [N, 32]`).
    package static func sample(
        checkpoint: URL,
        input: URL,
        parameters: SamplerParameters = .texSLat,
        shapeNormalization: SLatNormalization = .shape,
        texNormalization: SLatNormalization = .tex
    ) throws -> Data {
        try sample(
            checkpoint: checkpoint,
            input: input,
            parameters: parameters,
            shapeNormalization: shapeNormalization,
            texNormalization: texNormalization,
            dimensions: .texture
        )
    }

    /// Decodes aligned shape and texture SLats (`coords`, `shape_feats`, `tex_feats`)
    /// into raw `vertices` (`Float32 [V, 3]`), `faces` (`Int32 [F, 3]`),
    /// `voxel_coords` (`Int32 [M, 4]`), and `voxel_attrs` (`Float32 [M, 6]`).
    /// Defaults to `fillHoles: false` to match raw upstream decoder output.
    package static func decode(
        shapeDecoder: URL,
        texDecoder: URL,
        input: URL,
        resolution: Int = 1024,
        fillHoles: Bool = false
    ) throws -> Data {
        try decode(
            shapeDecoder: shapeDecoder,
            texDecoder: texDecoder,
            input: input,
            resolution: resolution,
            fillHoles: fillHoles,
            shapeConfig: .shape,
            texConfig: .texture
        )
    }

    static func sample(
        checkpoint: URL,
        input: URL,
        parameters: SamplerParameters,
        shapeNormalization: SLatNormalization,
        texNormalization: SLatNormalization,
        dimensions: SLatFlowModel.Dimensions
    ) throws -> Data {
        guard input.isFileURL, input.pathExtension == "safetensors" else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected local input safetensors")
        }
        let channels = dimensions.outChannels
        let arrays = try loadArrays(url: input, stream: .cpu)
        guard arrays.count == 4,
              let coordsArray = arrays["coords"],
              let shapeFeatsArray = arrays["shape_feats"],
              let noise = arrays["noise"],
              let tokens = arrays["conditioning"],
              coordsArray.ndim == 2, coordsArray.shape[0] > 0, coordsArray.shape[1] == 4,
              coordsArray.dtype == .int32 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected Int32 coords [N,4], FP32 shape_feats [N,\(channels)], noise [1,N,\(channels)], and conditioning [1,T,\(dimensions.context)]"
            )
        }
        let count = coordsArray.shape[0]
        guard shapeFeatsArray.shape == [count, channels], shapeFeatsArray.dtype == .float32,
              noise.shape == [1, count, channels], noise.dtype == .float32,
              tokens.ndim == 3, tokens.shape[0] == 1, tokens.shape[1] > 0,
              tokens.shape[2] == dimensions.context, tokens.dtype == .float32 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected FP32 shape_feats [\(count),\(channels)], noise [1,\(count),\(channels)], and conditioning [1,T,\(dimensions.context)]"
            )
        }
        let coordsList = try canonicalBatchZeroCoords(coordsArray, count: count)
        let shapeSLat = SparseTensor(
            coordinates: coordsList,
            features: rows(from: shapeFeatsArray, count: count, channels: channels)
        )
        let sampled = try TextureSLatStage.sample(
            shapeSLat: shapeSLat,
            noise: noise.asArray(Float.self),
            conditioning: tokens.asArray(Float.self),
            checkpoint: checkpoint,
            parameters: parameters,
            shapeNormalization: shapeNormalization,
            texNormalization: texNormalization,
            dimensions: dimensions
        )
        guard let features = sampled.features else {
            throw TRELLIS2Error.invalidConfiguration(reason: "sampled texture SLat missing features")
        }
        let outCoords = sampled.coordinates.flatMap { [$0.batch, $0.x, $0.y, $0.z] }
        let outFeats = features.flatMap { $0 }
        return try saveToData(arrays: [
            "coords": MLXArray(outCoords, [sampled.count, 4]),
            "feats": MLXArray(outFeats, [sampled.count, channels]),
        ])
    }

    static func decode(
        shapeDecoder: URL,
        texDecoder: URL,
        input: URL,
        resolution: Int,
        fillHoles: Bool,
        shapeConfig: SparseUnetVaeDecoder.Configuration,
        texConfig: SparseUnetVaeDecoder.Configuration
    ) throws -> Data {
        guard input.isFileURL, input.pathExtension == "safetensors" else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected local input safetensors")
        }
        guard resolution > 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "texture decode resolution must be positive")
        }
        let shapeChannels = shapeConfig.latentChannels
        let texChannels = texConfig.latentChannels
        let arrays = try loadArrays(url: input, stream: .cpu)
        guard arrays.count == 3,
              let coordsArray = arrays["coords"],
              let shapeFeatsArray = arrays["shape_feats"],
              let texFeatsArray = arrays["tex_feats"],
              coordsArray.ndim == 2, coordsArray.shape[0] > 0, coordsArray.shape[1] == 4,
              coordsArray.dtype == .int32 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected Int32 coords [N,4], FP32 shape_feats [N,\(shapeChannels)], and tex_feats [N,\(texChannels)]"
            )
        }
        let count = coordsArray.shape[0]
        guard shapeFeatsArray.shape == [count, shapeChannels], shapeFeatsArray.dtype == .float32,
              texFeatsArray.shape == [count, texChannels], texFeatsArray.dtype == .float32 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected FP32 shape_feats [\(count),\(shapeChannels)] and tex_feats [\(count),\(texChannels)]"
            )
        }
        let coordsList = try canonicalBatchZeroCoords(coordsArray, count: count)
        let shapeSLat = SparseTensor(
            coordinates: coordsList,
            features: rows(from: shapeFeatsArray, count: count, channels: shapeChannels)
        )
        let texSLat = SparseTensor(
            coordinates: coordsList,
            features: rows(from: texFeatsArray, count: count, channels: texChannels)
        )
        let result = try TextureSLatStage.decode(
            shapeSLat: shapeSLat,
            texSLat: texSLat,
            shapeDecoder: shapeDecoder,
            texDecoder: texDecoder,
            resolution: resolution,
            fillHoles: fillHoles,
            maxHolePerimeter: 3e-2,
            shapeConfig: shapeConfig,
            texConfig: texConfig
        )
        let flatVertices = result.vertices.flatMap { $0 }
        let flatFaces = result.faces.flatMap { $0 }
        let flatVoxelCoords = result.coords.flatMap { [$0.batch, $0.x, $0.y, $0.z] }
        let flatVoxelAttrs = result.attrs.flatMap { $0 }
        return try saveToData(arrays: [
            "vertices": MLXArray(flatVertices, [result.vertices.count, 3]),
            "faces": MLXArray(flatFaces, [result.faces.count, 3]),
            "voxel_coords": MLXArray(flatVoxelCoords, [result.coords.count, 4]),
            "voxel_attrs": MLXArray(flatVoxelAttrs, [result.attrs.count, texConfig.outChannels]),
        ])
    }

    /// Exports a safetensors file produced by `--decode-tex-slat` (`vertices`,
    /// `faces`, `voxel_coords`, `voxel_attrs`) as a glTF 2.0 binary (`.glb`) payload.
    package static func exportGLB(
        input: URL,
        resolution: Int = 1024,
        options: GLBExportOptions = .init()
    ) throws -> Data {
        guard input.isFileURL, input.pathExtension == "safetensors" else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected local input safetensors")
        }
        guard resolution > 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "export resolution must be positive")
        }
        let arrays = try loadArrays(url: input, stream: .cpu)
        let channels = PBRAttributeLayout.upstream.channelCount
        guard arrays.count == 4,
              let verticesArray = arrays["vertices"],
              let facesArray = arrays["faces"],
              let coordsArray = arrays["voxel_coords"],
              let attrsArray = arrays["voxel_attrs"],
              verticesArray.ndim == 2, verticesArray.shape[1] == 3, verticesArray.dtype == .float32,
              facesArray.ndim == 2, facesArray.shape[1] == 3, facesArray.dtype == .int32,
              coordsArray.ndim == 2, coordsArray.shape[1] == 4, coordsArray.dtype == .int32,
              attrsArray.ndim == 2, attrsArray.shape[1] == channels, attrsArray.dtype == .float32,
              coordsArray.shape[0] == attrsArray.shape[0] else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected vertices [V,3] FP32, faces [F,3] Int32, voxel_coords [M,4] Int32, and voxel_attrs [M,\(channels)] FP32"
            )
        }
        let vertexCount = verticesArray.shape[0]
        let faceCount = facesArray.shape[0]
        let voxelCount = coordsArray.shape[0]
        let rawCoords = coordsArray.asArray(Int32.self)
        let coords: [SparseCoordinate] = (0..<voxelCount).map { (i: Int) -> SparseCoordinate in
            let base: Int = 4 * i
            let batch: Int32 = rawCoords[base]
            let x: Int32 = rawCoords[base + 1]
            let y: Int32 = rawCoords[base + 2]
            let z: Int32 = rawCoords[base + 3]
            return SparseCoordinate(batch: batch, x: x, y: y, z: z)
        }
        let rawFaces = facesArray.asArray(Int32.self)
        let faces: [[Int32]] = (0..<faceCount).map { (i: Int) -> [Int32] in
            let base: Int = 3 * i
            return [rawFaces[base], rawFaces[base + 1], rawFaces[base + 2]]
        }
        let mesh = MeshWithVoxel(
            vertices: rows(from: verticesArray, count: vertexCount, channels: 3),
            faces: faces,
            origin: [-0.5, -0.5, -0.5],
            voxelSize: 1.0 / Float(resolution),
            coords: coords,
            attrs: rows(from: attrsArray, count: voxelCount, channels: channels),
            voxelShape: [1, channels, resolution, resolution, resolution],
            layout: .upstream
        )
        return try GLBExporter.encode(mesh, options: options)
    }

    private static func canonicalBatchZeroCoords(
        _ array: MLXArray,
        count: Int
    ) throws -> [SparseCoordinate] {
        let raw = array.asArray(Int32.self)
        let list: [SparseCoordinate] = (0..<count).map { (i: Int) -> SparseCoordinate in
            let base: Int = 4 * i
            return SparseCoordinate(batch: raw[base], x: raw[base + 1], y: raw[base + 2], z: raw[base + 3])
        }
        guard list.allSatisfy({ $0.batch == 0 }), SparseTensor.isCanonical(list) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "coords must be batch-zero, strictly sorted, and duplicate-free to align with feature rows"
            )
        }
        return list
    }

    private static func rows(from array: MLXArray, count: Int, channels: Int) -> [[Float]] {
        let flat = array.asArray(Float.self)
        return (0..<count).map { index in
            let start = index * channels
            return Array(flat[start..<(start + channels)])
        }
    }
}
