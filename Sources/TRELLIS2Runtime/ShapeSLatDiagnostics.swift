import Foundation
import MLX

/// Local safetensors interchange for standalone shape SLat sampling diagnostics.
package enum ShapeSLatDiagnostics {
    package static func sample(
        checkpoint: URL, input: URL,
        parameters: SamplerParameters = .shapeSLat,
        normalization: SLatNormalization = .shape
    ) throws -> Data {
        try sample(checkpoint: checkpoint, input: input, parameters: parameters,
                   normalization: normalization, dimensions: .shape)
    }

    static func sample(
        checkpoint: URL, input: URL,
        parameters: SamplerParameters, normalization: SLatNormalization,
        dimensions: SLatFlowModel.Dimensions
    ) throws -> Data {
        guard input.isFileURL, input.pathExtension == "safetensors" else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected local input safetensors")
        }
        let arrays = try loadArrays(url: input, stream: .cpu)
        guard arrays.count == 3,
              let coordsArray = arrays["coords"],
              let noise = arrays["noise"],
              let tokens = arrays["conditioning"],
              coordsArray.ndim == 2, coordsArray.shape[0] > 0, coordsArray.shape[1] == 4,
              coordsArray.dtype == .int32 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected Int32 coords [N,4], FP32 noise [1,N,\(dimensions.outChannels)], and conditioning [1,T,\(dimensions.context)]")
        }
        let count = coordsArray.shape[0]
        guard noise.shape == [1, count, dimensions.outChannels], noise.dtype == .float32,
              tokens.ndim == 3, tokens.shape[0] == 1, tokens.shape[1] > 0,
              tokens.shape[2] == dimensions.context, tokens.dtype == .float32 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected FP32 noise [1,N,\(dimensions.outChannels)] and conditioning [1,T,\(dimensions.context)]")
        }
        let coordsList: [SparseCoordinate] = decodeCoordinates(coordsArray, count: count)
        guard coordsList.allSatisfy({ $0.batch == 0 }), SparseTensor.isCanonical(coordsList) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "coords must be batch-zero, strictly sorted, and duplicate-free to align with noise rows")
        }
        let tensor = SparseTensor(coordinates: coordsList)
        let sampled = try ShapeSLatStage.sample(
            coordinates: tensor, noise: noise.asArray(Float.self),
            conditioning: tokens.asArray(Float.self), checkpoint: checkpoint,
            parameters: parameters, normalization: normalization, dimensions: dimensions)
        guard let features = sampled.features else {
            throw TRELLIS2Error.invalidConfiguration(reason: "sampled shape SLat missing features")
        }
        let outCoords = sampled.coordinates.flatMap { [$0.batch, $0.x, $0.y, $0.z] }
        let outFeats = features.flatMap { $0 }
        return try saveToData(arrays: [
            "coords": MLXArray(outCoords, [sampled.count, 4]),
            "feats": MLXArray(outFeats, [sampled.count, dimensions.outChannels]),
        ])
    }

    /// Decodes a standalone shape SLat safetensors file (`coords` Int32 `[N, 4]`,
    /// `feats` Float32 `[N, 32]`) into `vertices` Float32 `[V, 3]` and `faces`
    /// Int32 `[F, 3]` without hole filling by default to match raw upstream output.
    package static func decode(
        checkpoint: URL,
        input: URL,
        resolution: Int = 1024,
        fillHoles: Bool = false
    ) throws -> Data {
        try decode(
            checkpoint: checkpoint,
            input: input,
            resolution: resolution,
            fillHoles: fillHoles,
            configuration: .shape
        )
    }

    static func decode(
        checkpoint: URL,
        input: URL,
        resolution: Int,
        fillHoles: Bool,
        configuration: SparseUnetVaeDecoder.Configuration
    ) throws -> Data {
        guard input.isFileURL, input.pathExtension == "safetensors" else {
            throw TRELLIS2Error.invalidConfiguration(reason: "expected local input safetensors")
        }
        guard resolution > 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "shape decode resolution must be positive")
        }
        let arrays = try loadArrays(url: input, stream: .cpu)
        let channels = configuration.latentChannels
        guard arrays.count == 2,
              let coordsArray = arrays["coords"],
              let featsArray = arrays["feats"],
              coordsArray.ndim == 2, coordsArray.shape[0] > 0, coordsArray.shape[1] == 4,
              coordsArray.dtype == .int32 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected Int32 coords [N,4] and FP32 feats [N,\(channels)]"
            )
        }
        let count = coordsArray.shape[0]
        guard featsArray.shape == [count, channels], featsArray.dtype == .float32 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "expected FP32 feats [\(count),\(channels)]"
            )
        }
        let coordsList: [SparseCoordinate] = decodeCoordinates(coordsArray, count: count)
        guard coordsList.allSatisfy({ $0.batch == 0 }), SparseTensor.isCanonical(coordsList) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "coords must be batch-zero, strictly sorted, and duplicate-free to align with feature rows"
            )
        }
        let flatFeats = featsArray.asArray(Float.self)
        let rows = (0..<count).map { index in
            let start = index * channels
            return Array(flatFeats[start..<(start + channels)])
        }
        let shapeSLat = SparseTensor(coordinates: coordsList, features: rows)
        let mesh = try ShapeSLatStage.decode(
            shapeSLat: shapeSLat,
            checkpoint: checkpoint,
            resolution: resolution,
            fillHoles: fillHoles,
            maxHolePerimeter: 3e-2,
            decoderConfiguration: configuration
        )
        let flatVertices = mesh.vertices.flatMap { $0 }
        let flatFaces = mesh.faces.flatMap { $0 }
        return try saveToData(arrays: [
            "vertices": MLXArray(flatVertices, [mesh.vertexCount, 3]),
            "faces": MLXArray(flatFaces, [mesh.faceCount, 3]),
        ])
    }

    private static func decodeCoordinates(_ array: MLXArray, count: Int) -> [SparseCoordinate] {
        let rawCoords = array.asArray(Int32.self)
        return (0..<count).map { (i: Int) -> SparseCoordinate in
            let base: Int = 4 * i
            let batch: Int32 = rawCoords[base]
            let x: Int32 = rawCoords[base + 1]
            let y: Int32 = rawCoords[base + 2]
            let z: Int32 = rawCoords[base + 3]
            return SparseCoordinate(batch: batch, x: x, y: y, z: z)
        }
    }
}
