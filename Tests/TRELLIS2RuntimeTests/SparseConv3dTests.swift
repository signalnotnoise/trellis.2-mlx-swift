import MLX
import MLXNN
import XCTest
@testable import TRELLIS2Runtime

final class SparseConv3dTests: XCTestCase {
    func testSubmanifoldConv3dMatchesDense3DReference() throws {
        let inChannels = 4
        let outChannels = 5
        let coordinates = [
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 0), // corner neighbor of (1,1,1)
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1), // hub
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 1), // face neighbor dx=+1
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 2), // edge neighbor dy=+1, dz=+1
            SparseCoordinate(batch: 0, x: 2, y: 0, z: 2), // corner neighbor dx=+1, dy=-1, dz=+1
            SparseCoordinate(batch: 0, x: 5, y: 5, z: 5), // isolated
        ]

        let weightValues: [Float] = (0..<(outChannels * 27 * inChannels)).map {
            Float(($0 * 11 + 3) % 19 - 9) / 16
        }
        let biasValues: [Float] = (0..<outChannels).map {
            Float($0 * 3 - 5) / 8
        }
        let featureValues: [Float] = (0..<(coordinates.count * inChannels)).map {
            Float(($0 * 7 + 5) % 17 - 8) / 4
        }

        // Exact dense 3D reference using FlexGEMM offset sign (+dx, +dy, +dz).
        let gridSize = 7
        var grid = Array(repeating: Array(repeating: Float(0), count: inChannels),
                         count: gridSize * gridSize * gridSize)
        func flatGrid(_ x: Int, _ y: Int, _ z: Int) -> Int {
            (x * gridSize + y) * gridSize + z
        }
        for (row, coord) in coordinates.enumerated() {
            let slot = flatGrid(Int(coord.x), Int(coord.y), Int(coord.z))
            for c in 0..<inChannels {
                grid[slot][c] = featureValues[row * inChannels + c]
            }
        }
        var expected = Array(repeating: Float(0), count: coordinates.count * outChannels)
        for (row, coord) in coordinates.enumerated() {
            for co in 0..<outChannels {
                var sum = biasValues[co]
                for dx in -1...1 {
                    for dy in -1...1 {
                        for dz in -1...1 {
                            let nx = Int(coord.x) + dx
                            let ny = Int(coord.y) + dy
                            let nz = Int(coord.z) + dz
                            guard (0..<gridSize).contains(nx),
                                  (0..<gridSize).contains(ny),
                                  (0..<gridSize).contains(nz) else { continue }
                            let k = (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)
                            let src = grid[flatGrid(nx, ny, nz)]
                            for ci in 0..<inChannels {
                                let wIndex = ((co * 27) + k) * inChannels + ci
                                sum += src[ci] * weightValues[wIndex]
                            }
                        }
                    }
                }
                expected[row * outChannels + co] = sum
            }
        }

        let map = SparseConv3d.NeighborMap(coordinates: coordinates)
        let conv = SparseConv3d(inChannels: inChannels, outChannels: outChannels)

        // FP16 weights + features with FP32 cross-offset accumulation.
        let fp16Weight = MLXArray(weightValues, [outChannels, 3, 3, 3, inChannels]).asType(.float16)
        let fp16Bias = MLXArray(biasValues, [outChannels]).asType(.float16)
        let fp16Features = MLXArray(featureValues, [coordinates.count, inChannels]).asType(.float16)
        try conv.update(
            parameters: ModuleParameters.unflattened(["weight": fp16Weight, "bias": fp16Bias]),
            verify: [.shapeMismatch, .noUnusedKeys, .allModelKeysSet]
        )
        let fp16Out = conv(fp16Features, map: map)
        XCTAssertEqual(fp16Out.shape, [coordinates.count, outChannels])
        XCTAssertEqual(fp16Out.dtype, .float16)
        let fp16Actual = fp16Out.asType(.float32).asArray(Float.self)
        let fp16MaxErr = zip(fp16Actual, expected).map { abs($0 - $1) }.max() ?? .infinity
        XCTAssertLessThan(fp16MaxErr, 1e-2)

        // FP32 diagnostic precision matches dense reference closely.
        let fp32Weight = MLXArray(weightValues, [outChannels, 3, 3, 3, inChannels])
        let fp32Bias = MLXArray(biasValues, [outChannels])
        let fp32Features = MLXArray(featureValues, [coordinates.count, inChannels])
        try conv.update(
            parameters: ModuleParameters.unflattened(["weight": fp32Weight, "bias": fp32Bias]),
            verify: [.shapeMismatch, .noUnusedKeys, .allModelKeysSet]
        )
        let fp32Out = conv(fp32Features, map: map)
        XCTAssertEqual(fp32Out.dtype, .float32)
        let fp32Actual = fp32Out.asArray(Float.self)
        let fp32MaxErr = zip(fp32Actual, expected).map { abs($0 - $1) }.max() ?? .infinity
        XCTAssertLessThan(fp32MaxErr, 1e-5)

        // Empty neighbor map produces empty output cleanly.
        let emptyMap = SparseConv3d.NeighborMap(coordinates: [])
        let emptyOut = conv(MLXArray.zeros([0, inChannels]), map: emptyMap)
        XCTAssertEqual(emptyOut.shape, [0, outChannels])
    }

    func testChannelToSpatialBitOrderAndFeatureGather() throws {
        let parents = [
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 3),
            SparseCoordinate(batch: 0, x: 4, y: 0, z: 1),
        ]
        let maskValues: [Bool] = [
            true, true, true, true, true, true, true, true,
            false, true, false, false, true, false, false, true,
        ]
        let mask = MLXArray(maskValues, [2, 8])
        let up = try SparseConv3d.NeighborMap.upsample(coordinates: parents, mask: mask)

        let expectedCoords = [
            // Parent 0: subidx 0..7 -> dx=subidx&1, dy=(subidx>>1)&1, dz=(subidx>>2)&1
            SparseCoordinate(batch: 0, x: 2, y: 4, z: 6),
            SparseCoordinate(batch: 0, x: 3, y: 4, z: 6),
            SparseCoordinate(batch: 0, x: 2, y: 5, z: 6),
            SparseCoordinate(batch: 0, x: 3, y: 5, z: 6),
            SparseCoordinate(batch: 0, x: 2, y: 4, z: 7),
            SparseCoordinate(batch: 0, x: 3, y: 4, z: 7),
            SparseCoordinate(batch: 0, x: 2, y: 5, z: 7),
            SparseCoordinate(batch: 0, x: 3, y: 5, z: 7),
            // Parent 1: subidx 1 (1,0,0), 4 (0,0,1), 7 (1,1,1)
            SparseCoordinate(batch: 0, x: 9, y: 0, z: 2),
            SparseCoordinate(batch: 0, x: 8, y: 0, z: 3),
            SparseCoordinate(batch: 0, x: 9, y: 1, z: 3),
        ]
        XCTAssertEqual(up.coordinates, expectedCoords)
        XCTAssertEqual(up.parentIndices.asArray(Int32.self), [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
        XCTAssertEqual(up.gatherIndices.asArray(Int32.self), [0, 1, 2, 3, 4, 5, 6, 7, 9, 12, 15])

        // Feature layout [N, 8 * C] reshaped to [N * 8, C] gathered by active flat octant indices.
        let outChannels = 3
        let rawValues: [Float] = (0..<(2 * 8 * outChannels)).map { Float($0) }
        let features = MLXArray(rawValues, [2, 8 * outChannels])
        let gathered = SparseConv3d.NeighborMap.channelToSpatial(features, gatherIndices: up.gatherIndices)
        XCTAssertEqual(gathered.shape, [11, outChannels])
        let expectedFlat = [0, 1, 2, 3, 4, 5, 6, 7, 9, 12, 15].flatMap { slot in
            (0..<outChannels).map { Float(slot * outChannels + $0) }
        }
        XCTAssertEqual(gathered.asArray(Float.self), expectedFlat)

        // All-false subdivision mask throws invalidConfiguration.
        XCTAssertThrowsError(
            try SparseConv3d.NeighborMap.upsample(
                coordinates: parents,
                mask: MLXArray.zeros([2, 8], dtype: .bool)
            )
        ) { error in
            guard case TRELLIS2Error.invalidConfiguration = error else {
                return XCTFail("expected invalidConfiguration, got \(error)")
            }
        }

        // Wrong mask shape throws invalidConfiguration.
        XCTAssertThrowsError(
            try SparseConv3d.NeighborMap.upsample(
                coordinates: parents,
                mask: MLXArray.ones([1, 8], dtype: .bool)
            )
        ) { error in
            guard case TRELLIS2Error.invalidConfiguration = error else {
                return XCTFail("expected invalidConfiguration, got \(error)")
            }
        }
    }
}
