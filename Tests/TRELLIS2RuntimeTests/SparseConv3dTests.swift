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

    /// Every builder tier must produce exactly the pairs an independent
    /// dictionary enumeration of all 26 taps produces — the complete ordered
    /// list of nonempty kernels and both pair arrays, so a dropped or extra
    /// kernel fails — including first-index duplicate handling.
    func testNeighborMapTiersMatchDictionaryReference() throws {
        var coordinates: [SparseCoordinate] = []
        for x in 0..<5 {
            for y in 0..<5 {
                for z in 0..<5 where (x * 7 + y * 3 + z) % 3 != 0 {
                    coordinates.append(SparseCoordinate(batch: 0, x: Int32(x), y: Int32(y), z: Int32(z)))
                }
            }
        }
        coordinates.append(coordinates[10]) // duplicate; sort restores canonical order
        coordinates.sort()
        // Sorted tier (merge join).
        assertNeighborMapMatchesDictionary(coordinates)
        // Packed-key tier (unsorted, in-range): reversed order as a proxy.
        assertNeighborMapMatchesDictionary(Array(coordinates.reversed()))
        // Packed-key tier on genuine channel-to-spatial upsample output
        // (parent-major subindex order).
        let parents = [
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 1),
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 2),
            SparseCoordinate(batch: 0, x: 4, y: 4, z: 4),
        ]
        let maskValues: [Bool] = [
            true, true, false, true, false, false, true, false,
            true, false, true, true, false, true, false, false,
            false, true, true, false, true, false, false, true,
            true, true, true, true, true, true, true, true,
        ]
        let upsampled = try SparseConv3d.NeighborMap.upsample(
            coordinates: parents,
            mask: MLXArray(maskValues, [parents.count, 8])
        )
        assertNeighborMapMatchesDictionary(upsampled.coordinates)
        // Packed-key limits: max in-range batch and coordinates; the +1
        // neighbors at 2048 must be plain misses, not traps or wraps.
        assertNeighborMapMatchesDictionary([
            SparseCoordinate(batch: 63, x: 2047, y: 2047, z: 2047),
            SparseCoordinate(batch: 63, x: 2046, y: 2047, z: 2047),
            SparseCoordinate(batch: 63, x: 2047, y: 2046, z: 2046),
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 0),
        ])
        // Struct-keyed fallback: unsorted with out-of-packed-range values
        // (negative and >2047 coordinates, batch beyond 63 present as data).
        assertNeighborMapMatchesDictionary([
            SparseCoordinate(batch: 0, x: 5000, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 0, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: -3, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: 5001, y: 0, z: 0),
            SparseCoordinate(batch: 0, x: -2, y: 0, z: 0),
            SparseCoordinate(batch: 70, x: 0, y: 0, z: 0),
            SparseCoordinate(batch: 70, x: 1, y: 0, z: 0),
        ])
    }

    private func assertNeighborMapMatchesDictionary(_ coordinates: [SparseCoordinate]) {
        var lookup: [SparseCoordinate: Int32] = [:]
        for (index, coordinate) in coordinates.enumerated() where lookup[coordinate] == nil {
            lookup[coordinate] = Int32(index)
        }
        // Independently enumerate all 26 expected taps.
        var expected: [(kernelIndex: Int, sources: [Int32], destinations: [Int32])] = []
        for dx in Int32(-1)...1 {
            for dy in Int32(-1)...1 {
                for dz in Int32(-1)...1 {
                    let kernelIndex = Int((dx + 1) * 9 + (dy + 1) * 3 + (dz + 1))
                    if kernelIndex == 13 { continue }
                    var sources: [Int32] = []
                    var destinations: [Int32] = []
                    for (destination, coordinate) in coordinates.enumerated() {
                        let neighbor = SparseCoordinate(
                            batch: coordinate.batch, x: coordinate.x + dx,
                            y: coordinate.y + dy, z: coordinate.z + dz
                        )
                        if let source = lookup[neighbor] {
                            sources.append(source)
                            destinations.append(Int32(destination))
                        }
                    }
                    if !sources.isEmpty {
                        expected.append((kernelIndex, sources, destinations))
                    }
                }
            }
        }
        let map = SparseConv3d.NeighborMap(coordinates: coordinates)
        XCTAssertEqual(map.count, coordinates.count)
        XCTAssertEqual(
            map.offsets.map(\.kernelIndex), expected.map(\.kernelIndex),
            "complete ordered nonempty kernel list"
        )
        for (offset, tap) in zip(map.offsets, expected) {
            XCTAssertEqual(offset.sourceIndices.asArray(Int32.self), tap.sources, "kernel \(tap.kernelIndex) sources")
            XCTAssertEqual(offset.destinationIndices.asArray(Int32.self), tap.destinations, "kernel \(tap.kernelIndex) destinations")
        }
    }

    /// Scale guard for decoder neighbor-map construction on a 200³ surface shell,
    /// the per-stage host cost paid by both the shape and texture decoders.
    func testNeighborMapBuildPerformanceAtScale() throws {
        let side = 200
        var coordinates: [SparseCoordinate] = []
        coordinates.reserveCapacity(6 * side * side)
        for x in 0..<side {
            for y in 0..<side {
                for z in 0..<side
                where x == 0 || y == 0 || z == 0 || x == side - 1 || y == side - 1 || z == side - 1 {
                    coordinates.append(SparseCoordinate(batch: 0, x: Int32(x), y: Int32(y), z: Int32(z)))
                }
            }
        }
        let start = Date()
        let map = SparseConv3d.NeighborMap(coordinates: coordinates)
        let elapsed = Date().timeIntervalSince(start)
        XCTAssertEqual(map.count, coordinates.count)
        XCTAssertFalse(map.offsets.isEmpty)
        print("NeighborMapPerf coords=\(coordinates.count) build=\(elapsed)s")
        XCTAssertLessThan(elapsed, 60, "neighbor-map scale guard")

        // Genuine post-upsample order: children of a 100³ shell emitted by
        // `NeighborMap.upsample` in parent-major subindex order (packed tier).
        var parents: [SparseCoordinate] = []
        for x in 0..<100 {
            for y in 0..<100 {
                for z in 0..<100
                where x == 0 || y == 0 || z == 0 || x == 99 || y == 99 || z == 99 {
                    parents.append(SparseCoordinate(batch: 0, x: Int32(x), y: Int32(y), z: Int32(z)))
                }
            }
        }
        let maskValues: [Bool] = (0..<(parents.count * 8)).map { $0 % 3 != 0 }
        let upsampled = try SparseConv3d.NeighborMap.upsample(
            coordinates: parents,
            mask: MLXArray(maskValues, [parents.count, 8])
        )
        let upsampleStart = Date()
        let upsampleMap = SparseConv3d.NeighborMap(coordinates: upsampled.coordinates)
        let upsampleElapsed = Date().timeIntervalSince(upsampleStart)
        XCTAssertEqual(upsampleMap.count, upsampled.coordinates.count)
        XCTAssertFalse(upsampleMap.offsets.isEmpty)
        print("NeighborMapPerfUpsample coords=\(upsampled.coordinates.count) build=\(upsampleElapsed)s")
        XCTAssertLessThan(upsampleElapsed, 60, "neighbor-map upsample-order scale guard")
    }
}
