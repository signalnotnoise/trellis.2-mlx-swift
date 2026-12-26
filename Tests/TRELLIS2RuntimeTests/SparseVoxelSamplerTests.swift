import XCTest
@testable import TRELLIS2Runtime

final class SparseVoxelSamplerTests: XCTestCase {
    func testTrilinearAndNearestMatchFlexGEMMReference() throws {
        let coords = [
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 1),
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 2),
        ]
        let attrs: [[Float]] = [
            [1.0, 0.0, 0.0, 0.2, 0.8, 1.0],
            [0.0, 1.0, 0.0, 0.4, 0.6, 1.0],
            [0.0, 0.0, 1.0, 0.6, 0.4, 1.0],
            [1.0, 1.0, 0.0, 0.8, 0.2, 0.5],
        ]
        let origin: [Float] = [-0.5, -0.5, -0.5]
        let voxelSize: Float = 1.0 / 8.0
        let points: [[Float]] = [
            [-0.5 + 1.5 / 8, -0.5 + 1.5 / 8, -0.5 + 1.5 / 8], // exact center (1,1,1)
            [-0.5 + 2.0 / 8, -0.5 + 1.5 / 8, -0.5 + 1.5 / 8], // midpoint (1,1,1)-(2,1,1)
            [-0.5 + 1.75 / 8, -0.5 + 1.75 / 8, -0.5 + 1.75 / 8], // partial 4-of-8 neighborhood
            [-0.5 + 6.5 / 8, -0.5 + 6.5 / 8, -0.5 + 6.5 / 8], // far outside occupied region
            [-0.5 + 0.2 / 8, -0.5 + 0.2 / 8, -0.5 + 0.2 / 8], // boundary base=(-1,-1,-1)
        ]
        let expected: [[Float]] = [
            [1.0, 0.0, 0.0, 0.2, 0.8, 1.0],
            [0.5, 0.5, 0.0, 0.3, 0.7, 1.0],
            [0.666667, 0.333333, 0.166667, 0.4, 0.6, 0.916667],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]

        let sampled = try SparseVoxelSampler.sample(
            points: points,
            origin: origin,
            voxelSize: voxelSize,
            gridShape: [8, 8, 8],
            coords: coords,
            attrs: attrs,
            mode: .trilinear
        )
        XCTAssertEqual(sampled.count, expected.count)
        for (actual, want) in zip(sampled, expected) {
            XCTAssertEqual(actual.count, 6)
            for (a, w) in zip(actual, want) {
                XCTAssertEqual(a, w, accuracy: 1e-5)
            }
        }

        // Confirm boundary base=(-1,-1,-1) does NOT double-count (0,0,0) when (0,0,0) is occupied.
        let originCorner = try SparseVoxelSampler.sample(
            points: [[-0.5 + 0.2 / 8, -0.5 + 0.2 / 8, -0.5 + 0.2 / 8]],
            origin: origin,
            voxelSize: voxelSize,
            gridShape: [8, 8, 8],
            coords: [SparseCoordinate(batch: 0, x: 0, y: 0, z: 0)],
            attrs: [[0.9, 0.1, 0.2, 0.3, 0.4, 0.5]],
            mode: .trilinear
        )
        for (a, w) in zip(originCorner[0], [Float(0.9), 0.1, 0.2, 0.3, 0.4, 0.5]) {
            XCTAssertEqual(a, w, accuracy: 1e-5)
        }

        // Nearest hits exact voxel and returns zeros outside occupied cells or negative coords.
        let nearest = try SparseVoxelSampler.sample(
            points: [
                points[0],
                points[3],
                [-0.5 - 0.1 / 8, -0.5 + 1.5 / 8, -0.5 + 1.5 / 8],
            ],
            origin: origin,
            voxelSize: voxelSize,
            gridShape: [8, 8, 8],
            coords: coords,
            attrs: attrs,
            mode: .nearest
        )
        XCTAssertEqual(nearest[0], attrs[0])
        XCTAssertEqual(nearest[1], [0, 0, 0, 0, 0, 0])
        XCTAssertEqual(nearest[2], [0, 0, 0, 0, 0, 0])

        // MeshWithVoxel convenience methods agree with SparseVoxelSampler.sample.
        let mesh = MeshWithVoxel(
            vertices: points,
            faces: [[0, 1, 2]],
            origin: origin,
            voxelSize: voxelSize,
            coords: coords,
            attrs: attrs,
            voxelShape: [1, 6, 8, 8, 8]
        )
        XCTAssertEqual(try mesh.queryVertexAttributes(), sampled)
        XCTAssertEqual(try mesh.queryAttributes(at: [points[0]], mode: .nearest), [attrs[0]])
        XCTAssertEqual(try mesh.queryAttributes(at: []), [])

        // Empty voxel grid returns zero rows with requested channel count.
        let emptySample = try SparseVoxelSampler.sample(
            points: [points[0]],
            origin: origin,
            voxelSize: voxelSize,
            gridShape: [8, 8, 8],
            coords: [],
            attrs: [],
            channelCount: 6
        )
        XCTAssertEqual(emptySample, [[0, 0, 0, 0, 0, 0]])

        // Flat sampling returns the identical values packed row-major, in
        // both modes, and the flat mesh helpers agree with the row APIs.
        for mode in [SparseVoxelSampler.Mode.trilinear, .nearest] {
            let rows = try SparseVoxelSampler.sample(
                points: points,
                origin: origin,
                voxelSize: voxelSize,
                gridShape: [8, 8, 8],
                coords: coords,
                attrs: attrs,
                mode: mode
            )
            let flat = try SparseVoxelSampler.sampleFlat(
                points: points,
                origin: origin,
                voxelSize: voxelSize,
                gridShape: [8, 8, 8],
                coords: coords,
                attrs: attrs,
                mode: mode
            )
            XCTAssertEqual(flat, rows.flatMap { $0 })
            XCTAssertEqual(try mesh.queryVertexAttributesFlat(mode: mode), flat)
            XCTAssertEqual(try mesh.queryAttributesFlat(at: [points[0]], mode: mode), Array(flat[0..<6]))
        }
        XCTAssertEqual(
            try SparseVoxelSampler.sampleFlat(
                points: [], origin: origin, voxelSize: voxelSize, gridShape: [8, 8, 8],
                coords: coords, attrs: attrs
            ),
            []
        )
        XCTAssertEqual(
            try SparseVoxelSampler.sampleFlat(
                points: [points[0]], origin: origin, voxelSize: voxelSize, gridShape: [8, 8, 8],
                coords: [], attrs: [], channelCount: 6
            ),
            [0, 0, 0, 0, 0, 0]
        )
    }

    func testFlatSamplerPerformanceAtScale() throws {
        // Scale smoke + timing for the provider's per-vertex sampling path:
        // a 48^3 checkerboard-occupied grid and 100k trilinear queries.
        var coords: [SparseCoordinate] = []
        var attrs: [[Float]] = []
        for x in 0..<48 {
            for y in 0..<48 {
                for z in 0..<48 where (x + y + z).isMultiple(of: 2) {
                    coords.append(SparseCoordinate(batch: 0, x: Int32(x), y: Int32(y), z: Int32(z)))
                    let v = Float((x * 31 + y * 17 + z * 7) % 97) / 97.0
                    attrs.append([v, 1 - v, v * 0.5, 0.25, 0.75, 1.0])
                }
            }
        }
        var points: [[Float]] = []
        points.reserveCapacity(100_000)
        for i in 0..<100_000 {
            points.append([Float(i % 48) + 0.25, Float((i / 48) % 48) + 0.5, Float((i / 2304) % 48) + 0.75])
        }
        var checksum: Float = 0
        measure {
            let flat = try? SparseVoxelSampler.sampleFlat(
                points: points, origin: [0, 0, 0], voxelSize: 1, gridShape: [48, 48, 48],
                coords: coords, attrs: attrs, mode: .trilinear
            )
            checksum = flat?.reduce(0, +) ?? -1
        }
        XCTAssertTrue(checksum.isFinite)
        XCTAssertGreaterThan(checksum, 0)
    }

    func testSamplerRejectsInvalidInputs() {
        let coord = SparseCoordinate(batch: 0, x: 1, y: 1, z: 1)
        let attr: [Float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        let pt: [[Float]] = [[0, 0, 0]]
        let origin: [Float] = [-0.5, -0.5, -0.5]

        XCTAssertThrowsError(try SparseVoxelSampler.sample(
            points: pt, origin: [0, 0], voxelSize: 0.1, gridShape: [4, 4, 4], coords: [coord], attrs: [attr]))
        XCTAssertThrowsError(try SparseVoxelSampler.sample(
            points: pt, origin: origin, voxelSize: 0, gridShape: [4, 4, 4], coords: [coord], attrs: [attr]))
        XCTAssertThrowsError(try SparseVoxelSampler.sample(
            points: pt, origin: origin, voxelSize: 0.1, gridShape: [4, 0, 4], coords: [coord], attrs: [attr]))
        XCTAssertThrowsError(try SparseVoxelSampler.sample(
            points: pt, origin: origin, voxelSize: 0.1, gridShape: [4, 4, 4], coords: [coord, coord], attrs: [attr, attr]))
        XCTAssertThrowsError(try SparseVoxelSampler.sample(
            points: pt, origin: origin, voxelSize: 0.1, gridShape: [4, 4, 4],
            coords: [SparseCoordinate(batch: 1, x: 1, y: 1, z: 1)], attrs: [attr]))
        XCTAssertThrowsError(try SparseVoxelSampler.sample(
            points: pt, origin: origin, voxelSize: 0.1, gridShape: [4, 4, 4], coords: [coord], attrs: []))
        XCTAssertThrowsError(try SparseVoxelSampler.sample(
            points: [[Float.nan, 0, 0]], origin: origin, voxelSize: 0.1, gridShape: [4, 4, 4],
            coords: [coord], attrs: [attr]))
        XCTAssertThrowsError(try SparseVoxelSampler.sample(
            points: pt, origin: origin, voxelSize: 0.1, gridShape: [4, 4, 4],
            coords: [coord], attrs: [[0.1, 0.2, 0.3, 0.4, 0.5, Float.infinity]]))

        let badMesh = MeshWithVoxel(
            vertices: pt, faces: [], origin: origin, voxelSize: 0.1,
            coords: [coord], attrs: [attr], voxelShape: [1, 6, 4]
        )
        XCTAssertThrowsError(try badMesh.queryVertexAttributes())
    }
}
