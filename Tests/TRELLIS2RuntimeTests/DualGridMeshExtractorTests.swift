import XCTest
@testable import TRELLIS2Runtime

final class DualGridMeshExtractorTests: XCTestCase {
    func testExtractMatchesIndependentPyTorchReference() throws {
        // 2x2x2 cube of voxels at (1..2, 1..2, 1..2) plus an isolated voxel at (5,5,5).
        let coordinates = [
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 1, y: 1, z: 2),
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 1),
            SparseCoordinate(batch: 0, x: 1, y: 2, z: 2),
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 1),
            SparseCoordinate(batch: 0, x: 2, y: 1, z: 2),
            SparseCoordinate(batch: 0, x: 2, y: 2, z: 1),
            SparseCoordinate(batch: 0, x: 2, y: 2, z: 2),
            SparseCoordinate(batch: 0, x: 5, y: 5, z: 5),
        ]
        let dualVertices: [Float] = [
            0.2, 0.3, 0.4,
            0.5, 0.2, 0.7,
            0.1, 0.8, 0.3,
            0.6, 0.9, 0.8,
            0.8, 0.2, 0.2,
            0.9, 0.4, 0.6,
            0.7, 0.7, 0.1,
            0.85, 0.75, 0.9,
            0.5, 0.5, 0.5,
        ]
        let intersected: [Bool] = [
            true,  true,  true,
            false, false, true,
            false, true,  false,
            true,  true,  true,
            true,  false, false,
            false, false, false,
            false, false, false,
            false, false, false,
            true,  true,  true,
        ]
        let splitWeights: [Float] = [1.0, 2.0, 3.0, 0.5, 4.0, 0.2, 0.8, 2.5, 1.0]

        let mesh = try DualGridMeshExtractor.extract(
            coordinates: coordinates,
            dualVertices: dualVertices,
            intersected: intersected,
            splitWeights: splitWeights,
            gridSize: 8
        )
        let expectedVertices: [[Float]] = [
            [-0.35, -0.3375, -0.325],
            [-0.3125, -0.35, -0.1625],
            [-0.3625, -0.15, -0.3375],
            [-0.3, -0.1375, -0.15],
            [-0.15, -0.35, -0.35],
            [-0.1375, -0.325, -0.175],
            [-0.1625, -0.1625, -0.3625],
            [-0.14375, -0.15625, -0.1375],
            [0.1875, 0.1875, 0.1875],
        ]
        let expectedFaces: [[Int32]] = [
            [0, 1, 2], [2, 1, 3],
            [0, 4, 1], [1, 4, 5],
            [0, 2, 4], [4, 2, 6],
            [1, 3, 7], [1, 7, 5],
            [2, 6, 7], [2, 7, 3],
            [4, 5, 7], [4, 7, 6],
        ]
        XCTAssertEqual(mesh.vertexCount, expectedVertices.count)
        for (actual, want) in zip(mesh.vertices, expectedVertices) {
            XCTAssertEqual(actual.count, 3)
            for (a, w) in zip(actual, want) {
                XCTAssertEqual(a, w, accuracy: 1e-6)
            }
        }
        XCTAssertEqual(mesh.faces, expectedFaces)

        // Normal-alignment fallback (splitWeights: nil) produces 12 valid triangles.
        let aligned = try DualGridMeshExtractor.extract(
            coordinates: coordinates,
            dualVertices: dualVertices,
            intersected: intersected,
            splitWeights: nil,
            gridSize: 8
        )
        XCTAssertEqual(aligned.vertexCount, 9)
        XCTAssertEqual(aligned.faceCount, 12)
        for face in aligned.faces {
            XCTAssertEqual(face.count, 3)
            XCTAssertTrue(face.allSatisfy { (0..<9).contains(Int($0)) })
        }

        // Empty coordinate list produces an empty mesh.
        let empty = try DualGridMeshExtractor.extract(
            coordinates: [], dualVertices: [], intersected: [], splitWeights: [], gridSize: 8
        )
        XCTAssertEqual(empty, Mesh(vertices: [], faces: []))
    }

    func testFillHolesClosesSmallManifoldHoleAndPreservesLargeHole() throws {
        // Outward-oriented cube with edge length 0.005 (top face removed: hole perimeter = 0.02 < 0.03).
        let s: Float = 0.005
        let vertices: [[Float]] = [
            [0, 0, 0], [s, 0, 0], [s, s, 0], [0, s, 0],
            [0, 0, s], [s, 0, s], [s, s, s], [0, s, s],
        ]
        let openFaces: [[Int32]] = [
            [0, 2, 1], [0, 3, 2], // bottom
            [0, 1, 5], [0, 5, 4], // front
            [1, 2, 6], [1, 6, 5], // right
            [2, 3, 7], [2, 7, 6], // back
            [3, 0, 4], [3, 4, 7], // left
        ]
        let openCube = Mesh(vertices: vertices, faces: openFaces)

        let filled = try DualGridMeshExtractor.fillHoles(openCube, maxHolePerimeter: 3e-2)
        XCTAssertEqual(filled.vertexCount, 9)
        XCTAssertEqual(filled.faceCount, 14)
        XCTAssertEqual(filled.vertices[8][0], s / 2, accuracy: 1e-6)
        XCTAssertEqual(filled.vertices[8][1], s / 2, accuracy: 1e-6)
        XCTAssertEqual(filled.vertices[8][2], s, accuracy: 1e-6)

        // Verify every undirected edge appears twice with opposite directed half-edges.
        var directedEdges: [[Int32]: Int] = [:]
        var undirectedCounts: [[Int32]: Int] = [:]
        for face in filled.faces {
            for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
                directedEdges[[a, b], default: 0] += 1
                let key = a <= b ? [a, b] : [b, a]
                undirectedCounts[key, default: 0] += 1
            }
        }
        XCTAssertTrue(undirectedCounts.values.allSatisfy { $0 == 2 })
        for (edge, count) in directedEdges {
            XCTAssertEqual(count, 1)
            XCTAssertEqual(directedEdges[[edge[1], edge[0]]], 1)
        }

        // Calling fillHoles on the already-closed cube is a no-op.
        let closedAgain = try DualGridMeshExtractor.fillHoles(filled, maxHolePerimeter: 3e-2)
        XCTAssertEqual(closedAgain, filled)

        // Perimeter 0.02 >= 0.01 leaves the hole untouched.
        let preserved = try DualGridMeshExtractor.fillHoles(openCube, maxHolePerimeter: 0.01)
        XCTAssertEqual(preserved, openCube)

        // Closed tetrahedron with one flipped face has mixed-winding interior edges, not boundary holes.
        let mixedTetra = Mesh(
            vertices: [[0, 0, 0], [0.001, 0, 0], [0, 0.001, 0], [0, 0, 0.001]],
            faces: [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]
        )
        let mixedFlipped = Mesh(
            vertices: mixedTetra.vertices,
            faces: [[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 3, 2]]
        )
        XCTAssertEqual(try DualGridMeshExtractor.fillHoles(mixedFlipped, maxHolePerimeter: 3e-2), mixedFlipped)
    }

    func testExtractAndFillHolesRejectInvalidInputs() {
        let coord = SparseCoordinate(batch: 0, x: 1, y: 1, z: 1)
        // Duplicate coordinates.
        XCTAssertThrowsError(try DualGridMeshExtractor.extract(
            coordinates: [coord, coord],
            dualVertices: [0, 0, 0, 0, 0, 0],
            intersected: [false, false, false, false, false, false],
            gridSize: 8
        ))
        // Non-zero batch.
        XCTAssertThrowsError(try DualGridMeshExtractor.extract(
            coordinates: [SparseCoordinate(batch: 1, x: 1, y: 1, z: 1)],
            dualVertices: [0, 0, 0],
            intersected: [false, false, false],
            gridSize: 8
        ))
        // Mismatched lengths.
        XCTAssertThrowsError(try DualGridMeshExtractor.extract(
            coordinates: [coord], dualVertices: [0, 0], intersected: [false, false, false], gridSize: 8
        ))
        XCTAssertThrowsError(try DualGridMeshExtractor.extract(
            coordinates: [coord], dualVertices: [0, 0, 0], intersected: [false, false], gridSize: 8
        ))
        XCTAssertThrowsError(try DualGridMeshExtractor.extract(
            coordinates: [coord], dualVertices: [0, 0, 0], intersected: [false, false, false],
            splitWeights: [1, 2], gridSize: 8
        ))
        // Non-finite values.
        XCTAssertThrowsError(try DualGridMeshExtractor.extract(
            coordinates: [coord], dualVertices: [Float.nan, 0, 0], intersected: [false, false, false], gridSize: 8
        ))
        XCTAssertThrowsError(try DualGridMeshExtractor.extract(
            coordinates: [coord], dualVertices: [0, 0, 0], intersected: [false, false, false],
            splitWeights: [Float.infinity], gridSize: 8
        ))
        // Invalid grid size and inverted AABB.
        XCTAssertThrowsError(try DualGridMeshExtractor.extract(
            coordinates: [coord], dualVertices: [0, 0, 0], intersected: [false, false, false], gridSize: 0
        ))
        XCTAssertThrowsError(try DualGridMeshExtractor.extract(
            coordinates: [coord], dualVertices: [0, 0, 0], intersected: [false, false, false],
            gridSize: 8, aabb: .init(min: [0.5, 0, 0], max: [-0.5, 1, 1])
        ))
        // Out-of-bounds face index and invalid perimeter in fillHoles.
        let badMesh = Mesh(vertices: [[0, 0, 0], [1, 0, 0]], faces: [[0, 1, 2]])
        XCTAssertThrowsError(try DualGridMeshExtractor.fillHoles(badMesh, maxHolePerimeter: 3e-2))
        let goodMesh = Mesh(vertices: [[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces: [[0, 1, 2]])
        XCTAssertThrowsError(try DualGridMeshExtractor.fillHoles(goodMesh, maxHolePerimeter: -1))
        XCTAssertThrowsError(try DualGridMeshExtractor.fillHoles(goodMesh, maxHolePerimeter: .nan))
    }

    /// Scale guard for the post-decode tail: a solid 48³ block exercises the
    /// coordinate lookup, quad emission, and hole-filling edge accounting at a
    /// representative fraction of production mesh sizes.
    func testExtractAndFillHolesPerformanceAtScale() throws {
        let side = 48
        var coordinates: [SparseCoordinate] = []
        coordinates.reserveCapacity(side * side * side)
        for x in 0..<side {
            for y in 0..<side {
                for z in 0..<side {
                    coordinates.append(SparseCoordinate(batch: 0, x: Int32(x), y: Int32(y), z: Int32(z)))
                }
            }
        }
        let dualVertices = [Float](repeating: 0.5, count: coordinates.count * 3)
        let intersected = [Bool](repeating: true, count: coordinates.count * 3)
        let splitWeights = [Float](repeating: 1, count: coordinates.count)

        let extractStart = Date()
        let mesh = try DualGridMeshExtractor.extract(
            coordinates: coordinates, dualVertices: dualVertices, intersected: intersected,
            splitWeights: splitWeights, gridSize: 64
        )
        let extractElapsed = Date().timeIntervalSince(extractStart)
        XCTAssertEqual(mesh.vertices.count, coordinates.count)
        XCTAssertGreaterThan(mesh.faces.count, 100_000)

        let fillStart = Date()
        let filled = try DualGridMeshExtractor.fillHoles(mesh, maxHolePerimeter: 3e-2)
        let fillElapsed = Date().timeIntervalSince(fillStart)
        XCTAssertEqual(filled.faces.count, mesh.faces.count)

        print("DualGridPerf coords=\(coordinates.count) faces=\(mesh.faces.count) extract=\(extractElapsed)s fillHoles=\(fillElapsed)s")
        XCTAssertLessThan(extractElapsed, 60, "extraction scale guard")
        XCTAssertLessThan(fillElapsed, 60, "fillHoles scale guard")
    }
}
