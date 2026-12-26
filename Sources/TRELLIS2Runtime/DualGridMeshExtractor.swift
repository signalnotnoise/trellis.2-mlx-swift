import Foundation

/// Pure-Swift flexible dual-grid mesh extractor and manifold hole filler.
///
/// Mirrors upstream `o_voxel.convert.flexible_dual_grid_to_mesh` and
/// `CuMesh::fill_holes(max_hole_perimeter)` with zero MLX dependency so mesh
/// extraction runs deterministically on the host after bulk tensor readback.
public enum DualGridMeshExtractor {
    /// Axis-aligned bounding box defining world-space coordinates for a voxel grid.
    public struct AABB: Equatable, Sendable {
        /// Minimum corner `(x, y, z)`.
        public var min: [Float]
        /// Maximum corner `(x, y, z)`.
        public var max: [Float]

        /// Creates a bounding box from 3-element minimum and maximum corners.
        ///
        /// - Precondition: Both `min` and `max` must contain exactly 3 elements.
        public init(min: [Float], max: [Float]) {
            precondition(min.count == 3 && max.count == 3, "AABB corners must have 3 elements")
            self.min = min
            self.max = max
        }

        /// Upstream default unit cube centered at the origin: `[-0.5, 0.5]³`.
        public static let unitCentered = AABB(min: [-0.5, -0.5, -0.5], max: [0.5, 0.5, 0.5])
    }

    // Exact upstream `edge_neighbor_voxel_offset` from o_voxel/convert/flexible_dual_grid.py.
    private static let edgeNeighborOffsets: [[(Int32, Int32, Int32)]] = [
        [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)], // x-axis
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], // y-axis
        [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)], // z-axis
    ]

    private struct EdgeKey: Hashable, Comparable {
        let u: Int32
        let v: Int32

        init(_ a: Int32, _ b: Int32) {
            if a <= b {
                u = a
                v = b
            } else {
                u = b
                v = a
            }
        }

        static func < (lhs: EdgeKey, rhs: EdgeKey) -> Bool {
            lhs.u != rhs.u ? lhs.u < rhs.u : lhs.v < rhs.v
        }
    }

    /// Extracts a triangle mesh from a cubic sparse flexible dual grid.
    ///
    /// - Parameters:
    ///   - coordinates: Unique batch-zero sparse voxel coordinates `(batch, x, y, z)`.
    ///   - dualVertices: Flat row-major `[N * 3]` dual vertex offsets inside each voxel.
    ///   - intersected: Flat row-major `[N * 3]` edge-intersection flags for axes `(x, y, z)`.
    ///   - splitWeights: Optional per-voxel quad split weights `[N]`. When `nil`, each
    ///     quad splits along the diagonal maximizing triangle normal alignment.
    ///   - gridSize: Positive cubic voxel grid resolution along each axis.
    ///   - aabb: World-space bounding box of the grid. Defaults to ``AABB/unitCentered``.
    /// - Returns: Extracted triangle mesh with world-space vertices and triangle indices.
    /// - Throws: ``TRELLIS2Error/invalidConfiguration(reason:)`` for malformed,
    ///   duplicated, non-zero-batch, or non-finite inputs.
    public static func extract(
        coordinates: [SparseCoordinate],
        dualVertices: [Float],
        intersected: [Bool],
        splitWeights: [Float]? = nil,
        gridSize: Int,
        aabb: AABB = .unitCentered
    ) throws -> Mesh {
        try extract(
            coordinates: coordinates,
            dualVertices: dualVertices,
            intersected: intersected,
            splitWeights: splitWeights,
            gridSize: [gridSize, gridSize, gridSize],
            aabb: aabb
        )
    }

    /// Extracts a triangle mesh from a sparse flexible dual grid with per-axis resolution.
    ///
    /// - Parameters:
    ///   - coordinates: Unique batch-zero sparse voxel coordinates `(batch, x, y, z)`.
    ///   - dualVertices: Flat row-major `[N * 3]` dual vertex offsets inside each voxel.
    ///   - intersected: Flat row-major `[N * 3]` edge-intersection flags for axes `(x, y, z)`.
    ///   - splitWeights: Optional per-voxel quad split weights `[N]`. When `nil`, each
    ///     quad splits along the diagonal maximizing triangle normal alignment.
    ///   - gridSize: Positive 3-element voxel grid resolution `[nx, ny, nz]`.
    ///   - aabb: World-space bounding box of the grid. Defaults to ``AABB/unitCentered``.
    /// - Returns: Extracted triangle mesh with world-space vertices and triangle indices.
    /// - Throws: ``TRELLIS2Error/invalidConfiguration(reason:)`` for malformed,
    ///   duplicated, non-zero-batch, or non-finite inputs.
    public static func extract(
        coordinates: [SparseCoordinate],
        dualVertices: [Float],
        intersected: [Bool],
        splitWeights: [Float]? = nil,
        gridSize: [Int],
        aabb: AABB = .unitCentered
    ) throws -> Mesh {
        guard gridSize.count == 3, gridSize.allSatisfy({ $0 > 0 }) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "gridSize must contain 3 positive integers")
        }
        guard aabb.min.count == 3, aabb.max.count == 3,
              aabb.min.allSatisfy(\.isFinite), aabb.max.allSatisfy(\.isFinite),
              aabb.max[0] > aabb.min[0], aabb.max[1] > aabb.min[1], aabb.max[2] > aabb.min[2] else {
            throw TRELLIS2Error.invalidConfiguration(reason: "AABB bounds must be finite with max > min")
        }
        guard coordinates.allSatisfy({ $0.batch == 0 }) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "dual grid coordinates must all have batch == 0")
        }
        guard dualVertices.count == coordinates.count * 3, dualVertices.allSatisfy(\.isFinite) else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "dualVertices must have \(coordinates.count * 3) finite elements"
            )
        }
        guard intersected.count == coordinates.count * 3 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "intersected must have \(coordinates.count * 3) elements"
            )
        }
        if let splitWeights {
            guard splitWeights.count == coordinates.count, splitWeights.allSatisfy(\.isFinite) else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "splitWeights must have \(coordinates.count) finite elements"
                )
            }
        }
        guard !coordinates.isEmpty else {
            return Mesh(vertices: [], faces: [])
        }

        let voxelSizeX = (aabb.max[0] - aabb.min[0]) / Float(gridSize[0])
        let voxelSizeY = (aabb.max[1] - aabb.min[1]) / Float(gridSize[1])
        let voxelSizeZ = (aabb.max[2] - aabb.min[2]) / Float(gridSize[2])

        var lookup: [SparseCoordinate: Int32] = [:]
        lookup.reserveCapacity(coordinates.count)
        var vertices: [[Float]] = []
        vertices.reserveCapacity(coordinates.count)

        for (index, coord) in coordinates.enumerated() {
            guard lookup[coord] == nil else {
                throw TRELLIS2Error.invalidConfiguration(reason: "duplicate coordinates in dual grid")
            }
            lookup[coord] = Int32(index)
            let base = index * 3
            vertices.append([
                (Float(coord.x) + dualVertices[base]) * voxelSizeX + aabb.min[0],
                (Float(coord.y) + dualVertices[base + 1]) * voxelSizeY + aabb.min[1],
                (Float(coord.z) + dualVertices[base + 2]) * voxelSizeZ + aabb.min[2],
            ])
        }

        var faces: [[Int32]] = []
        faces.reserveCapacity(coordinates.count * 2)
        for (index, coord) in coordinates.enumerated() {
            let flagBase = index * 3
            for axis in 0..<3 where intersected[flagBase + axis] {
                let offsets = edgeNeighborOffsets[axis]
                guard let q0 = lookup[SparseCoordinate(batch: 0, x: coord.x + offsets[0].0,
                                                       y: coord.y + offsets[0].1, z: coord.z + offsets[0].2)],
                      let q1 = lookup[SparseCoordinate(batch: 0, x: coord.x + offsets[1].0,
                                                       y: coord.y + offsets[1].1, z: coord.z + offsets[1].2)],
                      let q2 = lookup[SparseCoordinate(batch: 0, x: coord.x + offsets[2].0,
                                                       y: coord.y + offsets[2].1, z: coord.z + offsets[2].2)],
                      let q3 = lookup[SparseCoordinate(batch: 0, x: coord.x + offsets[3].0,
                                                       y: coord.y + offsets[3].1, z: coord.z + offsets[3].2)] else {
                    continue
                }
                let useSplit1: Bool
                if let weights = splitWeights {
                    let w02 = weights[Int(q0)] * weights[Int(q2)]
                    let w13 = weights[Int(q1)] * weights[Int(q3)]
                    useSplit1 = w02 > w13
                } else {
                    let v0 = vertices[Int(q0)]
                    let v1 = vertices[Int(q1)]
                    let v2 = vertices[Int(q2)]
                    let v3 = vertices[Int(q3)]
                    let align0 = normalAlignment(v0, v1, v2, v0, v2, v3)
                    let align1 = normalAlignment(v0, v1, v3, v3, v1, v2)
                    useSplit1 = align0 > align1
                }
                if useSplit1 {
                    faces.append([q0, q1, q2])
                    faces.append([q0, q2, q3])
                } else {
                    faces.append([q0, q1, q3])
                    faces.append([q3, q1, q2])
                }
            }
        }
        return Mesh(vertices: vertices, faces: faces)
    }

    /// Fills small simple manifold boundary loops with a centroid fan, mirroring
    /// upstream `CuMesh::fill_holes(max_hole_perimeter)`.
    ///
    /// Edge incidence is counted over **undirected** vertex pairs so interior edges
    /// shared by two faces with mixed winding are never misclassified as boundary holes.
    /// Per-vertex attributes are dropped because new centroid vertices are added.
    ///
    /// - Parameters:
    ///   - mesh: Input triangle mesh.
    ///   - maxHolePerimeter: Strict upper bound on loop perimeter to fill; loops with
    ///     perimeter `>= maxHolePerimeter` remain open. Defaults to `3e-2`.
    /// - Returns: Mesh with qualifying boundary loops capped by centroid triangles.
    /// - Throws: ``TRELLIS2Error/invalidConfiguration(reason:)`` for invalid perimeter,
    ///   non-finite vertex coordinates, or out-of-bounds face indices.
    public static func fillHoles(_ mesh: Mesh, maxHolePerimeter: Float = 3e-2) throws -> Mesh {
        guard maxHolePerimeter.isFinite, maxHolePerimeter >= 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "maxHolePerimeter must be finite and non-negative")
        }
        let vertexCount = mesh.vertices.count
        for vertex in mesh.vertices {
            guard vertex.count == 3, vertex.allSatisfy(\.isFinite) else {
                throw TRELLIS2Error.invalidConfiguration(reason: "mesh vertices must have 3 finite coordinates")
            }
        }
        for face in mesh.faces {
            guard face.count == 3,
                  face.allSatisfy({ $0 >= 0 && Int($0) < vertexCount }) else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "mesh faces must contain 3 valid vertex indices"
                )
            }
        }
        guard !mesh.faces.isEmpty, maxHolePerimeter > 0 else {
            return mesh
        }

        // Count undirected incidence so mixed-winding interior edges are not flagged as holes.
        // One probe per edge into a single dictionary keyed by the packed vertex
        // pair `(min << 32) | max` (indices were validated non-negative above);
        // the first directed instance is retained, which is the only instance
        // for the boundary edges (`count == 1`) that later read it.
        struct EdgeInfo {
            var count = 0
            var from: Int32
            var to: Int32
        }
        func packedEdge(_ a: Int32, _ b: Int32) -> Int64 {
            let lo = a <= b ? a : b
            let hi = a <= b ? b : a
            return (Int64(lo) << 32) | Int64(UInt32(bitPattern: hi))
        }
        var edges: [Int64: EdgeInfo] = [:]
        edges.reserveCapacity(mesh.faces.count * 2)
        for face in mesh.faces {
            if face[0] != face[1] {
                edges[packedEdge(face[0], face[1]), default: EdgeInfo(from: face[0], to: face[1])].count += 1
            }
            if face[1] != face[2] {
                edges[packedEdge(face[1], face[2]), default: EdgeInfo(from: face[1], to: face[2])].count += 1
            }
            if face[2] != face[0] {
                edges[packedEdge(face[2], face[0]), default: EdgeInfo(from: face[2], to: face[0])].count += 1
            }
        }

        // Packed order matches `EdgeKey` lexicographic order for non-negative indices.
        let boundaryEdges = edges.compactMap { key, info in info.count == 1 ? key : nil }.sorted().map {
            EdgeKey(Int32(truncatingIfNeeded: $0 >> 32), Int32(truncatingIfNeeded: $0))
        }
        guard !boundaryEdges.isEmpty else {
            return mesh
        }

        var adjacency: [Int32: [EdgeKey]] = [:]
        for edge in boundaryEdges {
            adjacency[edge.u, default: []].append(edge)
            adjacency[edge.v, default: []].append(edge)
        }

        var outVertices = mesh.vertices
        var outFaces = mesh.faces
        var visited = Set<EdgeKey>()
        visited.reserveCapacity(boundaryEdges.count)

        for start in boundaryEdges where !visited.contains(start) {
            var loop: [Int32] = [start.u]
            var walkEdges: [EdgeKey] = [start]
            var seenVertices: Set<Int32> = [start.u]
            visited.insert(start)

            guard adjacency[start.u]?.count == 2, adjacency[start.v]?.count == 2 else {
                continue
            }

            var current = start.v
            var closed = false
            while true {
                if current == start.u {
                    closed = true
                    break
                }
                guard let incident = adjacency[current], incident.count == 2,
                      !seenVertices.contains(current),
                      let lastEdge = walkEdges.last else {
                    break
                }
                let nextEdge = incident[0] == lastEdge ? incident[1] : incident[0]
                guard !visited.contains(nextEdge) else {
                    break
                }
                loop.append(current)
                seenVertices.insert(current)
                walkEdges.append(nextEdge)
                visited.insert(nextEdge)
                current = nextEdge.u == current ? nextEdge.v : nextEdge.u
            }

            guard closed, loop.count >= 3 else { continue }

            var perimeter: Double = 0
            var sumX: Double = 0
            var sumY: Double = 0
            var sumZ: Double = 0
            for j in 0..<loop.count {
                let va = outVertices[Int(loop[j])]
                let vb = outVertices[Int(loop[(j + 1) % loop.count])]
                let dx = Double(vb[0]) - Double(va[0])
                let dy = Double(vb[1]) - Double(va[1])
                let dz = Double(vb[2]) - Double(va[2])
                perimeter += (dx * dx + dy * dy + dz * dz).squareRoot()
                sumX += Double(va[0])
                sumY += Double(va[1])
                sumZ += Double(va[2])
            }
            guard Float(perimeter) < maxHolePerimeter else { continue }

            let invCount = 1.0 / Double(loop.count)
            let centerIndex = Int32(outVertices.count)
            outVertices.append([
                Float(sumX * invCount),
                Float(sumY * invCount),
                Float(sumZ * invCount),
            ])

            var forwardMatches = 0
            var reverseMatches = 0
            for j in 0..<loop.count {
                let u = loop[j]
                let v = loop[(j + 1) % loop.count]
                if let directed = edges[packedEdge(walkEdges[j].u, walkEdges[j].v)] {
                    if directed.from == u && directed.to == v {
                        forwardMatches += 1
                    } else if directed.from == v && directed.to == u {
                        reverseMatches += 1
                    }
                }
            }

            let reverseLoop = forwardMatches >= reverseMatches
            for j in 0..<loop.count {
                let u = loop[j]
                let v = loop[(j + 1) % loop.count]
                outFaces.append(reverseLoop ? [v, u, centerIndex] : [u, v, centerIndex])
            }
        }

        return Mesh(vertices: outVertices, faces: outFaces, vertexAttributes: nil)
    }

    private static func normalAlignment(
        _ a0: [Float], _ b0: [Float], _ c0: [Float],
        _ a1: [Float], _ b1: [Float], _ c1: [Float]
    ) -> Float {
        let n0 = cross(subtract(b0, a0), subtract(c0, a0))
        let n1 = cross(subtract(b1, a1), subtract(c1, a1))
        return abs(n0.0 * n1.0 + n0.1 * n1.1 + n0.2 * n1.2)
    }

    private static func subtract(_ a: [Float], _ b: [Float]) -> (Float, Float, Float) {
        (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    }

    private static func cross(_ a: (Float, Float, Float), _ b: (Float, Float, Float)) -> (Float, Float, Float) {
        (
            a.1 * b.2 - a.2 * b.1,
            a.2 * b.0 - a.0 * b.2,
            a.0 * b.1 - a.1 * b.0
        )
    }
}
