import Foundation

/// Pure-Swift sparse 3D voxel attribute sampler mirroring upstream `FlexGEMM`
/// `grid_sample.cu` (`nearest` and `trilinear` modes) with zero MLX dependency.
public enum SparseVoxelSampler {
    /// Interpolation mode matching upstream `flex_gemm.ops.grid_sample.grid_sample_3d`.
    public enum Mode: Equatable, Sendable {
        /// Truncated integer voxel lookup; unoccupied cells return zeros.
        case nearest
        /// Trilinear blend over the 8 surrounding lattice cells (`floor(q - 0.5)`),
        /// renormalized over occupied neighbors only.
        case trilinear
    }

    /// Samples sparse voxel attributes at arbitrary world-space query points.
    ///
    /// - Parameters:
    ///   - points: World-space query positions `[L][3]`.
    ///   - origin: Grid world-space origin `[3]`.
    ///   - voxelSize: Positive edge length of one cubic voxel in world units.
    ///   - gridShape: Spatial dimensions `[width, height, depth]`, all positive.
    ///   - coords: Unique batch-zero sparse voxel coordinates aligned 1:1 with `attrs`.
    ///   - attrs: Per-voxel attribute rows `[N][C]`.
    ///   - mode: Interpolation mode (defaults to ``Mode/trilinear``).
    ///   - channelCount: Optional expected channel count when `coords` is empty.
    ///     Defaults to `attrs.first?.count` or ``PBRAttributeLayout/channelCount``.
    /// - Returns: Sampled attribute rows `[L][C]`; queries with no occupied support return zeros.
    /// - Throws: ``TRELLIS2Error/invalidConfiguration(reason:)`` for malformed,
    ///   duplicated, non-zero-batch, or non-finite inputs.
    public static func sample(
        points: [[Float]],
        origin: [Float],
        voxelSize: Float,
        gridShape: [Int],
        coords: [SparseCoordinate],
        attrs: [[Float]],
        mode: Mode = .trilinear,
        channelCount: Int? = nil
    ) throws -> [[Float]] {
        let flat = try sampleFlat(
            points: points,
            origin: origin,
            voxelSize: voxelSize,
            gridShape: gridShape,
            coords: coords,
            attrs: attrs,
            mode: mode,
            channelCount: channelCount
        )
        if points.isEmpty {
            return []
        }
        let channels = flat.count / points.count
        return (0..<points.count).map { index in
            Array(flat[(index * channels)..<((index + 1) * channels)])
        }
    }

    /// Flat variant of ``sample(points:origin:voxelSize:gridShape:coords:attrs:mode:channelCount:)``
    /// returning one packed `[L * C]` buffer instead of per-point row arrays.
    ///
    /// Values, ordering, validation, and interpolation math are identical to
    /// ``sample(points:origin:voxelSize:gridShape:coords:attrs:mode:channelCount:)``;
    /// this form exists so callers sampling millions of vertices pay for one
    /// exact-size allocation instead of one array per query point.
    /// - Returns: Packed sampled attributes, `C` consecutive values per query point.
    /// - Throws: ``TRELLIS2Error/invalidConfiguration(reason:)`` under the same
    ///   conditions as ``sample(points:origin:voxelSize:gridShape:coords:attrs:mode:channelCount:)``.
    public static func sampleFlat(
        points: [[Float]],
        origin: [Float],
        voxelSize: Float,
        gridShape: [Int],
        coords: [SparseCoordinate],
        attrs: [[Float]],
        mode: Mode = .trilinear,
        channelCount: Int? = nil
    ) throws -> [Float] {
        guard origin.count == 3, origin.allSatisfy(\.isFinite) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "voxel sampler origin must have 3 finite elements")
        }
        guard voxelSize.isFinite, voxelSize > 0 else {
            throw TRELLIS2Error.invalidConfiguration(reason: "voxelSize must be finite and positive")
        }
        guard gridShape.count == 3, gridShape.allSatisfy({ $0 > 0 }) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "gridShape must contain 3 positive integers")
        }
        guard coords.count == attrs.count else {
            throw TRELLIS2Error.invalidConfiguration(reason: "coords and attrs must align 1:1")
        }
        guard coords.allSatisfy({ $0.batch == 0 }) else {
            throw TRELLIS2Error.invalidConfiguration(reason: "voxel sampler coordinates must all have batch == 0")
        }
        if let explicit = channelCount {
            guard explicit > 0 else {
                throw TRELLIS2Error.invalidConfiguration(reason: "channelCount must be positive")
            }
        }
        let channels: Int
        if let firstRow = attrs.first {
            guard !firstRow.isEmpty else {
                throw TRELLIS2Error.invalidConfiguration(reason: "attribute rows must be nonempty")
            }
            if let explicit = channelCount, explicit != firstRow.count {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "expected \(explicit)-channel attribute rows, got \(firstRow.count)"
                )
            }
            channels = firstRow.count
        } else {
            channels = channelCount ?? PBRAttributeLayout.upstream.channelCount
        }
        for row in attrs {
            guard row.count == channels, row.allSatisfy(\.isFinite) else {
                throw TRELLIS2Error.invalidConfiguration(
                    reason: "all attribute rows must have \(channels) finite elements"
                )
            }
        }
        for point in points {
            guard point.count == 3, point.allSatisfy(\.isFinite) else {
                throw TRELLIS2Error.invalidConfiguration(reason: "query points must have 3 finite coordinates")
            }
        }
        if points.isEmpty {
            return []
        }

        var lookup: [SparseCoordinate: Int] = [:]
        lookup.reserveCapacity(coords.count)
        for (index, coord) in coords.enumerated() {
            guard lookup[coord] == nil else {
                throw TRELLIS2Error.invalidConfiguration(reason: "duplicate coordinates in sparse voxel grid")
            }
            lookup[coord] = index
        }

        let zeroRow = Array(repeating: Float(0), count: channels)
        if coords.isEmpty {
            return Array(repeating: Float(0), count: points.count * channels)
        }

        let width = Int32(gridShape[0])
        let height = Int32(gridShape[1])
        let depth = Int32(gridShape[2])
        let invVoxelSize = 1.0 / Double(voxelSize)
        let originX = Double(origin[0])
        let originY = Double(origin[1])
        let originZ = Double(origin[2])

        var results: [Float] = []
        results.reserveCapacity(points.count * channels)
        switch mode {
        case .nearest:
            for point in points {
                let qx = (Double(point[0]) - originX) * invVoxelSize
                let qy = (Double(point[1]) - originY) * invVoxelSize
                let qz = (Double(point[2]) - originZ) * invVoxelSize
                guard qx >= 0, qy >= 0, qz >= 0 else {
                    results.append(contentsOf: zeroRow)
                    continue
                }
                let x = Int32(qx)
                let y = Int32(qy)
                let z = Int32(qz)
                guard x < width, y < height, z < depth,
                      let index = lookup[SparseCoordinate(batch: 0, x: x, y: y, z: z)] else {
                    results.append(contentsOf: zeroRow)
                    continue
                }
                results.append(contentsOf: attrs[index])
            }
        case .trilinear:
            var acc = Array(repeating: Double(0), count: channels)
            for point in points {
                let qx = (Double(point[0]) - originX) * invVoxelSize
                let qy = (Double(point[1]) - originY) * invVoxelSize
                let qz = (Double(point[2]) - originZ) * invVoxelSize
                let baseX = Int32(floor(qx - 0.5))
                let baseY = Int32(floor(qy - 0.5))
                let baseZ = Int32(floor(qz - 0.5))
                for c in 0..<channels { acc[c] = 0 }
                var weightSum: Double = 0
                for octant in 0..<8 {
                    let x = baseX + Int32(octant & 1)
                    let y = baseY + Int32((octant >> 1) & 1)
                    let z = baseZ + Int32((octant >> 2) & 1)
                    guard x >= 0, x < width, y >= 0, y < height, z >= 0, z < depth,
                          let index = lookup[SparseCoordinate(batch: 0, x: x, y: y, z: z)] else {
                        continue
                    }
                    let wx = 1.0 - abs(qx - Double(x) - 0.5)
                    let wy = 1.0 - abs(qy - Double(y) - 0.5)
                    let wz = 1.0 - abs(qz - Double(z) - 0.5)
                    let weight = wx * wy * wz
                    weightSum += weight
                    let row = attrs[index]
                    for c in 0..<channels {
                        acc[c] += weight * Double(row[c])
                    }
                }
                let denominator = max(weightSum, 1e-12)
                for c in 0..<channels {
                    results.append(Float(acc[c] / denominator))
                }
            }
        }
        return results
    }
}

extension MeshWithVoxel {
    /// Queries sparse voxel PBR attributes at arbitrary world-space points.
    ///
    /// Mirrors upstream `MeshWithVoxel.query_attrs(xyz)`.
    /// - Throws: ``TRELLIS2Error/invalidConfiguration(reason:)`` if `voxelShape`
    ///   does not have 5 dimensions `[batch, channels, depth, height, width]` or
    ///   any coordinate/attribute/query input is invalid.
    public func queryAttributes(
        at points: [[Float]],
        mode: SparseVoxelSampler.Mode = .trilinear
    ) throws -> [[Float]] {
        guard voxelShape.count == 5, voxelShape[1] > 0 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "voxelShape must have 5 dimensions [batch, channels, depth, height, width]"
            )
        }
        return try SparseVoxelSampler.sample(
            points: points,
            origin: origin,
            voxelSize: voxelSize,
            gridShape: Array(voxelShape[2..<5]),
            coords: coords,
            attrs: attrs,
            mode: mode,
            channelCount: voxelShape[1]
        )
    }

    /// Queries sparse voxel PBR attributes at every vertex of this mesh.
    ///
    /// Mirrors upstream `MeshWithVoxel.query_vertex_attrs()`.
    public func queryVertexAttributes(
        mode: SparseVoxelSampler.Mode = .trilinear
    ) throws -> [[Float]] {
        try queryAttributes(at: vertices, mode: mode)
    }

    /// Flat variant of ``queryAttributes(at:mode:)`` returning one packed
    /// `[points.count * channels]` buffer (see ``SparseVoxelSampler/sampleFlat``).
    /// - Throws: ``TRELLIS2Error/invalidConfiguration(reason:)`` under the same
    ///   conditions as ``queryAttributes(at:mode:)``.
    public func queryAttributesFlat(
        at points: [[Float]],
        mode: SparseVoxelSampler.Mode = .trilinear
    ) throws -> [Float] {
        guard voxelShape.count == 5, voxelShape[1] > 0 else {
            throw TRELLIS2Error.invalidConfiguration(
                reason: "voxelShape must have 5 dimensions [batch, channels, depth, height, width]"
            )
        }
        return try SparseVoxelSampler.sampleFlat(
            points: points,
            origin: origin,
            voxelSize: voxelSize,
            gridShape: Array(voxelShape[2..<5]),
            coords: coords,
            attrs: attrs,
            mode: mode,
            channelCount: voxelShape[1]
        )
    }

    /// Flat variant of ``queryVertexAttributes(mode:)`` returning one packed
    /// `[vertices.count * channels]` buffer.
    public func queryVertexAttributesFlat(
        mode: SparseVoxelSampler.Mode = .trilinear
    ) throws -> [Float] {
        try queryAttributesFlat(at: vertices, mode: mode)
    }
}
