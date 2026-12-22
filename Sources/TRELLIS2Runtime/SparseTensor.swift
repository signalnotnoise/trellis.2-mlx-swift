import Foundation

/// One sparse voxel coordinate: `(batch, x, y, z)`.
///
/// This mirrors the layout of upstream `trellis2.modules.sparse.SparseTensor`
/// coordinates, whose first column is the batch index and whose remaining
/// columns are the voxel's `(x, y, z)` position. Ordering is lexicographic
/// by `(batch, x, y, z)`, which is the canonical order used throughout this
/// package. This file is pure Swift and has no MLX dependency.
public struct SparseCoordinate: Hashable, Codable, Sendable, Comparable {
    public var batch: Int32
    public var x: Int32
    public var y: Int32
    public var z: Int32

    public init(batch: Int32, x: Int32, y: Int32, z: Int32) {
        self.batch = batch
        self.x = x
        self.y = y
        self.z = z
    }

    public static func < (lhs: SparseCoordinate, rhs: SparseCoordinate) -> Bool {
        if lhs.batch != rhs.batch { return lhs.batch < rhs.batch }
        if lhs.x != rhs.x { return lhs.x < rhs.x }
        if lhs.y != rhs.y { return lhs.y < rhs.y }
        return lhs.z < rhs.z
    }
}

/// A pure-Swift sparse tensor: canonical coordinates plus optional
/// per-coordinate feature rows.
///
/// Invariant: `coordinates` is always sorted lexicographically and free of
/// duplicates. Both initializers enforce the invariant; when duplicates are
/// present, the first occurrence (in the caller's order, after a stable
/// sort) wins and its feature row is kept.
public struct SparseTensor: Equatable, Sendable {
    /// Canonical (sorted, deduplicated) coordinates.
    public private(set) var coordinates: [SparseCoordinate]
    /// Feature rows aligned 1:1 with `coordinates`, when features are carried.
    public private(set) var features: [[Float]]?

    /// Number of sparse elements.
    public var count: Int { coordinates.count }

    /// Creates a sparse tensor from coordinates only, canonicalizing them.
    public init(coordinates: [SparseCoordinate]) {
        let canonical = Self.canonicalize(coordinates: coordinates, features: nil)
        self.coordinates = canonical.coordinates
        self.features = nil
    }

    /// Creates a sparse tensor from coordinates and aligned feature rows.
    ///
    /// - Precondition: `features.count == coordinates.count`.
    public init(coordinates: [SparseCoordinate], features: [[Float]]) {
        precondition(features.count == coordinates.count,
                     "features must align 1:1 with coordinates")
        let canonical = Self.canonicalize(coordinates: coordinates, features: features)
        self.coordinates = canonical.coordinates
        self.features = canonical.features
    }

    /// Returns true when `coordinates` is already in canonical order
    /// (strictly increasing, hence duplicate-free).
    public static func isCanonical(_ coordinates: [SparseCoordinate]) -> Bool {
        for index in 1..<max(coordinates.count, 1) where coordinates[index - 1] >= coordinates[index] {
            return false
        }
        return true
    }

    private static func canonicalize(
        coordinates: [SparseCoordinate],
        features: [[Float]]?
    ) -> (coordinates: [SparseCoordinate], features: [[Float]]?) {
        // Stable sort by coordinate, keeping the original index so the
        // first occurrence of a duplicate can win deterministically.
        let order = coordinates.indices.sorted { lhs, rhs in
            if coordinates[lhs] != coordinates[rhs] {
                return coordinates[lhs] < coordinates[rhs]
            }
            return lhs < rhs
        }
        var outCoordinates: [SparseCoordinate] = []
        var outFeatures: [[Float]]? = features == nil ? nil : []
        outCoordinates.reserveCapacity(coordinates.count)
        for index in order {
            let coordinate = coordinates[index]
            if outCoordinates.last == coordinate { continue }
            outCoordinates.append(coordinate)
            if features != nil { outFeatures?.append(features![index]) }
        }
        return (outCoordinates, outFeatures)
    }
}
