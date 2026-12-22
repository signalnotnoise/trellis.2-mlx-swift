import Foundation

/// The PBR attribute layout of an O-Voxel attribute vector.
///
/// Mirrors upstream `pbr_attr_layout` in `Trellis2ImageTo3DPipeline`:
/// `base_color` occupies channels 0..<3, `metallic` 3..<4,
/// `roughness` 4..<5, and `alpha` 5..<6, for 6 channels in total.
public struct PBRAttributeLayout: Equatable, Sendable {
    public var baseColor: Range<Int> { 0..<3 }
    public var metallic: Range<Int> { 3..<4 }
    public var roughness: Range<Int> { 4..<5 }
    public var alpha: Range<Int> { 5..<6 }

    /// Total number of PBR attribute channels.
    public var channelCount: Int { 6 }

    public init() {}

    /// The shared upstream layout.
    public static let upstream = PBRAttributeLayout()
}

/// A plain triangle mesh, mirroring upstream `trellis2.representations.Mesh`.
///
/// Vertices are `[N][3]` Float32 positions and faces are `[M][3]` indices
/// into the vertex array. This is a value type: no GPU or MLX storage.
public struct Mesh: Equatable, Sendable {
    public var vertices: [[Float]]
    public var faces: [[Int32]]
    /// Optional per-vertex attributes, aligned 1:1 with `vertices`.
    public var vertexAttributes: [[Float]]?

    public init(vertices: [[Float]], faces: [[Int32]], vertexAttributes: [[Float]]? = nil) {
        self.vertices = vertices
        self.faces = faces
        self.vertexAttributes = vertexAttributes
    }

    public var vertexCount: Int { vertices.count }
    public var faceCount: Int { faces.count }
}

/// A mesh backed by an O-Voxel grid, mirroring upstream
/// `trellis2.representations.MeshWithVoxel`.
///
/// Upstream stores `origin`, `voxel_size`, sparse `coords` (without the
/// batch column), per-voxel `attrs`, a `voxel_shape` of
/// `[batch, channels, depth, height, width]`, and the PBR `layout`.
public struct MeshWithVoxel: Equatable, Sendable {
    public var vertices: [[Float]]
    public var faces: [[Int32]]
    /// World-space origin of the voxel grid (3 components).
    public var origin: [Float]
    /// Edge length of one voxel in world units.
    public var voxelSize: Float
    /// Sparse voxel coordinates `(x, y, z)`, aligned 1:1 with `attrs`.
    public var coords: [SparseCoordinate]
    /// Per-voxel PBR attributes, 6 channels in ``PBRAttributeLayout`` order.
    public var attrs: [[Float]]
    /// Upstream `voxel_shape`: `[batch, channels, depth, height, width]`.
    public var voxelShape: [Int]
    /// The PBR attribute layout for `attrs`.
    public var layout: PBRAttributeLayout

    public init(
        vertices: [[Float]],
        faces: [[Int32]],
        origin: [Float],
        voxelSize: Float,
        coords: [SparseCoordinate],
        attrs: [[Float]],
        voxelShape: [Int],
        layout: PBRAttributeLayout = .upstream
    ) {
        precondition(origin.count == 3, "origin must have 3 components")
        precondition(coords.count == attrs.count, "coords and attrs must align 1:1")
        self.vertices = vertices
        self.faces = faces
        self.origin = origin
        self.voxelSize = voxelSize
        self.coords = coords
        self.attrs = attrs
        self.voxelShape = voxelShape
        self.layout = layout
    }

    /// The plain mesh portion of this value.
    public var mesh: Mesh { Mesh(vertices: vertices, faces: faces) }

    /// World-space centre of the voxel at `index`, mirroring upstream
    /// `Voxel.position`: `(coord + 0.5) * voxel_size + origin`.
    public func voxelCentre(at index: Int) -> [Float] {
        let coord = coords[index]
        return [
            (Float(coord.x) + 0.5) * voxelSize + origin[0],
            (Float(coord.y) + 0.5) * voxelSize + origin[1],
            (Float(coord.z) + 0.5) * voxelSize + origin[2],
        ]
    }
}
