import CoreGraphics
import Foundation
import MLX3DRuntime
import Testing
import TRELLIS2Runtime
@testable import TRELLIS2Provider

struct TRELLIS2ProviderTests {
    @Test func sessionRoutesSingleImages() async throws {
        let session = MLX3DSession()
        try await session.register(TRELLIS2Provider.self)
        let descriptor = TRELLIS2Provider.descriptor
        let providers = await session.availableProviders
        #expect(providers.contains(descriptor))
        #expect(descriptor.capabilities == [.imageToMesh])
        #expect(!descriptor.supportsBatching && !descriptor.supportsPartialResults)

        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let key = MLX3DProviderKey(id: descriptor.id, bundleURL: root)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("weights"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let manifest = BundleManifest(
            formatVersion: 1, package: "TRELLIS2", models: BundleManifest.requiredModels)
        try JSONEncoder().encode(manifest).write(to: root.appendingPathComponent("manifest.json"))
        for entry in manifest.models {
            try Data().write(to: root.appendingPathComponent(entry.file))
        }
        try await session.load(provider: key)
        let context = try #require(CGContext(data: nil, width: 2, height: 2, bitsPerComponent: 8,
                                             bytesPerRow: 8, space: CGColorSpaceCreateDeviceRGB(),
                                             bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 1, height: 1))
        let input = MLX3DImageInput.cgImage(try #require(context.makeImage()))
        await #expect(throws: TRELLIS2Error.missingCheckpoint(stem: "dinov3-vitl16-pretrain-lvd1689m")) {
            try await session.generate(.imageToMesh(input), using: key)
        }
        let dummyDino = root.appendingPathComponent("dino.safetensors")
        let extraDino = root.appendingPathComponent("extra.safetensors")
        try Data().write(to: dummyDino)
        try Data().write(to: extraDino)
        let multiAuxKey = MLX3DProviderKey(
            id: descriptor.id, bundleURL: root, auxiliaryURLs: [dummyDino, extraDino]
        )
        await #expect(throws: MLX3DProviderError.incompatibleOptions(descriptor.id)) {
            try await session.load(provider: multiAuxKey)
        }
        let dinoKey = MLX3DProviderKey(
            id: descriptor.id, bundleURL: root, auxiliaryURLs: [dummyDino]
        )
        try await session.load(provider: dinoKey)
        do {
            _ = try await session.generate(.imageToMesh(input), using: dinoKey)
            Issue.record("Expected incompatibleWeights on empty dummy checkpoint")
        } catch let error as TRELLIS2Error {
            guard case .incompatibleWeights = error else {
                Issue.record("Expected incompatibleWeights, got \(error)")
                return
            }
        }
        await session.unload(provider: dinoKey)
        await #expect(throws: MLX3DProviderError.incompatibleOptions(descriptor.id)) {
            try await session.generate(.imageToMesh(input, options: .custom(1)), using: key)
        }
        let trellisOptions = TRELLIS2GenerationOptions(pipelineType: .resolution512, seed: 7)
        #expect(trellisOptions.configuration.pipelineType == .resolution512)
        #expect(trellisOptions.configuration.seed == 7)
        #expect(TRELLIS2GenerationOptions().configuration == TRELLIS2Configuration.upstreamDefault)
        await #expect(throws: TRELLIS2Error.missingCheckpoint(stem: "dinov3-vitl16-pretrain-lvd1689m")) {
            try await session.generate(
                .imageToMesh(input, options: .custom(trellisOptions)), using: key)
        }
        await #expect(throws: MLX3DProviderError.incompatibleOptions(descriptor.id)) {
            try await session.generate(.imageToMesh(input, batchSize: 2), using: key)
        }
        let unreadable = root.appendingPathComponent("manifest.json")
        await #expect(throws: MLX3DRuntimeError.imageUnreadable(unreadable.path)) {
            try await session.generate(.imageToMesh(.file(unreadable)), using: key)
        }
        await #expect(throws: MLX3DProviderError.unsupportedRequest(descriptor.id, .textToMesh)) {
            try await session.generate(.textToMesh("test"), using: key)
        }
        await session.unload(provider: key)
    }

    @Test func geometryPreservesTriangleOrderAndRejectsMalformedData() throws {
        var source = MeshWithVoxel(
            vertices: [[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces: [[2, 1, 0]],
            origin: [0, 0, 0], voxelSize: 1, coords: [], attrs: [], voxelShape: [1, 6, 1, 1, 1])
        guard case .meshes(let meshes) = try TRELLIS2Provider.geometry(source) else {
            Issue.record("Expected mesh output")
            return
        }
        #expect(meshes.count == 1)
        #expect(meshes.first?.positions == [0, 0, 0, 1, 0, 0, 0, 1, 0])
        #expect(meshes.first?.faces == [2, 1, 0])
        // No voxel attributes: geometry-only fallback stays colorless.
        #expect(meshes.first?.vertexColors == nil)
        #expect(meshes.first?.pbr == nil)
        for faces: [[Int32]] in [[], [[0, 1]], [[0, 0, 1]], [[0, 1, 3]]] {
            source.faces = faces
            #expect(throws: MLX3DProviderError.invalidOutput("trellis2")) {
                try TRELLIS2Provider.geometry(source)
            }
        }
    }

    @Test func geometrySamplesPBRAttributesAtNativeVertices() throws {
        // 4 occupied voxels, 3 mesh vertices (counts intentionally differ):
        // vertex 0 sits exactly on voxel (1,1,1), vertex 1 at the midpoint
        // between (1,1,1) and (2,1,1), vertex 2 outside all occupied cells.
        let center = { (x: Float, y: Float, z: Float) -> [Float] in
            [-0.5 + (x + 0.5) / 8, -0.5 + (y + 0.5) / 8, -0.5 + (z + 0.5) / 8]
        }
        let source = MeshWithVoxel(
            vertices: [
                center(1, 1, 1),
                [-0.5 + 2.0 / 8, -0.5 + 1.5 / 8, -0.5 + 1.5 / 8],
                [0.4, 0.4, 0.4],
            ],
            faces: [[0, 2, 1]],
            origin: [-0.5, -0.5, -0.5],
            voxelSize: 1.0 / 8.0,
            coords: [
                SparseCoordinate(batch: 0, x: 1, y: 1, z: 1),
                SparseCoordinate(batch: 0, x: 2, y: 1, z: 1),
                SparseCoordinate(batch: 0, x: 1, y: 2, z: 1),
                SparseCoordinate(batch: 0, x: 1, y: 1, z: 2),
            ],
            attrs: [
                [1.2, -0.1, 0.5, 0.25, 0.75, 1.4],
                [0.0, 1.0, 0.0, 0.5, 0.5, 0.6],
                [0.2, 0.2, 0.2, 0.1, 0.9, 1.0],
                [0.9, 0.9, 0.9, 0.9, 0.1, 0.2],
            ],
            voxelShape: [1, 6, 8, 8, 8]
        )

        let output = try TRELLIS2Provider.geometry(source)
        guard case .meshes(let meshes) = output, let mesh = meshes.first else {
            Issue.record("expected meshes output")
            return
        }
        // Positions stay in native Z-up coordinates, untouched.
        #expect(mesh.positions == source.vertices.flatMap { $0 })
        #expect(mesh.faces == [0, 2, 1])

        func expectClose(_ actual: [Float]?, _ expected: [Float]) {
            #expect(actual?.count == expected.count)
            for (a, e) in zip(actual ?? [], expected) {
                #expect(abs(a - e) < 1e-6)
            }
        }
        // Vertex 0: exact voxel values clamped to [0, 1].
        // Vertex 1: trilinear midpoint of voxels 0 and 1 (raw-space mix, then clamped).
        // Vertex 2: no occupied support, all zeros.
        expectClose(mesh.vertexColors, [
            1.0, 0.0, 0.5,
            0.6, 0.45, 0.25,
            0.0, 0.0, 0.0,
        ])
        let pbr = try #require(mesh.pbr)
        #expect(pbr.materials.count == 1)
        #expect(pbr.materials.first?.alphaMode == .blend)
        expectClose(pbr.metallic, [0.25, 0.375, 0.0])
        expectClose(pbr.roughness, [0.75, 0.625, 0.0])
        expectClose(pbr.opacity, [1.0, 1.0, 0.0])
        #expect(throws: Never.self) { try mesh.validatePBR() }
    }

    @Test func geometryRejectsMalformedAttributeGrid() throws {
        var source = MeshWithVoxel(
            vertices: [[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces: [[0, 1, 2]],
            origin: [0, 0, 0], voxelSize: 1,
            coords: [SparseCoordinate(batch: 0, x: 0, y: 0, z: 0)],
            attrs: [[1, 0, 0, 0, 1, 1]],
            voxelShape: [1, 6, 4]
        )
        #expect(throws: MLX3DProviderError.invalidOutput("trellis2")) {
            try TRELLIS2Provider.geometry(source)
        }
        // Attribute rows with the wrong channel count are invalid too.
        source.voxelShape = [1, 3, 4, 4, 4]
        #expect(throws: MLX3DProviderError.invalidOutput("trellis2")) {
            try TRELLIS2Provider.geometry(source)
        }
    }

    @Test func generationForwardsRuntimeProgressBeforeFailing() async throws {
        let session = MLX3DSession()
        try await session.register(TRELLIS2Provider.self)
        let descriptor = TRELLIS2Provider.descriptor
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("weights"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let manifest = BundleManifest(
            formatVersion: 1, package: "TRELLIS2", models: BundleManifest.requiredModels)
        try JSONEncoder().encode(manifest).write(to: root.appendingPathComponent("manifest.json"))
        for entry in manifest.models {
            try Data().write(to: root.appendingPathComponent(entry.file))
        }
        let dino = root.appendingPathComponent("dino.safetensors")
        try Data().write(to: dino)
        let key = MLX3DProviderKey(
            id: descriptor.id, bundleURL: root, auxiliaryURLs: [dino]
        )
        try await session.load(provider: key)
        let context = try #require(CGContext(data: nil, width: 2, height: 2, bitsPerComponent: 8,
                                             bytesPerRow: 8, space: CGColorSpaceCreateDeviceRGB(),
                                             bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 1, height: 1))
        let input = MLX3DImageInput.cgImage(try #require(context.makeImage()))

        final class EventLog: @unchecked Sendable {
            var events: [MLX3DGenerationEvent] = []
        }
        let log = EventLog()
        do {
            _ = try await session.generate(
                .imageToMesh(input),
                using: key,
                progress: { log.events.append($0) }
            )
            Issue.record("empty DINOv3 checkpoint must fail generation")
        } catch {
            // Any generation failure is fine; progress must have started first.
        }
        #expect(log.events.first?.phase == "conditioning")
        #expect(log.events.first?.step == 0)
        #expect(log.events.first?.totalSteps == 2)
        await session.unload(provider: key)
    }

    /// Scale guard for the provider conversion tail (flatten, trilinear
    /// sampling, channel split, `validatePBR`) on a 128³ shell fixture.
    @Test func geometryPerformanceAtScale() throws {
        let resolution = 128
        var coords: [SparseCoordinate] = []
        var vertices: [[Float]] = []
        let voxelSize = Float(1) / Float(resolution)
        for x in 0..<resolution {
            for y in 0..<resolution {
                for z in 0..<resolution
                where x == 0 || y == 0 || z == 0
                    || x == resolution - 1 || y == resolution - 1 || z == resolution - 1 {
                    coords.append(SparseCoordinate(batch: 0, x: Int32(x), y: Int32(y), z: Int32(z)))
                    vertices.append([
                        -0.5 + (Float(x) + 0.5) * voxelSize,
                        -0.5 + (Float(y) + 0.5) * voxelSize,
                        -0.5 + (Float(z) + 0.5) * voxelSize,
                    ])
                }
            }
        }
        let attrs: [[Float]] = coords.enumerated().map { index, _ in
            [Float(index % 97) / 97, 0.25, 0.75, 0.1, 0.9, 1]
        }
        let faces: [[Int32]] = (0..<(vertices.count - 2)).map {
            [Int32($0), Int32($0 + 1), Int32($0 + 2)]
        }
        let mesh = MeshWithVoxel(
            vertices: vertices, faces: faces,
            origin: [-0.5, -0.5, -0.5], voxelSize: voxelSize,
            coords: coords, attrs: attrs,
            voxelShape: [1, 6, resolution, resolution, resolution],
            layout: .upstream
        )
        let legacyStart = Date()
        let legacyPositions = vertices.flatMap { $0 }
        let legacyElapsed = Date().timeIntervalSince(legacyStart)
        let fastStart = Date()
        let fastPositions = TRELLIS2Provider.flattenRows3(vertices)
        let fastElapsed = Date().timeIntervalSince(fastStart)
        #expect(fastPositions == legacyPositions)
        print("FlattenPerf rows=\(vertices.count) flatMap=\(legacyElapsed)s bulkCopy=\(fastElapsed)s")

        let start = Date()
        let output = try TRELLIS2Provider.geometry(mesh)
        let geometryElapsed = Date().timeIntervalSince(start)
        guard case let .meshes(meshes) = output, let converted = meshes.first else {
            Issue.record("expected mesh output")
            return
        }
        let validateStart = Date()
        try converted.validatePBR()
        let validateElapsed = Date().timeIntervalSince(validateStart)
        print("ProviderGeometryPerf verts=\(vertices.count) faces=\(faces.count) geometry=\(geometryElapsed)s validatePBR=\(validateElapsed)s")
        #expect(geometryElapsed < 120)
    }
}
