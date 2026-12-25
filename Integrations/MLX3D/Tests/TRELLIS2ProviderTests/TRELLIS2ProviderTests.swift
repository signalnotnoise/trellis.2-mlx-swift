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
        #expect(meshes.first?.vertexColors == nil)
        for faces: [[Int32]] in [[], [[0, 1]], [[0, 0, 1]], [[0, 1, 3]]] {
            source.faces = faces
            #expect(throws: MLX3DProviderError.invalidOutput("trellis2")) {
                try TRELLIS2Provider.geometry(source)
            }
        }
    }
}
