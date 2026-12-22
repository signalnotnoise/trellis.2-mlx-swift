import MLX
import XCTest
@testable import TRELLIS2Runtime

final class SparseStructureDiagnosticsTests: XCTestCase {
    func testDecoderResultFilePreservesLogitsAndCanonicalIndices() throws {
        var values = [Float](repeating: -2, count: 64 * 64 * 64)
        values[0] = 0
        values[(4 * 64 + 6) * 64 + 8] = 0.25
        values[(5 * 64 + 7) * 64 + 9] = 1
        let logits = MLXArray(values, [1, 64, 64, 64, 1])
        let data = try SparseStructureDiagnostics.results(logits: logits)
        let arrays = try loadArrays(data: data)
        XCTAssertEqual(Set(arrays.keys), ["logits", "coords_32", "coords_64"])
        XCTAssertEqual(arrays["logits"]?.shape, logits.shape)
        XCTAssertEqual(arrays["logits"]?.dtype, .float32)
        XCTAssertEqual(arrays["logits"]?.asArray(Float.self), values)
        XCTAssertEqual(arrays["coords_32"]?.shape, [1, 4])
        XCTAssertEqual(arrays["coords_32"]?.asArray(Int32.self), [0, 2, 3, 4])
        XCTAssertEqual(arrays["coords_64"]?.shape, [2, 4])
        XCTAssertEqual(arrays["coords_64"]?.dtype, .int32)
        XCTAssertEqual(arrays["coords_64"]?.asArray(Int32.self), [0, 4, 6, 8, 0, 5, 7, 9])
    }

    func testCoordinateFileMatchesSelectedDecoderGrid() throws {
        var values = [Float](repeating: -1, count: 64 * 64 * 64)
        values[0] = 1
        values[1] = 1
        let logits = MLXArray(values, [1, 64, 64, 64, 1])
        let staged = try loadArrays(data: SparseStructureDiagnostics.results(logits: logits))
        for pipeline in TRELLIS2PipelineType.allCases {
            let side = pipeline.sparseStructureResolution
            let key = "coords_\(side)"
            let grid = try SparseStructureStage.coordinates(logits: logits, resolution: side)
            let data = try SparseStructureDiagnostics.coordinateData(grid, pipeline: pipeline)
            let direct = try loadArrays(data: data)
            XCTAssertEqual(Set(direct.keys), [key])
            XCTAssertEqual(direct[key]?.shape, [side == 32 ? 1 : 2, 4])
            XCTAssertEqual(direct[key]?.dtype, .int32)
            XCTAssertEqual(direct[key]?.asArray(Int32.self), staged[key]?.asArray(Int32.self))
        }
    }

    func testEmptyGridRetainsFourColumns() throws {
        let data = try SparseStructureDiagnostics.results(logits: .zeros([1, 64, 64, 64, 1]))
        let arrays = try loadArrays(data: data)
        XCTAssertEqual(arrays["coords_32"]?.shape, [0, 4])
        XCTAssertEqual(arrays["coords_64"]?.shape, [0, 4])
    }

    func testInvalidConditioningRejectedBeforeFlowLoading() throws {
        let file = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: file) }
        let noise = MLXArray.zeros([1, 16, 16, 16, 8])
        for tokens in [MLXArray.zeros([1, 1024]), .zeros([1, 1024, 1]),
                       .zeros([1, 2, 1024], dtype: .float16), .zeros([2, 1, 1024])] {
            try save(arrays: ["noise": noise, "conditioning": tokens], url: file)
            XCTAssertThrowsError(try SparseStructureDiagnostics.sample(checkpoint: file, input: file)) {
                guard case TRELLIS2Error.invalidConfiguration = $0 else {
                    return XCTFail("Unexpected error: \($0)")
                }
            }
        }
    }

    func testInvalidLatentRejectedBeforeCheckpointAccess() throws {
        let file = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathExtension("safetensors")
        defer { try? FileManager.default.removeItem(at: file) }
        let shape = [1, 16, 16, 16, 8]
        let valid = MLXArray.zeros(shape)
        let cases: [[String: MLXArray]] = [
            ["latent": valid.reshaped([1, 8, 16, 16, 16])],
            ["latent": valid.asType(.float16)],
            ["latent": valid, "extra": valid],
            ["latent": valid + Float.nan],
        ]
        for arrays in cases {
            try save(arrays: arrays, url: file)
            XCTAssertThrowsError(try SparseStructureDiagnostics.decode(checkpoint: file, input: file)) {
                guard case TRELLIS2Error.invalidConfiguration = $0 else {
                    return XCTFail("Unexpected error: \($0)")
                }
            }
        }
    }
}
