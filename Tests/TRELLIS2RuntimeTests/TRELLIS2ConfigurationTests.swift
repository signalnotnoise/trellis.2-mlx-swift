import XCTest
@testable import TRELLIS2Runtime

final class TRELLIS2ConfigurationTests: XCTestCase {
    func testSparseStructureSamplerPresetMatchesUpstream() {
        let params = SamplerParameters.sparseStructure
        XCTAssertEqual(params.steps, 12)
        XCTAssertEqual(params.guidanceStrength, 7.5)
        XCTAssertEqual(params.guidanceRescale, 0.7)
        XCTAssertEqual(params.guidanceInterval, 0.6...1.0)
        XCTAssertEqual(params.rescaleT, 5.0)
        XCTAssertEqual(params.sigmaMin, 1e-5)
    }

    func testShapeSLatSamplerPresetMatchesUpstream() {
        let params = SamplerParameters.shapeSLat
        XCTAssertEqual(params.steps, 12)
        XCTAssertEqual(params.guidanceStrength, 7.5)
        XCTAssertEqual(params.guidanceRescale, 0.5)
        XCTAssertEqual(params.guidanceInterval, 0.6...1.0)
        XCTAssertEqual(params.rescaleT, 3.0)
        XCTAssertEqual(params.sigmaMin, 1e-5)
    }

    func testTexSLatSamplerPresetMatchesUpstream() {
        let params = SamplerParameters.texSLat
        XCTAssertEqual(params.steps, 12)
        XCTAssertEqual(params.guidanceStrength, 1.0)
        XCTAssertEqual(params.guidanceRescale, 0.0)
        XCTAssertEqual(params.guidanceInterval, 0.6...0.9)
        XCTAssertEqual(params.rescaleT, 3.0)
        XCTAssertEqual(params.sigmaMin, 1e-5)
    }

    func testPipelineTypeRawValuesMatchUpstreamStrings() {
        XCTAssertEqual(TRELLIS2PipelineType.resolution512.rawValue, "512")
        XCTAssertEqual(TRELLIS2PipelineType.resolution1024.rawValue, "1024")
        XCTAssertEqual(TRELLIS2PipelineType.cascade1024.rawValue, "1024_cascade")
        XCTAssertEqual(TRELLIS2PipelineType.cascade1536.rawValue, "1536_cascade")
        XCTAssertEqual(TRELLIS2PipelineType.default, .cascade1024)
    }

    func testSparseStructureResolutionsMatchUpstreamRun() {
        XCTAssertEqual(TRELLIS2PipelineType.resolution512.sparseStructureResolution, 32)
        XCTAssertEqual(TRELLIS2PipelineType.resolution1024.sparseStructureResolution, 64)
        XCTAssertEqual(TRELLIS2PipelineType.cascade1024.sparseStructureResolution, 32)
        XCTAssertEqual(TRELLIS2PipelineType.cascade1536.sparseStructureResolution, 32)
    }

    func testNormalizationVectorsMatchFixture() throws {
        let fixture = try FixtureLoader.jsonObject(named: "normalization.json")
        for (key, normalization) in [("shape_slat", SLatNormalization.shape), ("tex_slat", SLatNormalization.tex)] {
            let block = try XCTUnwrap(fixture[key] as? [String: Any], key)
            let mean = try XCTUnwrap(block["mean"] as? [Double], "\(key).mean")
            let std = try XCTUnwrap(block["std"] as? [Double], "\(key).std")
            XCTAssertEqual(mean.count, 32)
            XCTAssertEqual(std.count, 32)
            for channel in 0..<32 {
                XCTAssertEqual(Double(normalization.mean[channel]), mean[channel], accuracy: 1e-6,
                               "\(key) mean[\(channel)]")
                XCTAssertEqual(Double(normalization.std[channel]), std[channel], accuracy: 1e-6,
                               "\(key) std[\(channel)]")
            }
        }
    }

    func testNormalizationRoundTrip() {
        for normalization in [SLatNormalization.shape, SLatNormalization.tex] {
            let values = (0..<32).map { Float($0) * 0.25 - 4 }
            let roundTripped = normalization.denormalize(normalization.normalize(values))
            for (original, restored) in zip(values, roundTripped) {
                XCTAssertEqual(original, restored, accuracy: 1e-4)
            }
        }
    }

    func testUpstreamDefaultConfiguration() {
        let config = TRELLIS2Configuration.upstreamDefault
        XCTAssertEqual(config.pipelineType, .cascade1024)
        XCTAssertEqual(config.seed, 42)
        XCTAssertEqual(config.maxNumTokens, 49152)
        XCTAssertEqual(config.sparseStructureSampler, .sparseStructure)
        XCTAssertEqual(config.shapeSLatSampler, .shapeSLat)
        XCTAssertEqual(config.texSLatSampler, .texSLat)
    }
}
