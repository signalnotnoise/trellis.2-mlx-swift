import MLX
import XCTest
@testable import TRELLIS2Runtime

final class MLXFlowEulerSamplerTests: XCTestCase {
    func testPerSampleCleanPredictionRescaling() throws {
        let p = SamplerParameters(steps: 2, guidanceStrength: 2, guidanceRescale: 0.7,
                                  guidanceInterval: 0...1, rescaleT: 1, sigmaMin: 0.1)
        let shape = [2, 2, 2]
        let noise = MLXArray([Float(1), 2, 3, 4, 4, -1, 2, 0], shape)
        let positive = MLXArray([Float(2), 1, 0, 3, 0, -1, 1, 3], shape)
        let negative = MLXArray([Float(1), 0, -1, 0, 2, 1, 1, -1], shape)
        let result = try MLXFlowEulerSampler.sample(noise: noise, parameters: p) { _, time, branch in
            XCTAssertEqual(time.shape, [2])
            return (branch == .positive ? positive : negative).asType(.bfloat16)
        }
        // Independent NumPy float64 reference, reducing both non-batch axes.
        let expected: [Float] = [-1.68917868, 0.02960203, 1.74838274, -1.64477563,
                                 4.05673653, 1.27127620, 0.72239093, -4.57092066]
        XCTAssertEqual(result.shape, shape)
        XCTAssertEqual(result.dtype, .float32)
        for (actual, reference) in zip(result.asArray(Float.self), expected) {
            XCTAssertEqual(actual, reference, accuracy: 0.00001)
        }
    }

    func testRestartPreservesEveryRemainingStateAndGuidanceBranch() throws {
        let p = SamplerParameters.sparseStructure
        let noise = MLXArray([Float(-1), 2, 0.5, -3], [1, 4])
        func run(_ start: MLXArray, after count: Int) throws -> [[Float]] {
            var states: [MLXArray] = []
            _ = try MLXFlowEulerSampler.sample(
                noise: start, parameters: p, completedSteps: count, onStep: { states.append($0) }
            ) { state, time, branch in
                let strength: Float = branch == .positive ? 0.25 : -0.1
                return state * strength + time * Float(0.0001)
            }
            return states.map { $0.asArray(Float.self) }
        }
        let full = try run(noise, after: 0)
        XCTAssertEqual(full.count, p.steps)
        for count in 1..<p.steps {
            let start = MLXArray(full[count - 1], noise.shape)
            XCTAssertEqual(try run(start, after: count), Array(full.dropFirst(count)))
        }
        for count in [-1, p.steps, Int.max] {
            XCTAssertThrowsError(try run(noise, after: count))
        }
    }

    func testIntervalAndWarpedModelTime() throws {
        let p = SamplerParameters(steps: 2, guidanceStrength: 3, guidanceRescale: 0,
                                  guidanceInterval: 0.9...1, rescaleT: 3)
        var times: [Float] = []
        var branches: [MLXFlowEulerSampler.Branch] = []
        let noise = MLXArray.zeros([1, 2], dtype: .float16)
        let result = try MLXFlowEulerSampler.sample(noise: noise, parameters: p) { state, time, branch in
            XCTAssertEqual(state.dtype, .float32)
            XCTAssertEqual(time.dtype, .float32)
            times += time.asArray(Float.self)
            branches.append(branch)
            return MLXArray.ones(state.shape) * (branch == .positive ? Float(2) : Float(1))
        }
        XCTAssertEqual(times, [1000, 1000, 750])
        XCTAssertEqual(branches, [.positive, .negative, .positive])
        XCTAssertEqual(result.asArray(Float.self), [-2.5, -2.5])
    }

    func testTraceContainsOnlyCompletedEulerStates() throws {
        let p = SamplerParameters(steps: 2, guidanceStrength: 3, guidanceRescale: 0,
                                  guidanceInterval: 0.9...1, rescaleT: 3)
        let noise = MLXArray.zeros([1, 2], dtype: .float16)
        var states: [MLXArray] = []
        let final = try MLXFlowEulerSampler.sample(noise: noise, parameters: p, onStep: {
            states.append($0)
        }) { state, _, branch in
            MLXArray.ones(state.shape) * (branch == .positive ? Float(2) : Float(1))
        }
        let trace = stacked(states, axis: 0)
        XCTAssertEqual(trace.shape, [2, 1, 2])
        XCTAssertEqual(trace.dtype, .float32)
        XCTAssertEqual(trace.asArray(Float.self), [-1, -1, -2.5, -2.5])
        XCTAssertEqual(states.last?.asArray(Float.self), final.asArray(Float.self))
    }

    func testZeroStrengthOnlyRequestsNegativeBranch() throws {
        var p = SamplerParameters.sparseStructure
        p.guidanceInterval = 0...1
        p.guidanceStrength = 0
        var calls = 0
        let result = try MLXFlowEulerSampler.sample(noise: MLXArray.zeros([1, 2]), parameters: p) {
            state, _, branch in
            XCTAssertEqual(branch, .negative)
            calls += 1
            return MLXArray.ones(state.shape)
        }
        XCTAssertEqual(calls, p.steps)
        XCTAssertEqual(result.asArray(Float.self).first ?? 0, -1, accuracy: 0.00001)
    }

    func testPopulationStdDegreesOfFreedomMatchesVarLenRescaling() throws {
        let p = SamplerParameters(steps: 1, guidanceStrength: 2, guidanceRescale: 0.5,
                                  guidanceInterval: 0...1, rescaleT: 1, sigmaMin: 0.1)
        let shape = [1, 1, 4]
        let noiseValues: [Float] = [1, 2, 3, 4]
        let posValues: [Float] = [2, 1, 0, 3]
        let negValues: [Float] = [1, 0, -1, 0]
        let result = try MLXFlowEulerSampler.sample(
            noise: MLXArray(noiseValues, shape), parameters: p, stdDegreesOfFreedom: 0
        ) { _, _, branch in
            MLXArray(branch == .positive ? posValues : negValues, shape)
        }
        func popStd(_ xs: [Double]) -> Double {
            let mean = xs.reduce(0, +) / Double(xs.count)
            return sqrt(xs.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(xs.count))
        }
        let base = noiseValues.map { 0.9 * Double($0) }
        let ref = zip(base, posValues).map { $0 - Double($1) }
        let clean = zip(base, zip(posValues, negValues)).map { b, pair in
            b - (2 * Double(pair.0) - Double(pair.1))
        }
        let ratio = popStd(ref) / popStd(clean)
        let expected = zip(noiseValues, zip(base, clean)).map { x, pair in
            let adjusted = 0.5 * (pair.1 * ratio) + 0.5 * pair.1
            return Float(Double(x) - (pair.0 - adjusted))
        }
        XCTAssertEqual(result.shape, shape)
        XCTAssertEqual(result.dtype, .float32)
        for (actual, want) in zip(result.asArray(Float.self), expected) {
            XCTAssertEqual(actual, want, accuracy: 0.00001)
        }
    }

    func testInvalidScheduleShapeAndNonfinitePrediction() {
        let noise = MLXArray.zeros([1, 2])
        var p = SamplerParameters.sparseStructure
        p.steps = 0
        XCTAssertThrowsError(try MLXFlowEulerSampler.sample(noise: noise, parameters: p) { _, _, _ in
            XCTFail("Invalid schedule reached model")
            return noise
        })
        p.steps = 1
        XCTAssertThrowsError(try MLXFlowEulerSampler.sample(noise: noise, parameters: p) { _, _, _ in
            MLXArray.zeros([2])
        })
        XCTAssertThrowsError(try MLXFlowEulerSampler.sample(noise: noise, parameters: p) { _, _, _ in
            MLXArray([Float.nan, 1], [1, 2])
        })
    }
}
