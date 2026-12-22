import XCTest
@testable import TRELLIS2Runtime

final class FlowEulerSamplerTests: XCTestCase {
    func testScheduleEndpointsAndCount() {
        for rescaleT in [5.0, 3.0, 1.0] {
            let sequence = FlowEulerSampler.rescaledTimesteps(steps: 12, rescaleT: rescaleT)
            XCTAssertEqual(sequence.count, 13)
            XCTAssertEqual(sequence.first, 1.0)
            XCTAssertEqual(sequence.last, 0.0)
        }
    }

    func testScheduleIsStrictlyDecreasing() {
        let sequence = FlowEulerSampler.rescaledTimesteps(steps: 12, rescaleT: 5.0)
        for index in 1..<sequence.count {
            XCTAssertLessThan(sequence[index], sequence[index - 1], "index \(index)")
        }
    }

    func testRescaleT1IsLinearSpacing() {
        let sequence = FlowEulerSampler.rescaledTimesteps(steps: 4, rescaleT: 1.0)
        XCTAssertEqual(sequence, [1.0, 0.75, 0.5, 0.25, 0.0])
    }

    func testRescaleWarpMatchesUpstreamFormula() {
        // Upstream: t' = rescale_t * t / (1 + (rescale_t - 1) * t).
        // For steps = 2, rescale_t = 5: raw t = [1, 0.5, 0] -> [1, 5/6, 0].
        let sequence = FlowEulerSampler.rescaledTimesteps(steps: 2, rescaleT: 5.0)
        XCTAssertEqual(sequence[0], 1.0, accuracy: 1e-12)
        XCTAssertEqual(sequence[1], 5.0 / 6.0, accuracy: 1e-12)
        XCTAssertEqual(sequence[2], 0.0, accuracy: 1e-12)
    }

    func testTimestepPairsCoverSchedule() {
        let pairs = FlowEulerSampler.timestepPairs(steps: 12, rescaleT: 3.0)
        XCTAssertEqual(pairs.count, 12)
        XCTAssertEqual(pairs.first?.t, 1.0)
        XCTAssertEqual(pairs.last?.tPrev, 0.0)
        for index in 1..<pairs.count {
            XCTAssertEqual(pairs[index].t, pairs[index - 1].tPrev)
        }
    }

    func testGuidanceIntervalPredicateIsInclusive() {
        let sparse = SamplerParameters.sparseStructure // interval 0.6...1.0
        XCTAssertTrue(FlowEulerSampler.guidanceApplies(at: 0.6, parameters: sparse))
        XCTAssertTrue(FlowEulerSampler.guidanceApplies(at: 1.0, parameters: sparse))
        XCTAssertTrue(FlowEulerSampler.guidanceApplies(at: 0.8, parameters: sparse))
        XCTAssertFalse(FlowEulerSampler.guidanceApplies(at: 0.59, parameters: sparse))
        XCTAssertFalse(FlowEulerSampler.guidanceApplies(at: 0.0, parameters: sparse))

        let tex = SamplerParameters.texSLat // interval 0.6...0.9
        XCTAssertTrue(FlowEulerSampler.guidanceApplies(at: 0.9, parameters: tex))
        XCTAssertFalse(FlowEulerSampler.guidanceApplies(at: 0.95, parameters: tex))
    }

    func testEffectiveGuidanceStrengthFallsBackToOneOutsideInterval() {
        let sparse = SamplerParameters.sparseStructure
        XCTAssertEqual(FlowEulerSampler.effectiveGuidanceStrength(at: 0.8, parameters: sparse), 7.5)
        XCTAssertEqual(FlowEulerSampler.effectiveGuidanceStrength(at: 0.3, parameters: sparse), 1.0)
    }

    func testEulerStepMatchesUpstreamUpdate() {
        // x_prev = x_t - (t - t_prev) * v
        let result = FlowEulerSampler.eulerStep(x: [1.0, 2.0], velocity: [0.5, -1.0], t: 0.8, tPrev: 0.6)
        XCTAssertEqual(result[0], 0.9, accuracy: 1e-12)
        XCTAssertEqual(result[1], 2.2, accuracy: 1e-12)
    }
}
