import XCTest
@testable import TRELLIS2Runtime

final class SparseTensorTests: XCTestCase {
    private func coord(_ batch: Int32, _ x: Int32, _ y: Int32, _ z: Int32) -> SparseCoordinate {
        SparseCoordinate(batch: batch, x: x, y: y, z: z)
    }

    func testInitSortsCoordinatesCanonically() {
        let tensor = SparseTensor(coordinates: [
            coord(0, 1, 0, 0),
            coord(1, 0, 0, 0),
            coord(0, 0, 1, 0),
            coord(0, 0, 0, 2),
            coord(0, 0, 0, 1),
        ])
        XCTAssertEqual(tensor.coordinates, [
            coord(0, 0, 0, 1),
            coord(0, 0, 0, 2),
            coord(0, 0, 1, 0),
            coord(0, 1, 0, 0),
            coord(1, 0, 0, 0),
        ])
        XCTAssertTrue(SparseTensor.isCanonical(tensor.coordinates))
    }

    func testInitDeduplicatesKeepingFirstFeatureRow() {
        let tensor = SparseTensor(
            coordinates: [coord(0, 2, 2, 2), coord(0, 1, 1, 1), coord(0, 2, 2, 2)],
            features: [[9], [1], [8]]
        )
        XCTAssertEqual(tensor.count, 2)
        XCTAssertEqual(tensor.coordinates, [coord(0, 1, 1, 1), coord(0, 2, 2, 2)])
        XCTAssertEqual(tensor.features, [[1], [9]])
    }

    func testIsCanonicalRejectsUnsortedAndDuplicated() {
        XCTAssertFalse(SparseTensor.isCanonical([coord(0, 1, 0, 0), coord(0, 0, 0, 0)]))
        XCTAssertFalse(SparseTensor.isCanonical([coord(0, 0, 0, 0), coord(0, 0, 0, 0)]))
        XCTAssertTrue(SparseTensor.isCanonical([]))
        XCTAssertTrue(SparseTensor.isCanonical([coord(0, 0, 0, 0)]))
    }

    func testCoordinateOrderingIsLexicographic() {
        XCTAssertLessThan(coord(0, 9, 9, 9), coord(1, 0, 0, 0))
        XCTAssertLessThan(coord(0, 0, 0, 9), coord(0, 0, 1, 0))
        XCTAssertLessThan(coord(0, 0, 1, 0), coord(0, 1, 0, 0))
    }

    func testEmptyTensor() {
        let tensor = SparseTensor(coordinates: [])
        XCTAssertEqual(tensor.count, 0)
        XCTAssertNil(tensor.features)
    }
}
