import Foundation

/// Loads files from the `Fixtures/` directory next to the test sources.
///
/// Fixtures are read through `#filePath` rather than a resource bundle so
/// the suite stays deterministic under `xcodebuild test` with no network,
/// no weights, and no live model.
enum FixtureLoader {
    static func data(named name: String) throws -> Data {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures")
            .appendingPathComponent(name)
        return try Data(contentsOf: url)
    }

    static func jsonObject(named name: String) throws -> [String: Any] {
        let data = try data(named: name)
        let object = try JSONSerialization.jsonObject(with: data)
        guard let dictionary = object as? [String: Any] else {
            throw NSError(domain: "FixtureLoader", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "\(name) is not a JSON object"])
        }
        return dictionary
    }
}
