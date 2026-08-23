#include "diagnostics.h"

#include <algorithm>
#include <charconv>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

bool Expect(bool condition, std::string_view description) {
    if (!condition) {
        std::cerr << "FAILED: " << description << std::endl;
    }
    return condition;
}

diagnostics::EnvironmentReader Environment(std::map<std::string, std::string> values) {
    return [values = std::move(values)](std::string_view name) -> std::optional<std::string> {
        const auto value = values.find(std::string(name));
        return value == values.end() ? std::nullopt : std::optional<std::string>(value->second);
    };
}

bool HasStage(const std::vector<std::string>& records, std::string_view stage) {
    const std::string needle = " stage=" + std::string(stage) + " ";
    return std::any_of(records.begin(), records.end(), [&needle](const std::string& record) {
        return record.find(needle) != std::string::npos;
    });
}

std::size_t CountStage(const std::vector<std::string>& records, std::string_view stage) {
    return static_cast<std::size_t>(std::count_if(records.begin(), records.end(), [stage](const std::string& record) {
        return record.find(" stage=" + std::string(stage) + " ") != std::string::npos;
    }));
}

std::int64_t ElapsedMilliseconds(const std::string& record) {
    constexpr std::string_view kPrefix = " elapsed_ms=";
    const std::size_t start = record.find(kPrefix);
    if (start == std::string::npos) {
        return -1;
    }

    std::int64_t elapsed = -1;
    const char* valueStart = record.data() + start + kPrefix.size();
    const char* valueEnd = record.data() + record.size();
    const auto [end, error] = std::from_chars(valueStart, valueEnd, elapsed);
    return error == std::errc() && end > valueStart ? elapsed : -1;
}

bool TestDefaults() {
    std::vector<std::string> records;
    const diagnostics::Config config = diagnostics::LoadConfig(
        Environment({}), [&records](std::string_view record) { records.emplace_back(record); }
    );
    return Expect(config.progressEveryFrames == 60, "default progress interval is 60")
        && Expect(!config.perFrame, "per-frame logging is disabled by default")
        && Expect(records.empty(), "default configuration emits no diagnostics");
}

bool TestInvalidEnvironmentFallsBack() {
    std::vector<std::string> records;
    const diagnostics::Config config = diagnostics::LoadConfig(
        Environment({
            {"A2F_LOG_PROGRESS_EVERY_FRAMES", "invalid"},
            {"A2F_LOG_PER_FRAME", "sometimes"},
        }),
        [&records](std::string_view record) { records.emplace_back(record); }
    );
    return Expect(config.progressEveryFrames == 60, "invalid progress interval falls back")
        && Expect(!config.perFrame, "invalid per-frame value falls back")
        && Expect(records.size() == 2, "invalid values emit diagnostics")
        && Expect(HasStage(records, "diagnostics-config"), "configuration diagnostics use stable stage formatting");
}

bool TestZeroProgressIntervalFallsBack() {
    std::vector<std::string> records;
    const diagnostics::Config config = diagnostics::LoadConfig(
        Environment({{"A2F_LOG_PROGRESS_EVERY_FRAMES", "0"}}),
        [&records](std::string_view record) { records.emplace_back(record); }
    );
    return Expect(config.progressEveryFrames == 60, "zero progress interval falls back")
        && Expect(records.size() == 1, "zero progress interval emits a diagnostic");
}

bool TestBoundedMilestonesAndTerminal() {
    std::vector<std::string> records;
    diagnostics::Lifecycle lifecycle(
        17,
        diagnostics::Config{2, false},
        [&records](std::string_view record) { records.emplace_back(record); }
    );
    lifecycle.SetClientStreamId("session-42");
    lifecycle.Stage("accepted");
    lifecycle.Stage("body-complete", "route=/blendshapes/stream");
    lifecycle.Stage("inference-start", "route=stream");
    lifecycle.Stage("executor-created");
    lifecycle.StreamReady(3, 60.0F);
    lifecycle.FrameReady(0);
    lifecycle.FrameSent(0);
    lifecycle.FrameReady(1);
    lifecycle.FrameSent(1);
    lifecycle.Terminal("completed");
    lifecycle.Terminal("ignored");
    lifecycle.Stage("cleanup-complete");

    const bool allStable = std::all_of(records.begin(), records.end(), [](const std::string& record) {
        return record.rfind("request=17 stage=", 0) == 0;
    });
    const bool elapsedIsMonotonic = std::is_sorted(
        records.begin(),
        records.end(),
        [](const std::string& left, const std::string& right) {
            return ElapsedMilliseconds(left) < ElapsedMilliseconds(right);
        }
    );
    const bool allElapsedValuesPresent = std::all_of(records.begin(), records.end(), [](const std::string& record) {
        return ElapsedMilliseconds(record) >= 0;
    });
    return Expect(HasStage(records, "stream-ready"), "stream readiness is logged")
        && Expect(HasStage(records, "first-frame-ready"), "first ready frame is logged")
        && Expect(HasStage(records, "first-frame-sent"), "first sent frame is logged")
        && Expect(HasStage(records, "progress"), "bounded progress is logged")
        && Expect(!HasStage(records, "frame-ready"), "default mode omits per-frame readiness")
        && Expect(!HasStage(records, "frame-sent"), "default mode omits per-frame sends")
        && Expect(CountStage(records, "terminal") == 1, "only one terminal outcome is emitted")
        && Expect(allStable, "request and stage prefix is stable")
        && Expect(allElapsedValuesPresent, "request records include elapsed values")
        && Expect(elapsedIsMonotonic, "request elapsed values are monotonic")
        && Expect(records.front().find("stream_id=\"session-42\"") != std::string::npos, "stream id is logged opaquely");
}

bool TestPerFrameOptIn() {
    std::vector<std::string> records;
    const diagnostics::Config config = diagnostics::LoadConfig(
        Environment({{"A2F_LOG_PER_FRAME", "true"}}),
        [&records](std::string_view record) { records.emplace_back(record); }
    );
    diagnostics::Lifecycle lifecycle(
        3,
        config,
        [&records](std::string_view record) { records.emplace_back(record); }
    );
    lifecycle.FrameReady(0);
    lifecycle.FrameSent(0);
    return Expect(config.perFrame, "A2F_LOG_PER_FRAME=true enables per-frame logging")
        && Expect(HasStage(records, "frame-ready"), "per-frame readiness is opt-in")
        && Expect(HasStage(records, "frame-sent"), "per-frame sends are opt-in");
}

} // namespace

int main() {
    bool passed = true;
    passed = TestDefaults() && passed;
    passed = TestInvalidEnvironmentFallsBack() && passed;
    passed = TestZeroProgressIntervalFallsBack() && passed;
    passed = TestBoundedMilestonesAndTerminal() && passed;
    passed = TestPerFrameOptIn() && passed;
    return passed ? 0 : 1;
}
