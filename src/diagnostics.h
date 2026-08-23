#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace diagnostics {

struct Config {
    std::size_t progressEveryFrames{60};
    bool perFrame{false};
};

using EnvironmentReader = std::function<std::optional<std::string>(std::string_view name)>;
using Sink = std::function<void(std::string_view record)>;

Config LoadConfig(const EnvironmentReader& environment, const Sink& sink);

class Lifecycle {
public:
    Lifecycle(std::uint64_t requestId, Config config, Sink sink);

    void SetClientStreamId(std::optional<std::string> streamId);
    void Stage(std::string_view stage, std::string_view fields = {});
    void Failure(std::string_view stage, std::string_view phase, std::string_view result, int errorNumber);
    void ClientDisconnected(std::string_view phase, int errorNumber);
    void StreamReady(std::size_t totalFrames, float fps);
    void FrameReady(std::size_t frameIndex);
    void FrameSent(std::size_t frameIndex);
    void Terminal(std::string_view outcome, std::string_view fields = {});

    bool HasTerminalOutcome() const;

private:
    void Emit(std::string_view stage, std::string_view fields);

    std::uint64_t requestId_;
    Config config_;
    Sink sink_;
    std::chrono::steady_clock::time_point startedAt_;
    std::optional<std::string> clientStreamId_;
    bool firstFrameReady_{false};
    bool firstFrameSent_{false};
    bool terminalEmitted_{false};
};

} // namespace diagnostics
