#include "diagnostics.h"

#include <charconv>
#include <iomanip>
#include <sstream>

namespace diagnostics {
namespace {

constexpr std::size_t kDefaultProgressEveryFrames = 60;

std::string EscapeField(std::string_view value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (const unsigned char character : value) {
        if (character >= 0x20U && character <= 0x7eU && character != '"' && character != '\\') {
            escaped.push_back(static_cast<char>(character));
        } else if (character == '"' || character == '\\') {
            escaped.push_back('\\');
            escaped.push_back(static_cast<char>(character));
        } else {
            static constexpr char kHex[] = "0123456789abcdef";
            escaped += "\\x";
            escaped.push_back(kHex[(character >> 4U) & 0x0fU]);
            escaped.push_back(kHex[character & 0x0fU]);
        }
    }
    return escaped;
}

bool ParseBool(std::string value, bool& output) {
    for (char& character : value) {
        if (character >= 'A' && character <= 'Z') {
            character = static_cast<char>(character - 'A' + 'a');
        }
    }
    if (value == "1" || value == "true" || value == "yes" || value == "on") {
        output = true;
        return true;
    }
    if (value == "0" || value == "false" || value == "no" || value == "off") {
        output = false;
        return true;
    }
    return false;
}

void ConfigDiagnostic(const Sink& sink, std::string_view variable, std::string_view fallback) {
    sink(
        "request=0 stage=diagnostics-config elapsed_ms=0 variable=" + std::string(variable)
        + " fallback=" + std::string(fallback)
    );
}

} // namespace

Config LoadConfig(const EnvironmentReader& environment, const Sink& sink) {
    Config config;

    const auto progressValue = environment("A2F_LOG_PROGRESS_EVERY_FRAMES");
    if (progressValue.has_value()) {
        std::size_t progressEveryFrames = 0;
        const auto [end, error] = std::from_chars(
            progressValue->data(), progressValue->data() + progressValue->size(), progressEveryFrames
        );
        if (error == std::errc() && end == progressValue->data() + progressValue->size()
            && progressEveryFrames > 0) {
            config.progressEveryFrames = progressEveryFrames;
        } else {
            ConfigDiagnostic(sink, "A2F_LOG_PROGRESS_EVERY_FRAMES", "60");
        }
    }

    const auto perFrameValue = environment("A2F_LOG_PER_FRAME");
    if (perFrameValue.has_value() && !ParseBool(perFrameValue.value(), config.perFrame)) {
        config.perFrame = false;
        ConfigDiagnostic(sink, "A2F_LOG_PER_FRAME", "false");
    }

    return config;
}

Lifecycle::Lifecycle(std::uint64_t requestId, Config config, Sink sink)
    : requestId_(requestId), config_(config), sink_(std::move(sink)), startedAt_(std::chrono::steady_clock::now()) {}

void Lifecycle::SetClientStreamId(std::optional<std::string> streamId) {
    clientStreamId_ = std::move(streamId);
}

void Lifecycle::Stage(std::string_view stage, std::string_view fields) {
    Emit(stage, fields);
}

void Lifecycle::Failure(
    std::string_view stage,
    std::string_view phase,
    std::string_view result,
    int errorNumber
) {
    Emit(
        stage,
        "phase=" + std::string(phase) + " result=" + std::string(result)
        + " errno=" + std::to_string(errorNumber)
    );
}

void Lifecycle::ClientDisconnected(std::string_view phase, int errorNumber) {
    Emit("client-disconnected", "phase=" + std::string(phase) + " errno=" + std::to_string(errorNumber));
    Terminal("client-disconnected");
}

void Lifecycle::StreamReady(std::size_t totalFrames, float fps) {
    std::ostringstream fields;
    fields << std::fixed << std::setprecision(3)
           << "total_frames=" << totalFrames << " fps=" << fps;
    Emit("stream-ready", fields.str());
}

void Lifecycle::FrameReady(std::size_t frameIndex) {
    if (!firstFrameReady_) {
        firstFrameReady_ = true;
        Emit("first-frame-ready", "index=" + std::to_string(frameIndex));
    }
    if (config_.perFrame) {
        Emit("frame-ready", "index=" + std::to_string(frameIndex));
    }
}

void Lifecycle::FrameSent(std::size_t frameIndex) {
    const std::size_t sentFrames = frameIndex + 1;
    if (!firstFrameSent_) {
        firstFrameSent_ = true;
        Emit("first-frame-sent", "index=" + std::to_string(frameIndex));
    }
    if (config_.perFrame) {
        Emit("frame-sent", "index=" + std::to_string(frameIndex));
    }
    if (sentFrames % config_.progressEveryFrames == 0) {
        Emit("progress", "sent_frames=" + std::to_string(sentFrames));
    }
}

void Lifecycle::Terminal(std::string_view outcome, std::string_view fields) {
    if (terminalEmitted_) {
        return;
    }
    terminalEmitted_ = true;
    std::string summary = "outcome=" + std::string(outcome);
    if (!fields.empty()) {
        summary += " ";
        summary += fields;
    }
    Emit("terminal", summary);
}

bool Lifecycle::HasTerminalOutcome() const {
    return terminalEmitted_;
}

void Lifecycle::Emit(std::string_view stage, std::string_view fields) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - startedAt_
    );
    std::ostringstream record;
    record << "request=" << requestId_ << " stage=" << stage << " elapsed_ms=" << elapsed.count();
    if (clientStreamId_.has_value()) {
        record << " stream_id=\"" << EscapeField(clientStreamId_.value()) << "\"";
    }
    if (!fields.empty()) {
        record << " " << fields;
    }
    sink_(record.str());
}

} // namespace diagnostics
