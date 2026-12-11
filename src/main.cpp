#include "audio2face/audio2face.h"
#include "audio2x/cuda_stream.h"
#include "audio2x/cuda_utils.h"
#include "diagnostics.h"
#include "transport.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kPort = 8765;
constexpr std::size_t kMaxHeaderBytes = 64 * 1024;
constexpr auto kRequestIoTimeout = std::chrono::seconds(30);
constexpr auto kResponseIoTimeout = std::chrono::seconds(15);

constexpr std::array<std::string_view, 52> kArkit52Names = {
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
    "tongueOut"
};

using HttpRequest = transport::HttpRequest;

struct SdkDestroyer {
    template <typename T>
    void operator()(T* ptr) const {
        if (ptr != nullptr) {
            ptr->Destroy();
        }
    }
};

template <typename T>
using SdkPtr = std::unique_ptr<T, SdkDestroyer>;

struct ScopedFd {
    explicit ScopedFd(int fdIn = -1) : fd(fdIn) {}

    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    ScopedFd(ScopedFd&& other) noexcept : fd(other.fd) { other.fd = -1; }

    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        Reset();
        fd = other.fd;
        other.fd = -1;
        return *this;
    }

    ~ScopedFd() { Reset(); }

    void Reset() {
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
    }

    int fd;
};

struct BlendshapeCollector {
    std::mutex mutex;
    std::vector<std::vector<float>> frames;
    std::vector<std::int64_t> frameTimestamps;
    std::error_code callbackError;

    static void HostCallback(
        void* userdata,
        const nva2f::IBlendshapeExecutor::HostResults& results,
        std::error_code errorCode
    ) {
        auto* collector = static_cast<BlendshapeCollector*>(userdata);
        std::lock_guard<std::mutex> lock(collector->mutex);
        if (errorCode) {
            if (!collector->callbackError) {
                collector->callbackError = errorCode;
            }
            return;
        }

        const nva2x::HostTensorFloatConstView weights = results.weights;
        collector->frames.emplace_back(weights.Data(), weights.Data() + weights.Size());
        collector->frameTimestamps.push_back(static_cast<std::int64_t>(results.timeStampCurrentFrame));
    }

    static bool DeviceCallback(
        void* userdata,
        const nva2f::IBlendshapeExecutor::DeviceResults& results
    ) {
        auto* collector = static_cast<BlendshapeCollector*>(userdata);

        std::vector<float> frame(results.weights.Size());
        const std::error_code copyError = nva2x::CopyDeviceToHost(
            nva2x::HostTensorFloatView{frame.data(), frame.size()},
            results.weights,
            results.cudaStream
        );

        std::lock_guard<std::mutex> lock(collector->mutex);
        if (copyError) {
            if (!collector->callbackError) {
                collector->callbackError = copyError;
            }
            return false;
        }

        collector->frames.emplace_back(std::move(frame));
        collector->frameTimestamps.push_back(static_cast<std::int64_t>(results.timeStampCurrentFrame));
        return true;
    }
};

struct GeometryCollector {
    struct FrameData {
        std::optional<std::vector<float>> jaw;
        std::optional<std::vector<float>> eyes;
    };

    std::mutex mutex;
    std::unordered_map<std::int64_t, FrameData> byTimestamp;
    std::vector<FrameData> orderedFrames;
    bool hasJawFrames{false};
    bool hasEyesFrames{false};
    std::error_code callbackError;

    static bool Callback(
        void* userdata,
        const nva2f::IGeometryExecutor::Results& results
    ) {
        auto* collector = static_cast<GeometryCollector*>(userdata);

        FrameData frame;
        if (results.jawTransform.Size() > 0) {
            std::vector<float> jaw(results.jawTransform.Size());
            const std::error_code copyError = nva2x::CopyDeviceToHost(
                nva2x::HostTensorFloatView{jaw.data(), jaw.size()},
                results.jawTransform,
                results.jawCudaStream
            );
            if (copyError) {
                std::lock_guard<std::mutex> lock(collector->mutex);
                if (!collector->callbackError) {
                    collector->callbackError = copyError;
                }
                return false;
            }
            frame.jaw = std::move(jaw);
        }

        if (results.eyesRotation.Size() > 0) {
            std::vector<float> eyes(results.eyesRotation.Size());
            const std::error_code copyError = nva2x::CopyDeviceToHost(
                nva2x::HostTensorFloatView{eyes.data(), eyes.size()},
                results.eyesRotation,
                results.eyesCudaStream
            );
            if (copyError) {
                std::lock_guard<std::mutex> lock(collector->mutex);
                if (!collector->callbackError) {
                    collector->callbackError = copyError;
                }
                return false;
            }
            frame.eyes = std::move(eyes);
        }

        const auto timestamp = static_cast<std::int64_t>(results.timeStampCurrentFrame);
        std::lock_guard<std::mutex> lock(collector->mutex);
        if (frame.jaw.has_value()) {
            collector->hasJawFrames = true;
        }
        if (frame.eyes.has_value()) {
            collector->hasEyesFrames = true;
        }
        collector->byTimestamp[timestamp] = std::move(frame);
        collector->orderedFrames.push_back(collector->byTimestamp[timestamp]);
        return true;
    }
};

struct StreamingFrameCollector {
    struct FrameData {
        std::int64_t timestamp{0};
        std::vector<float> weights;
        std::optional<std::vector<float>> jaw;
        std::optional<std::vector<float>> eyes;
    };

    std::mutex mutex;
    std::optional<FrameData> blendshapeFrame;
    std::unordered_map<std::int64_t, GeometryCollector::FrameData> geometryFrames;
    std::error_code callbackError;

    void Reset() {
        std::lock_guard<std::mutex> lock(mutex);
        blendshapeFrame.reset();
        geometryFrames.clear();
        callbackError.clear();
    }

    std::optional<FrameData> TakeFrame() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!blendshapeFrame.has_value()) {
            return std::nullopt;
        }

        FrameData frame = std::move(blendshapeFrame.value());
        const auto geometry = geometryFrames.find(frame.timestamp);
        if (geometry != geometryFrames.end()) {
            frame.jaw = std::move(geometry->second.jaw);
            frame.eyes = std::move(geometry->second.eyes);
        }
        return frame;
    }

    static void HostCallback(
        void* userdata,
        const nva2f::IBlendshapeInteractiveExecutor::HostResults& results,
        std::error_code errorCode
    ) {
        auto* collector = static_cast<StreamingFrameCollector*>(userdata);
        std::lock_guard<std::mutex> lock(collector->mutex);
        if (errorCode) {
            if (!collector->callbackError) {
                collector->callbackError = errorCode;
            }
            return;
        }

        const nva2x::HostTensorFloatConstView weights = results.weights;
        collector->blendshapeFrame = FrameData{
            static_cast<std::int64_t>(results.timeStampCurrentFrame),
            std::vector<float>(weights.Data(), weights.Data() + weights.Size()),
            std::nullopt,
            std::nullopt,
        };
    }

    static bool DeviceCallback(
        void* userdata,
        const nva2f::IBlendshapeInteractiveExecutor::DeviceResults& results
    ) {
        auto* collector = static_cast<StreamingFrameCollector*>(userdata);
        std::vector<float> weights(results.weights.Size());
        const std::error_code copyError = nva2x::CopyDeviceToHost(
            nva2x::HostTensorFloatView{weights.data(), weights.size()},
            results.weights,
            results.cudaStream
        );

        std::lock_guard<std::mutex> lock(collector->mutex);
        if (copyError) {
            if (!collector->callbackError) {
                collector->callbackError = copyError;
            }
            return false;
        }

        collector->blendshapeFrame = FrameData{
            static_cast<std::int64_t>(results.timeStampCurrentFrame),
            std::move(weights),
            std::nullopt,
            std::nullopt,
        };
        return true;
    }

    static bool GeometryCallback(
        void* userdata,
        const nva2f::IGeometryInteractiveExecutor::Results& results
    ) {
        auto* collector = static_cast<StreamingFrameCollector*>(userdata);
        GeometryCollector::FrameData frame;

        if (results.jawTransform.Size() > 0) {
            std::vector<float> jaw(results.jawTransform.Size());
            const std::error_code copyError = nva2x::CopyDeviceToHost(
                nva2x::HostTensorFloatView{jaw.data(), jaw.size()},
                results.jawTransform,
                results.jawCudaStream
            );
            if (copyError) {
                std::lock_guard<std::mutex> lock(collector->mutex);
                if (!collector->callbackError) {
                    collector->callbackError = copyError;
                }
                return false;
            }
            frame.jaw = std::move(jaw);
        }

        if (results.eyesRotation.Size() > 0) {
            std::vector<float> eyes(results.eyesRotation.Size());
            const std::error_code copyError = nva2x::CopyDeviceToHost(
                nva2x::HostTensorFloatView{eyes.data(), eyes.size()},
                results.eyesRotation,
                results.eyesCudaStream
            );
            if (copyError) {
                std::lock_guard<std::mutex> lock(collector->mutex);
                if (!collector->callbackError) {
                    collector->callbackError = copyError;
                }
                return false;
            }
            frame.eyes = std::move(eyes);
        }

        std::lock_guard<std::mutex> lock(collector->mutex);
        collector->geometryFrames[static_cast<std::int64_t>(results.timeStampCurrentFrame)] = std::move(frame);
        return true;
    }
};

struct InferenceOutput {
    std::vector<std::vector<float>> frames;
    std::vector<std::string> blendshapeNames;
    float fps;
    bool hasJawFrames{false};
    std::vector<std::optional<std::vector<float>>> jawFrames;
    bool hasEyesRotationFrames{false};
    std::vector<std::optional<std::vector<float>>> eyesRotationFrames;
};

enum class InferenceMode {
    Regression,
    Diffusion,
};

struct InferenceOptions {
    std::string modelJsonPath;
    nva2f::IGeometryExecutor::ExecutionOption executionOption;
    InferenceMode mode;
    std::size_t frameRateNumerator;
    std::size_t frameRateDenominator;
    bool useGpuSolver;
    std::size_t identityIndex;
    bool constantNoise;
    float inputStrength;
    std::optional<std::vector<float>> emotionOverride;
    float emotionBlend;
};

enum class ModelLayout {
    Unknown,
    Regression,
    Diffusion,
};

std::string Trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](const unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

std::string GetEnvOrDefault(const char* name, std::string_view fallback) {
    const char* value = std::getenv(name);
    if (value != nullptr && value[0] != '\0') {
        return value;
    }
    return std::string(fallback);
}

bool TryParseBool(std::string_view text, bool& outValue) {
    const std::string lower = ToLower(std::string(text));
    if (lower == "1" || lower == "true" || lower == "yes" || lower == "on") {
        outValue = true;
        return true;
    }
    if (lower == "0" || lower == "false" || lower == "no" || lower == "off") {
        outValue = false;
        return true;
    }
    return false;
}

bool TryParseSizeT(std::string_view text, std::size_t& outValue) {
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), outValue);
    return ec == std::errc() && ptr == text.data() + text.size();
}

bool TryParseFloat(std::string_view text, float& outValue) {
    std::string parsed(text);
    char* end = nullptr;
    errno = 0;
    const float value = std::strtof(parsed.c_str(), &end);
    if (errno != 0 || end == parsed.c_str() || *end != '\0') {
        return false;
    }
    outValue = value;
    return true;
}

int HexValue(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

std::string UrlDecode(std::string_view encoded) {
    std::string output;
    output.reserve(encoded.size());
    for (std::size_t i = 0; i < encoded.size(); ++i) {
        const char c = encoded[i];
        if (c == '+') {
            output.push_back(' ');
            continue;
        }
        if (c == '%' && (i + 2) < encoded.size()) {
            const int hi = HexValue(encoded[i + 1]);
            const int lo = HexValue(encoded[i + 2]);
            if (hi >= 0 && lo >= 0) {
                output.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        output.push_back(c);
    }
    return output;
}

std::unordered_map<std::string, std::string> ParseQueryString(std::string_view query) {
    std::unordered_map<std::string, std::string> output;
    std::size_t cursor = 0;
    while (cursor <= query.size()) {
        const std::size_t nextAmpersand = query.find('&', cursor);
        const std::size_t end = nextAmpersand == std::string_view::npos ? query.size() : nextAmpersand;
        const std::string_view token = query.substr(cursor, end - cursor);
        if (!token.empty()) {
            const std::size_t equals = token.find('=');
            if (equals == std::string_view::npos) {
                output[ToLower(UrlDecode(token))] = "";
            } else {
                const std::string key = ToLower(UrlDecode(token.substr(0, equals)));
                const std::string value = UrlDecode(token.substr(equals + 1));
                output[key] = value;
            }
        }

        if (nextAmpersand == std::string_view::npos) {
            break;
        }
        cursor = nextAmpersand + 1;
    }
    return output;
}

bool IsValidModelId(std::string_view modelId) {
    if (modelId.empty()) {
        return false;
    }
    for (const unsigned char c : modelId) {
        if (std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.') {
            continue;
        }
        return false;
    }
    return true;
}

nva2f::IGeometryExecutor::ExecutionOption ParseExecutionOption(
    std::string value,
    bool& ok
) {
    ok = true;
    value = ToLower(Trim(value));
    if (value.empty() || value == "skin") {
        return nva2f::IGeometryExecutor::ExecutionOption::Skin;
    }
    if (value == "all") {
        return nva2f::IGeometryExecutor::ExecutionOption::All;
    }

    nva2f::IGeometryExecutor::ExecutionOption output = nva2f::IGeometryExecutor::ExecutionOption::None;
    std::size_t cursor = 0;
    while (cursor <= value.size()) {
        const std::size_t comma = value.find(',', cursor);
        const std::size_t end = comma == std::string::npos ? value.size() : comma;
        const std::string token = Trim(value.substr(cursor, end - cursor));
        if (!token.empty()) {
            if (token == "skin") {
                output |= nva2f::IGeometryExecutor::ExecutionOption::Skin;
            } else if (token == "tongue") {
                output |= nva2f::IGeometryExecutor::ExecutionOption::Tongue;
            } else if (token == "jaw") {
                output |= nva2f::IGeometryExecutor::ExecutionOption::Jaw;
            } else if (token == "eyes") {
                output |= nva2f::IGeometryExecutor::ExecutionOption::Eyes;
            } else {
                ok = false;
                return nva2f::IGeometryExecutor::ExecutionOption::Skin;
            }
        }

        if (comma == std::string::npos) {
            break;
        }
        cursor = comma + 1;
    }

    if (output == nva2f::IGeometryExecutor::ExecutionOption::None) {
        output = nva2f::IGeometryExecutor::ExecutionOption::Skin;
    }
    return output;
}

bool HasExecutionFlag(
    nva2f::IGeometryExecutor::ExecutionOption value,
    nva2f::IGeometryExecutor::ExecutionOption flag
) {
    using Raw = std::underlying_type_t<nva2f::IGeometryExecutor::ExecutionOption>;
    return (static_cast<Raw>(value) & static_cast<Raw>(flag)) != 0;
}

std::optional<std::vector<float>> ParseEmotionCsv(std::string text, std::string& errorMessage) {
    text = Trim(text);
    if (text.empty()) {
        return std::nullopt;
    }

    std::vector<float> values;
    std::size_t cursor = 0;
    while (cursor <= text.size()) {
        const std::size_t comma = text.find(',', cursor);
        const std::size_t end = comma == std::string::npos ? text.size() : comma;
        const std::string token = Trim(text.substr(cursor, end - cursor));
        if (token.empty()) {
            errorMessage = "'emotion' must be a comma-separated float list without empty items";
            return std::nullopt;
        }

        float value = 0.0f;
        if (!TryParseFloat(token, value)) {
            errorMessage = "'emotion' contains an invalid float value: '" + token + "'";
            return std::nullopt;
        }
        values.push_back(value);

        if (comma == std::string::npos) {
            break;
        }
        cursor = comma + 1;
    }

    return values;
}

InferenceOptions BuildDefaultInferenceOptions() {
    const std::string defaultModelJson = GetEnvOrDefault("A2F_MODEL_JSON_PATH", "/models/model.json");
    const std::string defaultMode = ToLower(GetEnvOrDefault("A2F_DEFAULT_MODE", "regression"));
    const std::string defaultExecution = GetEnvOrDefault("A2F_DEFAULT_EXECUTION", "skin");

    bool executionOk = false;
    const nva2f::IGeometryExecutor::ExecutionOption executionOption =
        ParseExecutionOption(defaultExecution, executionOk);

    InferenceMode mode = InferenceMode::Regression;
    if (defaultMode == "diffusion") {
        mode = InferenceMode::Diffusion;
    }

    bool useGpuSolver = false;
    (void)TryParseBool(GetEnvOrDefault("A2F_DEFAULT_USE_GPU_SOLVER", "false"), useGpuSolver);

    std::size_t identityIndex = 0;
    (void)TryParseSizeT(GetEnvOrDefault("A2F_DEFAULT_IDENTITY_INDEX", "0"), identityIndex);

    bool constantNoise = false;
    (void)TryParseBool(GetEnvOrDefault("A2F_DEFAULT_CONSTANT_NOISE", "false"), constantNoise);

    std::size_t frameRateNumerator = 60;
    (void)TryParseSizeT(GetEnvOrDefault("A2F_DEFAULT_FPS", "60"), frameRateNumerator);

    float inputStrength = 1.0f;
    (void)TryParseFloat(GetEnvOrDefault("A2F_DEFAULT_INPUT_STRENGTH", "1.0"), inputStrength);

    float emotionBlend = 1.0f;
    (void)TryParseFloat(GetEnvOrDefault("A2F_DEFAULT_EMOTION_BLEND", "1.0"), emotionBlend);

    return InferenceOptions{
        defaultModelJson,
        executionOk ? executionOption : nva2f::IGeometryExecutor::ExecutionOption::Skin,
        mode,
        frameRateNumerator,
        1,
        useGpuSolver,
        identityIndex,
        constantNoise,
        inputStrength,
        std::nullopt,
        std::clamp(emotionBlend, 0.0f, 1.0f),
    };
}

bool BuildInferenceOptionsFromRequest(
    const HttpRequest& request,
    InferenceOptions& outOptions,
    std::string& errorMessage
) {
    outOptions = BuildDefaultInferenceOptions();

    const auto query = ParseQueryString(request.query);

    const auto modelIt = query.find("model");
    if (modelIt != query.end() && !Trim(modelIt->second).empty()) {
        const std::string modelId = ToLower(Trim(modelIt->second));
        if (!IsValidModelId(modelId)) {
            errorMessage = "'model' contains unsupported characters";
            return false;
        }
        const std::string modelsRoot = GetEnvOrDefault("A2F_MODELS_ROOT", "/app/models");
        outOptions.modelJsonPath = modelsRoot + "/" + modelId + "/model.json";
    }

    const auto modeIt = query.find("mode");
    if (modeIt != query.end()) {
        const std::string mode = ToLower(Trim(modeIt->second));
        if (mode == "regression") {
            outOptions.mode = InferenceMode::Regression;
        } else if (mode == "diffusion") {
            outOptions.mode = InferenceMode::Diffusion;
        } else {
            errorMessage = "'mode' must be 'regression' or 'diffusion'";
            return false;
        }
    }

    const auto executionIt = query.find("execution");
    if (executionIt != query.end()) {
        bool ok = false;
        outOptions.executionOption = ParseExecutionOption(executionIt->second, ok);
        if (!ok) {
            errorMessage = "'execution' must be 'skin', 'all', or a comma list of 'skin,tongue,jaw,eyes'";
            return false;
        }
    }

    const auto fpsIt = query.find("fps");
    if (fpsIt != query.end()) {
        if (!TryParseSizeT(Trim(fpsIt->second), outOptions.frameRateNumerator) || outOptions.frameRateNumerator == 0) {
            errorMessage = "'fps' must be a positive integer";
            return false;
        }
    }

    const auto inputStrengthIt = query.find("input_strength");
    if (inputStrengthIt != query.end()) {
        if (!TryParseFloat(Trim(inputStrengthIt->second), outOptions.inputStrength) || outOptions.inputStrength < 0.0f) {
            errorMessage = "'input_strength' must be a float >= 0";
            return false;
        }
    }

    const auto useGpuSolverIt = query.find("use_gpu_solver");
    if (useGpuSolverIt != query.end()) {
        if (!TryParseBool(Trim(useGpuSolverIt->second), outOptions.useGpuSolver)) {
            errorMessage = "'use_gpu_solver' must be a boolean";
            return false;
        }
    }

    const auto identityIt = query.find("identity_index");
    if (identityIt != query.end()) {
        if (!TryParseSizeT(Trim(identityIt->second), outOptions.identityIndex)) {
            errorMessage = "'identity_index' must be a non-negative integer";
            return false;
        }
    }

    const auto constantNoiseIt = query.find("constant_noise");
    if (constantNoiseIt != query.end()) {
        if (!TryParseBool(Trim(constantNoiseIt->second), outOptions.constantNoise)) {
            errorMessage = "'constant_noise' must be a boolean";
            return false;
        }
    }

    const auto emotionIt = query.find("emotion");
    if (emotionIt != query.end()) {
        auto parsed = ParseEmotionCsv(emotionIt->second, errorMessage);
        if (!parsed.has_value() && !errorMessage.empty()) {
            return false;
        }
        outOptions.emotionOverride = std::move(parsed);
    }

    const auto emotionBlendIt = query.find("emotion_blend");
    if (emotionBlendIt != query.end()) {
        if (!TryParseFloat(Trim(emotionBlendIt->second), outOptions.emotionBlend)) {
            errorMessage = "'emotion_blend' must be a float in [0,1]";
            return false;
        }
        if (outOptions.emotionBlend < 0.0f || outOptions.emotionBlend > 1.0f) {
            errorMessage = "'emotion_blend' must be in [0,1]";
            return false;
        }
    }

    return true;
}

ModelLayout DetectModelLayout(const std::string& modelJsonPath) {
    std::ifstream file(modelJsonPath);
    if (!file.is_open()) {
        return ModelLayout::Unknown;
    }

    const std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const bool hasRegressionKeys =
        content.find("\"modelConfigPath\"") != std::string::npos
        || content.find("\"emotionDatabasePath\"") != std::string::npos;
    const bool hasDiffusionKeys = content.find("\"modelConfigPaths\"") != std::string::npos;

    if (hasDiffusionKeys && !hasRegressionKeys) {
        return ModelLayout::Diffusion;
    }
    if (hasRegressionKeys && !hasDiffusionKeys) {
        return ModelLayout::Regression;
    }
    return ModelLayout::Unknown;
}

bool ValidateModeForModel(const InferenceOptions& options, std::string& errorMessage) {
    const ModelLayout layout = DetectModelLayout(options.modelJsonPath);
    if (layout == ModelLayout::Unknown) {
        return true;
    }

    if (options.mode == InferenceMode::Diffusion && layout == ModelLayout::Regression) {
        errorMessage =
            "Selected mode=diffusion but model appears regression-style. "
            "Use mode=regression for this model (or choose a diffusion model).";
        return false;
    }

    if (options.mode == InferenceMode::Regression && layout == ModelLayout::Diffusion) {
        errorMessage =
            "Selected mode=regression but model appears diffusion-style. "
            "Use mode=diffusion for this model (for example model=v3).";
        return false;
    }

    return true;
}

std::string JsonEscape(std::string_view value) {
    std::string output;
    output.reserve(value.size() + 8);
    for (const unsigned char c : value) {
        switch (c) {
            case '\\': output += "\\\\"; break;
            case '"': output += "\\\""; break;
            case '\b': output += "\\b"; break;
            case '\f': output += "\\f"; break;
            case '\n': output += "\\n"; break;
            case '\r': output += "\\r"; break;
            case '\t': output += "\\t"; break;
            default:
                if (c < 0x20U) {
                    char buffer[7] = {};
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned int>(c));
                    output += buffer;
                } else {
                    output.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return output;
}

std::string_view IoStatusName(transport::IoStatus status) {
    switch (status) {
        case transport::IoStatus::Ok: return "ok";
        case transport::IoStatus::TimedOut: return "timed-out";
        case transport::IoStatus::PeerClosed: return "peer-closed";
        case transport::IoStatus::Error: return "error";
    }
    return "unknown";
}

bool SendAll(
    int fd,
    std::string_view data,
    diagnostics::Lifecycle& lifecycle,
    std::string_view phase
) {
    const transport::IoResult result = transport::SendAll(fd, data, kResponseIoTimeout);
    if (result.Succeeded()) {
        return true;
    }

    lifecycle.Failure("send-end", phase, IoStatusName(result.status), result.errorNumber);
    if (result.status == transport::IoStatus::PeerClosed) {
        lifecycle.ClientDisconnected(phase, result.errorNumber);
    } else {
        lifecycle.Terminal("send-failed");
    }
    return false;
}

void SendJsonResponse(
    int fd,
    int statusCode,
    std::string_view statusText,
    const std::string& body,
    diagnostics::Lifecycle& lifecycle
) {
    std::ostringstream response;
    response << "HTTP/1.1 " << statusCode << " " << statusText << "\r\n";
    response << "Content-Type: application/json\r\n";
    response << "Content-Length: " << body.size() << "\r\n";
    response << "Connection: close\r\n";
    response << "Access-Control-Allow-Origin: *\r\n";
    response << "Access-Control-Allow-Headers: content-type\r\n";
    response << "Access-Control-Allow-Methods: POST, GET, OPTIONS\r\n";
    response << "\r\n";
    response << body;
    const std::string text = response.str();
    (void)SendAll(fd, text, lifecycle, "json-response");
}

bool SendNdjsonHeaders(int fd, diagnostics::Lifecycle& lifecycle) {
    static constexpr std::string_view kHeaders =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/x-ndjson\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: content-type\r\n"
        "Access-Control-Allow-Methods: POST, GET, OPTIONS\r\n"
        "\r\n";
    return SendAll(fd, kHeaders, lifecycle, "ndjson-headers");
}

bool SendNdjsonRecord(int fd, const std::string& record, diagnostics::Lifecycle& lifecycle, std::string_view phase) {
    std::ostringstream chunk;
    chunk << std::hex << record.size() + 1 << "\r\n";
    chunk << record << '\n' << "\r\n";
    return SendAll(fd, chunk.str(), lifecycle, phase);
}

bool FinishNdjsonResponse(int fd, diagnostics::Lifecycle& lifecycle) {
    return SendAll(fd, "0\r\n\r\n", lifecycle, "ndjson-complete");
}


[[noreturn]] void ThrowOnError(const std::error_code& error, std::string_view context) {
    std::ostringstream text;
    text << context << ": " << error.message();
    throw std::runtime_error(text.str());
}

void Check(const std::error_code& error, std::string_view context) {
    if (error) {
        ThrowOnError(error, context);
    }
}

std::vector<std::string> BuildBlendshapeNamesFallback(std::size_t weightCount) {
    std::vector<std::string> names;
    names.reserve(weightCount);
    for (std::size_t i = 0; i < weightCount; ++i) {
        if (i < kArkit52Names.size()) {
            names.emplace_back(kArkit52Names[i]);
            continue;
        }
        names.emplace_back("blendshape_" + std::to_string(i));
    }
    return names;
}

void AppendSolverPoseNames(
    std::vector<std::string>& names,
    nva2f::IBlendshapeSolver* solver
) {
    if (solver == nullptr) {
        return;
    }

    const std::size_t poseCount = static_cast<std::size_t>(solver->NumBlendshapePoses());
    names.reserve(names.size() + poseCount);
    for (std::size_t poseIndex = 0; poseIndex < poseCount; ++poseIndex) {
        const char* poseName = solver->GetPoseName(poseIndex);
        if (poseName != nullptr && poseName[0] != '\0') {
            names.emplace_back(poseName);
            continue;
        }
        names.emplace_back("blendshape_" + std::to_string(names.size()));
    }
}

std::vector<std::string> BuildBlendshapeNamesFromExecutor(const nva2f::IBlendshapeExecutor& executor) {
    const std::size_t weightCount = executor.GetWeightCount();

    std::vector<std::string> names;
    names.reserve(weightCount);

    nva2f::IBlendshapeSolver* skinSolver = nullptr;
    const std::error_code skinSolverError = nva2f::GetExecutorSkinSolver(executor, 0, &skinSolver);
    if (!skinSolverError) {
        AppendSolverPoseNames(names, skinSolver);
    }

    nva2f::IBlendshapeSolver* tongueSolver = nullptr;
    const std::error_code tongueSolverError = nva2f::GetExecutorTongueSolver(executor, 0, &tongueSolver);
    if (!tongueSolverError) {
        AppendSolverPoseNames(names, tongueSolver);
    }

    if (names.size() != weightCount) {
        return BuildBlendshapeNamesFallback(weightCount);
    }

    return names;
}

void AppendSolverPoseNames(
    std::vector<std::string>& names,
    const nva2f::BlendshapeSolveExecutorCreationParameters::BlendshapeParams* params
) {
    if (params == nullptr) {
        return;
    }

    const auto& data = params->data;
    names.reserve(names.size() + data.poseNamesSize);
    for (std::size_t poseIndex = 0; poseIndex < data.poseNamesSize; ++poseIndex) {
        const char* poseName = data.poseNames == nullptr ? nullptr : data.poseNames[poseIndex];
        if (poseName != nullptr && poseName[0] != '\0') {
            names.emplace_back(poseName);
            continue;
        }
        names.emplace_back("blendshape_" + std::to_string(names.size()));
    }
}

std::vector<std::string> BuildBlendshapeNamesFromParameters(
    const nva2f::BlendshapeSolveExecutorCreationParameters& params,
    std::size_t weightCount
) {
    std::vector<std::string> names;
    names.reserve(weightCount);
    AppendSolverPoseNames(names, params.initializationSkinParams);
    AppendSolverPoseNames(names, params.initializationTongueParams);
    return names.size() == weightCount ? names : BuildBlendshapeNamesFallback(weightCount);
}

std::vector<float> BuildEmotionTensor(
    const nva2x::HostTensorFloatConstView& defaultEmotion,
    const InferenceOptions& options
) {
    std::vector<float> emotion(defaultEmotion.Data(), defaultEmotion.Data() + defaultEmotion.Size());
    if (!options.emotionOverride.has_value()) {
        return emotion;
    }

    const std::vector<float>& overrideValues = options.emotionOverride.value();
    if (overrideValues.size() != emotion.size()) {
        throw std::runtime_error(
            "Emotion override size mismatch: expected " + std::to_string(emotion.size()) +
            " values but got " + std::to_string(overrideValues.size())
        );
    }

    const float blend = std::clamp(options.emotionBlend, 0.0f, 1.0f);
    const float inverseBlend = 1.0f - blend;
    for (std::size_t i = 0; i < emotion.size(); ++i) {
        emotion[i] = (emotion[i] * inverseBlend) + (overrideValues[i] * blend);
    }
    return emotion;
}

InferenceOutput RunExecutor(
    nva2f::IBlendshapeExecutorBundle& bundle,
    const nva2x::HostTensorFloatConstView& defaultEmotion,
    const std::vector<float>& pcm,
    const InferenceOptions& options
) {
    auto& executor = bundle.GetExecutor();

    nva2f::IGeometryExecutor* geometryExecutor = nullptr;
    Check(
        nva2f::GetExecutorGeometryExecutor(executor, &geometryExecutor),
        "Failed to get geometry executor"
    );
    if (geometryExecutor == nullptr) {
        throw std::runtime_error("Geometry executor is null");
    }

    const nva2f::IGeometryExecutor::ExecutionOption baseExecution = geometryExecutor->GetExecutionOption();
    const nva2f::IGeometryExecutor::ExecutionOption mergedExecution =
        baseExecution | options.executionOption;
    if (mergedExecution != baseExecution) {
        Check(
            geometryExecutor->SetExecutionOption(mergedExecution),
            "Failed to apply requested geometry execution option"
        );
    }

    // Disable saccade on the eyes animator — the random micro-jitter it adds
    // is designed for bone-driven eyeball rotation and produces erratic noise
    // when translated to blendshape weights.
    {
        nva2f::AnimatorEyesParams eyesParams{};
        const std::error_code getErr = nva2f::GetExecutorEyesParameters(executor, 0, eyesParams);
        if (!getErr) {
            eyesParams.saccadeStrength = 0.0f;
            const std::error_code setErr = nva2f::SetExecutorEyesParameters(executor, 0, eyesParams);
            if (setErr) {
                std::cerr << "Warning: failed to disable saccade on eyes animator" << std::endl;
            }
        }
    }

    auto& audioAccumulator = bundle.GetAudioAccumulator(0);
    auto& emotionAccumulator = bundle.GetEmotionAccumulator(0);
    auto& cudaStream = bundle.GetCudaStream();

    if (std::abs(options.inputStrength - 1.0f) > 1e-6f) {
        Check(
            nva2f::SetExecutorInputStrength(executor, options.inputStrength),
            "Failed to set executor input strength"
        );
    }

    const std::vector<float> emotion = BuildEmotionTensor(defaultEmotion, options);
    Check(
        emotionAccumulator.Accumulate(
            0,
            nva2x::HostTensorFloatConstView{emotion.data(), emotion.size()},
            cudaStream.Data()
        ),
        "Failed to accumulate emotion"
    );
    Check(emotionAccumulator.Close(), "Failed to close emotion accumulator");

    Check(
        audioAccumulator.Accumulate(nva2x::HostTensorFloatConstView{pcm.data(), pcm.size()}, cudaStream.Data()),
        "Failed to accumulate audio"
    );
    Check(audioAccumulator.Close(), "Failed to close audio accumulator");

    GeometryCollector geometryCollector;
    Check(
        nva2f::SetExecutorGeometryResultsCallback(
            executor,
            &GeometryCollector::Callback,
            &geometryCollector
        ),
        "Failed to set geometry callback"
    );

    BlendshapeCollector collector;
    const auto resultsType = executor.GetResultType();
    if (resultsType == nva2f::IBlendshapeExecutor::ResultsType::HOST) {
        Check(
            executor.SetResultsCallback(&BlendshapeCollector::HostCallback, &collector),
            "Failed to set host blendshape callback"
        );
    } else if (resultsType == nva2f::IBlendshapeExecutor::ResultsType::DEVICE) {
        Check(
            executor.SetResultsCallback(&BlendshapeCollector::DeviceCallback, &collector),
            "Failed to set device blendshape callback"
        );
    } else {
        throw std::runtime_error("Unsupported blendshape executor results type");
    }

    while (nva2x::GetNbReadyTracks(executor) > 0) {
        Check(executor.Execute(nullptr), "Executor::Execute failed");
    }
    Check(executor.Wait(0), "Executor::Wait failed");

    if (collector.callbackError) {
        ThrowOnError(collector.callbackError, "Blendshape callback reported failure");
    }
    if (geometryCollector.callbackError) {
        ThrowOnError(geometryCollector.callbackError, "Geometry callback reported failure");
    }

    std::vector<std::vector<float>> frames;
    std::vector<std::int64_t> frameTimestamps;
    {
        std::lock_guard<std::mutex> lock(collector.mutex);
        frames = std::move(collector.frames);
        frameTimestamps = std::move(collector.frameTimestamps);
    }

    std::vector<std::optional<std::vector<float>>> jawFrames;
    std::vector<std::optional<std::vector<float>>> eyesRotationFrames;
    bool hasJawFrames = false;
    bool hasEyesRotationFrames = false;
    {
        std::lock_guard<std::mutex> lock(geometryCollector.mutex);
        hasJawFrames = geometryCollector.hasJawFrames;
        hasEyesRotationFrames = geometryCollector.hasEyesFrames;

        if (hasJawFrames) {
            jawFrames.resize(frameTimestamps.size());
        }
        if (hasEyesRotationFrames) {
            eyesRotationFrames.resize(frameTimestamps.size());
        }

        std::size_t timestampMatches = 0;
        for (std::size_t i = 0; i < frameTimestamps.size(); ++i) {
            const auto it = geometryCollector.byTimestamp.find(frameTimestamps[i]);
            if (it == geometryCollector.byTimestamp.end()) {
                continue;
            }
            ++timestampMatches;
            if (hasJawFrames && it->second.jaw.has_value()) {
                jawFrames[i] = it->second.jaw;
            }
            if (hasEyesRotationFrames && it->second.eyes.has_value()) {
                eyesRotationFrames[i] = it->second.eyes;
            }
        }

        if (timestampMatches == 0 && !geometryCollector.orderedFrames.empty()) {
            const std::size_t count = std::min(frameTimestamps.size(), geometryCollector.orderedFrames.size());
            for (std::size_t i = 0; i < count; ++i) {
                const auto& frameData = geometryCollector.orderedFrames[i];
                if (hasJawFrames && frameData.jaw.has_value()) {
                    jawFrames[i] = frameData.jaw;
                }
                if (hasEyesRotationFrames && frameData.eyes.has_value()) {
                    eyesRotationFrames[i] = frameData.eyes;
                }
            }
        }
    }

    std::size_t frameRateNumerator = 0;
    std::size_t frameRateDenominator = 1;
    executor.GetFrameRate(frameRateNumerator, frameRateDenominator);
    float fps = 0.0f;
    if (frameRateDenominator != 0) {
        fps = static_cast<float>(frameRateNumerator) / static_cast<float>(frameRateDenominator);
    }

    return InferenceOutput{
        std::move(frames),
        BuildBlendshapeNamesFromExecutor(executor),
        fps,
        hasJawFrames,
        std::move(jawFrames),
        hasEyesRotationFrames,
        std::move(eyesRotationFrames),
    };
}

InferenceOutput RunInference(
    const std::vector<float>& pcm,
    const InferenceOptions& options,
    diagnostics::Lifecycle& lifecycle
) {
    if (pcm.empty()) {
        throw std::runtime_error("Audio payload is empty");
    }

    if (options.mode == InferenceMode::Regression) {
        nva2f::IRegressionModel::IGeometryModelInfo* geometryInfoRaw = nullptr;
        nva2f::IRegressionModel::IBlendshapeSolveModelInfo* blendshapeInfoRaw = nullptr;

        nva2f::IBlendshapeExecutorBundle* bundleRaw = nva2f::ReadRegressionBlendshapeSolveExecutorBundle(
            1,
            options.modelJsonPath.c_str(),
            options.executionOption,
            options.useGpuSolver,
            options.frameRateNumerator,
            options.frameRateDenominator,
            &geometryInfoRaw,
            &blendshapeInfoRaw
        );
        if (bundleRaw == nullptr) {
            throw std::runtime_error(
                "ReadRegressionBlendshapeSolveExecutorBundle failed for model path: " + options.modelJsonPath
            );
        }

        SdkPtr<nva2f::IBlendshapeExecutorBundle> bundle(bundleRaw);
        SdkPtr<nva2f::IRegressionModel::IGeometryModelInfo> geometryInfo(geometryInfoRaw);
        SdkPtr<nva2f::IRegressionModel::IBlendshapeSolveModelInfo> blendshapeInfo(blendshapeInfoRaw);
        lifecycle.Stage("executor-created", "mode=regression");
        return RunExecutor(*bundle, geometryInfo->GetNetworkInfo().GetDefaultEmotion(), pcm, options);
    }

    nva2f::IDiffusionModel::IGeometryModelInfo* geometryInfoRaw = nullptr;
    nva2f::IDiffusionModel::IBlendshapeSolveModelInfo* blendshapeInfoRaw = nullptr;

    nva2f::IBlendshapeExecutorBundle* bundleRaw = nva2f::ReadDiffusionBlendshapeSolveExecutorBundle(
        1,
        options.modelJsonPath.c_str(),
        options.executionOption,
        options.useGpuSolver,
        options.identityIndex,
        options.constantNoise,
        &geometryInfoRaw,
        &blendshapeInfoRaw
    );
    if (bundleRaw == nullptr) {
        throw std::runtime_error(
            "ReadDiffusionBlendshapeSolveExecutorBundle failed for model path: " + options.modelJsonPath
        );
    }

    SdkPtr<nva2f::IBlendshapeExecutorBundle> bundle(bundleRaw);
    SdkPtr<nva2f::IDiffusionModel::IGeometryModelInfo> geometryInfo(geometryInfoRaw);
    SdkPtr<nva2f::IDiffusionModel::IBlendshapeSolveModelInfo> blendshapeInfo(blendshapeInfoRaw);
    lifecycle.Stage("executor-created", "mode=diffusion");
    return RunExecutor(*bundle, geometryInfo->GetNetworkInfo().GetDefaultEmotion(), pcm, options);
}

void AppendJsonFloatArray(std::ostringstream& json, const std::vector<float>& values) {
    json << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            json << ',';
        }
        json << (std::isfinite(values[i]) ? values[i] : 0.0F);
    }
    json << ']';
}

std::string BuildStreamingMetadataJson(float fps, const std::vector<std::string>& blendshapeNames) {
    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\"type\":\"metadata\",\"fps\":" << fps << ",\"blendshape_names\":[";
    for (std::size_t i = 0; i < blendshapeNames.size(); ++i) {
        if (i > 0) {
            json << ',';
        }
        json << '"' << JsonEscape(blendshapeNames[i]) << '"';
    }
    json << "]}";
    return json.str();
}

std::string BuildStreamingFrameJson(
    std::size_t index,
    const StreamingFrameCollector::FrameData& frame
) {
    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\"type\":\"frame\",\"index\":" << index
         << ",\"timestamp\":" << frame.timestamp << ",\"weights\":";
    AppendJsonFloatArray(json, frame.weights);
    if (frame.jaw.has_value()) {
        json << ",\"jaw\":";
        AppendJsonFloatArray(json, frame.jaw.value());
    }
    if (frame.eyes.has_value()) {
        json << ",\"eye_rotation\":";
        AppendJsonFloatArray(json, frame.eyes.value());
    }
    json << '}';
    return json.str();
}

void RunStreamingRegressionInference(
    int clientFd,
    const std::vector<float>& pcm,
    const InferenceOptions& options,
    bool& responseStarted,
    diagnostics::Lifecycle& lifecycle
) {
    SdkPtr<nva2f::IRegressionModel::IGeometryModelInfo> geometryInfo(
        nva2f::ReadRegressionModelInfo(options.modelJsonPath.c_str())
    );
    if (!geometryInfo) {
        throw std::runtime_error("ReadRegressionModelInfo failed for model path: " + options.modelJsonPath);
    }

    SdkPtr<nva2f::IRegressionModel::IBlendshapeSolveModelInfo> blendshapeInfo(
        nva2f::ReadRegressionBlendshapeSolveModelInfo(options.modelJsonPath.c_str())
    );
    if (!blendshapeInfo) {
        throw std::runtime_error(
            "ReadRegressionBlendshapeSolveModelInfo failed for model path: " + options.modelJsonPath
        );
    }

    SdkPtr<nva2x::ICudaStream> cudaStream(nva2x::CreateCudaStream());
    SdkPtr<nva2x::IAudioAccumulator> audioAccumulator(nva2x::CreateAudioAccumulator(16000, 0));
    const std::size_t emotionSize = geometryInfo->GetNetworkInfo().GetEmotionsCount();
    SdkPtr<nva2x::IEmotionAccumulator> emotionAccumulator(
        nva2x::CreateEmotionAccumulator(emotionSize, 300, 0)
    );
    if (!cudaStream || !audioAccumulator || !emotionAccumulator) {
        throw std::runtime_error("Failed to create streaming inference resources");
    }

    const nva2x::IAudioAccumulator* audioAccumulatorPtr = audioAccumulator.get();
    const nva2x::IEmotionAccumulator* emotionAccumulatorPtr = emotionAccumulator.get();
    nva2f::GeometryExecutorCreationParameters geometryParams{};
    geometryParams.cudaStream = cudaStream->Data();
    geometryParams.nbTracks = 1;
    geometryParams.sharedAudioAccumulators = &audioAccumulatorPtr;
    geometryParams.sharedEmotionAccumulators = &emotionAccumulatorPtr;

    // The SDK interactive regression implementation always executes every
    // post-processing animator, even when an execution option omits one.
    const auto regressionParams = geometryInfo->GetExecutorCreationParameters(
        nva2f::IGeometryExecutor::ExecutionOption::All,
        options.frameRateNumerator,
        options.frameRateDenominator
    );
    SdkPtr<nva2f::IGeometryInteractiveExecutor> geometryExecutor(
        // Batch 1 matches the single track. Batch 0 would size the execution
        // buffers for the engine's maximum batch instead.
        nva2f::CreateRegressionGeometryInteractiveExecutor(geometryParams, regressionParams, 1)
    );
    if (!geometryExecutor) {
        throw std::runtime_error("Failed to create regression interactive geometry executor");
    }

    const auto blendshapeParams = blendshapeInfo->GetExecutorCreationParameters(options.executionOption);
    SdkPtr<nva2f::IBlendshapeInteractiveExecutor> executor;
    if (options.useGpuSolver) {
        nva2f::DeviceBlendshapeSolveExecutorCreationParameters params{};
        params.initializationSkinParams = blendshapeParams.initializationSkinParams;
        params.initializationTongueParams = blendshapeParams.initializationTongueParams;
        executor.reset(nva2f::CreateDeviceBlendshapeSolveInteractiveExecutor(geometryExecutor.release(), params));
    } else {
        nva2f::HostBlendshapeSolveExecutorCreationParameters params{};
        params.initializationSkinParams = blendshapeParams.initializationSkinParams;
        params.initializationTongueParams = blendshapeParams.initializationTongueParams;
        executor.reset(nva2f::CreateHostBlendshapeSolveInteractiveExecutor(geometryExecutor.release(), params));
    }
    if (!executor) {
        throw std::runtime_error("Failed to create interactive blendshape executor");
    }
    lifecycle.Stage("executor-created", "mode=streaming-regression");

    if (std::abs(options.inputStrength - 1.0f) > 1e-6f) {
        Check(
            nva2f::SetInteractiveExecutorInputStrength(*executor, options.inputStrength),
            "Failed to set interactive executor input strength"
        );
    }

    nva2f::AnimatorEyesParams eyesParams{};
    if (HasExecutionFlag(options.executionOption, nva2f::IGeometryExecutor::ExecutionOption::Eyes)
        && !nva2f::GetInteractiveExecutorEyesParameters(*executor, eyesParams)) {
        eyesParams.saccadeStrength = 0.0f;
        const std::error_code error = nva2f::SetInteractiveExecutorEyesParameters(*executor, eyesParams);
        if (error) {
            std::cerr << "Warning: failed to disable saccade on interactive eyes animator" << std::endl;
        }
    }

    const std::vector<float> emotion = BuildEmotionTensor(
        geometryInfo->GetNetworkInfo().GetDefaultEmotion(), options
    );
    Check(
        emotionAccumulator->Accumulate(
            0,
            nva2x::HostTensorFloatConstView{emotion.data(), emotion.size()},
            cudaStream->Data()
        ),
        "Failed to accumulate emotion"
    );
    Check(emotionAccumulator->Close(), "Failed to close emotion accumulator");
    Check(
        audioAccumulator->Accumulate(
            nva2x::HostTensorFloatConstView{pcm.data(), pcm.size()}, cudaStream->Data()
        ),
        "Failed to accumulate audio"
    );
    Check(audioAccumulator->Close(), "Failed to close audio accumulator");

    StreamingFrameCollector collector;
    Check(
        nva2f::SetInteractiveExecutorGeometryResultsCallback(
            *executor, &StreamingFrameCollector::GeometryCallback, &collector
        ),
        "Failed to set interactive geometry callback"
    );
    if (executor->GetResultType() == nva2f::IBlendshapeInteractiveExecutor::ResultsType::HOST) {
        Check(
            executor->SetResultsCallback(&StreamingFrameCollector::HostCallback, &collector),
            "Failed to set interactive host blendshape callback"
        );
    } else if (executor->GetResultType() == nva2f::IBlendshapeInteractiveExecutor::ResultsType::DEVICE) {
        Check(
            executor->SetResultsCallback(&StreamingFrameCollector::DeviceCallback, &collector),
            "Failed to set interactive device blendshape callback"
        );
    } else {
        throw std::runtime_error("Unsupported interactive blendshape executor results type");
    }

    std::size_t frameRateNumerator = 0;
    std::size_t frameRateDenominator = 1;
    executor->GetFrameRate(frameRateNumerator, frameRateDenominator);
    const float fps = frameRateDenominator == 0
        ? 0.0f
        : static_cast<float>(frameRateNumerator) / static_cast<float>(frameRateDenominator);
    const std::vector<std::string> blendshapeNames =
        BuildBlendshapeNamesFromParameters(blendshapeParams, executor->GetWeightCount());

    responseStarted = true;
    if (!SendNdjsonHeaders(clientFd, lifecycle)
        || !SendNdjsonRecord(clientFd, BuildStreamingMetadataJson(fps, blendshapeNames), lifecycle, "ndjson-metadata")) {
        return;
    }

    const std::size_t frameCount = executor->GetTotalNbFrames();
    lifecycle.StreamReady(frameCount, fps);
    for (std::size_t frameIndex = 0; frameIndex < frameCount; ++frameIndex) {
        const transport::IoResult peerState = transport::CheckPeerDisconnected(clientFd);
        if (!peerState.Succeeded()) {
            if (peerState.status == transport::IoStatus::PeerClosed) {
                lifecycle.ClientDisconnected("peer-check", peerState.errorNumber);
            } else {
                lifecycle.Failure("peer-check", "peer-check", IoStatusName(peerState.status), peerState.errorNumber);
                lifecycle.Terminal("peer-check-failed");
            }
            return;
        }

        collector.Reset();
        Check(executor->ComputeFrame(frameIndex), "Interactive executor ComputeFrame failed");
        if (collector.callbackError) {
            ThrowOnError(collector.callbackError, "Interactive executor callback reported failure");
        }

        auto frame = collector.TakeFrame();
        if (!frame.has_value()) {
            throw std::runtime_error(
                "Interactive executor did not produce a blendshape frame for index " + std::to_string(frameIndex)
            );
        }
        if (!HasExecutionFlag(options.executionOption, nva2f::IGeometryExecutor::ExecutionOption::Jaw)) {
            frame->jaw.reset();
        }
        if (!HasExecutionFlag(options.executionOption, nva2f::IGeometryExecutor::ExecutionOption::Eyes)) {
            frame->eyes.reset();
        }
        lifecycle.FrameReady(frameIndex);
        if (!SendNdjsonRecord(
                clientFd, BuildStreamingFrameJson(frameIndex, frame.value()), lifecycle, "ndjson-frame"
            )) {
            return;
        }
        lifecycle.FrameSent(frameIndex);
    }

    const std::string complete =
        std::string("{\"type\":\"complete\",\"frame_count\":") + std::to_string(frameCount) + "}";
    if (SendNdjsonRecord(clientFd, complete, lifecycle, "ndjson-complete")) {
        (void)FinishNdjsonResponse(clientFd, lifecycle);
    }
}

std::string BuildInferenceJson(const InferenceOutput& result) {
    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\"fps\":" << result.fps << ",\"blendshape_names\":[";
    for (std::size_t i = 0; i < result.blendshapeNames.size(); ++i) {
        if (i > 0) {
            json << ',';
        }
        json << '"' << JsonEscape(result.blendshapeNames[i]) << '"';
    }
    json << "],\"frames\":[";
    for (std::size_t frameIndex = 0; frameIndex < result.frames.size(); ++frameIndex) {
        if (frameIndex > 0) {
            json << ',';
        }
        json << '[';
        const auto& frame = result.frames[frameIndex];
        for (std::size_t i = 0; i < frame.size(); ++i) {
            if (i > 0) {
                json << ',';
            }
            const float value = std::isfinite(frame[i]) ? frame[i] : 0.0F;
            json << value;
        }
        json << ']';
    }

    if (result.hasJawFrames) {
        json << "],\"jaw_frames\":[";
        for (std::size_t frameIndex = 0; frameIndex < result.jawFrames.size(); ++frameIndex) {
            if (frameIndex > 0) {
                json << ',';
            }
            if (!result.jawFrames[frameIndex].has_value()) {
                json << "null";
                continue;
            }

            json << '[';
            const auto& frame = result.jawFrames[frameIndex].value();
            for (std::size_t i = 0; i < frame.size(); ++i) {
                if (i > 0) {
                    json << ',';
                }
                const float value = std::isfinite(frame[i]) ? frame[i] : 0.0F;
                json << value;
            }
            json << ']';
        }
    }

    if (result.hasEyesRotationFrames) {
        json << "],\"eye_rotation_frames\":[";
        for (std::size_t frameIndex = 0; frameIndex < result.eyesRotationFrames.size(); ++frameIndex) {
            if (frameIndex > 0) {
                json << ',';
            }
            if (!result.eyesRotationFrames[frameIndex].has_value()) {
                json << "null";
                continue;
            }

            json << '[';
            const auto& frame = result.eyesRotationFrames[frameIndex].value();
            for (std::size_t i = 0; i < frame.size(); ++i) {
                if (i > 0) {
                    json << ',';
                }
                const float value = std::isfinite(frame[i]) ? frame[i] : 0.0F;
                json << value;
            }
            json << ']';
        }
    }

    json << "]}";
    return json.str();
}

void HandleRequest(int clientFd, const HttpRequest& request, diagnostics::Lifecycle& lifecycle) {
    if (request.method == "OPTIONS") {
        SendJsonResponse(clientFd, 200, "OK", "{}", lifecycle);
        return;
    }

    if (request.method == "GET" && request.path == "/health") {
        SendJsonResponse(clientFd, 200, "OK", "{\"status\":\"ok\"}", lifecycle);
        return;
    }

    if (request.method == "POST" && request.path == "/blendshapes/stream") {
        if (request.body.empty()) {
            SendJsonResponse(
                clientFd,
                400,
                "Bad Request",
                "{\"error\":\"Request body is empty\"}",
                lifecycle
            );
            return;
        }
        if ((request.body.size() % sizeof(float)) != 0U) {
            SendJsonResponse(
                clientFd,
                400,
                "Bad Request",
                "{\"error\":\"Body size must be divisible by 4 bytes (float32 PCM)\"}",
                lifecycle
            );
            return;
        }

        InferenceOptions options{};
        std::string optionError;
        if (!BuildInferenceOptionsFromRequest(request, options, optionError)) {
            const std::string body =
                std::string("{\"error\":\"") + JsonEscape(optionError) + "\"}";
            SendJsonResponse(clientFd, 400, "Bad Request", body, lifecycle);
            return;
        }

        if (options.mode != InferenceMode::Regression) {
            SendJsonResponse(
                clientFd,
                400,
                "Bad Request",
                "{\"error\":\"Streaming supports regression mode only\"}",
                lifecycle
            );
            return;
        }

        if (access(options.modelJsonPath.c_str(), R_OK) != 0) {
            const std::string body =
                std::string("{\"error\":\"Model config not found: ") +
                JsonEscape(options.modelJsonPath) + "\"}";
            SendJsonResponse(clientFd, 400, "Bad Request", body, lifecycle);
            return;
        }

        std::string modeValidationError;
        if (!ValidateModeForModel(options, modeValidationError)) {
            const std::string body =
                std::string("{\"error\":\"") + JsonEscape(modeValidationError) + "\"}";
            SendJsonResponse(clientFd, 400, "Bad Request", body, lifecycle);
            return;
        }

        std::vector<float> pcm(request.body.size() / sizeof(float));
        std::memcpy(pcm.data(), request.body.data(), request.body.size());

        bool responseStarted = false;
        try {
            lifecycle.Stage("inference-start", "route=stream");
            RunStreamingRegressionInference(clientFd, pcm, options, responseStarted, lifecycle);
        } catch (const std::exception& ex) {
            lifecycle.Failure("inference-failed", "streaming", "exception", 0);
            lifecycle.Terminal("inference-failed");
            if (!responseStarted) {
                const std::string body =
                    std::string("{\"error\":\"") + JsonEscape(ex.what()) + "\"}";
                SendJsonResponse(clientFd, 500, "Internal Server Error", body, lifecycle);
            }
        }
        return;
    }

    if (request.method == "POST" && request.path == "/blendshapes") {
        if (request.body.empty()) {
            SendJsonResponse(
                clientFd,
                400,
                "Bad Request",
                "{\"error\":\"Request body is empty\"}",
                lifecycle
            );
            return;
        }
        if ((request.body.size() % sizeof(float)) != 0U) {
            SendJsonResponse(
                clientFd,
                400,
                "Bad Request",
                "{\"error\":\"Body size must be divisible by 4 bytes (float32 PCM)\"}",
                lifecycle
            );
            return;
        }

        std::vector<float> pcm(request.body.size() / sizeof(float));
        std::memcpy(pcm.data(), request.body.data(), request.body.size());

        InferenceOptions options{};
        std::string optionError;
        if (!BuildInferenceOptionsFromRequest(request, options, optionError)) {
            const std::string body =
                std::string("{\"error\":\"") + JsonEscape(optionError) + "\"}";
            SendJsonResponse(clientFd, 400, "Bad Request", body, lifecycle);
            return;
        }

        if (access(options.modelJsonPath.c_str(), R_OK) != 0) {
            const std::string body =
                std::string("{\"error\":\"Model config not found: ") +
                JsonEscape(options.modelJsonPath) + "\"}";
            SendJsonResponse(clientFd, 400, "Bad Request", body, lifecycle);
            return;
        }

        std::string modeValidationError;
        if (!ValidateModeForModel(options, modeValidationError)) {
            const std::string body =
                std::string("{\"error\":\"") + JsonEscape(modeValidationError) + "\"}";
            SendJsonResponse(clientFd, 400, "Bad Request", body, lifecycle);
            return;
        }

        try {
            lifecycle.Stage("inference-start", "route=batch");
            const InferenceOutput result = RunInference(pcm, options, lifecycle);
            if (HasExecutionFlag(options.executionOption, nva2f::IGeometryExecutor::ExecutionOption::Eyes)
                && !result.hasEyesRotationFrames) {
                lifecycle.Stage("inference-warning", "phase=eyes-output");
            }
            SendJsonResponse(clientFd, 200, "OK", BuildInferenceJson(result), lifecycle);
        } catch (const std::exception& ex) {
            lifecycle.Failure("inference-failed", "batch", "exception", 0);
            lifecycle.Terminal("inference-failed");
            const std::string body =
                std::string("{\"error\":\"") + JsonEscape(ex.what()) + "\"}";
            SendJsonResponse(clientFd, 500, "Internal Server Error", body, lifecycle);
        }
        return;
    }

    SendJsonResponse(clientFd, 404, "Not Found", "{\"error\":\"Route not found\"}", lifecycle);
}

} // namespace

int main() {
    try {
        const InferenceOptions defaults = BuildDefaultInferenceOptions();
        (void)defaults;
        const diagnostics::Config diagnosticsConfig = diagnostics::LoadConfig(
            [](std::string_view name) -> std::optional<std::string> {
                const char* value = std::getenv(std::string(name).c_str());
                if (value == nullptr) {
                    return std::nullopt;
                }
                return value;
            },
            [](std::string_view record) { std::cout << record << std::endl; }
        );

        Check(nva2x::SetCudaDeviceIfNeeded(0), "Failed to set CUDA device 0");

        ScopedFd serverFd(socket(AF_INET, SOCK_STREAM, 0));
        if (serverFd.fd < 0) {
            throw std::runtime_error(std::string("socket() failed: ") + std::strerror(errno));
        }

        int enableReuse = 1;
        if (setsockopt(serverFd.fd, SOL_SOCKET, SO_REUSEADDR, &enableReuse, sizeof(enableReuse)) < 0) {
            throw std::runtime_error(std::string("setsockopt(SO_REUSEADDR) failed: ") + std::strerror(errno));
        }

        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        address.sin_port = htons(static_cast<uint16_t>(kPort));

        if (bind(serverFd.fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
            throw std::runtime_error(std::string("bind() failed: ") + std::strerror(errno));
        }

        if (listen(serverFd.fd, 16) < 0) {
            throw std::runtime_error(std::string("listen() failed: ") + std::strerror(errno));
        }

        std::cout << "Audio2Face API server listening on 0.0.0.0:" << kPort << '\n';
        std::cout << "Default model configuration loaded." << std::endl;

        std::uint64_t nextRequestId = 1;
        while (true) {
            sockaddr_in clientAddr{};
            socklen_t clientAddrLen = sizeof(clientAddr);
            const int acceptedFd = accept(serverFd.fd, reinterpret_cast<sockaddr*>(&clientAddr), &clientAddrLen);
            if (acceptedFd < 0) {
                std::cerr << "accept() failed: " << std::strerror(errno) << std::endl;
                continue;
            }

            const std::uint64_t requestId = nextRequestId++;
            diagnostics::Lifecycle lifecycle(
                requestId,
                diagnosticsConfig,
                [](std::string_view record) { std::cout << record << std::endl; }
            );
            lifecycle.Stage("accepted");
            try {
                ScopedFd clientFd(acceptedFd);
                int disableNagle = 1;
                if (setsockopt(clientFd.fd, IPPROTO_TCP, TCP_NODELAY, &disableNagle, sizeof(disableNagle)) < 0) {
                    lifecycle.Failure("tcp-nodelay", "connection-setup", "error", errno);
                }

                HttpRequest request;
                std::string error;
                const transport::IoResult parseResult = transport::ParseHttpRequest(
                    clientFd.fd, request, error, kRequestIoTimeout, kMaxHeaderBytes
                );
                if (!parseResult.Succeeded()) {
                    lifecycle.Failure(
                        "request-read", "request-read", IoStatusName(parseResult.status), parseResult.errorNumber
                    );
                    if (parseResult.status == transport::IoStatus::PeerClosed) {
                        lifecycle.ClientDisconnected("request-read", parseResult.errorNumber);
                    } else if (parseResult.status == transport::IoStatus::Error
                               && (parseResult.errorNumber == EPROTO || parseResult.errorNumber == EMSGSIZE)) {
                        const std::string body = std::string("{\"error\":\"") + JsonEscape(error) + "\"}";
                        lifecycle.Terminal("request-read-failed");
                        SendJsonResponse(clientFd.fd, 400, "Bad Request", body, lifecycle);
                    } else {
                        lifecycle.Terminal("request-read-failed");
                    }
                } else {
                    lifecycle.SetClientStreamId(request.clientStreamId);
                    lifecycle.Stage("body-complete", "route=" + request.path);
                    HandleRequest(clientFd.fd, request, lifecycle);
                }
            } catch (...) {
                lifecycle.Terminal("unhandled-exception");
                lifecycle.Stage("cleanup-complete");
                throw;
            }

            lifecycle.Terminal("completed");
            lifecycle.Stage("cleanup-complete");
        }
    } catch (const std::exception& ex) {
        std::cerr << "Fatal error: " << ex.what() << std::endl;
        return 1;
    }
}
