#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace transport {

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::string body;
    std::optional<std::string> clientStreamId;
};

enum class IoStatus {
    Ok,
    TimedOut,
    PeerClosed,
    Error,
};

struct IoResult {
    IoStatus status;
    int errorNumber;

    bool Succeeded() const { return status == IoStatus::Ok; }
};

IoResult SendAll(int fd, std::string_view data, std::chrono::milliseconds timeout);
IoResult ParseHttpRequest(
    int fd,
    HttpRequest& request,
    std::string& errorMessage,
    std::chrono::milliseconds timeout,
    std::size_t maxHeaderBytes
);
IoResult CheckPeerDisconnected(int fd);

} // namespace transport
