#include "transport.h"

#include <cerrno>
#include <charconv>
#include <cctype>
#include <cstring>
#include <limits>
#include <poll.h>
#include <sys/socket.h>

#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>

namespace transport {
namespace {

constexpr std::size_t kRecvChunkBytes = 8192;

std::string Trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::string ToLower(std::string value) {
    for (char& character : value) {
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    }
    return value;
}

IoResult SocketError() {
    return {IoStatus::Error, errno};
}

IoResult WaitForSocket(
    int fd,
    short events,
    std::chrono::steady_clock::time_point deadline
) {
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return {IoStatus::TimedOut, ETIMEDOUT};
        }

        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        const int timeoutMs = remaining.count() > 0
            ? static_cast<int>(std::min<std::int64_t>(remaining.count(), std::numeric_limits<int>::max()))
            : 1;
        pollfd pollFd{fd, events, 0};
        const int pollResult = poll(&pollFd, 1, timeoutMs);
        if (pollResult == 0) {
            return {IoStatus::TimedOut, ETIMEDOUT};
        }
        if (pollResult < 0) {
            if (errno == EINTR) {
                continue;
            }
            return SocketError();
        }
        if ((pollFd.revents & events) != 0) {
            return {IoStatus::Ok, 0};
        }
        if ((pollFd.revents & POLLHUP) != 0) {
            return {IoStatus::PeerClosed, 0};
        }
        if ((pollFd.revents & (POLLERR | POLLNVAL)) != 0) {
            int socketError = 0;
            socklen_t socketErrorSize = sizeof(socketError);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &socketError, &socketErrorSize) != 0) {
                return SocketError();
            }
            return {IoStatus::Error, socketError == 0 ? EIO : socketError};
        }
    }
}

IoResult ReceiveSome(
    int fd,
    char* buffer,
    std::size_t size,
    std::chrono::steady_clock::time_point deadline,
    ssize_t& received
) {
    while (true) {
        const IoResult ready = WaitForSocket(fd, POLLIN, deadline);
        if (!ready.Succeeded()) {
            return ready;
        }

        received = recv(fd, buffer, size, MSG_DONTWAIT);
        if (received > 0) {
            return {IoStatus::Ok, 0};
        }
        if (received == 0) {
            return {IoStatus::PeerClosed, 0};
        }
        if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            return SocketError();
        }
    }
}

IoResult ReceiveInto(
    int fd,
    std::string& destination,
    std::chrono::steady_clock::time_point deadline
) {
    std::array<char, kRecvChunkBytes> buffer{};
    ssize_t received = 0;
    const IoResult result = ReceiveSome(fd, buffer.data(), buffer.size(), deadline, received);
    if (result.Succeeded()) {
        destination.append(buffer.data(), static_cast<std::size_t>(received));
    }
    return result;
}

std::string DescribeReadFailure(const IoResult& result, std::string_view stage) {
    if (result.status == IoStatus::TimedOut) {
        return "Timed out while reading " + std::string(stage);
    }
    if (result.status == IoStatus::PeerClosed) {
        return "Connection closed while reading " + std::string(stage);
    }
    return "recv() failed while reading " + std::string(stage) + ": " + std::strerror(result.errorNumber);
}

} // namespace

IoResult SendAll(int fd, std::string_view data, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::size_t sent = 0;
    while (sent < data.size()) {
        const IoResult ready = WaitForSocket(fd, POLLOUT, deadline);
        if (!ready.Succeeded()) {
            return ready;
        }

        const ssize_t written = send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (written > 0) {
            sent += static_cast<std::size_t>(written);
            continue;
        }
        if (written == 0) {
            return {IoStatus::PeerClosed, 0};
        }
        if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            return SocketError();
        }
    }
    return {IoStatus::Ok, 0};
}

IoResult ParseHttpRequest(
    int fd,
    HttpRequest& request,
    std::string& errorMessage,
    std::chrono::milliseconds timeout,
    std::size_t maxHeaderBytes
) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::string raw;
    raw.reserve(4096);

    std::size_t headerEnd = std::string::npos;
    while (headerEnd == std::string::npos) {
        const IoResult result = ReceiveInto(fd, raw, deadline);
        if (!result.Succeeded()) {
            errorMessage = DescribeReadFailure(result, "headers");
            return result;
        }
        headerEnd = raw.find("\r\n\r\n");
        if ((headerEnd == std::string::npos && raw.size() > maxHeaderBytes)
            || (headerEnd != std::string::npos && headerEnd + 4 > maxHeaderBytes)) {
            errorMessage = "Request headers are too large";
            return {IoStatus::Error, EMSGSIZE};
        }
    }

    const std::string headers = raw.substr(0, headerEnd);
    request.body = raw.substr(headerEnd + 4);

    std::istringstream headerStream(headers);
    std::string requestLine;
    if (!std::getline(headerStream, requestLine)) {
        errorMessage = "Missing request line";
        return {IoStatus::Error, EPROTO};
    }
    requestLine = Trim(requestLine);

    std::istringstream requestLineStream(requestLine);
    if (!(requestLineStream >> request.method >> request.path)) {
        errorMessage = "Malformed request line";
        return {IoStatus::Error, EPROTO};
    }

    std::size_t contentLength = 0;
    request.clientStreamId.reset();
    std::string line;
    while (std::getline(headerStream, line)) {
        line = Trim(line);
        if (line.empty()) {
            continue;
        }

        const auto separator = line.find(':');
        if (separator == std::string::npos) {
            continue;
        }
        const std::string key = ToLower(Trim(line.substr(0, separator)));
        const std::string value = Trim(line.substr(separator + 1));
        if (key == "content-length") {
            const auto [ptr, ec] = std::from_chars(
                value.data(), value.data() + value.size(), contentLength
            );
            if (ec != std::errc() || ptr != value.data() + value.size()) {
                errorMessage = "Invalid content-length value";
                return {IoStatus::Error, EPROTO};
            }
        } else if (key == "x-client-stream-id") {
            request.clientStreamId = value;
        }
    }

    while (request.body.size() < contentLength) {
        const IoResult result = ReceiveInto(fd, request.body, deadline);
        if (!result.Succeeded()) {
            errorMessage = DescribeReadFailure(result, "request body");
            return result;
        }
    }
    if (request.body.size() > contentLength) {
        request.body.resize(contentLength);
    }

    request.query.clear();
    const auto queryPos = request.path.find('?');
    if (queryPos != std::string::npos) {
        request.query = request.path.substr(queryPos + 1);
        request.path.resize(queryPos);
    }
    return {IoStatus::Ok, 0};
}

IoResult CheckPeerDisconnected(int fd) {
    pollfd pollFd{fd, POLLIN, 0};
    const int pollResult = poll(&pollFd, 1, 0);
    if (pollResult == 0) {
        return {IoStatus::Ok, 0};
    }
    if (pollResult < 0) {
        return SocketError();
    }
    if ((pollFd.revents & POLLHUP) != 0) {
        return {IoStatus::PeerClosed, 0};
    }
    if ((pollFd.revents & (POLLERR | POLLNVAL)) != 0) {
        int socketError = 0;
        socklen_t socketErrorSize = sizeof(socketError);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &socketError, &socketErrorSize) != 0) {
            return SocketError();
        }
        return {IoStatus::Error, socketError == 0 ? EIO : socketError};
    }
    if ((pollFd.revents & POLLIN) == 0) {
        return {IoStatus::Ok, 0};
    }

    char byte = 0;
    const ssize_t received = recv(fd, &byte, sizeof(byte), MSG_PEEK | MSG_DONTWAIT);
    if (received == 0) {
        return {IoStatus::PeerClosed, 0};
    }
    if (received > 0 || errno == EAGAIN || errno == EWOULDBLOCK) {
        return {IoStatus::Ok, 0};
    }
    return SocketError();
}

} // namespace transport
