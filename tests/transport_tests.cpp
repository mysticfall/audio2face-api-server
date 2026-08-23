#include "transport.h"

#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <iostream>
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

struct SocketPair {
    ~SocketPair() {
        if (fds[0] >= 0) {
            close(fds[0]);
        }
        if (fds[1] >= 0) {
            close(fds[1]);
        }
    }

    bool Open() { return Expect(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair succeeds"); }

    int fds[2]{-1, -1};
};

bool TestSuccessfulSend() {
    SocketPair sockets;
    if (!sockets.Open()) {
        return false;
    }

    const transport::IoResult result = transport::SendAll(
        sockets.fds[0], "ping", std::chrono::milliseconds(50)
    );
    char received[4]{};
    const ssize_t read = recv(sockets.fds[1], received, sizeof(received), 0);
    return Expect(result.status == transport::IoStatus::Ok, "send completes")
        && Expect(read == static_cast<ssize_t>(sizeof(received)), "peer receives complete send")
        && Expect(std::string_view(received, sizeof(received)) == "ping", "peer receives sent bytes");
}

bool TestBlockedSendDeadline() {
    SocketPair sockets;
    if (!sockets.Open()) {
        return false;
    }

    const std::vector<char> payload(4 * 1024 * 1024, 'x');
    const auto start = std::chrono::steady_clock::now();
    const transport::IoResult result = transport::SendAll(
        sockets.fds[0], std::string_view(payload.data(), payload.size()), std::chrono::milliseconds(50)
    );
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return Expect(result.status == transport::IoStatus::TimedOut, "blocked send times out")
        && Expect(elapsed < std::chrono::milliseconds(500), "blocked send honours deadline");
}

bool TestPeerDisconnect() {
    SocketPair sockets;
    if (!sockets.Open()) {
        return false;
    }

    if (!Expect(close(sockets.fds[1]) == 0, "peer closes")) {
        return false;
    }
    sockets.fds[1] = -1;
    const transport::IoResult result = transport::CheckPeerDisconnected(sockets.fds[0]);
    return Expect(result.status == transport::IoStatus::PeerClosed, "closed peer is detected");
}

bool TestBufferedPeerDisconnect() {
    SocketPair sockets;
    if (!sockets.Open()) {
        return false;
    }

    constexpr std::string_view kBufferedData = "buffered";
    if (!Expect(
            send(sockets.fds[1], kBufferedData.data(), kBufferedData.size(), 0)
                == static_cast<ssize_t>(kBufferedData.size()),
            "peer buffers data before closing"
        ) || !Expect(close(sockets.fds[1]) == 0, "peer closes after buffering data")) {
        return false;
    }
    sockets.fds[1] = -1;

    const transport::IoResult result = transport::CheckPeerDisconnected(sockets.fds[0]);
    return Expect(result.status == transport::IoStatus::PeerClosed, "buffered hangup is detected");
}

bool TestIncompleteSlowBodyDeadline() {
    SocketPair sockets;
    if (!sockets.Open()) {
        return false;
    }

    const std::string request = "POST /blendshapes HTTP/1.1\r\nContent-Length: 4\r\n\r\nab";
    if (!Expect(
            send(sockets.fds[1], request.data(), request.size(), 0) == static_cast<ssize_t>(request.size()),
            "request prefix is sent"
        )) {
        return false;
    }

    transport::HttpRequest parsed;
    std::string error;
    const transport::IoResult result = transport::ParseHttpRequest(
        sockets.fds[0], parsed, error, std::chrono::milliseconds(50), 64 * 1024
    );
    return Expect(result.status == transport::IoStatus::TimedOut, "incomplete body times out")
        && Expect(error == "Timed out while reading request body", "body timeout is reported");
}

bool TestCompletedHeaderLimit() {
    SocketPair sockets;
    if (!sockets.Open()) {
        return false;
    }

    constexpr std::string_view kRequest = "GET / HTTP/1.1\r\n\r\n";
    if (!Expect(
            send(sockets.fds[1], kRequest.data(), kRequest.size(), 0) == static_cast<ssize_t>(kRequest.size()),
            "boundary header is sent"
        )) {
        return false;
    }

    transport::HttpRequest parsed;
    std::string error;
    const transport::IoResult result = transport::ParseHttpRequest(
        sockets.fds[0], parsed, error, std::chrono::milliseconds(50), kRequest.size() - 1
    );
    return Expect(result.status == transport::IoStatus::Error, "oversized completed header is rejected")
        && Expect(result.errorNumber == EMSGSIZE, "header limit reports EMSGSIZE")
        && Expect(error == "Request headers are too large", "header limit is reported");
}

bool TestClientStreamIdHeader() {
    SocketPair sockets;
    if (!sockets.Open()) {
        return false;
    }

    constexpr std::string_view kRequest =
        "GET /health HTTP/1.1\r\nX-Client-Stream-Id: session-42\r\nContent-Length: 0\r\n\r\n";
    if (!Expect(
            send(sockets.fds[1], kRequest.data(), kRequest.size(), 0) == static_cast<ssize_t>(kRequest.size()),
            "request with client stream id is sent"
        )) {
        return false;
    }

    transport::HttpRequest parsed;
    std::string error;
    const transport::IoResult result = transport::ParseHttpRequest(
        sockets.fds[0], parsed, error, std::chrono::milliseconds(50), 64 * 1024
    );
    return Expect(result.status == transport::IoStatus::Ok, "request with client stream id parses")
        && Expect(parsed.clientStreamId.has_value(), "client stream id is retained")
        && Expect(parsed.clientStreamId.value() == "session-42", "client stream id remains opaque");
}

} // namespace

int main() {
    bool passed = true;
    passed = TestSuccessfulSend() && passed;
    passed = TestBlockedSendDeadline() && passed;
    passed = TestPeerDisconnect() && passed;
    passed = TestBufferedPeerDisconnect() && passed;
    passed = TestIncompleteSlowBodyDeadline() && passed;
    passed = TestCompletedHeaderLimit() && passed;
    passed = TestClientStreamIdHeader() && passed;
    return passed ? 0 : 1;
}
