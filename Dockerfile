# ─── Stage 1: Build ────────────────────────────────────────────────────────────
# Use the official Go image to compile the binary.
# This stage is temporary — it won't be in the final image.
FROM golang:1.26 AS builder

WORKDIR /app

# Download dependencies first (cached separately so rebuilds are fast)
COPY go.mod go.sum ./
RUN go mod download

# Copy source code and build a fully static binary
COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -ldflags="-s -w" -o ais_server .


# ─── Stage 2: Final image ──────────────────────────────────────────────────────
# Use scratch (completely empty base) — no OS, no shell, just the binary.
# This keeps the final image at ~15-20 MB total.
FROM scratch

# Set working directory — ai.json and .env are expected here at runtime
WORKDIR /app

# Copy the compiled binary from the build stage
COPY --from=builder /app/ais_server /app/ais_server

EXPOSE 8000

ENTRYPOINT ["/app/ais_server"]
