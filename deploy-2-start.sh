#!/usr/bin/env bash
set -e
echo "[START] 启动服务..."
docker compose up -d
echo "[START] 服务已启动：http://localhost:5000"
docker compose ps
