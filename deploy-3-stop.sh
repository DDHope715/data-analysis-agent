#!/usr/bin/env bash
set -e
echo "[STOP] 停止并移除容器..."
docker compose down
echo "[STOP] 完成"
