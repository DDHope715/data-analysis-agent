#!/usr/bin/env bash
set -e
[ ! -f .env ] && echo "[ERROR] .env 文件不存在，请先复制 .env.sample 并填写" && exit 1
echo "[BUILD] 构建镜像..."
docker compose build --no-cache
echo "[BUILD] 完成"
