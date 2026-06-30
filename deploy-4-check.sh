#!/usr/bin/env bash
echo "=== 容器状态 ==="
docker compose ps
echo ""
echo "=== 最近 50 行日志 ==="
docker compose logs --tail=50 app
echo ""
echo "=== 日志文件列表 ==="
ls -lh logs/ 2>/dev/null || echo "logs/ 目录不存在或为空"
