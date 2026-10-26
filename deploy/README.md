# Milvus standalone 部署参考

本仓库**不**内置 Milvus 的 compose 文件：官方文件按版本发布，手抄或改写过
的服务定义会与官方支持的部署方式分叉。这里只记录版本、官方地址与步骤。

## 服务器版本

执行 `uv run python -c "from pymilvus import MilvusClient; from app.config import settings; print(MilvusClient(settings.milvus_uri).get_server_version())"`
实测：**2.5.6**。

## 官方 standalone compose

- 地址：<https://github.com/milvus-io/milvus/releases/download/v2.5.6/milvus-standalone-docker-compose.yml>
- 由官方 release 直接提供，包含 etcd + MinIO + milvus-standalone 三个服务；
  对外端口 `19530`（gRPC）、`9091`（HTTP / 指标）。

## 启动步骤

```bash
# 下载官方文件（不要手写）
curl -fL -o deploy/milvus-standalone.yml \
  https://github.com/milvus-io/milvus/releases/download/v2.5.6/milvus-standalone-docker-compose.yml

docker compose -f deploy/milvus-standalone.yml up -d
curl http://localhost:9091/healthz   # 返回 OK
```

## 注意

- 默认处于**本地开发**配置：MinIO / etcd 的默认凭据只适合开发，
  不要把端口暴露到公网，也不要把任何口令写进本文件或 `.env.example`。
- 有口令就只写本机 `.env` 的 `MILVUS_TOKEN`；没有就保持空。
- 本仓库的开发机把 Milvus 跑在 `192.168.172.130`，与 MySQL 同机；
  应用侧只认 `.env` 里的 `MILVUS_URI`。
