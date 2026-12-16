# Langfuse 自部署参考（ch09）

本仓库**不**内置 Langfuse 的 compose 文件：官方文件按版本发布，手抄或改写过的
服务定义会与官方支持的部署方式分叉。这里只记录版本、官方地址与步骤。

## 服务器版本

实测 `GET /api/public/health` 返回 `{"status":"OK","version":"4.99.0"}`
（2026-12-16，<http://192.168.172.130:3000/api/public/health>）。

| 服务 | 镜像 | 说明 |
|---|---|---|
| langfuse-web | `docker.langfuse.com/langfuse/langfuse:4.99.0` | UI + API，端口 3000 |
| langfuse-worker | `docker.langfuse.com/langfuse/langfuse-worker:4.99.0` | 异步写入 |
| clickhouse | `clickhouse/clickhouse-server:26.3.62.3` | 事件 / observation 存储 |
| postgres | `postgres:17` | 元数据库 |
| redis | `redis:7` | 队列 |
| minio | `cgr.dev/chainguard/minio` | 事件 blob 存储 |

官方 compose 还带 `langfuse-ai-gateway` 服务，本章不用它，起服务时按服务名
显式列出要起的六个服务来跳过。

## 官方文件与文档

- 官方 compose：<https://github.com/langfuse/langfuse/blob/v4.99.0/docker-compose.yml>
  （raw：`https://raw.githubusercontent.com/langfuse/langfuse/v4.99.0/docker-compose.yml`）
- 自部署文档：<https://langfuse.com/self-hosting>
- 无头初始化（`LANGFUSE_INIT_*`）：
  <https://langfuse.com/self-hosting/administration/headless-initialization>
- Python SDK LangChain / LangGraph 集成：
  <https://langfuse.com/docs/integrations/frameworks/langchain>
  （v3+ 用 `from langfuse.langchain import CallbackHandler`）

## 启动步骤（开发机 192.168.172.130，`~/langfuse/`）

```bash
mkdir -p ~/langfuse && cd ~/langfuse
curl -fL -o docker-compose.yml \
  https://raw.githubusercontent.com/langfuse/langfuse/v4.99.0/docker-compose.yml

# .env：随机口令 + 无头初始化（组织 mew / 项目 mew-help / 初始用户 / API Key）
# 口令、登录账号与 API Key 只写 VM 的 ~/langfuse/.env，不进本仓库。
docker compose up -d postgres redis clickhouse minio langfuse-web langfuse-worker
curl http://127.0.0.1:3000/api/public/health    # {"status":"OK","version":"4.99.0"}
```

本机的 Docker daemon 经代理访问 `docker.io` 很慢 / 超时；postgres 17 与
clickhouse 26.3.62.3 当时改用 `crane` 从快镜像源拉成 tarball 再 `docker load`
（digest 与上表镜像一致），官方 compose 文件一行未改。

### 端口覆盖（`docker-compose.override.yml`）

官方 compose 把基础设施端口绑在宿主机 `127.0.0.1`，与本机已有项目冲突，用
override（`ports: !override`）挪开；服务之间仍走 compose 内网，不受影响：

| 服务 | 官方端口 | 实际映射 | 冲突原因 |
|---|---|---|---|
| redis | 127.0.0.1:6379 | 127.0.0.1:16379 | realtimehub-redis 占用 6379 |
| clickhouse | 127.0.0.1:8123 / 9000 | 127.0.0.1:18123 / 19000 | milvus-minio 占用 9000 |
| minio 控制台 | 127.0.0.1:9091 | 127.0.0.1:19091 | 9091 留给 milvus |
| minio API | 9090 | 9090 | 不变（浏览器要从这里下载媒体；`.env` 的 `LANGFUSE_S3_MEDIA_UPLOAD_ENDPOINT` 填 `http://192.168.172.130:9090`） |

## 注意

- 自部署地址：<http://192.168.172.130:3000>。初始登录账号在 VM
  `~/langfuse/.env` 的 `LANGFUSE_INIT_USER_EMAIL` / `LANGFUSE_INIT_USER_PASSWORD`；
  项目 API Key 在 VM `.env` 的 `LANGFUSE_INIT_PROJECT_PUBLIC_KEY` /
  `LANGFUSE_INIT_PROJECT_SECRET_KEY`。应用侧只写本机 `.env` 的 `LANGFUSE_BASE_URL` /
  `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`，`.env.example` 里留空。
- `TELEMETRY_ENABLED=false`：链路数据不出自家服务器。
- **v4 是 events_only 模式**：trace 走 OpenTelemetry 上报，旧的公共 REST 接口
  `/api/public/traces` 不可用（会返回 "events_only mode" 提示）。核对是否入库
  看 ClickHouse `default.events_core` / `events_full`，或直接开 UI。
- Langfuse 容器 `restart: always`，VM 重启后自启；Milvus 那套要手动
  `cd ~/milvus && docker compose up -d`。
