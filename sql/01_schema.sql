-- mew · 电商智能客服 · 建表脚本
--
-- 用法：mysql -u root -p --default-character-set=utf8mb4 < sql/01_schema.sql
--
-- 开头必须 SET NAMES utf8mb4：客户端默认字符集可能是 latin1，那样表里的
-- 中文注释和中文数据会存成乱码（Docker 镜像里的 mysql 客户端就是这个毛病，
-- 本地 Windows 客户端不一定，但脚本要能两边跑）。
SET NAMES utf8mb4;

CREATE DATABASE IF NOT EXISTS mew
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_0900_ai_ci;

USE mew;

-- ── 1. 会话 ──────────────────────────────────────────────────────────
-- 一次从开始到结束的对话。status 是代码里的状态机，所以用英文封闭取值；
-- 中文说明写在 COMMENT 里，浏览数据时照样看得懂。
CREATE TABLE conversations (
  id         BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  session_id VARCHAR(64) NOT NULL COMMENT '客户端传来的会话标识（沿用 ch01 的 session_id），对外的会话身份',
  user_id    VARCHAR(64) NULL COMMENT '用户标识。目前没有用户体系与鉴权，先留列',
  status     ENUM('active','handoff','closed') NOT NULL DEFAULT 'active'
             COMMENT 'active=进行中 handoff=已转人工 closed=已结束',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  -- 对外标识与内部主键分开：外键只要 8 字节，客户端改会话标识也不动主键。
  UNIQUE KEY uk_session_id (session_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='会话：一次从开始到结束的对话';

-- ── 2. 消息流水 ──────────────────────────────────────────────────────
-- 一轮对话里的每一条都留档，出问题能倒查。role 三值对齐 OpenAI 协议：
-- assistant 可能带着 tool_calls（模型开的申请单），tool 是工具返回的结果，
-- 两者靠 tool_call_id 配对，所以是两条独立记录而不是一条。
CREATE TABLE messages (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  conversation_id BIGINT UNSIGNED NOT NULL,
  role            ENUM('user','assistant','tool') NOT NULL
                  COMMENT '对齐 OpenAI 协议；tool 是工具返回，assistant 可能带着 tool_calls',
  content         TEXT NULL COMMENT '文本内容。带 tool_calls 的 assistant 消息 content 可以为空',
  -- 存 OpenAI 线格式（id / type / function{name,arguments}）而不是 LangChain 的内部
  -- 形状：应用侧统一说 OpenAI 协议，读出来能直接还原成 AIMessage(tool_calls=[...])。
  tool_calls      JSON NULL COMMENT 'assistant 开出的工具申请单，原样存 OpenAI 线格式',
  tool_call_id    VARCHAR(64) NULL COMMENT 'role=tool 时，指明这条结果回填的是哪张申请单',
  created_at      DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3)
                  COMMENT '毫秒精度：一轮里工具往返会连插好几条，秒级分不出先后',
  PRIMARY KEY (id),
  KEY idx_conversation (conversation_id, id),
  CONSTRAINT fk_messages_conversation FOREIGN KEY (conversation_id) REFERENCES conversations (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='消息流水：一轮里每条都留档，出问题能倒查';

-- ── 3. FAQ 知识库 ────────────────────────────────────────────────────
-- query_faq 工具的数据源。category 用 VARCHAR 不用 ENUM：值是内容不是状态机，
-- 业务加分类时不该被 ALTER TABLE 卡住。
CREATE TABLE faq (
  id         BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  question   VARCHAR(255) NOT NULL,
  answer     TEXT NOT NULL,
  category   VARCHAR(32) NOT NULL COMMENT '分类：订单/物流/退换货/支付/发票/账号/其他',
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  KEY idx_category (category)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='常见问答，query_faq 工具的数据源';

-- ── 4. 人工工单 ──────────────────────────────────────────────────────
-- create_ticket 工具写入。ticket_no 由应用生成（TK+日期+序列），不做自增拼接：
-- 自增拼出来的工单号在分库、迁移、重放时会断。DB 只负责唯一约束。
CREATE TABLE tickets (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  ticket_no       VARCHAR(32) NOT NULL COMMENT '工单号，对外展示。应用侧生成，不靠自增拼接',
  conversation_id BIGINT UNSIGNED NOT NULL COMMENT '关联会话',
  description     TEXT NOT NULL COMMENT '问题描述',
  type            VARCHAR(32) NOT NULL
                  COMMENT '工单类型，取值与 ch01 的 IssueType 对齐（退款/退货/换货/维修/物流/质量问题/发票/投诉/其他）',
  status          ENUM('pending','processing','resolved','closed') NOT NULL DEFAULT 'pending'
                  COMMENT 'pending=待处理 processing=处理中 resolved=已解决 closed=已关闭',
  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  UNIQUE KEY uk_ticket_no (ticket_no),
  KEY idx_conversation (conversation_id),
  KEY idx_status (status),
  CONSTRAINT fk_tickets_conversation FOREIGN KEY (conversation_id) REFERENCES conversations (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='人工工单，create_ticket 工具写入';
