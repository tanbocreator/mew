SET NAMES utf8mb4;

-- =============================================================
-- ch08 · 即插即用工具系统 · 建表 DDL
-- 本章新建 tool_audit_logs：每次工具调用一行，含被权限拒/被校验拦的调用。
-- 审计不挂外键：它是观测，不是业务事实；写入失败不反向影响工具执行。
-- =============================================================

CREATE TABLE tool_audit_logs (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  conversation_id BIGINT UNSIGNED NULL                    COMMENT '所属会话,不挂外键',
  tool_call_id    VARCHAR(64)     NULL                    COMMENT '本轮工具调用 id',
  tool_name       VARCHAR(128)    NOT NULL                COMMENT '工具名',
  source          VARCHAR(64)     NOT NULL                COMMENT 'builtin / mcp:<server> / unknown',
  arguments       JSON            NULL                    COMMENT '调用参数,中文不转义',
  result_summary  TEXT            NULL                    COMMENT '结果或错误摘要(截断)',
  status          ENUM('成功','失败','超时','校验拦下','权限拒绝') NOT NULL COMMENT '本次调用的结局',
  error           TEXT            NULL                    COMMENT '失败/超时/拦下的原因',
  retries         INT             NOT NULL DEFAULT 0      COMMENT '实际重试次数',
  elapsed_ms      INT             NOT NULL DEFAULT 0      COMMENT '含重试的总耗时',
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '调用时间',
  PRIMARY KEY (id),
  KEY idx_audit_conversation (conversation_id),
  KEY idx_audit_tool_call (tool_call_id),
  KEY idx_audit_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='工具调用审计';
