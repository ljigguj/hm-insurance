-- 新安装自动执行。已有库也可单独执行此脚本，不修改原业务表。
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    subject VARCHAR(12) NOT NULL,
    fields JSONB NOT NULL,
    revision UUID NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id, subject)
);
