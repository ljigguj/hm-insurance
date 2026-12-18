import { LockOutlined, UserOutlined } from '@ant-design/icons';
import { Alert, Button, Form, Input, Modal } from 'antd';
import { useState } from 'react';

import { authenticate } from './api';
import type { AuthSession } from './types';

interface AuthModalProps {
  open: boolean;
  onCancel: () => void;
  onSuccess: (session: AuthSession) => void;
}

interface AuthFormValues {
  username: string;
  email?: string;
  password: string;
}

export function AuthModal({ open, onCancel, onSuccess }: AuthModalProps) {
  const [form] = Form.useForm<AuthFormValues>();
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const register = mode === 'register';

  async function submit(values: AuthFormValues) {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const body = { username: values.username.trim(), password: values.password };
      const session = await authenticate(mode, register ? { ...body, email: values.email?.trim() } : body);
      form.resetFields();
      onSuccess(session);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '请求失败，请重试');
    } finally {
      setBusy(false);
    }
  }

  function switchMode() {
    setMode(register ? 'login' : 'register');
    setError('');
    form.resetFields();
  }

  return (
    <Modal
      open={open}
      onCancel={() => { if (!busy) onCancel(); }}
      footer={null}
      width={420}
      destroyOnHidden
      centered
      afterClose={() => {
        setError('');
        setMode('login');
      }}
    >
      <div className="auth-modal__header">
        <h2>{register ? '注册安心保账号' : '登录安心保'}</h2>
      </div>
      <Form form={form} layout="vertical" onFinish={submit} preserve={false}>
        <Form.Item label={register ? '用户名' : '用户名或邮箱'} name="username"
          rules={[{ required: true, whitespace: true, message: '请输入用户名' }]}>
          <Input prefix={<UserOutlined />} autoComplete="username" />
        </Form.Item>
        {register && <Form.Item label="邮箱" name="email"
          rules={[{ required: true, type: 'email', message: '请输入有效邮箱' }]}
        >
          <Input autoComplete="email" />
        </Form.Item>}
        <Form.Item label="密码" name="password" rules={[{ required: true, message: '请输入密码' },
          ...(register ? [{ min: 6, message: '密码至少需要 6 位' }] : [])]}>
          <Input.Password prefix={<LockOutlined />} autoComplete={register ? 'new-password' : 'current-password'} />
        </Form.Item>
        {error && <Alert type="error" role="alert" message={error} />}
        <Button block type="primary" htmlType="submit" loading={busy}>
          {register ? '注册并登录' : '登录'}
        </Button>
        <Button disabled={busy} type="link" onClick={switchMode}>
          {register ? '已有账号，去登录' : '注册账号'}
        </Button>
      </Form>
    </Modal>
  );
}
