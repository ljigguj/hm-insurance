import { DeleteOutlined, EditOutlined, PlusOutlined } from '@ant-design/icons';
import {
  Alert, AutoComplete, Button, Drawer, Form, Input, InputNumber, Modal, Popconfirm, Radio, Select, Spin,
} from 'antd';
import { useEffect, useState } from 'react';

import { ApiError, confirmProfile, deleteProfile, listProfiles } from './api';
import { CATEGORY_LABELS } from './categoryLabels';
import type { ProfileDraft, ProfileFields, SavedProfile } from './types';

interface Props {
  accessToken: string;
  drafts: ProfileDraft[];
  onDismiss: (subject: string) => void;
  onClose: () => void;
  onSessionExpired: () => void;
}

const subjects = ['本人', '父亲', '母亲', '配偶', '儿子', '女儿', '大儿子', '小儿子', '大女儿', '小女儿'];
const subjectPattern = /^(本人|父亲|母亲|配偶|[大小二三四五]?(儿子|女儿|孩子)[1-9]?)$/;
const categories = { ...CATEGORY_LABELS, medical: '医疗险' } as Record<string, string>;

function describe(fields: ProfileFields) {
  return [
    fields.age != null && `${fields.age} 岁`,
    fields.occupation,
    fields.has_social_security != null && (fields.has_social_security ? '有社保' : '无社保'),
    fields.annual_budget != null && `年预算 ${fields.annual_budget.toLocaleString()} 元`,
    fields.preferences?.map((key) => categories[key]).join('、'),
  ].filter(Boolean).join(' · ');
}

export function MemoryDrawer({ accessToken, drafts, onDismiss, onClose, onSessionExpired }: Props) {
  const [profiles, setProfiles] = useState<SavedProfile[]>([]);
  const [editing, setEditing] = useState<ProfileDraft | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [reload, setReload] = useState(0);

  useEffect(() => {
    let ignore = false;
    setLoading(true);
    listProfiles(accessToken).then((data) => {
      if (!ignore) setProfiles(data);
    }).catch((reason) => {
      if (ignore) return;
      if (reason instanceof ApiError && reason.status === 401) onSessionExpired();
      else setError('资料加载失败，请稍后刷新。');
    }).finally(() => {
      if (!ignore) setLoading(false);
    });
    return () => { ignore = true; };
  }, [accessToken, onSessionExpired, reload]);

  function edit(item: ProfileDraft) {
    setError('');
    setEditing(item);
  }

  async function change(subject: string, perform: () => Promise<unknown>) {
    setSaving(true);
    setError('');
    try {
      await perform();
      onDismiss(subject);
      setEditing(null);
      setReload((v) => v + 1);
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === 401) return onSessionExpired();
      if (reason instanceof ApiError && reason.status === 409) {
        onDismiss(subject);
        setEditing(null);
        setReload((v) => v + 1);
        setError('这位成员的资料已变化，已重新加载，请核对后再修改。');
      } else {
        setError(reason instanceof ApiError && reason.status === 422
          ? '请检查资料格式，至少填写一项有效信息。'
          : '操作未完成，请稍后重试。');
      }
    } finally {
      setSaving(false);
    }
  }

  function save({ subject, fields }: ProfileDraft) {
    if (!editing) return;
    const cleaned = { ...fields, occupation: fields.occupation?.trim() || undefined };
    if (!describe(cleaned)) {
      setError('至少填写一项资料。清空所有资料请使用删除功能。');
      return;
    }
    if (!editing.revision && profiles.some((p) => p.subject === subject)) {
      setError('这位成员已有资料，请在下方已保存的资料中编辑。');
      return;
    }
    void change(editing.subject || subject, () => confirmProfile(accessToken, {
      subject, fields: cleaned, revision: editing.revision,
    }));
  }

  return (
    <Drawer title="记忆管理" open width={440} onClose={onClose} closable={!saving} maskClosable={!saving}>
      <p className="memory-note">确认后的资料会用于本账号以后的保险咨询。删除资料会停止跨会话使用，原聊天记录和已保存方案会保留。</p>
      {error && !editing && <Alert type="warning" message={error} action={
        <Button type="link" onClick={() => { setError(''); setReload((v) => v + 1); }}>刷新</Button>
      } />}
      <Spin spinning={loading || saving}>
        {drafts.length > 0 && <h3>本次咨询 · 待确认</h3>}
        {drafts.map((item) => (
          <section key={item.subject} className="memory-item memory-item--draft">
            <strong>{item.subject}</strong>
            <p>{describe(item.fields)}</p>
            <Button type="primary" size="small" onClick={() => edit(item)}>核对资料</Button>
            <Button type="text" size="small" onClick={() => onDismiss(item.subject)}>不保存</Button>
          </section>
        ))}
        <h3>已保存的资料</h3>
        {!loading && !profiles.length && !error && <p className="memory-note">还没有保存任何成员资料。</p>}
        {profiles.map((item) => (
          <section key={item.subject} className="memory-item">
            <strong>{item.subject}</strong>
            <small>{new Date(item.updated_at).toLocaleDateString()} 更新</small>
            <p>{describe(item.fields)}</p>
            <Button size="small" icon={<EditOutlined />} onClick={() => edit(item)}>编辑</Button>
            <Popconfirm title={`删除“${item.subject}”的跨会话资料？`} okText="删除" cancelText="取消"
              onConfirm={() => change(item.subject, () => deleteProfile(accessToken, item))}>
              <Button size="small" type="text" danger icon={<DeleteOutlined />}>删除</Button>
            </Popconfirm>
          </section>
        ))}
        <Button block icon={<PlusOutlined />} onClick={() => edit({ subject: '', fields: {} })}>
          添加成员资料
        </Button>
      </Spin>
      {editing && (
        <Modal open title="核对跨会话资料" onCancel={() => { setEditing(null); setError(''); }}
          closable={!saving} maskClosable={!saving} keyboard={!saving} footer={null}>
          <Form<ProfileDraft> layout="vertical" initialValues={editing} onFinish={save} disabled={saving}>
            <Form.Item label="成员" name="subject" extra="有多个孩子时可填写大女儿、小女儿或儿子2等。"
              rules={[{ required: true, pattern: subjectPattern, message: '请选择家庭成员或填写带序号的孩子称呼' }]}>
              <AutoComplete options={subjects.map((value) => ({ value }))} disabled={!!editing.revision || saving} />
            </Form.Item>
            <Form.Item label="年龄（周岁）" name={['fields', 'age']}>
              <InputNumber min={0} max={120} precision={0} style={{ width: '100%' }} />
            </Form.Item>
            <Form.Item label="职业" name={['fields', 'occupation']}
              rules={[{ pattern: /^[\p{Script=Han}a-zA-Z /·+-]+$/u, message: '请仅填写职业名' }]}>
              <Input maxLength={24} placeholder="只填职业，请勿填写姓名或证件信息" />
            </Form.Item>
            <Form.Item label="社保" name={['fields', 'has_social_security']}>
              <Radio.Group options={[{ label: '有', value: true }, { label: '无', value: false }, { label: '不记录', value: null }]} />
            </Form.Item>
            <Form.Item label="年预算（元）" name={['fields', 'annual_budget']}>
              <InputNumber min={0} max={100000000} precision={0} style={{ width: '100%' }} />
            </Form.Item>
            <Form.Item label="关注险种" name={['fields', 'preferences']}>
              <Select mode="multiple" allowClear options={Object.entries(categories).map(([value, label]) => ({ value, label }))} />
            </Form.Item>
            {error && <Alert type="warning" message={error} />}
            <Button type="primary" block htmlType="submit" loading={saving}>确认保存资料</Button>
          </Form>
        </Modal>
      )}
    </Drawer>
  );
}
