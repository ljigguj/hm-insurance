"""可选集成测试。仅使用当前连接的 pg_temp，外层事务始终回滚。"""
import os
import unittest
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.core.exceptions import ApplicationError
from app.infra.database import get_session
from app.main import handle_application_error
from app.modules.auth.security import get_current_user_id
from app.modules.insurance_plan.service import InsurancePlanService
from app.modules.memory.router import router

URL = "/api/v1/memories"


@unittest.skipUnless(os.getenv("RUN_MEMORY_POSTGRES") == "1", "需要显式开启 PostgreSQL 临时表测试")
class PostgresMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        engine = create_async_engine(settings.db.url, poolclass=NullPool, echo=False)
        self.addAsyncCleanup(engine.dispose)
        self.conn = conn = await self.enterAsyncContext(engine.connect())
        tx = await conn.begin()
        self.addAsyncCleanup(tx.rollback)
        await conn.exec_driver_sql("SET LOCAL search_path TO pg_temp")
        await conn.exec_driver_sql("CREATE TEMP TABLE users(id bigint primary key) ON COMMIT DROP")
        await conn.exec_driver_sql("INSERT INTO pg_temp.users VALUES (1), (2)")
        path = Path(__file__).resolve().parents[2] / "deploy/postgres/init/03-user-profiles.sql"
        ddl = path.read_text(encoding="utf-8").replace("CREATE TABLE IF NOT EXISTS", "CREATE TEMP TABLE")
        self.assertIn("CREATE TEMP TABLE user_profiles", ddl)
        await conn.exec_driver_sql(ddl)

        self.owner = 1
        app = FastAPI()
        app.include_router(router)
        app.add_exception_handler(ApplicationError, handle_application_error)

        async def session():
            async with self.new_session() as s:
                yield s

        app.dependency_overrides[get_session] = session
        app.dependency_overrides[get_current_user_id] = lambda: self.owner
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ))

    def new_session(self):
        return AsyncSession(
            bind=self.conn, join_transaction_mode="create_savepoint", expire_on_commit=False
        )

    async def test_profile_api(self):
        data = {"subject": "本人", "fields": {"age": 30, "has_social_security": False}}
        self.assertEqual((await self.client.put(URL, json=data)).status_code, 422)
        data["confirmed"] = True
        self.assertEqual((await self.client.put(URL, json=data | {"user_id": 2})).status_code, 422)
        self.assertEqual((await self.client.get(URL)).json(), [])
        saved = (await self.client.put(URL, json=data)).raise_for_status().json()
        self.assertFalse(saved["fields"]["has_social_security"])
        self.assertEqual((await self.client.put(URL, json=data)).status_code, 409)
        rev = saved["revision"]
        edit = data | {"revision": rev, "fields": {"annual_budget": 0}}
        self.owner = 2
        self.assertEqual((await self.client.get(URL)).json(), [])
        self.assertEqual((await self.client.put(URL, json=edit)).status_code, 409)
        self.assertEqual((await self.client.delete(f"{URL}/本人?revision={rev}")).status_code, 409)
        self.owner = 1
        changed = (await self.client.put(URL, json=edit)).raise_for_status().json()
        self.assertNotEqual(changed["revision"], rev)
        self.assertIsNone(changed["fields"]["age"])
        self.assertEqual(changed["fields"]["annual_budget"], 0)
        self.assertEqual((await self.client.put(URL, json=edit)).status_code, 409)
        self.assertEqual((await self.client.delete(f"{URL}/本人?revision={rev}")).status_code, 409)
        for subject in ("父亲", "大女儿", "小女儿"):
            (await self.client.put(URL, json=data | {"subject": subject})).raise_for_status()
        url = f"{URL}/本人?revision={changed['revision']}"
        self.assertEqual((await self.client.delete(url)).status_code, 204)
        self.assertEqual({p["subject"] for p in (await self.client.get(URL)).json()},
                         {"父亲", "大女儿", "小女儿"})

    async def test_owned_plan_pagination(self):
        conn = self.conn
        await conn.exec_driver_sql("""CREATE TEMP TABLE insurance_plans(
            id uuid, user_id bigint, plan_name text, status text, annual_premium_budget numeric,
            created_at timestamptz) ON COMMIT DROP""")
        await conn.exec_driver_sql("""CREATE TEMP TABLE insurance_plan_items(
            id uuid, plan_id uuid, product_id bigint, priority int, recommendation_reason text,
            annual_premium_budget numeric, status text, created_at timestamptz) ON COMMIT DROP""")
        await conn.exec_driver_sql("""CREATE TEMP TABLE products(
            id bigint, name text, category text, image_url text) ON COMMIT DROP""")
        await conn.exec_driver_sql("INSERT INTO pg_temp.products VALUES (1, '样品', 'medical', null)")
        for i in range(7):
            plan_id = uuid4()
            await conn.execute(text("""INSERT INTO pg_temp.insurance_plans VALUES
                (:id, :owner, :name, 'uninsured', 199, now() + make_interval(days => :i))"""),
                {"id": plan_id, "owner": 2 if i == 6 else 1, "name": f"方案{i}", "i": i})
            await conn.execute(text("""INSERT INTO pg_temp.insurance_plan_items VALUES
                (:id, :plan, 1, 1, '内部备注', 199, 'uninsured', now())"""),
                {"id": uuid4(), "plan": plan_id})
        async with self.new_session() as session:
            service = InsurancePlanService(session)
            self.assertEqual(await service.repository.count_owned(1), 6)
            first = await service.list_for_advisor(1)
            self.assertEqual(first["next_offset"], 5)
            self.assertEqual(first["plans"][0]["plan_name"], "方案5")
            self.assertEqual(first["plans"][0]["items"][0]["product_name"], "样品")
            self.assertNotIn("内部备注", str(first))
            self.assertNotIn("方案6", str(first))
            last = await service.list_for_advisor(1, first["next_offset"])
            self.assertIsNone(last["next_offset"])
            self.assertEqual([p["plan_name"] for p in last["plans"]], ["方案0"])
