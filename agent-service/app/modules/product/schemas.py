from decimal import Decimal
from pydantic import BaseModel, field_validator, ConfigDict
from app.common.schemas import BaseSchema

#decimal 高精度浮点数

class ProductResponse(BaseSchema):
    """保险产品响应结果"""
    #model_config = ConfigDict(from_attributes=True) #将普通类对象转换为basemodel类对象 的确保字段名一致
    id: int
    name: str
    clause_name: str
    category: str
    insurer: str
    image_url: str
    description: str
    min_premium: Decimal | None
    max_premium: Decimal | None
    target_group: str | None
    highlights: list[str]
    status: str