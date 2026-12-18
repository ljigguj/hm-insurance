from pydantic import BaseModel, ConfigDict


class BaseSchema(BaseModel): #以后的Base类都继承这个类，都具有转换功能
    model_config = ConfigDict(from_attributes=True)
