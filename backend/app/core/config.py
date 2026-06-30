from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    hf_token: str = ""
    model_path: str = "./trained_model"
    model_name: str = "distilbert-base-uncased"

    class Config:
        env_file = ".env"


settings = Settings()
