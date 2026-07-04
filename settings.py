from pathlib import Path


class Settings:
    project_name: str = "PragyaDrishti"
    api_version: str = "0.1.0"
    api_prefix: str = ""
    secret_key: str = "pragyadrishti-dev-secret"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    @property
    def backend_dir(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def project_root(self) -> Path:
        return self.backend_dir.parent

    @property
    def data_dir(self) -> Path:
        path = self.project_root / "data"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def uploads_dir(self) -> Path:
        path = self.data_dir / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cleaned_dir(self) -> Path:
        path = self.data_dir / "cleaned"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def metadata_dir(self) -> Path:
        path = self.data_dir / "metadata"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def logs_dir(self) -> Path:
        path = self.project_root / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
