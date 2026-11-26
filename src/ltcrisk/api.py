"""HTTP service around the book valuation: GET /health, POST /value with a list of positions."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import tool


class PositionIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    kind: str
    mw: float = Field(gt=0, le=5000)
    price: float = Field(ge=0, le=10_000)
    side: str = "buy"
    technology: str = "solar"
    first_year: int = 2027
    years: int = Field(default=5, ge=1, le=10)


class Request(BaseModel):
    positions: list[PositionIn] = Field(min_length=1, max_length=20)
    paths: int = Field(default=50, ge=10, le=500)
    gas: float | None = Field(default=None, gt=0, le=500)      # None: latest price in the data
    eua: float | None = Field(default=None, gt=0, le=500)


def create_app(model_file: Path) -> FastAPI:
    app = FastAPI(title="Long-term power contract risk")
    model = tool.load_model(Path(model_file))

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/value")
    def value(request: Request) -> dict:
        names = [p.name for p in request.positions]
        if len(set(names)) != len(names):
            raise HTTPException(422, "position names must be unique")
        try:
            book = [tool.Position(**p.model_dump()) for p in request.positions]
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        table, _ = tool.value_book(model, book, request.paths, request.gas, request.eua)
        return {"positions": table.to_dict(orient="records"),
                "diversification_m_eur": table.attrs["diversification_m_eur"]}

    return app
