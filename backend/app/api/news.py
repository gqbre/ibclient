from fastapi import APIRouter, Query

from app.api.responses import ok
from app.core.order_tags import ORDER_REF
from app.models.common import Symbol
from app.models.news import SecondLookRequest, ToneRequest
from app.services.news_analysis_service import news_analysis_service
from app.services.news_service import news_service

router = APIRouter(prefix="/news", tags=["news"])


@router.get("/providers")
async def get_providers():
    return ok(await news_service.get_providers())


@router.get("/headlines/{symbol}")
async def get_headlines(
    symbol: Symbol,
    provider_codes: str = "",
    total_results: int = Query(20, ge=1, le=300),
    start: str = "",
    end: str = "",
):
    return ok(
        await news_service.get_headlines(
            symbol,
            provider_codes=provider_codes,
            total_results=total_results,
            start=start,
            end=end,
        )
    )


@router.get("/article/{provider_code}/{article_id}")
async def get_article(provider_code: str, article_id: str):
    return ok(await news_service.get_article(provider_code, article_id))


@router.post("/tone")
async def tone(req: ToneRequest):
    return ok({"tones": await news_analysis_service.tones(req.headlines)})


@router.post("/second-look")
async def second_look(req: SecondLookRequest):
    buy, why = await news_analysis_service.second_look(
        ORDER_REF.get() or "unknown", **req.model_dump()
    )
    return ok({"buy": buy, "why": why})
