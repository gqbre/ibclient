from fastapi import APIRouter

from app.api.responses import ok
from app.core.allocator import Settings
from app.services.allocator_service import allocator_service

router = APIRouter(prefix="/allocator", tags=["allocator"])


@router.get("/")
async def get_allocator():
    """The settings, the market's state and each algo's size today with its parts."""
    return ok(await allocator_service.overview())


@router.post("/settings")
async def save_allocator_settings(req: Settings):
    """Replace the settings. A running algo that has asked for today's size keeps it until tomorrow."""
    allocator_service.save(req)
    return ok(await allocator_service.overview())


@router.get("/size/{key}")
async def get_size(key: str):
    """What the algo multiplies its usual size by today, and why."""
    return ok(await allocator_service.size(key))
