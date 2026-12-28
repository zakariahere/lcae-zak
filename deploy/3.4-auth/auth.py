"""3.4 Custom auth for the Agent Server.

AuthN (@auth.authenticate): WHO are you? Runs on every request.
AuthZ (@auth.on...):        WHAT may you do? Runs per resource and action.

The tokens are FAKE and hardcoded on purpose. A real server would verify a JWT
from an identity provider (Auth0, Okta, Supabase...) instead.
"""

from langgraph_sdk import Auth

auth = Auth()

USERS = {
    "alice-token": {"identity": "alice", "permissions": ["threads:write"]},
    "bob-token": {"identity": "bob", "permissions": []},  # read-only user
}


@auth.authenticate
async def authenticate(authorization: str | None) -> Auth.types.MinimalUserDict:
    token = (authorization or "").removeprefix("Bearer ").strip()
    if token not in USERS:
        raise Auth.exceptions.HTTPException(status_code=401, detail="Unknown or missing token")
    user = USERS[token]
    return {"identity": user["identity"], "permissions": user["permissions"]}


@auth.on
async def owner_only(ctx: Auth.types.AuthContext, value: dict):
    """Every resource and action: stamp the owner on create, filter by owner on read."""
    value.setdefault("metadata", {})["owner"] = ctx.user.identity
    return {"owner": ctx.user.identity}


@auth.on.threads.create
async def create_thread(ctx: Auth.types.AuthContext, value: dict):
    """More specific than @auth.on, so it wins for thread creation."""
    if "threads:write" not in ctx.permissions:
        raise Auth.exceptions.HTTPException(status_code=403, detail="Needs threads:write")
    value.setdefault("metadata", {})["owner"] = ctx.user.identity
    return {"owner": ctx.user.identity}
