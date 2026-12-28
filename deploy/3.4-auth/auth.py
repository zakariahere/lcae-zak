"""3.4 Custom auth for the Agent Server.

AuthN (@auth.authenticate): WHO are you? Runs on every request.
AuthZ (@auth.on...):        WHAT may you do? Runs per resource and action.

The tokens are FAKE and hardcoded on purpose. A real server would verify a JWT
from an identity provider (Auth0, Okta, Supabase...) instead.

The most specific handler wins, so the catch-all @auth.on is the fallback for
every action nobody wrote a handler for. It therefore DENIES writes by default:
a write handler you forget to add fails closed, not open.

Threads, assistants and crons are isolated with an owner metadata filter.
The store has no owner metadata: it is isolated by forcing the caller's
identity to the front of the namespace, in its own @auth.on.store handler.
"""

from langgraph_sdk import Auth

auth = Auth()

USERS = {
    "alice-token": {"identity": "alice", "permissions": ["threads:write"]},
    "bob-token": {"identity": "bob", "permissions": []},  # read-only user
}

READ_ACTIONS = {"read", "search"}


def require_write(ctx: Auth.types.AuthContext) -> None:
    if "threads:write" not in ctx.permissions:
        raise Auth.exceptions.HTTPException(status_code=403, detail="Needs threads:write")


@auth.authenticate
async def authenticate(authorization: str | None) -> Auth.types.MinimalUserDict:
    token = (authorization or "").removeprefix("Bearer ").strip()
    if token not in USERS:
        raise Auth.exceptions.HTTPException(status_code=401, detail="Unknown or missing token")
    user = USERS[token]
    return {"identity": user["identity"], "permissions": user["permissions"]}


@auth.on
async def owner_only(ctx: Auth.types.AuthContext, value: dict):
    """Fallback for threads, assistants and crons: reads are filtered by owner,
    every other action (create, update, delete, create_run) needs threads:write."""
    if ctx.action not in READ_ACTIONS:
        require_write(ctx)
        value.setdefault("metadata", {})["owner"] = ctx.user.identity
    return {"owner": ctx.user.identity}


@auth.on.threads.create
async def create_thread(ctx: Auth.types.AuthContext, value: dict):
    """More specific than @auth.on, so it wins for thread creation."""
    require_write(ctx)
    value.setdefault("metadata", {})["owner"] = ctx.user.identity
    return {"owner": ctx.user.identity}


@auth.on.threads.create_run
async def create_run(ctx: Auth.types.AuthContext, value: dict):
    """Starting a run is a write. The owner filter keeps it to the caller's threads.

    With if_not_exists="create" the run also creates its thread, and that thread
    takes its metadata from the run, not from @auth.on.threads.create. So stamp the
    owner here too, in both places a client can set it: the run metadata and the
    config metadata. Otherwise the new thread has no owner (nobody can see it), or
    one the client chose (it shows up in someone else's list)."""
    require_write(ctx)
    me = ctx.user.identity
    value["metadata"] = {**(value.get("metadata") or {}), "owner": me}
    config = (value.get("kwargs") or {}).get("config")
    if isinstance(config, dict):
        config["metadata"] = {**(config.get("metadata") or {}), "owner": me}
    return {"owner": me}


@auth.on.store
async def own_namespace(ctx: Auth.types.AuthContext, value: dict):
    """Store: a metadata filter does nothing here. Rewrite the namespace instead,
    so every caller only ever reaches items under (identity, ...)."""
    if ctx.action in {"put", "delete"}:
        require_write(ctx)
    ns = tuple(value.get("namespace") or ())
    if ns[:1] != (ctx.user.identity,):
        value["namespace"] = (ctx.user.identity, *ns)
