"""FastAPI application for 启元·无人机航拍图搜图平台 V1.0."""

import csv
import hashlib
import io
import json
import mimetypes
import re
import shutil
import uuid
import zipfile

mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("image/jpeg", ".jpg")
mimetypes.add_type("image/png", ".png")
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np
from fastapi import (Depends, FastAPI, File, Form, HTTPException, Request,
                     UploadFile)
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import config, db, security

app = FastAPI(title=config.APP_NAME, version=config.APP_VERSION,
              docs_url=None, redoc_url=None, openapi_url="/openapi.json")
app.add_middleware(GZipMiddleware, minimum_size=600)
STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.on_event("startup")
def startup():
    config.ensure_dirs()
    db.init_db()
    security.bootstrap_admin()
    with db.db() as conn:
        rows = conn.execute("SELECT id FROM jobs WHERE status='running'").fetchall()
        for row in rows:
            conn.execute(
                "UPDATE jobs SET status='interrupted', finished_at=?, error=? "
                "WHERE id=?", (db.now(), "服务重启，任务标记为中断", row["id"]))
        conn.execute(
            "UPDATE job_items SET status='interrupted', error='服务重启，任务标记为中断' "
            "WHERE job_id IN (SELECT id FROM jobs WHERE status='interrupted')")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
    return response


def require_csrf(request: Request):
    security.check_csrf(request)


def user_payload(user):
    return {"id": user["id"], "username": user["username"],
            "display_name": user["display_name"], "role": user["role"]}


def cookie_secure(request):
    return (config.COOKIE_SECURE or is_public(request)
            or request.url.scheme == "https")


def is_public(request: Request) -> bool:
    """Requests arriving through the public tunnel only see public galleries."""
    return config.PUBLIC_MODE or bool(request.headers.get("cf-connecting-ip"))


PUBLIC_GALLERY_SQL = "gallery_id IN (SELECT gallery_id FROM gallery_versions WHERE visibility='public')"


def get_gallery(conn, gallery_id, public):
    row = conn.execute("SELECT * FROM gallery_versions WHERE gallery_id=?",
                       (gallery_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="图库不存在")
    if row["status"] != "ready":
        raise HTTPException(status_code=409, detail="图库未就绪")
    if public and row["visibility"] != "public":
        raise HTTPException(status_code=403, detail="公网仅开放演示图库")
    return dict(row)


def image_meta(conn, gallery_id, image_id):
    row = conn.execute(
        "SELECT * FROM images WHERE gallery_id=? AND image_id=?",
        (gallery_id, image_id)).fetchone()
    if not row:
        return None
    return {
        "image_id": row["image_id"],
        "file_name": row["file_name"],
        "width": row["width"],
        "height": row["height"],
        "thumb_url": f"/api/thumbs/{gallery_id}/{row['image_id']}?v={row['sha256'][:8]}",
        "image_url": f"/api/images/{gallery_id}/{row['image_id']}",
    }


def candidate_list(conn, gallery_id, ranking):
    if not ranking:
        return []
    ids = [int(x) for x in ranking]
    placeholders = ",".join("?" * len(ids))
    rows = {row["image_id"]: row for row in conn.execute(
        f"SELECT * FROM images WHERE gallery_id=? AND image_id IN ({placeholders})",
        (gallery_id, *ids))}
    out = []
    for index, image_id in enumerate(ids, start=1):
        meta = image_meta(conn, gallery_id, image_id) if image_id in rows else None
        out.append({"rank": index, "image_id": image_id, "image": meta})
    return out


def serialize_job(conn, job, with_items=True):
    payload = {
        "id": job["id"],
        "kind": job["kind"],
        "status": job["status"],
        "gallery_id": job["gallery_id"],
        "total": job["total"] or 0,
        "done": job["done"] or 0,
        "failed": job["failed"] or 0,
        "progress": round((job["done"] or 0) / job["total"] * 100, 1)
                    if job["total"] else 0.0,
        "created_at": job["created_at"],
        "started_at": job["started_at"],
        "finished_at": job["finished_at"],
        "error": job["error"],
    }
    if not with_items:
        payload["items"] = []
        return payload
    items = [dict(row) for row in conn.execute(
        "SELECT * FROM job_items WHERE job_id=? ORDER BY seq", (job["id"],))]
    payload_items = []
    for item in items:
        ranking = json.loads(item["ranking"]) if item["ranking"] else None
        bbox = json.loads(item["bbox"]) if item["bbox"] else None
        payload_items.append({
            "seq": item["seq"],
            "query_id": item["query_id"],
            "name": item["original_name"],
            "status": item["status"],
            "image_id": item["image_id"],
            "score": item["score"],
            "bbox": bbox,
            "ranking": ranking,
            "degraded": bool(item["degraded"]),
            "elapsed_ms": item["elapsed_ms"],
            "error": item["error"],
            "search_id": item["search_id"],
            "query_url": f"/api/search/{item['search_id']}/query"
                         if item["search_id"] else None,
            "candidates": candidate_list(conn, job["gallery_id"], ranking),
        })
    payload["items"] = payload_items
    return payload


@app.get("/api/health")
@app.get("/healthz", include_in_schema=False)
def health(request: Request):
    try:
        with db.db() as conn:
            if is_public(request):
                images = conn.execute(
                    f"SELECT COUNT(*) AS n FROM images WHERE {PUBLIC_GALLERY_SQL}"
                ).fetchone()["n"]
            else:
                images = conn.execute(
                    "SELECT COUNT(*) AS n FROM images").fetchone()["n"]
        ok = True
    except Exception:
        images = 0
        ok = False
    payload = {"status": "ok" if ok else "error", "app": config.APP_NAME,
               "version": config.APP_VERSION, "images": images, "time": db.now()}
    return JSONResponse(payload, status_code=200 if ok else 503)


@app.get("/docs", include_in_schema=False)
def api_docs():
    return FileResponse(STATIC_DIR / "docs.html", media_type="text/html")


# ---------------------------------------------------------------- auth

def issue_session(user: dict, request: Request):
    token = security.create_token(user)
    csrf = security.new_csrf()
    response = JSONResponse({"user": user_payload(user), "csrf": csrf,
                             "public_mode": is_public(request)})
    max_age = config.SESSION_HOURS * 3600
    secure = cookie_secure(request)
    response.set_cookie(config.COOKIE_NAME, token, max_age=max_age,
                        httponly=True, samesite="lax", secure=secure,
                        path="/")
    response.set_cookie(config.CSRF_COOKIE, csrf, max_age=max_age,
                        httponly=False, samesite="lax", secure=secure,
                        path="/")
    return response


@app.post("/api/auth/register")
def register(request: Request, body: dict):
    if not config.ALLOW_REGISTRATION:
        raise HTTPException(status_code=403, detail="当前未开放自助注册")
    ip = security.client_ip(request)
    locked = security.registration_locked(ip)
    if locked:
        raise HTTPException(status_code=429,
                            detail=f"注册过于频繁，请 {locked} 秒后再试")
    security.note_registration(ip)
    username = str(body.get("username", "")).strip().lower()
    display_name = str(body.get("display_name", "")).strip()[:40]
    password = str(body.get("password", ""))
    if not re.fullmatch(r"[a-z0-9_.-]{3,32}", username):
        raise HTTPException(status_code=422,
                            detail="账号需为 3–32 位字母/数字/下划线/点/连字符")
    if len(password) < 10:
        raise HTTPException(status_code=422, detail="口令至少 10 位")
    if not display_name:
        display_name = username
    with db.db() as conn:
        exists = conn.execute(
            "SELECT id FROM users WHERE LOWER(username)=?", (username,)).fetchone()
        if exists:
            raise HTTPException(status_code=409, detail="该账号已被占用")
        cursor = conn.execute(
            "INSERT INTO users (username, display_name, password_hash, role, "
            "is_active, created_at) VALUES (?,?,?,?,1,?)",
            (username, display_name, security.hash_password(password),
             "operator", db.now()))
        row = conn.execute("SELECT * FROM users WHERE id=?",
                           (cursor.lastrowid,)).fetchone()
        db.log_event("register", dict(row), f"username={username} role=operator",
                     ip, conn=conn)
    return issue_session(dict(row), request)


@app.post("/api/auth/login")
def login(request: Request, body: dict):
    username = str(body.get("username", "")).strip()
    password = str(body.get("password", ""))
    ip = security.client_ip(request)
    if not username or not password:
        raise HTTPException(status_code=422, detail="请输入用户名和口令")
    locked = security.is_locked(ip, username)
    if locked:
        raise HTTPException(status_code=429,
                            detail=f"登录失败次数过多，请 {locked} 秒后再试")
    with db.db() as conn:
        row = conn.execute("SELECT * FROM users WHERE LOWER(username)=?",
                           (username.lower(),)).fetchone()
        if not row or not row["is_active"] or not security.verify_password(
                password, row["password_hash"]):
            security.note_failure(ip, username)
            db.log_event("login_failed", None, f"用户名: {username}", ip, conn=conn)
            raise HTTPException(status_code=401, detail="用户名或口令错误")
        security.clear_failures(ip, username)
        conn.execute("UPDATE users SET last_login_at=? WHERE id=?",
                     (db.now(), row["id"]))
        db.log_event("login", dict(row), "", ip, conn=conn)
    return issue_session(dict(row), request)


@app.get("/api/auth/me")
def auth_me(request: Request, user=Depends(security.current_user)):
    csrf = request.cookies.get(config.CSRF_COOKIE)
    if not csrf:
        csrf = security.new_csrf()
    response = JSONResponse({"user": user_payload(user), "csrf": csrf,
                             "cookie_secure": cookie_secure(request),
                             "public_mode": is_public(request)})
    response.set_cookie(config.CSRF_COOKIE, csrf,
                        max_age=config.SESSION_HOURS * 3600, httponly=False,
                        samesite="lax", secure=cookie_secure(request), path="/")
    return response


@app.post("/api/auth/logout")
def logout(request: Request, user=Depends(security.current_user),
           _=Depends(require_csrf)):
    with db.db() as conn:
        db.log_event("logout", user, "", security.client_ip(request), conn=conn)
    response = JSONResponse({"ok": True})
    response.delete_cookie(config.COOKIE_NAME, path="/",
                           secure=cookie_secure(request), httponly=True,
                           samesite="lax")
    response.delete_cookie(config.CSRF_COOKIE, path="/",
                           secure=cookie_secure(request), samesite="lax")
    return response


@app.post("/api/auth/change-password")
def change_password(request: Request, body: dict,
                    user=Depends(security.current_user),
                    _=Depends(require_csrf)):
    old = str(body.get("old_password", ""))
    new = str(body.get("new_password", ""))
    locked = security.password_change_locked(user["id"])
    if locked:
        raise HTTPException(status_code=429,
                            detail=f"改密尝试过于频繁，请 {locked} 秒后再试")
    security.note_password_change(user["id"])
    if len(new) < 10:
        raise HTTPException(status_code=422, detail="新口令至少 10 位")
    if not security.verify_password(old, user["password_hash"]):
        raise HTTPException(status_code=401, detail="原口令错误")
    with db.db() as conn:
        conn.execute("UPDATE users SET password_hash=? WHERE id=?",
                     (security.hash_password(new), user["id"]))
        security.clear_password_changes(user["id"])
        db.log_event("change_password", user, "", security.client_ip(request),
                     conn=conn)
    return {"ok": True}


# ---------------------------------------------------------------- gallery

@app.get("/api/gallery/versions")
def gallery_versions(request: Request, user=Depends(security.current_user)):
    public = is_public(request)
    where = "WHERE visibility='public'" if public else ""
    with db.db() as conn:
        rows = [dict(row) for row in conn.execute(
            f"SELECT gallery_id, version, status, image_count, visibility, "
            f"created_at, note FROM gallery_versions {where} "
            f"ORDER BY created_at DESC")]
    return {"versions": rows}


@app.get("/api/gallery")
def gallery(request: Request, gallery_id: str = config.DEFAULT_GALLERY_ID,
            page: int = 1, size: int = 24, q: str = "",
            user=Depends(security.current_user)):
    public = is_public(request)
    size = max(1, min(size, 96))
    page = max(1, page)
    like = f"%{q.strip()}%" if q.strip() else None
    with db.db() as conn:
        version = get_gallery(conn, gallery_id, public)
        where = "gallery_id=?"
        args = [gallery_id]
        if like:
            where += " AND file_name LIKE ?"
            args.append(like)
        total = conn.execute(f"SELECT COUNT(*) AS n FROM images WHERE {where}",
                             args).fetchone()["n"]
        rows = conn.execute(
            f"SELECT * FROM images WHERE {where} ORDER BY image_id LIMIT ? OFFSET ?",
            (*args, size, (page - 1) * size)).fetchall()
        images = []
        for row in rows:
            meta = image_meta(conn, gallery_id, row["image_id"])
            if version["visibility"] == "public":
                meta["thumb_url"] = (
                    f"/media/thumbs/{gallery_id}/{row['image_id']}.jpg"
                    f"?v={row['sha256'][:8]}")
            meta["sha256"] = row["sha256"][:16]
            images.append(meta)
    return {"gallery": {"gallery_id": version["gallery_id"],
                        "version": version["version"],
                        "status": version["status"],
                        "visibility": version["visibility"],
                        "image_count": version["image_count"],
                        "note": version["note"]},
            "total": total, "page": page, "size": size, "images": images}


@app.get("/media/thumbs/{gallery_id}/{image_id}.jpg")
def public_thumb(gallery_id: str, image_id: int):
    """Cache-friendly thumbnail for the public demo gallery only."""
    with db.db() as conn:
        version = get_gallery(conn, gallery_id, False)
        if version["visibility"] != "public":
            raise HTTPException(status_code=404, detail="缩略图不存在")
        row = conn.execute(
            "SELECT thumb_path FROM images WHERE gallery_id=? AND image_id=?",
            (gallery_id, image_id)).fetchone()
    if not row or not Path(row["thumb_path"]).is_file():
        raise HTTPException(status_code=404, detail="缩略图不存在")
    return FileResponse(row["thumb_path"], media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/thumbs/{gallery_id}/{image_id}")
def thumb(request: Request, gallery_id: str, image_id: int,
          user=Depends(security.current_user)):
    with db.db() as conn:
        get_gallery(conn, gallery_id, is_public(request))
        row = conn.execute(
            "SELECT thumb_path FROM images WHERE gallery_id=? AND image_id=?",
            (gallery_id, image_id)).fetchone()
    if not row or not Path(row["thumb_path"]).is_file():
        raise HTTPException(status_code=404, detail="缩略图不存在")
    return FileResponse(row["thumb_path"], media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=86400"})


@app.get("/api/images/{gallery_id}/{image_id}")
def original(request: Request, gallery_id: str, image_id: int,
             user=Depends(security.current_user)):
    with db.db() as conn:
        get_gallery(conn, gallery_id, is_public(request))
        row = conn.execute(
            "SELECT original_path FROM images WHERE gallery_id=? AND image_id=?",
            (gallery_id, image_id)).fetchone()
    if not row or not Path(row["original_path"]).is_file():
        raise HTTPException(status_code=404, detail="原图不存在")
    return FileResponse(row["original_path"], media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=3600"})


# ---------------------------------------------------------------- gallery import

def gallery_zip_entries(archive):
    entries = []
    total = 0
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        if info.is_dir():
            continue
        if name.startswith("__MACOSX/") or name.rsplit("/", 1)[-1] == ".DS_Store":
            continue
        if (name.startswith("/") or ".." in name.split("/") or ":" in name
                or name.startswith("~")):
            raise HTTPException(status_code=422,
                                detail=f"ZIP 包含非法路径: {info.filename[:80]}")
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise HTTPException(status_code=422, detail="ZIP 包含符号链接")
        if Path(name).suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            raise HTTPException(status_code=422,
                                detail=f"ZIP 包含非影像文件: {info.filename[:80]}")
        if info.file_size > config.MAX_GALLERY_IMAGE_MB * 1024 * 1024:
            raise HTTPException(status_code=413,
                                detail=f"单张影像超过 {config.MAX_GALLERY_IMAGE_MB} MB")
        total += info.file_size
        if total > config.MAX_GALLERY_ZIP_MB * 2 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="解压总量超限")
        entries.append(info)
    if not entries:
        raise HTTPException(status_code=422, detail="ZIP 中没有可用影像")
    if len(entries) > config.MAX_GALLERY_IMAGES:
        raise HTTPException(status_code=413,
                            detail=f"单次导入不得超过 {config.MAX_GALLERY_IMAGES} 张")
    return entries


def thumbnail_bytes(image):
    height, width = image.shape[:2]
    thumb = image
    scale = 480 / max(height, width)
    if scale < 1:
        thumb = cv.resize(image, None, fx=scale, fy=scale,
                          interpolation=cv.INTER_AREA)
    ok, encoded = cv.imencode(".jpg", thumb, [cv.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise HTTPException(status_code=422, detail="缩略图生成失败")
    return encoded.tobytes()


def extract_gallery_archive(archive, images_dir, thumbs_dir):
    entries = gallery_zip_entries(archive)
    seen_names = set()
    seen_stems = set()
    seen_hashes = set()
    images = []
    for index, info in enumerate(sorted(entries, key=lambda item: item.filename.casefold()),
                                 start=1):
        name = Path(info.filename.replace("\\", "/")).name
        stem = Path(name).stem.casefold()
        if name.casefold() in seen_names or stem in seen_stems:
            raise HTTPException(status_code=422, detail=f"影像文件名重复: {name}")
        with archive.open(info) as handle:
            data = handle.read(config.MAX_GALLERY_IMAGE_MB * 1024 * 1024 + 1)
        if len(data) > config.MAX_GALLERY_IMAGE_MB * 1024 * 1024:
            raise HTTPException(status_code=413,
                                detail=f"单张影像超过 {config.MAX_GALLERY_IMAGE_MB} MB")
        image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=422, detail=f"无法解码影像: {name}")
        height, width = image.shape[:2]
        if width * height > config.MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=413, detail=f"影像像素数超限: {name}")
        if min(width, height) < 32:
            raise HTTPException(status_code=422, detail=f"影像尺寸过小: {name}")
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen_hashes:
            raise HTTPException(status_code=422, detail=f"ZIP 内存在重复影像: {name}")
        seen_names.add(name.casefold())
        seen_stems.add(stem)
        seen_hashes.add(digest)
        (images_dir / name).write_bytes(data)
        (thumbs_dir / f"{Path(name).stem}.jpg").write_bytes(thumbnail_bytes(image))
        images.append({
            "image_id": index,
            "file_name": name,
            "width": int(width),
            "height": int(height),
            "bytes": len(data),
            "sha256": digest,
            "source": "web_import",
            "license_note": "由管理员通过 Web 导入；授权由导入方负责",
        })
    return images


@app.post("/api/gallery/import")
async def import_gallery(request: Request, file: UploadFile = File(...),
                         gallery_id: str = Form(""),
                         note: str = Form(""),
                         visibility: str = Form("private"),
                         user=Depends(security.current_user),
                         _=Depends(require_csrf)):
    if is_public(request):
        raise HTTPException(status_code=403, detail="公网不开放图库导入")
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    if visibility not in ("private", "public"):
        raise HTTPException(status_code=422, detail="可见性参数无效")
    gallery_id = gallery_id.strip().lower() or f"gv-import-{datetime.now():%Y%m%d-%H%M%S}"
    if not re.fullmatch(r"[a-z][a-z0-9-]{2,39}", gallery_id):
        raise HTTPException(status_code=422,
                            detail="图库 ID 需为 3–40 位小写字母/数字/连字符，且以字母开头")
    target = config.GALLERY_DIR / gallery_id
    if target.exists():
        raise HTTPException(status_code=409, detail="图库已存在，禁止静默覆盖")
    note = note.strip()[:200]

    staging_root = config.GALLERY_DIR / ".staging" / gallery_id
    if staging_root.exists():
        shutil.rmtree(staging_root)
    images_dir = staging_root / "images"
    thumbs_dir = staging_root / "thumbs"
    images_dir.mkdir(parents=True)
    thumbs_dir.mkdir(parents=True)
    temp_zip = config.GALLERY_DIR / ".staging" / f"{gallery_id}-{uuid.uuid4().hex[:8]}.zip"
    temp_zip.parent.mkdir(parents=True, exist_ok=True)
    limit = config.MAX_GALLERY_ZIP_MB * 1024 * 1024
    total = 0
    try:
        with temp_zip.open("wb") as handle:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(status_code=413,
                                        detail=f"ZIP 不得超过 {config.MAX_GALLERY_ZIP_MB} MB")
                handle.write(chunk)
        if total == 0:
            raise HTTPException(status_code=422, detail="上传文件为空")
        try:
            with zipfile.ZipFile(temp_zip) as archive:
                images = extract_gallery_archive(archive, images_dir, thumbs_dir)
        except zipfile.BadZipFile:
            raise HTTPException(status_code=422, detail="ZIP 文件损坏或格式不正确")
        created = datetime.now().astimezone().isoformat(timespec="seconds")
        if len(images) < 5:
            raise HTTPException(status_code=422,
                                detail="图库至少需要 5 张影像（引擎检索下限）")
        manifest = {
            "gallery_id": gallery_id,
            "version": 1,
            "status": "ready",
            "visibility": visibility,
            "created_at": created,
            "image_count": len(images),
            "source": "web_import",
            "note": note or "管理员通过影像资源页导入",
            "images": images,
        }
        (staging_root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        staging_root.rename(target)
    except HTTPException:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise
    except Exception as error:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise HTTPException(status_code=422, detail=f"图库导入失败: {error}")
    finally:
        temp_zip.unlink(missing_ok=True)

    db.sync_gallery_manifests()
    with db.db() as conn:
        db.log_event("gallery_import", user,
                     f"gallery={gallery_id} images={len(images)} "
                     f"visibility={visibility} bytes={total}",
                     security.client_ip(request), conn=conn)
    return {"ok": True, "gallery_id": gallery_id, "image_count": len(images),
            "visibility": visibility, "bytes": total}


# ---------------------------------------------------------------- single search

def image_ext(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:2] == b"BM":
        return ".bmp"
    return ".jpg"


def validate_query_bytes(data):
    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=422, detail="无法解码该图片")
    height, width = image.shape[:2]
    if width * height > config.MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail="图片像素数超限")
    if min(width, height) < 32:
        raise HTTPException(status_code=422, detail="图片尺寸过小")
    return width, height


def enqueue_items(job_id, gallery_id, user_id, items):
    """items: list of (name, bytes, ext). Creates job items and search rows."""
    created = []
    with db.db() as conn:
        for seq, (name, data, ext) in enumerate(items, start=1):
            search_id = "s-" + uuid.uuid4().hex[:16]
            item_id = "i-" + uuid.uuid4().hex[:16]
            folder = config.UPLOAD_DIR / job_id
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{seq:03d}{ext}"
            path.write_bytes(data)
            conn.execute(
                "INSERT INTO job_items (id, job_id, seq, query_id, patch_path, "
                "original_name, status, search_id) VALUES (?,?,?,?,?,?,?,?)",
                (item_id, job_id, seq, seq, str(path), name, "queued", search_id))
            conn.execute(
                "INSERT INTO searches (id, job_id, user_id, gallery_id, "
                "query_patch, query_name, status, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (search_id, job_id, user_id, gallery_id, str(path), name,
                 "queued", db.now()))
            created.append(search_id)
    return created


@app.post("/api/search")
async def create_search(request: Request, file: UploadFile = File(...),
                        gallery_id: str = Form(config.DEFAULT_GALLERY_ID),
                        user=Depends(security.current_user),
                        _=Depends(require_csrf)):
    public = is_public(request)
    with db.db() as conn:
        get_gallery(conn, gallery_id, public)
    data = await file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if not data:
        raise HTTPException(status_code=422, detail="上传文件为空")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413,
                            detail=f"查询图不得超过 {config.MAX_UPLOAD_MB} MB")
    width, height = validate_query_bytes(data)
    job_id = "j-" + uuid.uuid4().hex[:16]
    requested = str(file.filename or "query")
    if len(requested) > 120:
        requested = requested[-120:]
    ext = image_ext(data)
    with db.db() as conn:
        conn.execute(
            "INSERT INTO jobs (id, user_id, gallery_id, kind, status, total, done, "
            "failed, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (job_id, user["id"], gallery_id, "single", "queued", 1, 0, 0, db.now()))
        db.log_event("search_submit", user,
                     f"job={job_id} gallery={gallery_id} size={width}x{height}",
                     security.client_ip(request), conn=conn)
    search_ids = enqueue_items(job_id, gallery_id, user["id"],
                               [(requested, data, ext)])
    return {"job_id": job_id, "search_id": search_ids[0],
            "query": {"name": requested, "width": width, "height": height,
                      "url": f"/api/search/{search_ids[0]}/query"}}


@app.get("/api/search/{search_id}/query")
def search_query_image(search_id: str, request: Request,
                       user=Depends(security.current_user)):
    with db.db() as conn:
        row = conn.execute("SELECT * FROM searches WHERE id=?",
                           (search_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="检索记录不存在")
        get_gallery(conn, row["gallery_id"], is_public(request))
    if user["role"] != "admin" and row["user_id"] != user["id"]:
        raise HTTPException(status_code=403, detail="无权访问该记录")
    if not Path(row["query_patch"]).is_file():
        raise HTTPException(status_code=404, detail="查询图已不存在")
    media = {".png": "image/png", ".bmp": "image/bmp"}.get(
        Path(row["query_patch"]).suffix.lower(), "image/jpeg")
    return FileResponse(row["query_patch"], media_type=media,
                        headers={"Cache-Control": "private, max-age=3600"})


# ---------------------------------------------------------------- batch

def safe_zip_entries(data):
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise HTTPException(status_code=422, detail="ZIP 文件损坏或格式不正确")
    entries = []
    total = 0
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        if info.is_dir():
            continue
        parts = name.split("/")
        if (name.startswith("/") or ".." in parts or ":" in name
                or name.startswith("~")):
            raise HTTPException(status_code=422,
                                detail=f"ZIP 包含非法路径: {info.filename[:80]}")
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise HTTPException(status_code=422, detail="ZIP 包含符号链接")
        suffix = Path(name).suffix.lower()
        if suffix not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        if info.file_size > config.MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(status_code=413,
                                detail=f"单张图片超过 {config.MAX_UPLOAD_MB} MB")
        total += info.file_size
        if total > config.MAX_BATCH_ZIP_MB * 4 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="解压总量超限")
        with archive.open(info) as handle:
            content = handle.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
        if len(content) > config.MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(status_code=413, detail="单张图片超过大小限制")
        entries.append((Path(name).name, suffix, content))
        if len(entries) > config.MAX_BATCH_ITEMS:
            raise HTTPException(status_code=413,
                                detail=f"批量查询不得超过 {config.MAX_BATCH_ITEMS} 条")
    if not entries:
        raise HTTPException(status_code=422, detail="ZIP 中没有可用的 JPG/PNG/BMP 图片")
    archive.close()
    return entries


@app.post("/api/jobs/batch")
async def create_batch(request: Request, file: UploadFile = File(...),
                       gallery_id: str = Form(config.DEFAULT_GALLERY_ID),
                       user=Depends(security.current_user),
                       _=Depends(require_csrf)):
    with db.db() as conn:
        get_gallery(conn, gallery_id, is_public(request))
    data = await file.read(config.MAX_BATCH_ZIP_MB * 1024 * 1024 + 1)
    if not data:
        raise HTTPException(status_code=422, detail="上传文件为空")
    if len(data) > config.MAX_BATCH_ZIP_MB * 1024 * 1024:
        raise HTTPException(status_code=413,
                            detail=f"ZIP 不得超过 {config.MAX_BATCH_ZIP_MB} MB")
    entries = safe_zip_entries(data)
    items = []
    for name, suffix, content in entries:
        validate_query_bytes(content)
        items.append((name, content, image_ext(content)))
    job_id = "j-" + uuid.uuid4().hex[:16]
    with db.db() as conn:
        conn.execute(
            "INSERT INTO jobs (id, user_id, gallery_id, kind, status, total, done, "
            "failed, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (job_id, user["id"], gallery_id, "batch", "queued", len(items), 0, 0,
             db.now()))
        db.log_event("batch_submit", user,
                     f"job={job_id} items={len(items)} gallery={gallery_id}",
                     security.client_ip(request), conn=conn)
    enqueue_items(job_id, gallery_id, user["id"], items)
    return {"job_id": job_id, "total": len(items)}


# ---------------------------------------------------------------- jobs

def job_allowed(conn, job, request, user):
    if is_public(request) and job["kind"] != "evaluation":
        get_gallery(conn, job["gallery_id"], True)
    if user["role"] != "admin" and job["user_id"] != user["id"]:
        raise HTTPException(status_code=403, detail="无权访问该任务")


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, request: Request,
            user=Depends(security.current_user)):
    with db.db() as conn:
        job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not job:
            raise HTTPException(status_code=404, detail="任务不存在")
        job_allowed(conn, job, request, user)
        payload = serialize_job(conn, job)
    return payload


@app.get("/api/jobs")
def list_jobs(request: Request, limit: int = 20,
              user=Depends(security.current_user)):
    limit = max(1, min(limit, 100))
    with db.db() as conn:
        if user["role"] == "admin":
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (limit,)).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
                (user["id"], limit)).fetchall()
        jobs = []
        for row in rows:
            try:
                job_allowed(conn, row, request, user)
            except HTTPException:
                continue
            jobs.append(serialize_job(conn, row, with_items=False))
    return {"jobs": jobs}


# ---------------------------------------------------------------- history

def serialize_search(conn, row, with_items=False):
    ranking = json.loads(row["ranking"]) if row["ranking"] else None
    bbox = json.loads(row["bbox"]) if row["bbox"] else None
    payload = {
        "id": row["id"],
        "job_id": row["job_id"],
        "gallery_id": row["gallery_id"],
        "query_name": row["query_name"],
        "query_url": f"/api/search/{row['id']}/query",
        "status": row["status"],
        "image_id": row["image_id"],
        "score": row["score"],
        "bbox": bbox,
        "ranking": ranking,
        "degraded": bool(row["degraded"]),
        "elapsed_ms": row["elapsed_ms"],
        "created_at": row["created_at"],
        "finished_at": row["finished_at"],
        "error": row["error"],
        "review_status": row["review_status"],
        "review_note": row["review_note"],
        "reviewed_at": row["reviewed_at"],
        "review_revision": row["review_revision"],
    }
    if row["image_id"]:
        payload["top_image"] = image_meta(conn, row["gallery_id"], row["image_id"])
    if with_items:
        payload["candidates"] = candidate_list(conn, row["gallery_id"], ranking)
    return payload


@app.get("/api/history")
def history(request: Request, page: int = 1, size: int = 20, status: str = "",
            q: str = "", user=Depends(security.current_user)):
    public = is_public(request)
    size = max(1, min(size, 100))
    page = max(1, page)
    where = ["1=1"]
    args = []
    if user["role"] != "admin":
        where.append("user_id=?")
        args.append(user["id"])
    if public:
        where.append(PUBLIC_GALLERY_SQL)
    if status:
        where.append("status=?")
        args.append(status)
    if q.strip():
        where.append("(query_name LIKE ? OR id LIKE ?)")
        args.extend([f"%{q.strip()}%", f"%{q.strip()}%"])
    clause = " AND ".join(where)
    with db.db() as conn:
        total = conn.execute(f"SELECT COUNT(*) AS n FROM searches WHERE {clause}",
                             args).fetchone()["n"]
        rows = conn.execute(
            f"SELECT * FROM searches WHERE {clause} ORDER BY created_at DESC "
            f"LIMIT ? OFFSET ?", (*args, size, (page - 1) * size)).fetchall()
        items = [serialize_search(conn, row) for row in rows]
    return {"total": total, "page": page, "size": size, "searches": items}


@app.get("/api/history/{search_id}")
def history_detail(search_id: str, request: Request,
                   user=Depends(security.current_user)):
    with db.db() as conn:
        row = conn.execute("SELECT * FROM searches WHERE id=?",
                           (search_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="检索记录不存在")
        get_gallery(conn, row["gallery_id"], is_public(request))
        if user["role"] != "admin" and row["user_id"] != user["id"]:
            raise HTTPException(status_code=403, detail="无权访问该记录")
        payload = serialize_search(conn, row, with_items=True)
        job = conn.execute("SELECT * FROM jobs WHERE id=?", (row["job_id"],)).fetchone()
        if job:
            payload["job"] = {"id": job["id"], "status": job["status"],
                              "created_at": job["created_at"],
                              "finished_at": job["finished_at"]}
    return payload


@app.post("/api/history/review-batch")
def review_batch(request: Request, body: dict,
                 user=Depends(security.current_user),
                 _=Depends(require_csrf)):
    ids = body.get("ids")
    if not isinstance(ids, list) or not ids:
        raise HTTPException(status_code=422, detail="请选择要复核的记录")
    ids = list(dict.fromkeys(str(value) for value in ids))
    if len(ids) > 200:
        raise HTTPException(status_code=422, detail="单次批量复核不得超过 200 条")
    status = str(body.get("status", "confirmed"))
    if status not in ("pending", "confirmed", "doubt"):
        raise HTTPException(status_code=422, detail="复核状态无效")
    note = str(body.get("note", ""))[:500]
    updated = skipped = 0
    with db.db() as conn:
        for search_id in ids:
            row = conn.execute("SELECT * FROM searches WHERE id=?",
                               (search_id,)).fetchone()
            if not row:
                skipped += 1
                continue
            try:
                get_gallery(conn, row["gallery_id"], is_public(request))
            except HTTPException:
                skipped += 1
                continue
            if user["role"] != "admin" and row["user_id"] != user["id"]:
                skipped += 1
                continue
            revision = row["review_revision"] + 1
            conn.execute(
                "UPDATE searches SET review_status=?, review_note=?, reviewed_at=?, "
                "reviewed_by=?, review_revision=? WHERE id=?",
                (status, note, db.now(), user["id"], revision, search_id))
            db.log_event(
                "review", user,
                f"search={search_id} status={status} revision={revision} "
                f"batch=1 note={note[:100]}",
                security.client_ip(request), conn=conn)
            updated += 1
    return {"ok": True, "updated": updated, "skipped": skipped, "status": status}


@app.get("/api/history/{search_id}/reviews")
def history_reviews(search_id: str, request: Request,
                    user=Depends(security.current_user)):
    with db.db() as conn:
        row = conn.execute("SELECT * FROM searches WHERE id=?",
                           (search_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="检索记录不存在")
        get_gallery(conn, row["gallery_id"], is_public(request))
        if user["role"] != "admin" and row["user_id"] != user["id"]:
            raise HTTPException(status_code=403, detail="无权访问该记录")
        events = conn.execute(
            "SELECT ts, username, detail FROM events WHERE action='review' "
            "AND detail LIKE ? ORDER BY id DESC LIMIT 50",
            (f"%search={search_id}%",)).fetchall()
    return {"reviews": [dict(event) for event in events]}


@app.post("/api/history/{search_id}/review")
def review_search(search_id: str, request: Request, body: dict,
                  user=Depends(security.current_user),
                  _=Depends(require_csrf)):
    status = str(body.get("status", "pending"))
    if status not in ("pending", "confirmed", "doubt"):
        raise HTTPException(status_code=422, detail="复核状态无效")
    note = str(body.get("note", ""))[:500]
    expected = body.get("revision")
    with db.db() as conn:
        row = conn.execute("SELECT * FROM searches WHERE id=?",
                           (search_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="检索记录不存在")
        get_gallery(conn, row["gallery_id"], is_public(request))
        if user["role"] != "admin" and row["user_id"] != user["id"]:
            raise HTTPException(status_code=403, detail="无权复核该记录")
        if expected is not None:
            try:
                expected = int(expected)
            except (TypeError, ValueError):
                raise HTTPException(status_code=422, detail="复核修订号无效")
            if expected != row["review_revision"]:
                raise HTTPException(
                    status_code=409,
                    detail="该记录已被他人更新，请刷新后重试")
        revision = row["review_revision"] + 1
        conn.execute(
            "UPDATE searches SET review_status=?, review_note=?, reviewed_at=?, "
            "reviewed_by=?, review_revision=? WHERE id=?",
            (status, note, db.now(), user["id"], revision, search_id))
        db.log_event(
            "review", user,
            f"search={search_id} status={status} revision={revision} "
            f"note={note[:120]}", security.client_ip(request), conn=conn)
    return {"ok": True, "review_status": status, "note": note,
            "revision": revision}


# ---------------------------------------------------------------- reports

def report_rows(request, user, ids="", job_id="", limit=500):
    public = is_public(request)
    where = ["1=1"]
    args = []
    if user["role"] != "admin":
        where.append("user_id=?")
        args.append(user["id"])
    if public:
        where.append(PUBLIC_GALLERY_SQL)
    if ids:
        id_list = [x.strip() for x in ids.split(",") if x.strip()][:200]
        if id_list:
            where.append(f"id IN ({','.join('?' * len(id_list))})")
            args.extend(id_list)
    if job_id:
        where.append("job_id=?")
        args.append(job_id)
    clause = " AND ".join(where)
    with db.db() as conn:
        return [dict(row) for row in conn.execute(
            f"SELECT * FROM searches WHERE {clause} ORDER BY created_at DESC "
            f"LIMIT ?", (*args, limit))]


def csv_cell(value):
    text = "" if value is None else str(value)
    if text[:1] in ("=", "+", "-", "@", "\t", "\r"):
        text = "'" + text
    return text


REPORT_HEADERS = ["检索ID", "时间", "图库", "查询图", "状态", "来源图号", "分数",
                  "定位框", "Top5", "降级", "耗时ms", "复核状态", "复核备注"]


def report_row(row):
    bbox = json.loads(row["bbox"]) if row["bbox"] else None
    ranking = json.loads(row["ranking"]) if row["ranking"] else None
    return [row["id"], row["created_at"], row["gallery_id"], row["query_name"],
            row["status"], row["image_id"], row["score"],
            " ".join(str(x) for x in bbox) if bbox else "",
            " ".join(str(x) for x in ranking) if ranking else "",
            "是" if row["degraded"] else "否", row["elapsed_ms"],
            row["review_status"], row["review_note"]]


@app.get("/api/reports/searches.csv")
def report_csv(request: Request, ids: str = "", job_id: str = "",
               user=Depends(security.current_user)):
    rows = report_rows(request, user, ids, job_id)
    buffer = io.StringIO()
    buffer.write("\ufeff")
    writer = csv.writer(buffer)
    writer.writerow(REPORT_HEADERS)
    for row in rows:
        writer.writerow([csv_cell(cell) for cell in report_row(row)])
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    return Response(
        buffer.getvalue(), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition":
                 f'attachment; filename="qiyuan_searches_{stamp}.csv"'})


@app.get("/api/reports/searches.json")
def report_json(request: Request, ids: str = "", job_id: str = "",
                user=Depends(security.current_user)):
    rows = report_rows(request, user, ids, job_id)
    with db.db() as conn:
        searches = [serialize_search(conn, row) for row in rows]
    payload = {"app": config.APP_NAME, "version": config.APP_VERSION,
               "exported_at": db.now(), "count": len(searches),
               "searches": searches}
    return JSONResponse(payload, headers={
        "Content-Disposition": 'attachment; filename="qiyuan_searches.json"'})


@app.get("/api/reports/searches.pdf")
def report_pdf(request: Request, ids: str = "", job_id: str = "",
               user=Depends(security.current_user)):
    rows = report_rows(request, user, ids, job_id)
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                        TableStyle)
        font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
        if not font_path.is_file():
            raise RuntimeError("中文字体不可用")
        pdfmetrics.registerFont(TTFont("QYCN", str(font_path), subfontIndex=0))
    except Exception as error:
        raise HTTPException(status_code=501,
                            detail=f"PDF 导出环境不可用: {error}")
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4),
                            leftMargin=20, rightMargin=20,
                            topMargin=26, bottomMargin=22,
                            title=f"{config.APP_NAME} 检索报告")
    style = ParagraphStyle("cn", fontName="QYCN", fontSize=7.4, leading=9.2)
    head_style = ParagraphStyle("head", fontName="QYCN", fontSize=7.4, leading=9.2,
                                textColor=colors.HexColor("#13181D"))
    title = ParagraphStyle("title", fontName="QYCN", fontSize=16, leading=20,
                           textColor=colors.HexColor("#1E262C"))
    small = ParagraphStyle("small", fontName="QYCN", fontSize=8, leading=11,
                           textColor=colors.HexColor("#5B6B73"))
    elements = [Paragraph(config.APP_NAME, title),
                Paragraph(f"检索档案导出 · {db.now()} · 共 {len(rows)} 条 · "
                          f"图库版本与引擎分数均为原始记录", small),
                Spacer(1, 10)]
    status_cn = {"queued": "排队中", "running": "执行中", "succeeded": "已完成",
                 "failed": "失败", "partial": "部分成功", "interrupted": "已中断"}
    review_cn = {"pending": "待复核", "confirmed": "匹配确认", "doubt": "匹配存疑"}

    def pdf_row(row):
        cells = report_row(row)
        cells[1] = str(cells[1])[:19].replace("T", " ")
        cells[4] = status_cn.get(cells[4], str(cells[4]))
        cells[11] = review_cn.get(cells[11], str(cells[11]))
        return cells

    data = [[Paragraph(str(cell), head_style) for cell in REPORT_HEADERS]]
    for row in rows[:300]:
        data.append([Paragraph(csv_cell(cell), style) for cell in pdf_row(row)])
    table = Table(data, repeatRows=1,
                  colWidths=[78, 84, 44, 96, 46, 38, 32, 64, 62, 28, 38, 46, 86])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE5E2")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#AAB7B3")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F3F6F5")]),
    ]))
    elements.append(table)
    if len(rows) > 300:
        elements.append(Spacer(1, 6))
        elements.append(Paragraph("仅导出前 300 条；完整记录请使用 CSV。", small))
    doc.build(elements)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    return Response(
        buffer.getvalue(), media_type="application/pdf",
        headers={"Content-Disposition":
                 f'attachment; filename="qiyuan_searches_{stamp}.pdf"'})


# ---------------------------------------------------------------- accuracy

@app.get("/api/accuracy")
def accuracy(request: Request, user=Depends(security.current_user)):
    if is_public(request):
        raise HTTPException(status_code=403, detail="公网不开放内部评测")
    path = config.REPORT_DIR / "accuracy_latest.json"
    if not path.is_file():
        return {"status": "not_run",
                "protocol": "validate.py：官方训练包 val 77 图库 / 296 查询；"
                            "R@1、R@5、定位 Acc 按两框中心不变、边长放大 3 倍计算 IoU",
                "note": "尚无本地评测记录；不展示任何未经复算的准确率"}
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/accuracy/run")
def accuracy_run(request: Request, user=Depends(security.current_user),
                 _=Depends(require_csrf)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    if is_public(request):
        raise HTTPException(status_code=403, detail="公网不开放内部评测")
    job_id = "j-" + uuid.uuid4().hex[:16]
    with db.db() as conn:
        conn.execute(
            "INSERT INTO jobs (id, user_id, gallery_id, kind, status, total, done, "
            "failed, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (job_id, user["id"], config.DEFAULT_GALLERY_ID, "evaluation",
             "queued", 1, 0, 0, db.now()))
        db.log_event("evaluation_submit", user, f"job={job_id}",
                     security.client_ip(request), conn=conn)
    return {"job_id": job_id}


# ---------------------------------------------------------------- stats

@app.get("/api/dashboard")
def dashboard(request: Request, user=Depends(security.current_user)):
    public = is_public(request)
    gal = f" AND {PUBLIC_GALLERY_SQL}" if public else ""
    with db.db() as conn:
        gallery_count = conn.execute(
            f"SELECT COUNT(*) AS n FROM images WHERE 1=1{gal}").fetchone()["n"]
        versions = [dict(row) for row in conn.execute(
            f"SELECT gallery_id, version, status, image_count, visibility, created_at "
            f"FROM gallery_versions WHERE 1=1{gal} ORDER BY created_at DESC")]
        searches_total = conn.execute(
            f"SELECT COUNT(*) AS n FROM searches WHERE 1=1{gal}").fetchone()["n"]
        searches_today = conn.execute(
            f"SELECT COUNT(*) AS n FROM searches WHERE substr(created_at,1,10)=?{gal}",
            (db.now()[:10],)).fetchone()["n"]
        succeeded = conn.execute(
            f"SELECT COUNT(*) AS n FROM searches WHERE status='succeeded'{gal}"
        ).fetchone()["n"]
        failed = conn.execute(
            f"SELECT COUNT(*) AS n FROM searches WHERE status='failed'{gal}"
        ).fetchone()["n"]
        pending = conn.execute(
            f"SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running'){gal}"
        ).fetchone()["n"]
        recent = [serialize_search(conn, row) for row in conn.execute(
            f"SELECT * FROM searches WHERE 1=1{gal} ORDER BY created_at DESC LIMIT 8")]
        avg = conn.execute(
            f"SELECT AVG(elapsed_ms) AS a FROM searches WHERE status='succeeded' "
            f"AND elapsed_ms IS NOT NULL{gal}").fetchone()["a"]
    return {
        "counts": {"images": gallery_count, "searches_total": searches_total,
                   "searches_today": searches_today, "succeeded": succeeded,
                   "failed": failed, "pending_jobs": pending,
                   "avg_elapsed_ms": round(avg, 1) if avg else None},
        "galleries": versions,
        "recent": recent,
        "engine": engine_public_info(),
        "worker": worker_status(),
        "public_mode": public,
    }


def engine_public_info():
    return {
        "name": "航拍图块检索与定位引擎（exp17 / RootSIFT）",
        "pipeline": "RootSIFT 切块检索 → 候选验证 → 仿射定位",
        "params": config.ENGINE_PARAMS,
        "index_mode": "无持久化向量索引；每次任务按图库版本全库扫描，"
                      "任务完成后记录真实耗时",
        "score_note": "仅 Top-1 定位给出引擎分数（0–1 相似度，非概率）；"
                      "官方协议不提供第 2–5 名排序分，界面不补造",
        "accuracy_note": "无合法真值的检索集不展示准确率；"
                         "精度实验室单独标注评测口径",
    }


def worker_status():
    path = config.LOG_DIR / "worker_status.json"
    if not path.is_file():
        return {"state": "offline", "detail": "未发现 Worker 状态文件"}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "unknown", "detail": "Worker 状态文件不可读"}
    try:
        updated = datetime.fromisoformat(payload.get("updated_at", ""))
        age = (datetime.now().astimezone() - updated).total_seconds()
        payload["age_seconds"] = round(age, 1)
        if age > 30 and payload.get("state") not in ("idle",):
            payload["state"] = "stale"
    except Exception:
        pass
    return payload


@app.get("/api/stats")
def stats(request: Request, user=Depends(security.current_user)):
    public = is_public(request)
    gal = f" AND {PUBLIC_GALLERY_SQL}" if public else ""
    with db.db() as conn:
        rows = conn.execute(
            f"SELECT elapsed_ms, status, created_at FROM searches "
            f"WHERE elapsed_ms IS NOT NULL{gal} ORDER BY created_at DESC LIMIT 200"
        ).fetchall()
        by_day = [dict(row) for row in conn.execute(
            f"SELECT substr(created_at,1,10) AS day, COUNT(*) AS total, "
            f"SUM(CASE WHEN status='succeeded' THEN 1 ELSE 0 END) AS succeeded "
            f"FROM searches WHERE 1=1{gal} GROUP BY day ORDER BY day DESC LIMIT 14")]
        gallery = conn.execute(
            f"SELECT gallery_id, version, image_count, status, visibility "
            f"FROM gallery_versions WHERE 1=1{gal}").fetchall()
    times = sorted(row["elapsed_ms"] for row in rows)

    def pct(p):
        if not times:
            return None
        index = min(len(times) - 1, int(round((len(times) - 1) * p)))
        return times[index]

    return {
        "runtime": {
            "samples": len(times),
            "avg_ms": round(sum(times) / len(times), 1) if times else None,
            "p50_ms": pct(0.5), "p95_ms": pct(0.95),
            "success_rate": round(sum(1 for r in rows if r["status"] == "succeeded")
                                  / len(rows) * 100, 1) if rows else None,
        },
        "by_day": by_day,
        "galleries": [dict(row) for row in gallery],
        "accuracy": None,
        "accuracy_note": "无合法真值的检索集不计算 R@1/R@5；"
                         "官方 val 评测结果见精度实验室",
        "engine": engine_public_info(),
        "worker": worker_status(),
    }


# ---------------------------------------------------------------- accounts

def user_admin_only(request, user):
    if is_public(request):
        raise HTTPException(status_code=403, detail="公网不开放账号管理")
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")


def user_row(row):
    return {"id": row["id"], "username": row["username"],
            "display_name": row["display_name"], "role": row["role"],
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"], "last_login_at": row["last_login_at"]}


@app.get("/api/users")
def list_users(request: Request, user=Depends(security.current_user)):
    user_admin_only(request, user)
    with db.db() as conn:
        rows = conn.execute(
            "SELECT * FROM users WHERE deleted_at IS NULL ORDER BY id").fetchall()
    return {"users": [user_row(row) for row in rows]}


@app.post("/api/users")
def create_user(request: Request, body: dict,
                user=Depends(security.current_user),
                _=Depends(require_csrf)):
    user_admin_only(request, user)
    username = str(body.get("username", "")).strip()
    display_name = str(body.get("display_name", "")).strip()[:40] or username
    role = str(body.get("role", "operator"))
    password = str(body.get("password", ""))
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username):
        raise HTTPException(status_code=422,
                            detail="账号需为 3–32 位字母/数字/下划线/点/连字符")
    if role not in ("admin", "operator"):
        raise HTTPException(status_code=422, detail="角色无效")
    if len(password) < 10:
        raise HTTPException(status_code=422, detail="初始口令至少 10 位")
    with db.db() as conn:
        exists = conn.execute("SELECT id FROM users WHERE username=?",
                              (username,)).fetchone()
        if exists:
            raise HTTPException(status_code=409, detail="账号已存在")
        conn.execute(
            "INSERT INTO users (username, display_name, password_hash, role, "
            "is_active, created_at) VALUES (?,?,?,?,1,?)",
            (username, display_name, security.hash_password(password), role,
             db.now()))
        db.log_event("user_create", user, f"username={username} role={role}",
                     security.client_ip(request), conn=conn)
    return {"ok": True}


@app.put("/api/users/{user_id}/toggle")
def toggle_user(user_id: int, request: Request,
                user=Depends(security.current_user),
                _=Depends(require_csrf)):
    user_admin_only(request, user)
    with db.db() as conn:
        target = conn.execute(
            "SELECT * FROM users WHERE id=? AND deleted_at IS NULL",
            (user_id,)).fetchone()
        if not target:
            raise HTTPException(status_code=404, detail="账号不存在")
        if target["id"] == user["id"]:
            raise HTTPException(status_code=400, detail="不能停用当前登录账号")
        if target["role"] == "admin" and target["is_active"]:
            admins = conn.execute(
                "SELECT COUNT(*) AS n FROM users WHERE role='admin' AND is_active=1 "
                "AND deleted_at IS NULL").fetchone()["n"]
            if admins <= 1:
                raise HTTPException(status_code=400, detail="不能停用最后一个管理员")
        conn.execute("UPDATE users SET is_active=? WHERE id=?",
                     (0 if target["is_active"] else 1, user_id))
        db.log_event("user_toggle", user,
                     f"username={target['username']} active={0 if target['is_active'] else 1}",
                     security.client_ip(request), conn=conn)
    return {"ok": True, "is_active": not bool(target["is_active"])}


@app.delete("/api/users/{user_id}")
def delete_user(user_id: int, request: Request,
                user=Depends(security.current_user),
                _=Depends(require_csrf)):
    """Soft delete: keep historical searches/audit, revoke login."""
    user_admin_only(request, user)
    with db.db() as conn:
        target = conn.execute(
            "SELECT * FROM users WHERE id=? AND deleted_at IS NULL",
            (user_id,)).fetchone()
        if not target:
            raise HTTPException(status_code=404, detail="账号不存在")
        if target["id"] == user["id"]:
            raise HTTPException(status_code=400, detail="不能删除当前登录账号")
        if target["role"] == "admin" and target["is_active"]:
            admins = conn.execute(
                "SELECT COUNT(*) AS n FROM users WHERE role='admin' AND is_active=1 "
                "AND deleted_at IS NULL").fetchone()["n"]
            if admins <= 1:
                raise HTTPException(status_code=400, detail="不能删除最后一个管理员")
        conn.execute(
            "UPDATE users SET is_active=0, deleted_at=? WHERE id=?",
            (db.now(), user_id))
        db.log_event("user_delete", user,
                     f"username={target['username']} soft_delete=1",
                     security.client_ip(request), conn=conn)
    return {"ok": True, "deleted": True}


@app.post("/api/users/{user_id}/reset-password")
def reset_user_password(user_id: int, request: Request, body: dict,
                        user=Depends(security.current_user),
                        _=Depends(require_csrf)):
    user_admin_only(request, user)
    password = str(body.get("password", ""))
    if len(password) < 10:
        raise HTTPException(status_code=422, detail="新口令至少 10 位")
    with db.db() as conn:
        target = conn.execute(
            "SELECT * FROM users WHERE id=? AND deleted_at IS NULL",
            (user_id,)).fetchone()
        if not target:
            raise HTTPException(status_code=404, detail="账号不存在")
        conn.execute("UPDATE users SET password_hash=? WHERE id=?",
                     (security.hash_password(password), user_id))
        db.log_event("user_reset_password", user, f"username={target['username']}",
                     security.client_ip(request), conn=conn)
    return {"ok": True}


# ---------------------------------------------------------------- admin

@app.get("/api/logs")
def logs(request: Request, limit: int = 100,
         user=Depends(security.current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    if is_public(request):
        raise HTTPException(status_code=403, detail="公网不开放操作日志")
    limit = max(1, min(limit, 500))
    with db.db() as conn:
        rows = [dict(row) for row in conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))]
    return {"events": rows}


@app.get("/api/system")
def system_info(request: Request, user=Depends(security.current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    if is_public(request):
        raise HTTPException(status_code=403, detail="公网不开放运行控制台")
    with db.db() as conn:
        jobs = conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
    return {
        "app": {"name": config.APP_NAME, "version": config.APP_VERSION,
                "host": config.HOST, "port": config.PORT,
                "cookie_secure": config.COOKIE_SECURE,
                "session_hours": config.SESSION_HOURS,
                "public_mode": is_public(request)},
        "storage": {"data_root": str(config.DATA_ROOT),
                    "db": str(config.DB_PATH),
                    "gallery_dir": str(config.GALLERY_DIR),
                    "note": "数据目录在仓库之外；备份需覆盖 gallery/queries/jobs/db"},
        "limits": {"max_upload_mb": config.MAX_UPLOAD_MB,
                   "max_batch_zip_mb": config.MAX_BATCH_ZIP_MB,
                   "max_batch_items": config.MAX_BATCH_ITEMS,
                   "max_gallery_zip_mb": config.MAX_GALLERY_ZIP_MB,
                   "max_gallery_images": config.MAX_GALLERY_IMAGES,
                   "engine_timeout_seconds": config.ENGINE_TIMEOUT_SECONDS},
        "jobs": {row["status"]: row["n"] for row in jobs},
        "engine": engine_public_info(),
        "worker": worker_status(),
    }


# ---------------------------------------------------------------- pages

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def portal():
    return FileResponse(STATIC_DIR / "portal.html", media_type="text/html",
                        headers={"Cache-Control": "no-store"})


@app.get("/app")
def index():
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html",
                        headers={"Cache-Control": "no-store"})


@app.get("/login", include_in_schema=False)
def login_page():
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html",
                        headers={"Cache-Control": "no-store"})


@app.get("/register", include_in_schema=False)
def register_page():
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html",
                        headers={"Cache-Control": "no-store"})


@app.exception_handler(HTTPException)
def http_error(request: Request, exc: HTTPException):
    return JSONResponse({"detail": exc.detail, "status": exc.status_code},
                        status_code=exc.status_code)
