"""Gemini 原生生成动图（models/omni_1p5_gif）与 Task 图片/GIF 产物提取及内存代理缓存。

官网在普通对话模式下通过视频模型 ``models/omni_1p5_gif`` 直接生成循环短 GIF，
其正文只含占位链接 ``http://googleusercontent.com/generated_animated_image/...``
（会被常规正则剥离），而真实直链位于会话历史（``LIST_CONVERSATION_TURNS`` / ``hNvQHb``）
候选稀疏键 ``"60"`` 的 ``[0][0][9][0]`` 中；Task 模式生成的 GIF/图片则位于稀疏键 ``"59"``。

由于 ``AUTO_DELETE_CHAT=true`` 删除会话后 ``lh3.googleusercontent.com/gg/...`` 链接会立即 404，
本模块在删会话前先用本次请求所属账号的 Cookie 拉取字节并写入带 TTL + LRU 上限的内存缓存，
再通过 ``/gemini-proxy/media`` 签名端点返回给客户端。
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import re
import time
import urllib.parse
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

DOWNLOAD_COOKIE_WHITELIST = frozenset(
	{
		"HSID",
		"SSID",
		"APISID",
		"SAPISID",
		"__Secure-1PAPISID",
		"__Secure-3PAPISID",
		"SID",
		"__Secure-1PSID",
		"__Secure-3PSID",
		"GOOGLE_ABUSE_EXEMPTION",
		"NID",
		"__Secure-1PSIDTS",
		"__Secure-1PSIDRTS",
		"__Secure-3PSIDTS",
		"__Secure-3PSIDRTS",
		"SIDCC",
		"__Secure-1PSIDCC",
		"__Secure-3PSIDCC",
	}
)

MEDIA_MAX_BYTES = 25 * 1024 * 1024
MEDIA_CACHE_MAX_ITEMS = 64
MEDIA_CACHE_MAX_TOTAL_BYTES = 256 * 1024 * 1024
MEDIA_CACHE_TTL_SECONDS = 3600

ANIMATED_MEDIA_HINT_RE = re.compile(r"gif|动图|动态图|表情包|animated|looping|animation", re.IGNORECASE)
_ARTIFACTS_RE = re.compile(r"https?://googleusercontent\.com/(?:\w+/)+\d+\n*")
_STALE_REFUSAL_HINTS = (
	"无法直接生成",
	"无法生成",
	"不能生成",
	"cannot generate",
	"can't generate",
	"unable to generate",
)

_DEFAULT_USER_AGENT = (
	"Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
	"AppleWebKit/537.36 (KHTML, like Gecko) Chrome/144.0.0.0 Safari/537.36"
)


class MediaCache:
	"""带 TTL 与容量上限（LRU）的生成媒体字节缓存。"""

	def __init__(
		self,
		max_items: int = MEDIA_CACHE_MAX_ITEMS,
		max_total_bytes: int = MEDIA_CACHE_MAX_TOTAL_BYTES,
		ttl_seconds: int = MEDIA_CACHE_TTL_SECONDS,
	):
		self.max_items = max(1, int(max_items))
		self.max_total_bytes = max(1, int(max_total_bytes))
		self.ttl_seconds = max(1, int(ttl_seconds))
		self._entries: "collections.OrderedDict[str, Dict[str, Any]]" = collections.OrderedDict()
		self._total_bytes = 0

	def _evict_expired(self, now: float) -> None:
		expired = [
			token for token, item in self._entries.items() if (now - item["created"]) > self.ttl_seconds
		]
		for token in expired:
			removed = self._entries.pop(token, None)
			if removed is not None:
				self._total_bytes = max(0, self._total_bytes - len(removed["data"]))

	def _evict_oldest(self) -> None:
		while self._entries and (len(self._entries) > self.max_items or self._total_bytes > self.max_total_bytes):
			_token, removed = self._entries.popitem(last=False)
			self._total_bytes = max(0, self._total_bytes - len(removed["data"]))

	def put(self, data: bytes, mime: str, name: str) -> str:
		"""写入媒体字节并返回随机 token。"""
		now = time.time()
		self._evict_expired(now)
		token = uuid.uuid4().hex
		self._entries[token] = {
			"data": data,
			"mime": mime,
			"name": name,
			"created": now,
		}
		self._total_bytes += len(data)
		self._evict_oldest()
		return token

	def get(self, token: str) -> Optional[Dict[str, Any]]:
		"""按 token 读取未过期条目，命中则刷新 LRU 位置。"""
		item = self._entries.get(token)
		if item is None:
			return None
		if (time.time() - item["created"]) > self.ttl_seconds:
			self._entries.pop(token, None)
			self._total_bytes = max(0, self._total_bytes - len(item["data"]))
			return None
		self._entries.move_to_end(token)
		return item

	def clear(self) -> None:
		"""清空缓存（测试用）。"""
		self._entries.clear()
		self._total_bytes = 0


MEDIA_CACHE = MediaCache()


def should_fetch_turn_media(latest_user_text: str, reply_text: str, *, has_images: bool, is_task: bool) -> bool:
	"""判断是否需要补查会话历史稀疏键（60/59）提取原生 GIF 或 Task 图片产物。"""
	if is_task:
		return "[file-tag:" in (reply_text or "") or not (reply_text or "").strip()
	if has_images:
		return False
	return bool(
		ANIMATED_MEDIA_HINT_RE.search(latest_user_text or "")
		or ANIMATED_MEDIA_HINT_RE.search(reply_text or "")
		or not (reply_text or "").strip()
	)


def _locate_latest_turn(raw_turns_json: Any) -> Any:
	"""兼容 hNvQHb 常见的外层嵌套结构，定位最新一轮对话数组。"""
	if isinstance(raw_turns_json, list) and raw_turns_json:
		first = raw_turns_json[0]
		if isinstance(first, list) and first and isinstance(first[0], list):
			return first[0]
		return first
	return raw_turns_json


def _extract_turn_reply_text(turn: Any) -> str:
	"""从最新轮次结构 turn[3][0][0][1][0] 安全提取最终正文并剥离占位符。"""
	cur = turn
	for idx in (3, 0, 0, 1, 0):
		if isinstance(cur, list) and 0 <= idx < len(cur):
			cur = cur[idx]
		else:
			return ""
	if not isinstance(cur, str):
		return ""
	return _ARTIFACTS_RE.sub("", cur).strip()


def _walk_sparse_key(obj: Any, key: str) -> List[Any]:
	"""递归收集所有字典中的指定稀疏键内容。"""
	hits: List[Any] = []
	if isinstance(obj, dict):
		if key in obj:
			hits.append(obj[key])
		for val in obj.values():
			hits.extend(_walk_sparse_key(val, key))
	elif isinstance(obj, list):
		for item in obj:
			hits.extend(_walk_sparse_key(item, key))
	return hits


def _full_size_media_url(url: str, mime: str = "") -> str:
	"""对无尺寸后缀的 lh3.googleusercontent.com 图片地址补全 =s0 原图后缀。"""
	if "lh3.googleusercontent.com/" not in (url or "") or not mime.lower().startswith("image/"):
		return url
	last_segment = url.rsplit("/", 1)[-1]
	if last_segment and "=" not in last_segment:
		return url + "=s0"
	return url


def _turn_is_pending(raw_turns_json: Any) -> bool:
	"""判断 hNvQHb 轮次候选 phase（turn[3][0][0][8][0]）是否仍在后台生成中（!= 4）。"""
	turn = _locate_latest_turn(raw_turns_json)
	cur = turn
	for idx in (3, 0, 0, 8, 0):
		if isinstance(cur, list) and 0 <= idx < len(cur):
			cur = cur[idx]
		else:
			return False
	return isinstance(cur, int) and not isinstance(cur, bool) and cur != 4


def _walk_gif_entries(obj: Any, results: List[Dict[str, str]]) -> None:
	"""在稀疏键 60 内部递归查找 [.., name, url, .., mime] 形态的原生动图条目。"""
	if isinstance(obj, list):
		if (
			len(obj) > 11
			and isinstance(obj[3], str)
			and "lh3.googleusercontent.com/gg/" in obj[3]
			and isinstance(obj[11], str)
			and obj[11].startswith("image/")
		):
			results.append(
				{
					"name": str(obj[2] or "animated_image.gif"),
					"url": _full_size_media_url(obj[3], obj[11]),
					"mime": obj[11],
					"kind": "animated_gif",
					"tag": "",
				}
			)
			return
		for item in obj:
			_walk_gif_entries(item, results)
	elif isinstance(obj, dict):
		for val in obj.values():
			_walk_gif_entries(val, results)


def _walk_task_image_entries(obj: Any, results: List[Dict[str, str]]) -> None:
	"""在稀疏键 59 内部查找 [file-tag: xxx, None, [..., name, url, ..., mime]] 图片/GIF 条目。"""
	if isinstance(obj, list):
		if (
			len(obj) >= 3
			and isinstance(obj[0], str)
			and obj[0].startswith("[file-tag:")
			and isinstance(obj[2], list)
			and len(obj[2]) > 11
			and isinstance(obj[2][3], str)
			and "lh3.googleusercontent.com/" in obj[2][3]
			and isinstance(obj[2][11], str)
			and obj[2][11].startswith("image/")
		):
			meta = obj[2]
			results.append(
				{
					"name": str(meta[2] or "image.gif"),
					"url": _full_size_media_url(meta[3], meta[11]),
					"mime": meta[11],
					"kind": "task_image",
					"tag": obj[0],
				}
			)
			return
		for item in obj:
			_walk_task_image_entries(item, results)
	elif isinstance(obj, dict):
		for val in obj.values():
			_walk_task_image_entries(val, results)


def extract_turn_media(raw_turns_json: Any) -> Tuple[List[Dict[str, str]], str]:
	"""从 hNvQHb 响应 JSON 中提取原生 GIF（稀疏键 60）与 Task 图片（稀疏键 59），返回 (items, finalized_text)。"""
	turn = _locate_latest_turn(raw_turns_json)
	finalized_text = _extract_turn_reply_text(turn)
	items: List[Dict[str, str]] = []

	for s60 in _walk_sparse_key(turn, "60"):
		# 优先走已验证的标准路径 s60[0][0][9]，未命中再递归兜底
		matched = False
		try:
			gif_list = s60[0][0][9]
			if isinstance(gif_list, list):
				for entry in gif_list:
					if (
						isinstance(entry, list)
						and len(entry) > 11
						and isinstance(entry[3], str)
						and "lh3.googleusercontent.com/gg/" in entry[3]
						and isinstance(entry[11], str)
						and entry[11].startswith("image/")
					):
						items.append(
							{
								"name": str(entry[2] or "animated_image.gif"),
								"url": _full_size_media_url(entry[3], entry[11]),
								"mime": entry[11],
								"kind": "animated_gif",
								"tag": "",
							}
						)
						matched = True
		except (IndexError, KeyError, TypeError):
			pass
		if not matched:
			_walk_gif_entries(s60, items)

	for s59 in _walk_sparse_key(turn, "59"):
		_walk_task_image_entries(s59, items)

	# 按 URL 去重并保持顺序
	deduped: List[Dict[str, str]] = []
	seen = set()
	for item in items:
		url = item["url"]
		if url in seen:
			continue
		seen.add(url)
		deduped.append(item)
	return deduped, finalized_text


def _read_cookie_jar_items(cookies_obj: Any) -> Dict[str, str]:
	"""从 httpx/curl_cffi cookie 容器或普通 dict 中读取键值。"""
	if not cookies_obj:
		return {}
	if isinstance(cookies_obj, dict):
		return {str(k): str(v) for k, v in cookies_obj.items() if k and v}
	out: Dict[str, str] = {}
	for name in DOWNLOAD_COOKIE_WHITELIST:
		for domain in (".google.com", ".googleusercontent.com", None):
			try:
				val = cookies_obj.get(name, domain=domain) if domain is not None else cookies_obj.get(name)
			except TypeError:
				val = cookies_obj.get(name)
			except Exception:
				val = ""
			if val:
				out[name] = str(val)
				break
	return out


def collect_download_cookies(client: Any, fallback_cookies: Optional[Dict[str, str]] = None) -> Dict[str, str]:
	"""合并静态配置与运行时客户端 Cookie（运行时优先），并按白名单过滤。"""
	merged: Dict[str, str] = {}
	if fallback_cookies:
		for key, val in fallback_cookies.items():
			if key in DOWNLOAD_COOKIE_WHITELIST and val:
				merged[key] = str(val)
	for source in (getattr(client, "cookies", None), getattr(getattr(client, "_live_client", None), "cookies", None)):
		for key, val in _read_cookie_jar_items(source).items():
			if key in DOWNLOAD_COOKIE_WHITELIST and val:
				merged[key] = val
	return merged


def _looks_like_image_bytes(data: bytes, content_type: str) -> bool:
	if content_type.startswith("image/"):
		return True
	return (
		data.startswith((b"GIF89a", b"GIF87a", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff"))
		or (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
	)


async def download_media_bytes(
	url: str,
	client: Any,
	fallback_cookies: Optional[Dict[str, str]] = None,
	max_bytes: int = MEDIA_MAX_BYTES,
) -> Optional[Tuple[bytes, str]]:
	"""沿 302 重定向每跳重发过滤后的 Cookie 拉取媒体字节。"""
	cookies_map = collect_download_cookies(client, fallback_cookies)
	if not cookies_map:
		return None
	cookie_header = "; ".join(f"{k}={v}" for k, v in cookies_map.items())
	base_headers = {
		"Cookie": cookie_header,
		"Origin": "https://gemini.google.com",
		"Referer": "https://gemini.google.com/",
		"Accept": "*/*",
		"Sec-Fetch-Mode": "cors",
		"Sec-Fetch-Dest": "empty",
		"User-Agent": _DEFAULT_USER_AGENT,
	}

	current_url = url
	try:
		async with httpx.AsyncClient(http2=True, follow_redirects=False) as http_client:
			for _hop in range(8):
				host = (urllib.parse.urlparse(current_url).hostname or "").lower()
				headers = dict(base_headers)
				if host.endswith(".usercontent.google.com") or host.endswith(".google.com"):
					headers["Sec-Fetch-Site"] = "same-site"
				else:
					headers["Sec-Fetch-Site"] = "cross-site"

				async with http_client.stream("GET", current_url, headers=headers, timeout=30.0) as resp:
					if resp.status_code in (301, 302, 303, 307, 308):
						location = resp.headers.get("location")
						if not location:
							return None
						current_url = urllib.parse.urljoin(current_url, location)
						continue
					if resp.status_code != 200:
						logger.warning("媒体下载失败：status=%s host=%s", resp.status_code, host)
						return None

					buf = bytearray()
					async for chunk in resp.aiter_bytes():
						buf.extend(chunk)
						if len(buf) > max_bytes:
							logger.warning("媒体体积超过上限 %s bytes，放弃缓存", max_bytes)
							return None

					raw = bytes(buf)
					ct = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
					if not raw or not _looks_like_image_bytes(raw, ct):
						logger.warning("媒体响应非图片类型：ct=%s size=%s", ct, len(raw))
						return None
					return raw, (ct if ct.startswith("image/") else "image/gif")
	except Exception as exc:
		logger.warning("媒体下载异常：%s", exc)
	return None


async def fetch_and_cache_turn_media(
	client: Any,
	cid: str,
	base_url: str,
	sign_fn: Callable[[str], str],
	fallback_cookies: Optional[Dict[str, str]] = None,
	cache: Optional[MediaCache] = None,
	poll_attempts: int = 24,
	poll_interval: float = 5.0,
) -> Tuple[List[Dict[str, str]], str]:
	"""查询当前会话最新轮次中的 GIF/图片产物（若仍在后台生成则按短间隔轮询），下载进缓存并生成代理 URL。"""
	if not client or not cid:
		return [], ""

	try:
		from gemini_webapi.constants import GRPC
		from gemini_webapi.types import RPCData
		from gemini_webapi.utils import extract_json_from_response
	except Exception as exc:
		logger.warning("导入 gemini_webapi 解析组件失败：%s", exc)
		return [], ""

	raw_items: List[Dict[str, str]] = []
	finalized_text = ""
	attempts = max(1, int(poll_attempts))
	for attempt in range(attempts):
		try:
			resp = await client._batch_execute(
				[RPCData(rpcid=GRPC.LIST_CONVERSATION_TURNS, payload=json.dumps([cid, 5, None, 1, [1], [4], None, 1]))],
				source_path="/app",
			)
			outer = extract_json_from_response(resp.text)
			inner = json.loads(outer[0][2])
		except Exception as exc:
			logger.warning("读取会话 %s 媒体历史失败：%s", cid, exc)
			return [], ""

		raw_items, finalized_text = extract_turn_media(inner)
		if raw_items or not _turn_is_pending(inner) or attempt + 1 >= attempts:
			break
		if poll_interval > 0:
			await asyncio.sleep(poll_interval)

	if not raw_items:
		return [], finalized_text

	target_cache = cache or MEDIA_CACHE
	resolved: List[Dict[str, str]] = []
	base = (base_url or "").rstrip("/")
	for item in raw_items:
		downloaded = await download_media_bytes(item["url"], client, fallback_cookies=fallback_cookies)
		if downloaded is not None:
			data, detected_mime = downloaded
			mime = item["mime"] if item["mime"].startswith("image/") else detected_mime
			token = target_cache.put(data, mime, item["name"])
			sig = sign_fn(token)
			proxy_url = f"{base}/gemini-proxy/media?token={token}&sig={sig}" if base else f"/gemini-proxy/media?token={token}&sig={sig}"
		else:
			sig = sign_fn(item["url"])
			encoded = urllib.parse.quote(item["url"])
			proxy_url = (
				f"{base}/gemini-proxy/image?url={encoded}&sig={sig}"
				if base
				else f"/gemini-proxy/image?url={encoded}&sig={sig}"
			)
		resolved.append({**item, "proxy_url": proxy_url})
	return resolved, finalized_text


def looks_like_stale_refusal(text: str) -> bool:
	"""判断初版文本是否属于模型后台切换前留下的拒答草稿。"""
	lowered = (text or "").strip().lower()
	if not lowered:
		return False
	return any(hint in lowered for hint in _STALE_REFUSAL_HINTS)


def render_media_into_text(
	text: str,
	items: List[Dict[str, str]],
	finalized_text: str = "",
) -> Tuple[str, str]:
	"""把已提取的媒体条目渲染进正文，返回 (更新后完整正文, 仅需追加的 Markdown)。"""
	if not items:
		return text, ""

	updated = text or ""
	appended_parts: List[str] = []
	has_animated = any(item.get("kind") == "animated_gif" for item in items)

	if has_animated and (not updated.strip() or looks_like_stale_refusal(updated)):
		if finalized_text and not looks_like_stale_refusal(finalized_text):
			updated = finalized_text
		else:
			updated = "你的 GIF 已准备好！"

	for item in items:
		md = f"![{item['name']}]({item['proxy_url']})"
		tag = item.get("tag") or ""
		if item.get("kind") == "task_image" and tag and tag in updated:
			updated = updated.replace(tag, md)
		else:
			appended_parts.append(f"\n\n{md}")

	appended_md = "".join(appended_parts)
	if appended_md:
		updated = (updated.rstrip() + appended_md) if updated.strip() else appended_md.lstrip()
	return updated, appended_md
