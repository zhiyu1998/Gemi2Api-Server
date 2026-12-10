"""把 Gemini 4 系列真正送进 StreamGenerate 的线上改写层。

gemini-webapi 只把模型 hex 写进 ``x-goog-ext-525001261-jspb``，4 系列还需要三样东西才能被服务端
认下来（对齐 gemini-web2api-go 的抓包结论）：

1. header 下标 14 的**档位**：4 Carbon/Argon 必须写 8，4 Neon 写 3，光有 hex 不生效；
2. header 下标 15 / ``inner[80]`` 的**思考档**：1 普通、2 扩展(High)、4 中档；
3. 防挂槽位 ``inner[49]=40``：档位 8 恒补；付费号在档位 1/6（普通思考档）与
   登录号的档位 3 上也要补，否则会高频挂起或返回兜底失败文案（免费/匿名号不补）。

这些槽位在不同版本的库里位置不一样（2.0.0 的 inner 只有 69 槽，2.1.1 是 81 槽），
所以不改编库，而是在 HTTP 层做一次改写：拿到真正要发出去的 header 和 ``f.req``，
按模型规格重写，再交给原来的 stream 方法。
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import uuid
from typing import Any, Dict, Optional

from gemini_webapi.constants import MODEL_HEADER_KEY

from gemini_models import THINK_NORMAL, ModelSpec, build_header_string

logger = logging.getLogger(__name__)

#: 当前请求要用的模型规格（每请求一份，asyncio 下用 ContextVar 隔离）
_active_spec: contextvars.ContextVar[Optional[ModelSpec]] = contextvars.ContextVar("gemini_active_spec", default=None)

#: 需要补槽位时数组要够长（Go 版固定发 99 槽）
_WIRE_MIN_SLOTS = 99

#: 官网网页端普通对话请求带的输入框工具能力位（含视频/GIF 生成路由能力）
_CHAT_TOOL_CAPABILITIES = [4, 27, 28, 16, 19, 12]


@contextlib.contextmanager
def active_spec(spec: Optional[ModelSpec]):
	"""在上下文里挂上本次请求的模型规格，出口自动还原。"""
	token = _active_spec.set(spec)
	try:
		yield spec
	finally:
		_active_spec.reset(token)


def push_spec(spec: Optional[ModelSpec]):
	"""流式生成器里用：挂上规格并返回 token（配 :func:`pop_spec`）。"""
	return _active_spec.set(spec)


def pop_spec(token) -> None:
	"""还原上一份规格。"""
	_active_spec.reset(token)


def get_session(client):
	"""取库底层真正发 HTTP 的对象（2.0.0 叫 client，2.1.1 叫 _live_client）。"""
	for attr in ("_live_client", "client"):
		session = getattr(client, attr, None)
		if session is not None and hasattr(session, "stream"):
			return session
	return None


def install(client) -> bool:
	"""给一个 GeminiClient 装上线上改写层（幂等）。"""
	session = get_session(client)
	if session is None:
		logger.warning("Gemini wire: 没找到底层 HTTP session，跳过改写层安装")
		return False

	if getattr(session, "_gemini_wire_installed", False):
		return True

	original_stream = session.stream

	def stream(method, url, *args, **kwargs):
		if "StreamGenerate" in str(url):
			try:
				_rewrite_request(kwargs, client)
			except Exception:
				logger.exception("Gemini wire: 改写 StreamGenerate 请求失败，按原样发送")
		return original_stream(method, url, *args, **kwargs)

	try:
		session.stream = stream
		session._gemini_wire_installed = True
		logger.info("Gemini wire: 已挂上模型改写层 (%s)", type(session).__name__)
		return True
	except Exception as exc:  # 少数实现不允许实例属性赋值
		logger.warning("Gemini wire: 无法直接改写 session.stream (%s)，改用代理对象", exc)
		proxy = _SessionProxy(session, stream)
		for attr in ("_live_client", "client"):
			if getattr(client, attr, None) is session:
				try:
					setattr(client, attr, proxy)
					return True
				except Exception:
					logger.exception("Gemini wire: 代理替换 %s 失败", attr)
		return False


class _SessionProxy:
	"""兜底：包一层，只接管 stream，其余属性转发。"""

	def __init__(self, session, stream):
		self._session = session
		self.stream = stream

	def __getattr__(self, name):
		return getattr(self._session, name)


def _cookie_value(client, name: str) -> str:
	"""从 client.cookies（dict 或 http.cookiejar）里取 cookie 值，拿不到返回空串。"""
	cookies = getattr(client, "cookies", None)
	if not cookies:
		return ""
	try:
		value = cookies.get(name)  # dict / RequestsCookieJar 都支持
		if value:
			return str(value)
	except Exception:
		pass
	try:  # 兜底：http.cookiejar.CookieJar
		for cookie in cookies:
			if getattr(cookie, "name", None) == name:
				return str(getattr(cookie, "value", "") or "")
	except (TypeError, AttributeError):
		pass
	return ""


def _account_state(client) -> "tuple[bool, bool]":
	"""读账号状态，返回 ``(paid_tier, logged_in)``。

	- ``paid_tier``：``usage_info["tier"]["id"] > 1``（gemini-webapi 2.1.1 的
		``_fetch_usage_info`` 产物）。取不到或解析失败一律按免费号处理（保守，
		宁可不补防挂槽位，不给免费号引入回归）。
	- ``logged_in``：``__Secure-1PSID`` 存在且非占位值。guest/匿名请求通常不带该
		cookie；``"None"`` 是历史占位，此处保留该判断作防御性守卫（无害）。
	"""
	paid_tier = False
	try:
		usage = getattr(client, "usage_info", None)
		if isinstance(usage, dict):
			tier = usage.get("tier")
			if isinstance(tier, dict):
				tier_id = tier.get("id")
				if isinstance(tier_id, int) and tier_id > 1:
					paid_tier = True
	except Exception:
		logger.debug("Gemini wire: 读取 usage_info 失败，按免费号处理", exc_info=True)

	psid = _cookie_value(client, "__Secure-1PSID")
	logged_in = bool(psid) and psid != "None"
	return paid_tier, logged_in


def _rewrite_request(kwargs: Dict[str, Any], client=None) -> None:
	spec = _active_spec.get()
	if spec is None:
		return

	headers = kwargs.get("headers")
	if headers is not None:
		rewritten = dict(headers)
		rewritten[MODEL_HEADER_KEY] = build_header_string(
			spec.hex_id,
			spec.capacity,
			spec.mode,
			spec.think_wire,
			str(uuid.uuid4()).upper(),
		)
		kwargs["headers"] = rewritten

	data = kwargs.get("data")
	if isinstance(data, dict) and isinstance(data.get("f.req"), str):
		paid_tier, logged_in = _account_state(client) if client is not None else (False, False)
		data["f.req"] = _rewrite_freq(data["f.req"], spec, paid_tier=paid_tier, logged_in=logged_in)


def _rewrite_freq(freq: str, spec: ModelSpec, *, paid_tier: bool = False, logged_in: bool = False) -> str:
	"""重写 f.req 里的 inner 数组槽位。解析失败就原样返回。"""
	try:
		outer = json.loads(freq)
		inner = json.loads(outer[1])
	except Exception:
		logger.debug("Gemini wire: f.req 解析失败，跳过槽位改写")
		return freq

	if not isinstance(inner, list):
		return freq

	_apply_slots(inner, spec, paid_tier=paid_tier, logged_in=logged_in)

	outer[1] = json.dumps(inner)
	return json.dumps(outer)


def _apply_slots(inner: list, spec: ModelSpec, *, paid_tier: bool = False, logged_in: bool = False) -> None:
	"""按规格补/改槽位。

	只动模型选择与能力选择相关的槽，提示词、附件、Gem、临时对话这些库已经填好的槽保持原样。
	``paid_tier`` / ``logged_in`` 来自账号状态（见 :func:`_account_state`），用于防挂槽位。
	"""
	think = spec.think_wire
	if len(inner) < _WIRE_MIN_SLOTS:
		inner.extend([None] * (_WIRE_MIN_SLOTS - len(inner)))

	if len(inner) > 79:
		inner[79] = spec.mode
	if len(inner) > 80:
		inner[80] = think
	if len(inner) > 96:
		inner[96] = 1 if think != THINK_NORMAL else 0

	# Task 模式（featureMode 40）：按官网抓包补输入框工具槽位。
	# inner[49]=featureMode、inner[83]=1；inner[6]/[30]/[68]/[91]/[96]/[98] 用 Task 自己的值，
	# 不能沿用 mode 8 防挂那套（会给 inner[6]=[1]、inner[68]=2，Task 下是错的）。
	if spec.feature:
		inner[6] = [0]
		inner[30] = list(_CHAT_TOOL_CAPABILITIES)
		inner[49] = spec.feature
		inner[68] = 1
		inner[83] = 1
		inner[91] = 0
		inner[96] = 0
		inner[98] = 1
		return

	deep_research = isinstance(inner[3], str) and inner[3].startswith("!")

	if spec.mode == 8:
		# 档位 8 的必需槽位。inner[49]=40 是让付费号不挂的那一个，
		# 但它会关掉思考档——深度研究（inner[3] 为长 token）自己要用 inner[49]，
		# 那种请求不覆盖。
		inner[6] = [1]
		inner[30] = []
		if not deep_research:
			inner[49] = 40
		inner[68] = 2
		inner[83] = 1
		inner[91] = 1
		inner[96] = 1
		inner[98] = 1
		return

	# 普通对话模型（非 mode 8 / 非 feature）：补齐官网完整能力列表，使自然口语可触发
	# models/omni_1p5_gif 等原生媒体生成；深度研究请求不覆盖其专用槽位。
	if not deep_research:
		inner[6] = [0]
		inner[30] = list(_CHAT_TOOL_CAPABILITIES)
		inner[68] = 1
		inner[91] = 0
		inner[98] = 1

		# 防挂槽位（对齐 gemini-web2api-go 的 applyNoHangSlots，见上游 issue #64）：
		# - 付费档 + mode 1/6 + 普通思考档：补 inner[49]=40；不补会高频挂起或吐兜底
		#   失败文案。仅 mode 1/6 排除 High（40 会关掉思考链）；免费/匿名号不补。
		#   mode 1/6 的 medium(4) 档上游未实测，此处沿用「仅普通档补」并留待验证。
		# - 已登录 + mode 3（4 Neon）：无条件补（不看思考档）。代价：Neon 的
		#   High/Medium 思考档会被降级为普通（参考实现 2026-11-30 实测：不带 49
		#   的 -thinking 0/3 全挂，带 40 的 -thinking 3/3 但只回报普通 "4 Neon"）。
		#   匿名不补（会 0.2s 回空响应）。
		#   注意：不要给 mode 3 加 think!=EXTENDED 守卫——会把 Neon -thinking 重新弄挂。
		if paid_tier and spec.mode in (1, 6) and think == THINK_NORMAL:
			inner[49] = 40
		elif spec.mode == 3 and logged_in:
			inner[49] = 40
