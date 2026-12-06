"""``_apply_slots`` / ``_account_state`` 的离线单测（不联网、不依赖真实 gemini-webapi）。"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

# gemini_wire / gemini_models 顶层 import gemini_webapi.constants；离线环境用桩模块替代。
if "gemini_webapi" not in sys.modules:
	_stub = types.ModuleType("gemini_webapi")
	_stub_constants = types.ModuleType("gemini_webapi.constants")
	_stub_constants.MODEL_HEADER_KEY = "x-goog-ext-525001261-jspb"
	_stub.constants = _stub_constants
	sys.modules["gemini_webapi"] = _stub
	sys.modules["gemini_webapi.constants"] = _stub_constants

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemini_models import THINK_NORMAL, ModelSpec  # noqa: E402
from gemini_wire import _account_state, _apply_slots  # noqa: E402

_MIN_LEN = 99


def _inner(prompt: str = "hi") -> list:
	"""构造与库 2.1.1 相近的 inner 数组：69 槽 + 提示词在 0/2 槽。"""
	inner: list = [None] * 69
	inner[0] = prompt
	return inner


def _spec(mode: int = 1, think: int = THINK_NORMAL, feature: int = 0) -> ModelSpec:
	return ModelSpec(name="test", hex_id="hex", capacity="cap", mode=mode, think=think, feature=feature)


def test_paid_mode1_normal_think_gets_no_hang_slot():
	inner = _inner()
	_apply_slots(inner, _spec(mode=1), paid_tier=True, logged_in=True)
	assert inner[49] == 40


def test_paid_mode6_normal_think_gets_no_hang_slot():
	inner = _inner()
	_apply_slots(inner, _spec(mode=6), paid_tier=True, logged_in=True)
	assert inner[49] == 40


def test_free_tier_mode1_does_not_get_slot():
	inner = _inner()
	_apply_slots(inner, _spec(mode=1), paid_tier=False, logged_in=True)
	assert inner[49] is None


def test_paid_mode1_high_think_does_not_get_slot():
	"""inner[49]=40 会关掉思考链，High 档不补。"""
	inner = _inner()
	_apply_slots(inner, _spec(mode=1, think=2), paid_tier=True, logged_in=True)
	assert inner[49] is None


def test_logged_in_mode3_gets_no_hang_slot():
	inner = _inner()
	_apply_slots(inner, _spec(mode=3), paid_tier=False, logged_in=True)
	assert inner[49] == 40


def test_anonymous_mode3_does_not_get_slot():
	inner = _inner()
	_apply_slots(inner, _spec(mode=3), paid_tier=False, logged_in=False)
	assert inner[49] is None


def test_mode8_keeps_existing_no_hang_slot():
	"""原行为不变：mode 8 恒补 40。"""
	inner = _inner()
	_apply_slots(inner, _spec(mode=8), paid_tier=False, logged_in=False)
	assert inner[49] == 40
	assert inner[6] == [1]


def test_task_feature_slot_untouched():
	"""Task 模式 inner[49]=feature，防挂逻辑不得覆盖它。"""
	inner = _inner()
	_apply_slots(inner, _spec(mode=1, feature=40), paid_tier=True, logged_in=True)
	assert inner[49] == 40
	assert inner[6] == [0]
	assert inner[83] == 1


def test_deep_research_slot_not_overwritten():
	"""深度研究（inner[3] 为长 token）自己要用 inner[49]，防挂逻辑不覆盖。"""
	inner = _inner()
	inner[3] = "!aaaaaaaaaaaaaaaaaaaaaaaaaa"
	_apply_slots(inner, _spec(mode=1), paid_tier=True, logged_in=True)
	assert inner[49] is None


class _FakeClient:
	def __init__(self, usage_info=None, cookies=None):
		self.usage_info = usage_info
		self.cookies = cookies


def test_account_state_paid_and_logged_in():
	client = _FakeClient(
		usage_info={"tier": {"id": 2}},
		cookies={"__Secure-1PSID": "g.a000xxx"},
	)
	assert _account_state(client) == (True, True)


def test_account_state_free_tier():
	client = _FakeClient(usage_info={"tier": {"id": 1}}, cookies={"__Secure-1PSID": "g.a000xxx"})
	assert _account_state(client) == (False, True)


def test_account_state_anonymous_placeholder_cookie():
	"""gemini-webapi 匿名号把 __Secure-1PSID 初始化为字符串 "None"。"""
	client = _FakeClient(usage_info={"tier": {"id": 2}}, cookies={"__Secure-1PSID": "None"})
	assert _account_state(client) == (True, False)


def test_account_state_missing_everything_is_conservative():
	"""拿不到任何账号信息时保守按 (免费, 未登录) 处理。"""
	assert _account_state(_FakeClient()) == (False, False)
	assert _account_state(None) == (False, False)


def test_account_state_tolerates_malformed_usage_info():
	client = _FakeClient(usage_info={"tier": "not-a-dict"}, cookies={"__Secure-1PSID": "g.a000xxx"})
	assert _account_state(client) == (False, True)


@pytest.mark.parametrize("mode,paid,logged,expect", [
	(1, True, True, 40),
	(1, False, True, None),
	(3, False, True, 40),
	(3, False, False, None),
	(8, False, False, 40),
])
def test_no_hang_slot_matrix(mode, paid, logged, expect):
	inner = _inner()
	_apply_slots(inner, _spec(mode=mode), paid_tier=paid, logged_in=logged)
	assert inner[49] == expect
