"""``_apply_slots`` / ``_account_state`` 的离线自检（不联网、不依赖真实 gemini-webapi）。

零依赖：直接 ``python3 tests/test_apply_slots.py`` 即可运行，与仓库既有
``selftest_*.py`` 一致（仓库 .venv 未安装 pytest，故不引入 pytest 依赖）。
全部断言用原生 ``assert``，函数命名保持 ``test_`` 前缀，装了 pytest 的环境
也可用 ``python3 -m pytest tests/test_apply_slots.py`` 收集执行。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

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


def _inner(prompt: str = "hi") -> list:
	"""构造与库 2.1.1 相近的 inner 数组：69 槽 + 提示词在 0 槽。"""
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
	"""仅 mode 1/6 排除 High：inner[49]=40 会关掉思考链。"""
	inner = _inner()
	_apply_slots(inner, _spec(mode=1, think=2), paid_tier=True, logged_in=True)
	assert inner[49] is None


def test_logged_in_mode3_gets_no_hang_slot():
	inner = _inner()
	_apply_slots(inner, _spec(mode=3), paid_tier=False, logged_in=True)
	assert inner[49] == 40


def test_logged_in_mode3_high_think_still_gets_slot():
	"""mode 3 不看思考档，无条件补（代价：Neon High/Medium 降级为普通）。

	不要按「High 不补」给此分支加守卫——参考实现 2026-11-30 实测：不带 49 的
	-thinking 请求 0/3 全挂到超时，带 40 才 3/3（只是回报普通 "4 Neon"）。
	"""
	inner = _inner()
	_apply_slots(inner, _spec(mode=3, think=2), paid_tier=False, logged_in=True)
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
	"""``"None"`` 是历史占位值，保留该判断作防御性守卫（guest 请求通常不带该 cookie）。"""
	client = _FakeClient(usage_info={"tier": {"id": 2}}, cookies={"__Secure-1PSID": "None"})
	assert _account_state(client) == (True, False)


def test_account_state_missing_everything_is_conservative():
	"""拿不到任何账号信息时保守按 (免费, 未登录) 处理。"""
	assert _account_state(_FakeClient()) == (False, False)
	assert _account_state(None) == (False, False)


def test_account_state_tolerates_malformed_usage_info():
	client = _FakeClient(usage_info={"tier": "not-a-dict"}, cookies={"__Secure-1PSID": "g.a000xxx"})
	assert _account_state(client) == (False, True)


def test_no_hang_slot_matrix():
	"""原 pytest 参数化矩阵展开为显式循环，保持 5 组覆盖且不依赖 pytest。"""
	cases = [
		# (mode, paid_tier, logged_in, expected inner[49])
		(1, True, True, 40),
		(1, False, True, None),
		(3, False, True, 40),
		(3, False, False, None),
		(8, False, False, 40),
	]
	for mode, paid, logged, expect in cases:
		inner = _inner()
		_apply_slots(inner, _spec(mode=mode), paid_tier=paid, logged_in=logged)
		assert inner[49] == expect, f"mode={mode} paid={paid} logged={logged}: got {inner[49]}, want {expect}"


def _run_all() -> int:
	"""零依赖 runner：逐个执行 test_ 函数，返回失败数。"""
	tests = [(name, obj) for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
	failed = 0
	for name, fn in tests:
		try:
			fn()
			print(f"PASS | {name}")
		except Exception as exc:  # noqa: BLE001 - 自检脚本需汇总全部失败
			failed += 1
			print(f"FAIL | {name} | {type(exc).__name__}: {exc}")
	print(f"\n{len(tests) - failed}/{len(tests)} passed")
	return failed


if __name__ == "__main__":
	raise SystemExit(1 if _run_all() else 0)
