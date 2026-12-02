"""本地自检：原生 GIF / Task 图片提取与缓存逻辑（不访问 Google）。"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gemini_media as gm


def check(name, condition, detail=""):
	print(("  OK  " if condition else "  FAIL") + f" {name}" + (f"  {detail}" if detail else ""))
	if not condition:
		raise SystemExit(1)


print("== 1. extract_turn_media：普通模式 omni_1p5_gif 稀疏键 60 ==")
turn_omni = [
	[
		[
			["c_abc", "r_1"],
			None,
			[["生成橘猫GIF"]],
			[
				[
					[
						"rc_1",
						["你的GIF已准备好！\n\nhttp://googleusercontent.com/generated_animated_image/123456"],
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						[
							{
								"60": [
									[
										[
											None,
											[None, None, ["models/omni_1p5_gif"]],
											["http://googleusercontent.com/generated_animated_image/123456"],
											None,
											None,
											None,
											None,
											None,
											["omni_context.pb"],
											[
												[
													None,
													1,
													"animated_image.gif",
													"https://lh3.googleusercontent.com/gg/FAKE_OMNI_GIF_URL",
													None,
													None,
													None,
													None,
													None,
													None,
													None,
													"image/gif",
												]
											],
										]
									]
								]
							}
						],
					]
				]
			],
		]
	]
]
items, finalized = gm.extract_turn_media(turn_omni)
check("提取到 1 个 animated_gif", len(items) == 1, str(items))
check("kind 为 animated_gif", items[0]["kind"] == "animated_gif")
check("mime 为 image/gif", items[0]["mime"] == "image/gif")
check("url 正确", items[0]["url"] == "https://lh3.googleusercontent.com/gg/FAKE_OMNI_GIF_URL=s0")
check("finalized 正文剥离占位符", finalized == "你的GIF已准备好！", repr(finalized))


print("== 2. extract_turn_media：Task 模式稀疏键 59（GIF vs PDF） ==")
turn_task_gif = [
	[
		[
			["c_task", "r_2"],
			None,
			None,
			[
				[
					[
						"rc_2",
						["已为你生成：\n[file-tag: bouncing_red_ball.gif]\n完成。"],
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						[
							{
								"59": [
									[
										[
											"[file-tag: bouncing_red_ball.gif]",
											None,
											[
												None,
												1,
												"bouncing_red_ball.gif",
												"https://lh3.googleusercontent.com/gg/FAKE_TASK_GIF_URL",
												None,
												None,
												None,
												None,
												None,
												None,
												None,
												"image/gif",
											],
										]
									]
								]
							}
						],
					]
				]
			],
		]
	]
]
task_items, _ = gm.extract_turn_media(turn_task_gif)
check("Task GIF 提取到 1 条", len(task_items) == 1)
check("kind 为 task_image", task_items[0]["kind"] == "task_image")
check("tag 保留完整", task_items[0]["tag"] == "[file-tag: bouncing_red_ball.gif]")

turn_task_pdf = [
	[
		[
			["c_pdf", "r_3"],
			None,
			None,
			[
				[
					[
						"rc_3",
						["[file-tag: report.pdf]"],
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						None,
						[
							{
								"59": [
									[
										[
											"[file-tag: report.pdf]",
											None,
											[
												None,
												2,
												"report.pdf",
												None,
												None,
												None,
												None,
												["https://contribution.usercontent.google.com/download?c=xxx"],
												None,
												None,
												None,
												"application/pdf",
											],
										]
									]
								]
							}
						],
					]
				]
			],
		]
	]
]
pdf_items, _ = gm.extract_turn_media(turn_task_pdf)
check("Task PDF 不按图片提取", pdf_items == [])


print("== 3. should_fetch_turn_media 触发判定 ==")
check("GIF 关键词触发", gm.should_fetch_turn_media("帮我生成橘猫GIF动图", "好的", has_images=False, is_task=False))
check("英文 animated 触发", gm.should_fetch_turn_media("create an animated cat", "", has_images=False, is_task=False))
check("普通文本不触发", not gm.should_fetch_turn_media("用Python写个快排", "def qsort(): pass", has_images=False, is_task=False))
check("已有普通图片不触发", not gm.should_fetch_turn_media("画个GIF风格的猫", "ok", has_images=True, is_task=False))
check("Task 有 file-tag 触发", gm.should_fetch_turn_media("做个图", "[file-tag: a.gif]", has_images=False, is_task=True))


print("== 4. render_media_into_text 渲染与陈旧拒答覆盖 ==")
rendered, appended = gm.render_media_into_text(
	"我目前无法直接生成或输出 GIF 动图文件，但为你准备了提示词",
	[{"name": "animated_image.gif", "proxy_url": "https://x/media?token=t1&sig=s1", "kind": "animated_gif", "tag": ""}],
	"你的GIF已准备好！",
)
check("陈旧拒答被替换", "无法直接生成" not in rendered and "你的GIF已准备好！" in rendered, rendered)
check("动图 Markdown 已附加", "![animated_image.gif](https://x/media?token=t1&sig=s1)" in rendered)
check("appended 含动图链接", "![animated_image.gif](https://x/media?token=t1&sig=s1)" in appended)

task_rendered, _ = gm.render_media_into_text(
	"完成：\n[file-tag: bouncing_red_ball.gif]\n请查收\n[file-tag: report.pdf]",
	[
		{
			"name": "bouncing_red_ball.gif",
			"proxy_url": "https://x/media?token=t2&sig=s2",
			"kind": "task_image",
			"tag": "[file-tag: bouncing_red_ball.gif]",
		}
	],
)
check("Task GIF 标签就地替换", "![bouncing_red_ball.gif](https://x/media?token=t2&sig=s2)" in task_rendered)
check("Task PDF 标签原样保留", "[file-tag: report.pdf]" in task_rendered)


print("== 5. MediaCache 容量淘汰与 TTL 过期 ==")
cache = gm.MediaCache(max_items=2, max_total_bytes=10, ttl_seconds=60)
t1 = cache.put(b"12345", "image/gif", "a.gif")
t2 = cache.put(b"67890", "image/gif", "b.gif")
check("命中 t1 并刷新 LRU", cache.get(t1)["data"] == b"12345")
t3 = cache.put(b"abcde", "image/gif", "c.gif")
check("超容量淘汰最久未用的 t2", cache.get(t2) is None)
check("t1 与 t3 仍存在", cache.get(t1) is not None and cache.get(t3) is not None)

ttl_cache = gm.MediaCache(max_items=4, max_total_bytes=1024, ttl_seconds=1)
t_exp = ttl_cache.put(b"gif", "image/gif", "exp.gif")
ttl_cache._entries[t_exp]["created"] = time.time() - 5
check("过期条目返回 None", ttl_cache.get(t_exp) is None)


print("== 6. =s0 原图补全与后台生成状态判断 ==")
check(
	"无后缀补全 =s0",
	gm._full_size_media_url("https://lh3.googleusercontent.com/gg/ABC123", "image/gif")
	== "https://lh3.googleusercontent.com/gg/ABC123=s0",
)
check(
	"已有 =s0 保持不变",
	gm._full_size_media_url("https://lh3.googleusercontent.com/gg/ABC123=s0", "image/gif")
	== "https://lh3.googleusercontent.com/gg/ABC123=s0",
)
pending_turn = [[None, None, None, [[[None, ["生成中"], None, None, None, None, None, None, [1]]]]]]
done_turn = [[None, None, None, [[[None, ["完成"], None, None, None, None, None, None, [4]]]]]]
check("phase=1 识别为后台生成中", gm._turn_is_pending(pending_turn))
check("phase=4 识别为已完成", not gm._turn_is_pending(done_turn))

print("\n全部通过")
