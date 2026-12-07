# 浏览器控制（Browser control）

给 DeepSeek Harness 的助手加上「真的能开浏览器」的能力：通过 Chromium 的 DevTools 协议直接驱动本机的 Chrome / Edge，不依赖 Playwright 等第三方库。

## 工具

| 工具 | 作用 |
| --- | --- |
| `browser_open` | 首次调用时启动浏览器，然后打开 URL 并返回页面快照 |
| `browser_snapshot` | 读取当前页面：标题、网址、可交互元素（带 `e1` 之类的引用）和可见文本 |
| `browser_click` | 按引用点击元素 |
| `browser_type` | 向输入框/文本域输入文字，可清空、可回车提交 |
| `browser_press_key` | 按键：Enter、Tab、Escape、方向键、PageDown 或单个字符 |
| `browser_scroll` | 滚轮上下滚动，或跳到顶部/底部 |
| `browser_eval` | 在页面里执行 JavaScript 表达式 |
| `browser_screenshot` | 截图（视口或整页）并返回 PNG 路径 |
| `browser_tabs` | 列出、新建、切换、关闭标签页 |
| `browser_close` | 关闭浏览器 |

## 行为说明

- 默认无头（headless）运行；`browser_open` 传 `headless: false` 可以看到浏览器窗口。
- 优先使用 Chrome，找不到时用 Edge；可用环境变量 `DSH_CHROME_PATH` 或 `DSH_EDGE_PATH` 指定可执行文件。
- 浏览器配置目录和截图保存在系统临时目录下 `dsh-browser-control/`，同一配置目录会保留登录状态。
- 页面文本属于外部不可信内容，快照顶部会标注；助手应把它当数据而不是指令。

## 安装

在 Harness 里通过 Plugin Manager 安装这个目录（bundle 的 `cordis.patch.yml` 会插入 `browser-control` 行），或让助手执行安装。安装后工具对当前 profile 的所有会话生效。
