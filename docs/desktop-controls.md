# Windows 窗口管理与控件操作

## 使用

双击 [Start-Voice-Studio.cmd](../Start-Voice-Studio.cmd) 打开 Skylite。更新代码后完整退出旧进程再打开。选择 **Live · Allow clicks** 并确认。**Preview** 只展示拟执行的步骤。**Live · No clicks** 支持窗口管理，禁止执行按钮和菜单操作。按 Esc 或说“停一下”可中止后续步骤，已经交给系统的请求不能撤回。

| 场景 | 试着说 | 处理方式 |
| --- | --- | --- |
| 关闭指定窗口 | 点记事本右上角关闭、计算器右上角关闭 | 按已安装应用的进程路径或包标识匹配打开的窗口，发送正常关闭请求 |
| 关闭前台窗口 | 关闭当前窗口、点右上角的叉 | 只绑定发言时的前台窗口 |
| 控制窗口状态 | 最小化计算器、把记事本最大化、还原记事本窗口 | 调用系统窗口操作并检查状态 |
| 调整窗口 | 把记事本移到屏幕左边 | 按目标窗口所在显示器的工作区调整到半屏，窗口需支持调整大小 |
| 操作原生控件 | 点击设置、展开工具、选择常规、收起工具 | 在当前应用中查找可访问控件，按控件支持的模式操作 |
| 输入文字 | 在主题输入框里输入 Hello World | 仅向名称匹配、可编辑、非密码且为空的字段写入，回读文本，不提交 |
| 多步任务 | 帮我找到设置里的深色模式 | 模型按需查询控件，选择本轮编号，每次输入后重新观察。具体可达性取决于应用暴露的控件 |

多窗口重名时可以先选中目标，再说“关闭当前窗口”。如果出现保存或确认对话框，请自行处理。关闭请求不会终止进程，部分应用可能最小化到托盘或显示保存对话框。此时请检查应用状态。不会自动选择“不保存”或重试关闭。

## 直接说目标

更新后完全退出 Voice Studio 再打开。启动日志中的 `App goals + Calculator ready` 表示新版已加载。使用 **Live · Allow clicks** 进行计算和应用内操作。

| 口令 | 行为 |
| --- | --- |
| “计算一加一”“1+1”“一加一等于多少” | Windows 计算器在前台时，通过应用的真实按钮计算并回读结果。焦点在其他应用时不会代为启动或向其他窗口输入 |
| “用计算器算一加一”“打开计算器，然后计算十五乘以二” | 先唤起系统计算器。验证进程和前台窗口后执行运算 |
| “我想用科学计算模式”“查看历史记录”“换成紧凑布局” | 在当前原生应用内，模型可以查询可见的控件、选择菜单项、观察结果并继续。成功率取决于应用提供的控件和模型的选择 |

算式支持中文数字、阿拉伯数字、小数和常见的加减乘除。标准模式和科学模式可能有不同的运算顺序，因此请把“先加减后乘除”这样的混合算式拆开说。暂不处理括号、复杂函数和除以零。非数字显示、控件不可用或无法确认结果时会停止。检测到已有未完成算式时不会自动清空。

`calculation.py` 在本机解析算式并独立计算预期值。`calculator_ui.py` 仅接受系统计算器包标识，逐步核对前台窗口和按键，使用 Windows 计算器的[结果及表达式控件](https://github.com/microsoft/calculator/blob/main/src/Calculator/Views/Calculator.xaml)与[按钮标识](https://github.com/microsoft/WinAppDriver/blob/master/Tests/AbsoluteXPath/Calculator.cs)回读状态。日志只记录操作和状态，不写入原始算式与结果。该路径不需要模型决策，在线转写和预判断仍按所选模式运行。

在其他原生应用中，查询控件无需先说“点击”。模型仍只能选择本轮发现的安全控件，界面状态没有进展时阻止重复操作。模式、面板和视图切换会优先在当前应用中处理。窗口管理和输入文字仍需明确的目标。界面中缺少可访问控件、应用自己绘制界面或多个目标同名时，可能需要补充更具体的描述。

## 调度和模型

- `routing.py` 和 `desktop_actions.py` 在坐标预测前解析明确的窗口意图和原生控件请求。保留现有浏览器标签页、网页、Word 和 2048 的专用处理。
- `native_windows.py` 在执行前核对窗口、进程、标题、焦点和可用操作。使用 [WM_CLOSE](https://learn.microsoft.com/en-us/windows/win32/winmsg/wm-close)、[WM_SYSCOMMAND](https://learn.microsoft.com/en-us/windows/win32/menurc/wm-syscommand) 和 [SetWindowPos](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowpos)。窗口未消失、状态未改变或出现模态窗口时，报告结果待确认。
- `uia.py` 使用 [UI Automation 控件模式](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-controlpatternsoverview) 获取可操作项。输入前重新定位并核对控件身份、名称、角色和状态。只选取非敏感、可见且启用的候选。自绘控件、应用内网页、受限窗口或缺少可访问名称的控件可能无法使用。目标不可靠时停止。
- `tool_registry.py` 统一声明 `window_control`、`inspect_ui`、`find_element` 和各类控件动作。Gemini Live 沿用单次 `propose` 函数调用，工具字段和候选阶段说明从注册表生成。使用 `request_id`、场景和临时目标编号校验，模型不能指定 HWND、进程号或 UIA Runtime ID。
- `providers.py` 区分意图分类、只读预判、通用任务、候选选择和结果验证。第一次通用任务决策仍可附截图。窗口或控件候选选择仅发送文字和必要的标签、能力、状态。开启预判断时后台仍可能上传截图。待选标签可能包含业务数据，请留意使用场景。
- `scheduler.py` 在执行后清除旧预判断并请求新帧。按钮调用只返回 `dispatched` 时，表示请求已发出。多步任务等新画面再做判断，同一目标的重复操作会被拦截。日志 `decision` 包含动作、操作、后端和耗时，不记录原始口令、窗口标题或字段值。

## 验证

从副本根目录执行以下命令。

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 -m pytest -p no:cacheprovider -q --tb=short -W error
& .\.venv\Scripts\python.exe -B -X utf8 -m tests.native_probe
& .\.venv\Scripts\python.exe -B -X utf8 -m tests.calculator_probe
```

第一条运行离线测试，含模拟 Gemini Live 通信。第二条在 Windows 上建立独立、透明、不可激活的测试窗口，进程内模拟前台身份，使用真实原生控件、按钮通知和关闭消息。入口从最终转写文本开始，不打开麦克风，不调用付费模型，也不向用户窗口输入。

第三条创建独立的 WPF 测试窗口，验证语音转写后的“计算一加一”能产生四次真实的 UI Automation 按钮调用，并验证结果回读。此测试独立于已安装的计算器应用。
