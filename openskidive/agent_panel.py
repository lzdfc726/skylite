"""Tk thread only. Background updates never raise or focus a window."""
import os
from pathlib import Path
import tkinter as tk

from .studio import WIDTH, HEIGHT, TEXT, MUTED, DARK, TEAL, PURPLE, LILAC

PANE = 394
FINISHED = {"complete", "cancelled", "blocked", "preview"}


class AgentPanel:
    def __init__(self, root, ui, cancel, resume=None):
        self.px = px = ui.px
        root.geometry(f"{px(WIDTH)+px(PANE)}x{px(HEIGHT)}")
        frame = tk.Frame(root, bg="white")
        frame.place(x=px(WIDTH), y=0, width=px(PANE), height=px(HEIGHT))
        def font(size, bold=False):
            return ("Microsoft YaHei UI", -px(size), "bold" if bold else "normal")
        def label(y, text, size, color, bold=False, w=350, h=24, x=22):
            item = tk.Label(frame, text=text, anchor="w", bg="white", fg=color, font=font(size,bold), bd=0)
            item.place(x=px(x), y=px(y), width=px(w), height=px(h))
            return item

        label(18, "后台任务", 21, DARK, True, h=32)
        label(22, "UNIFIED", 12, PURPLE, True, x=303, w=75)
        self.background = tk.BooleanVar(master=frame, value=True)
        self.switch = tk.Checkbutton(frame, text="允许后台检索、GPT 分析和按指令新建 Word", variable=self.background,
                                     anchor="w", font=font(14, True), fg=PURPLE, bg="white",
                                     activebackground="white", selectcolor=LILAC, borderwidth=0,
                                     highlightthickness=0, cursor="hand2")
        self.switch.place(x=px(19), y=px(51), width=px(355), height=px(31))
        self.listbox = tk.Listbox(frame, bg="#F6F7FC", fg=TEXT, font=font(13), bd=0,
                                  selectbackground=LILAC, selectforeground=PURPLE,
                                  activestyle="none", highlightthickness=0, exportselection=False)
        self.listbox.place(x=px(22), y=px(92), width=px(350), height=px(114))
        self.listbox.bind("<<ListboxSelect>>", self.select)
        self.status = label(215, "", 14, TEAL, True, w=252, h=32)
        self.cancel = cancel
        self.resume = resume
        self.proceed = tk.Button(frame, font=font(12, True), bg=LILAC,
                                 fg=PURPLE, relief="flat", borderwidth=0)
        self.stop = tk.Button(frame, text="取消任务", font=font(12, True), bg=LILAC,
                              fg=PURPLE, relief="flat", borderwidth=0,
                              command=self.task_action)
        self.stop.place(x=px(280), y=px(215), width=px(92), height=px(32))
        self.bar = tk.Canvas(frame, bg="#EDEFF7", highlightthickness=0, bd=0)
        self.bar.place(x=px(22), y=px(257), width=px(350), height=px(5))
        self.route = label(274, "", 12, MUTED)
        self.body = tk.Text(frame, state="disabled", wrap="char", fg=TEXT, bg="white", font=font(13),
                            selectbackground="#D1CBFF", spacing1=px(2), spacing3=px(3),
                            highlightthickness=0, relief="flat", bd=0, padx=0)
        self.body.place(x=px(22), y=px(311), width=px(335), height=px(365))
        scroll = tk.Scrollbar(frame, command=self.body.yview)
        scroll.place(x=px(358), y=px(311), width=px(14), height=px(365))
        self.body.configure(yscrollcommand=scroll.set)
        self.body.tag_configure("heading", foreground=PURPLE, font=font(13, True))
        self.body.tag_configure("source", foreground=MUTED, font=font(12))
        self.notice = label(687, "", 12, TEAL, True)
        self.transcripts = tk.BooleanVar(master=frame, value=False)
        self.record = tk.Checkbutton(frame, text="本次监听将过滤后的转写保存到本地日志",
                                     variable=self.transcripts, anchor="w", font=font(12),
                                     bg="white", fg=MUTED, activebackground="white",
                                     borderwidth=0, highlightthickness=0, cursor="hand2")
        self.record.place(x=px(19), y=px(715), width=px(355), height=px(26))
        self.access = label(742, "桌面仅预览时也能检索  ·  联网调用模型可能计费", 12, MUTED)
        self.clear()

    def permissions(self, auto, busy):
        self.switch.configure(state="normal" if auto and not busy else "disabled")
        self.record.configure(state="normal" if auto and not busy else "disabled")
        self.access.configure(text=("固定模型模式不运行后台任务" if not auto else
                                    "只读任务可联网，可能产生模型费用" if self.background.get() else
                                    "已关闭后台检索与分析，只预览 Gemini 的分派"))

    def clear(self):
        self.proceed.place_forget()
        self.jobs, self.selected = {}, None
        self.listbox.delete(0, "end")
        self.status.configure(text="等待任务")
        self.route.configure(text="Gemini Live 分派  ·  GPT-6.1 最多同时处理 3 项")
        self.notice.configure(text="结果可选中复制，重新启动会话时清空")
        self.stop.configure(text="取消任务", state="disabled")
        self.bar.delete("all")
        self.body.configure(state="normal")
        self.body.delete("1.0", "end")
        self.body.insert("end", "试试这些指令\n\n", "heading")
        self.body.insert("end", "帮我找三篇自然语言处理相关的论文，对比它们的方法。\n"
                         "查找论文时，未指定数量默认返回三篇。\n\n"
                         "查完后可以说“把这三篇文章的摘要写成一个文档”。新文件保存在 runs/notes。\n\n"
                         "查了三组各三篇后，可以说“帮我把九篇论文整理成文档”或“对比第一组和第三组论文”。\n\n"
                         "并行分析端侧推理、云端推理。\n\n"
                         "可说「任务一进度」「把结果写成摘要」「取消任务一」。\n\n"
                         "后台仅读取公开结果，不读取个人标签页。需要验证时，可从任务栏打开独立验证窗口。\n\n"
                         "需要使用键盘或鼠标的任务仍由前台逐步执行。")
        self.body.configure(state="disabled")

    def task_action(self):
        item = self.jobs.get(self.selected)
        if not item:
            return
        if item.get("document") and item["stage"] == "complete":
            path = Path(item["document"])
            try:
                if path.suffix.lower() != ".docx" or not path.is_file():
                    raise OSError()
                os.startfile(str(path))
            except OSError:
                self.notice.configure(text="无法打开 Word 文件，请检查文件位置")
        elif item["stage"] not in FINISHED:
            self.cancel(self.selected)

    def select(self, event=None):
        selection = self.listbox.curselection()
        if selection and selection[0] < len(self.jobs):
            self.selected = list(self.jobs)[selection[0]]
            self.render()

    def show_output(self, task):
        item = self.jobs.get(task)
        if not item or item["stage"] != "complete" or not item.get("document"):
            return
        self.selected = task
        index = list(self.jobs).index(task)
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(index)
        self.listbox.see(index)
        self.render()
        self.notice.configure(text=f"预览模式已定位任务 #{task}，点击「打开 Word」查看")

    def show_answer(self, answer):
        task = answer["task"]
        item = self.jobs.get(task)
        if not item or item["revision"] != answer["revision"] or item["stage"] != "complete":
            return
        item["reply"] = answer["text"]
        self.selected = task
        index = list(self.jobs).index(task)
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(index)
        self.listbox.see(index)
        self.render()
        self.body.yview_moveto(0)
        self.notice.configure(text=f"已回答任务 #{task} 的追问，可选中复制")

    def update_job(self, item):
        key = item["id"]
        previous = self.jobs.get(key)
        if previous and item["revision"] < previous["revision"]:
            return
        if previous and previous.get("reply") and item["revision"] == previous["revision"]:
            item = dict(item, reply=previous["reply"])
        if key not in self.jobs:
            self.selected = key
            if len(self.jobs) >= 24:
                oldest = item.get("evicted") or next(k for k, j in self.jobs.items()
                              if j["stage"] in FINISHED and k != item.get("parent"))
                del self.jobs[oldest]
        self.jobs[key] = item
        self.listbox.delete(0, "end")
        for j in self.jobs.values():
            self.listbox.insert("end", f"  #{j['id']}   {j['completed']}/{j['total']}   {j['status']}    {j['goal']}")
        index = list(self.jobs).index(self.selected)
        self.listbox.selection_set(index)
        self.listbox.see(index)
        if self.selected == key:
            self.render()

    def render(self):
        j = self.jobs[self.selected]
        if j.get("prompt") and self.resume:
            label = {"verification": "打开验证页", "verifying": "继续读取", "retry": "重试"}[j["stage"]]
            self.proceed.configure(text=label, command=lambda: self.resume(j["id"], j["revision"], j["prompt"]))
            self.proceed.place(x=self.px(184), y=self.px(215), width=self.px(90), height=self.px(32))
        else:
            self.proceed.place_forget()
        self.status.configure(text=f"#{j['id']}   {j['status']}   {j['completed']}/{j['total']}",
                              fg="#A13931" if j["error"] else TEAL)
        saved = j.get("document") and j["stage"] == "complete"
        self.stop.configure(text="打开 Word" if saved else "取消任务",
                            state="normal" if saved or j["stage"] not in FINISHED else "disabled")
        self.bar.delete("all")
        if j["completed"]:
            self.bar.create_rectangle(0, 0, self.px(350*min(1, j["completed"]/j["total"])), self.px(6),
                                      fill=TEAL if j["stage"] == "complete" else PURPLE, width=0)
        route = ("GPT 复核" if j["stage"] == "resolving" else
                 "本地合并" if j["stage"] == "collecting" else
                 "本地 Word 导出" if j["stage"] == "exporting" or j["tool"] == "export_summary"
                 else "Gemini → GPT 兜底" if j.get("route") == "fallback"
                 else "Gemini Live 自行处理" if j.get("provider") == "gemini"
                 else "GPT 兜底" if j.get("route") == "review"
                 else "Gemini → GPT 并行" if j["tool"] == "parallel_tasks"
                 else "Gemini → GPT" if j.get("provider") == "gpt"
                 else j["tool"] or "Gemini Live")
        self.route.configure(text=f"{route}    ·    第 {j['revision']} 版    ·    {j['elapsed']:.1f} 秒")
        self.body.configure(state="normal")
        self.body.delete("1.0", "end")
        if j.get("reply"):
            self.body.insert("end", "追问答复\n", "heading")
            self.body.insert("end", j["reply"] + "\n\n")
        self.body.insert("end", j["goal"]+"\n\n", "heading")
        if j.get("delivery"):
            start = "使用已有论文" if j.get("parent") else "检索并核对"
            end = " → 打开新文件" if "open_document" in j["delivery"] else ""
            self.body.insert("end", f"{start} → 汇总 → 新建 Word{end}\n\n", "source")
        if j.get("platform"):
            self.body.insert("end", f"指定来源  {j['platform']}\n\n", "source")
            if j["platform"] == "谷歌学术" and j["sources"]:
                self.body.insert("end", "依据检索页片段，链接为题名检索，未核实全文。\n\n", "source")
        if j.get("parents"):
            labels = "、".join(f"#{i} 第 {v} 版" for i, v in j["parents"])
            self.body.insert("end", f"合并来源  {labels}\n\n", "source")
        if j.get("parent"):
            version = f" 第 {j['parent_revision']} 版" if j.get("parent_revision") else ""
            self.body.insert("end", f"接续任务 #{j['parent']}{version}  ·  使用原有材料\n\n", "source")
        if saved:
            self.body.insert("end", "新建的 Word 文档\n" + j["document"] + "\n\n", "heading")
        if j["stage"] == "preview":
            self.body.insert("end", "停止会话，勾选上方的后台检索与分析，再次启动即可。无需开启桌面控制。\n\n")
        if j["error"]:
            self.body.insert("end", j["error"]+"\n\n")
        if j["answer"]:
            self.body.insert("end", j["answer"]+"\n\n")
        for label, state in j["workers"].items():
            self.body.insert("end", f"  {label}    {state}\n", "source")
        for i, (title, url, quote) in enumerate(j["sources"], 1):
            self.body.insert("end", f"\n[{i}]  {title}\n", "heading")
            if url:
                self.body.insert("end", url+"\n", "source")
            if quote:
                self.body.insert("end", quote+"\n")
        self.body.configure(state="disabled")
