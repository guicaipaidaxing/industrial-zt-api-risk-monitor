# -*- coding: utf-8 -*-
"""
Generate a clean, jargon-free, 12-slide 16:9 Chinese briefing PPT:
  e:\API动态监测模型\零信任工业数据API动态风险监测_汇报PPT.pptx
- ZERO R01..R20 / Q1..Q6 / "赛道" jargon in slide text
- Built strictly around 6 intuitive factory API dynamic risks + concrete examples
- Plain-language methodology analogies and plain-Chinese data readouts
"""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "repro" / "outputs" / "tracks" / "figures"
OUT_PPTX = ROOT / "零信任工业数据API动态风险监测_汇报PPT.pptx"

# Clean Industrial Modern Palette
C_NAVY = RGBColor(15, 23, 42)        # #0F172A
C_NAVY2 = RGBColor(30, 58, 138)      # #1E3A8A
C_BLUE = RGBColor(37, 99, 235)       # #2563EB
C_CYAN = RGBColor(14, 165, 233)      # #0EA5E9
C_GREEN = RGBColor(16, 185, 129)     # #10B981
C_AMBER = RGBColor(217, 119, 6)      # #D97706
C_RED = RGBColor(220, 38, 38)        # #DC2626
C_PURPLE = RGBColor(124, 58, 237)    # #7C3AED
C_BG = RGBColor(248, 250, 252)       # #F8FAFC
C_WHITE = RGBColor(255, 255, 255)
C_TEXT = RGBColor(30, 41, 59)        # #1E293B
C_MUTED = RGBColor(100, 116, 139)    # #64748B
C_BORDER = RGBColor(226, 232, 240)   # #E2E8F0
C_SOFT_BLUE = RGBColor(239, 246, 255)
C_SOFT_GREEN = RGBColor(236, 253, 245)
C_SOFT_AMBER = RGBColor(255, 251, 235)
C_SOFT_RED = RGBColor(254, 242, 242)
C_SOFT_PURPLE = RGBColor(245, 243, 255)
C_SOFT_CYAN = RGBColor(240, 249, 255)

FONT = "Microsoft YaHei"


def set_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color, border_color=None, border_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if border_color is not None:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    if rounded:
        try:
            sh.adjustments[0] = 0.06
        except Exception:
            pass
    return sh


def add_textbox(slide, left, top, width, height, text="", font_size=14, bold=False, color=C_TEXT, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, font_size=11.5, color=C_TEXT, space_after=5):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.20
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = "• " + lead
            r1.font.name = FONT
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = "• " + item
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.color.rgb = color
    return tb


def add_header(slide, title, subtitle, page_num, total_pages=12, tag=None, tag_color=C_BLUE, tag_bg=C_SOFT_BLUE):
    set_bg(slide, C_BG)
    add_rect(slide, 0, 0, 13.333, 0.09, tag_color)
    add_rect(slide, 0, 0.09, 13.333, 0.92, C_WHITE, border_color=C_BORDER, border_pt=0.75)
    add_textbox(slide, 0.5, 0.15, 10.1, 0.44, title, font_size=21, bold=True, color=C_NAVY)
    add_textbox(slide, 0.5, 0.59, 10.2, 0.34, subtitle, font_size=11.5, color=C_MUTED)
    if tag:
        badge = add_rect(slide, 10.65, 0.27, 2.20, 0.44, tag_bg, border_color=tag_color, border_pt=1.0, rounded=True)
        tf = badge.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = tag
        r.font.name = FONT
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = tag_color
    add_textbox(
        slide, 0.5, 7.12, 9.8, 0.28,
        "零信任工业数据 API 动态风险监测 · 六类核心风险与通俗防护方案汇报",
        font_size=9.5, color=C_MUTED,
    )
    add_textbox(
        slide, 11.4, 7.12, 1.45, 0.28,
        f"{page_num} / {total_pages}",
        font_size=9.5, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT,
    )


def add_picture_fit(slide, img_path, box_left, box_top, box_w, box_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(box_w / iw, box_h / ih)
    w = iw * scale
    h = ih * scale
    left = box_left + (box_w - w) / 2.0
    top = box_top + (box_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))


def style_cell(cell, text, font_size=10, bold=False, color=C_TEXT, bg_color=None, align=PP_ALIGN.LEFT):
    if bg_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.04)
    cell.margin_bottom = Inches(0.04)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color


def build_ppt():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Cover
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_NAVY)
    add_rect(s1, 0, 0, 0.25, 7.5, C_CYAN)
    add_rect(s1, 0.25, 0, 13.083, 0.10, C_BLUE)

    add_rect(s1, 9.5, 0.72, 3.3, 6.06, RGBColor(23, 37, 84), border_color=C_BLUE, border_pt=1.0, rounded=True)
    add_textbox(s1, 9.75, 1.0, 2.8, 0.45, "一眼看懂实测效果", font_size=16, bold=True, color=C_CYAN)
    cover_stats = [
        ("6 种核心风险", "从夹带毒代码到改坏机器\n一类风险配一套专治方案"),
        ("漏报降 88%", "72 次没见过的新攻击\n漏放从 50 次压到 6 次"),
        ("千万级/秒", "边缘极速计数草图\n纯 CPU 扛住满厂乱扫"),
        ("6 / 6 硬拦截", "AI 亮绿灯也绕不过安全锁\n攻击后 18 分钟不洗白"),
    ]
    for i, (num, desc) in enumerate(cover_stats):
        y = 1.65 + i * 1.25
        add_textbox(s1, 9.75, y, 2.8, 0.42, num, font_size=20, bold=True, color=C_WHITE)
        add_textbox(s1, 9.75, y + 0.40, 2.8, 0.65, desc, font_size=10.5, color=RGBColor(203, 213, 225))

    add_textbox(s1, 0.85, 1.55, 8.2, 0.45, "INDUSTRIAL ZERO-TRUST DATA API SECURITY", font_size=12, bold=True, color=C_CYAN)
    add_textbox(s1, 0.85, 2.10, 8.3, 1.45, "零信任工业数据 API\n动态风险监测与防护方案", font_size=38, bold=True, color=C_WHITE)
    add_textbox(
        s1, 0.85, 3.80, 8.1, 0.90,
        "6 种常见风险通俗案例 · 对应防护方法原理 · 真实数据实测 · 工厂落地架构",
        font_size=16, color=RGBColor(203, 213, 225),
    )
    add_rect(s1, 0.85, 5.05, 5.4, 0.04, C_CYAN)
    add_textbox(
        s1, 0.85, 5.30, 8.1, 0.90,
        "把“工业数据 API”看作工厂查数据、改参数的电子窗口：\n"
        "全部 6 类防护方法均已在权威公开数据集上跑通实测，用真实数据说话。",
        font_size=12, color=RGBColor(148, 163, 184),
    )

    # =========================================================================
    # SLIDE 2: What is "Dynamic Risk"? Factory Analogy
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "一分钟看懂：什么是工业 API 的“动态风险”？",
               "同一个“修改设备参数”的电子窗口，10:10 操作是正常检修，10:30 操作就可能出安全事故", 2, tag="通俗概念")

    add_rect(s2, 0.5, 1.25, 7.55, 5.65, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_textbox(s2, 0.75, 1.40, 7.0, 0.40, "工厂车间的真实一幕：同一条合法指令，换个时间就变危险", font_size=15, bold=True, color=C_NAVY)

    steps = [
        ("10:10  正常放行", "检修工单有效 · 设备已停机隔离 · 工程师本人操作",
         "人是对的、工单在、机器也没带载运行 → 调用“修改参数 API”完全合法安全。", C_GREEN, C_SOFT_GREEN),
        ("10:30  危险红灯！", "工单刚结束 · 机器已切回带载高速生产 · 旧登录凭证还没过期",
         "门禁卡还是真的、请求格式也完全合规，传统防火墙 100% 放行！但此时改参数就会出事故！", C_RED, C_SOFT_RED),
        ("10:35  复核后放行", "车间主任签发临时应急工单 · 操作员通过二次身份认证",
         "不能一刀切把“非工作时间”全当黑客封死，而是要结合当前工单与人工复核动态放行。", C_AMBER, C_SOFT_AMBER),
    ]
    for i, (st_t, st_ctx, st_desc, col, soft) in enumerate(steps):
        y = 1.98 + i * 1.56
        add_rect(s2, 0.75, y, 7.05, 1.38, soft, border_color=col, border_pt=1.2, rounded=True)
        add_rect(s2, 0.75, y, 0.14, 1.38, col)
        add_textbox(s2, 1.02, y + 0.08, 2.2, 0.36, st_t, font_size=14, bold=True, color=col)
        add_textbox(s2, 3.20, y + 0.10, 4.50, 0.34, st_ctx, font_size=10.8, bold=True, color=C_NAVY)
        add_textbox(s2, 1.02, y + 0.50, 6.65, 0.78, st_desc, font_size=11.5, color=C_TEXT)

    add_rect(s2, 8.28, 1.25, 4.55, 5.65, C_NAVY, rounded=True)
    add_textbox(s2, 8.55, 1.45, 4.0, 0.42, "动态监测必须实时盯紧 5 件事", font_size=16, bold=True, color=C_CYAN)
    q5 = [
        ("1. 是本人吗？", "账号有没有被盗用？行为还像不像他平时习惯？"),
        ("2. 现在还有权吗？", "工单过期了吗？换产线了吗？终端中毒了吗？"),
        ("3. 动作顺序对吗？", "有没有跳过审批？有没有满厂乱扫或蚂蚁搬家？"),
        ("4. 现场允许改吗？", "机器在带载生产还是检修？安全锁合上了吗？"),
        ("5. 改完安全吗？", "命令发下去后，温度/压力/液位是不是正常变化？"),
    ]
    for i, (qt, qd) in enumerate(q5):
        y = 2.02 + i * 0.94
        add_textbox(s2, 8.55, y, 4.0, 0.34, qt, font_size=13, bold=True, color=C_WHITE)
        add_textbox(s2, 8.55, y + 0.32, 4.0, 0.55, qd, font_size=10.5, color=RGBColor(203, 213, 225))

    # =========================================================================
    # SLIDE 3: Risks 1 - 3 (Plain Language + Factory Examples)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "工业 API 里最常见的 6 种风险（上：风险 1 ~ 3）",
               "先把“坏事到底长什么样”看明白，后面再看每种怎么治", 3, tag="6 种风险 · 上")

    r_top = [
        ("风险 1：请求里“夹带毒代码”，还冒出没见过的新花样", C_RED, C_SOFT_RED,
         "大白话解释", "表面上是正常查数据或填表单，其实在参数里偷偷塞了恶意指令，想趁机打穿后台数据库或服务器；更棘手的是黑客总在发明没见过的新漏洞。",
         "工厂里的例子", "有人调用“查历史产量 API”，本来应该填日期 2026-11-23，却填入一串恶意代码（如 SQL 注入或 Log4j 漏洞指令），想让后台直接把整张密码表吐出来。"),
        ("风险 2：高频冲击和“满厂乱扫”", C_CYAN, C_SOFT_CYAN,
         "大白话解释", "短时间内发海量请求把网关挤瘫，或者一个账号疯狂试探厂里所有设备和接口——就像小偷进大楼后挨个去拧每一间办公室的门把手。",
         "工厂里的例子", "车间里某台边缘盒子中了毒，1 分钟内疯狂呼叫全厂几百台 PLC 的接口，把正常下发控制命令的通道全堵死了。"),
        ("风险 3：“真账号干坏事”——盗号越界、过期不走、蚂蚁搬家", C_BLUE, C_SOFT_BLUE,
         "大白话解释", "用的账号、密码、令牌全都是真的，发请求的速度也不快，但干的事完全偏离了他平时的工作圈子。",
         "工厂里的例子", "① A 产线员工账号被盗，半夜跑去读 B 产线配方；② 外包维修工单 10:30 到期，旧令牌 11:00 还在改参数；③ 持合法权限每天只查 5 条配方，一个月悄悄把机密搬空。"),
    ]
    for i, (rt, col, soft, l1, b1, l2, b2) in enumerate(r_top):
        y = 1.24 + i * 1.92
        add_rect(s3, 0.5, y, 12.33, 1.76, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
        add_rect(s3, 0.5, y, 12.33, 0.44, soft, border_color=col, border_pt=0.8)
        add_rect(s3, 0.5, y, 0.14, 1.76, col)
        add_textbox(s3, 0.78, y + 0.06, 11.8, 0.34, rt, font_size=14, bold=True, color=col)
        add_textbox(s3, 0.78, y + 0.54, 1.35, 0.34, l1 + "：", font_size=11.5, bold=True, color=C_NAVY)
        add_textbox(s3, 2.05, y + 0.54, 10.55, 0.52, b1, font_size=11.2, color=C_TEXT)
        add_textbox(s3, 0.78, y + 1.12, 1.35, 0.34, l2 + "：", font_size=11.5, bold=True, color=col)
        add_textbox(s3, 2.05, y + 1.12, 10.55, 0.56, b2, font_size=11.2, color=C_TEXT)

    # =========================================================================
    # SLIDE 4: Risks 4 - 6 (Plain Language + Factory Examples)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "工业 API 里最常见的 6 种风险（下：风险 4 ~ 6）",
               "除了代码和账号，还要盯紧操作顺序、车间物理安全和最后拍板的大脑", 4, tag="6 种风险 · 下")

    r_bot = [
        ("风险 4：“办事不按流程”——跳过审批、越权管集群、发版改名就误报", C_GREEN, C_SOFT_GREEN,
         "大白话解释", "正常业务有固定先后顺序，有人故意跳步或乱调管理员接口；同时，软件升级常把接口改名，靠死板规则的老安全工具一改名就不认识了、开始瞎报警。",
         "工厂里的例子", "① 下发生产任务跳过“校验→审批”强行执行；② 云平台(K8s)里普通监控服务突然去删密钥；③ 研发把接口名从 secrets 改成 secret_objects，老规则瞬间满屏误报。"),
        ("风险 5：“口令全合法，但把机器改坏了”——物理世界出异常", C_AMBER, C_SOFT_AMBER,
         "大白话解释", "身份对、工单在、参数格式也没错，但命令发下去后，车间里的温度、压力、液位等物理数据违背了正常生产规律。",
         "工厂里的例子", "① 带载乱改：停机态才准发的调参命令在高速生产时发下去；② 温水煮青蛙：每次微调 1% 都没超限，连调 20 次把炉子顶爆；③ 假仪表盘：一直上报旧的“正常温度”蒙蔽中控室。"),
        ("风险 6：“各说各话、停手洗白、突破安全底线”——缺一个统一拍板的大脑", C_PURPLE, C_SOFT_PURPLE,
         "大白话解释", "前面 5 种检查都装上后还有 3 个难题：① 两个工具意见打架听谁的？② 黑客试探完停手装乖几分钟就把坏记录洗白怎么办？③ AI 看走眼放行，但物理安全锁没合上谁踩刹车？",
         "工厂里的例子", "黑客扫完一圈停 5 分钟再发正常心跳试图洗白；或者所有 AI 都觉得请求没问题，但现场安全联锁开关明明是断开的、压根不能允许写入。"),
    ]
    for i, (rt, col, soft, l1, b1, l2, b2) in enumerate(r_bot):
        y = 1.24 + i * 1.92
        add_rect(s4, 0.5, y, 12.33, 1.76, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
        add_rect(s4, 0.5, y, 12.33, 0.44, soft, border_color=col, border_pt=0.8)
        add_rect(s4, 0.5, y, 0.14, 1.76, col)
        add_textbox(s4, 0.78, y + 0.06, 11.8, 0.34, rt, font_size=14, bold=True, color=col)
        add_textbox(s4, 0.78, y + 0.54, 1.35, 0.34, l1 + "：", font_size=11.5, bold=True, color=C_NAVY)
        add_textbox(s4, 2.05, y + 0.54, 10.55, 0.52, b1, font_size=11.2, color=C_TEXT)
        add_textbox(s4, 0.78, y + 1.12, 1.35, 0.34, l2 + "：", font_size=11.5, bold=True, color=col)
        add_textbox(s4, 2.05, y + 1.12, 10.55, 0.56, b2, font_size=11.2, color=C_TEXT)

    # =========================================================================
    # SLIDE 5: 6 Risks -> 6 Methods One-to-One Mapping
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "一一对应：6 种风险分别用什么方法治？",
               "不用死记模型名，先记住每种方法的“生活化类比”", 5, tag="对号入座")

    tbl_shape = s5.shapes.add_table(7, 4, Inches(0.45), Inches(1.25), Inches(12.43), Inches(5.60))
    tbl = tbl_shape.table
    for ci, cw in enumerate([2.75, 2.40, 2.75, 4.53]):
        tbl.columns[ci].width = Inches(cw)

    headers = ["要治的风险", "对应防护方法", "生活化类比", "核心怎么干活（一句话）"]
    for ci, h in enumerate(headers):
        style_cell(tbl.cell(0, ci), h, font_size=11.5, bold=True, color=C_WHITE, bg_color=C_NAVY, align=PP_ALIGN.CENTER)

    table_data = [
        ("风险 1：夹带毒代码 +\n没见过的新漏洞", "SecBERT +\nTranscendent", "懂黑客黑话的安检员 +\n不懂就举手问领导",
         "安全语言模型读懂变形毒代码；遇到没学过的新漏洞不瞎蒙，主动举手转人工或二次认证"),
        ("风险 2：高频冲击 +\n满厂乱扫", "AnoEdge / AnoGraph-K\n（C++ 极速草图）", "高速路收费站上的\n极速车流计数器",
         "免 GPU 免训练，用极小内存每秒扫千万条请求，第一时间揪出突发洪泛与扎堆乱连"),
        ("风险 3：真账号干坏事\n（盗号/过期/蚂蚁搬家）", "SLADE\n（动态图记忆网络）", "记住每个员工日常\n活动圈的老保安",
         "不用提前标坏人，自动记住员工只在哪个工段活动：容忍同产线换新接口，一跨圈就报警"),
        ("风险 4：跳步越权 +\n发版改名就误报", "NeuralLog\n（无解析器序列监测）", "不背死板编号、靠理解\n句意查流程的审计员",
         "彻底扔掉一改名就失效的旧字典，直接理解每步操作字面意思并核查前后顺序是否反常"),
        ("风险 5：口令全合法\n但把机器改坏了", "TranAD & 去泄漏 GDN\n（物理过程监测）", "懂车间物理规律的\n写后质检员",
         "TranAD 盯热工走势，GDN 懂阀门-流量-液位联动网；违背物理守恒立刻告警，模糊区人工复核"),
        ("风险 6：意见打架 +\n停手洗白 + 安全底线", "doxa 主观逻辑 +\nOPA 五级联动", "懂权衡、会记仇、手握\n一票否决权的总调度长",
         "模型打架转成“看不准”弹二次验证；坏印象慢衰减防洗白；工单/产线/物理锁破红线直接拦死"),
    ]
    for ri, row_vals in enumerate(table_data, start=1):
        bg = C_WHITE if ri % 2 == 1 else C_BG
        for ci, val in enumerate(row_vals):
            style_cell(tbl.cell(ri, ci), val, font_size=10.2, bold=(ci <= 1), color=(C_NAVY2 if ci == 1 else C_TEXT), bg_color=bg)

    # =========================================================================
    # SLIDE 6: Method for Risk 1 (SecBERT + Transcendent)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "治风险 1（夹带毒代码 + 新漏洞）：SecBERT + Transcendent",
               "通俗类比：懂黑客黑话的安检员 + 遇到陌生面孔主动“举手问领导”",
               6, tag="风险 1 防护", tag_color=C_RED, tag_bg=C_SOFT_RED)

    add_rect(s6, 0.5, 1.18, 6.05, 2.25, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_textbox(s6, 0.7, 1.25, 5.6, 0.32, "用在哪 & 怎么干活", font_size=13.5, bold=True, color=C_RED)
    add_bullets(s6, 0.68, 1.58, 5.7, 1.80, [
        ("部署位置：", "网关应用层旁路（每条仅 3.65 毫秒），专查带复杂参数的配方写入、导出、运维接口。"),
        ("读懂黑话：", "先抹掉随机流水号防止死记硬背，再用学过安全语料的 SecBERT 识别变形注入代码。"),
        ("不懂就举手：", "Transcendent 给每条判断算“把握度”，碰到没见过的新漏洞主动拦截转人工/二次验证。"),
    ], font_size=10.8, space_after=4)

    add_rect(s6, 6.78, 1.18, 6.05, 2.25, C_SOFT_RED, border_color=C_RED, border_pt=1.0, rounded=True)
    add_textbox(s6, 6.98, 1.25, 5.6, 0.32, "实测数据怎么看（大白话解读）", font_size=13.5, bold=True, color=C_NAVY)
    add_bullets(s6, 6.96, 1.58, 5.7, 1.80, [
        ("常见毒代码：", "测试集综合准度 98.95%，几乎不误伤正常请求（固定格式接口配轻量树模型也很快很准）。"),
        ("新漏洞压测：", "故意藏起 72 次 LOG4J/RCE 新攻击不让学——老办法放跑 50 次(漏7成)；加举手机制只漏 6 次，放行区准度 99.1%！"),
        ("实战提醒：", "直接把 A 系统训好的模型搬去 B 系统(ECML)会水土不服(区分度掉到 0.62)，换新系统要微调适配(回升到 0.97)。"),
    ], font_size=10.8, space_after=4)

    add_rect(s6, 0.5, 3.56, 12.33, 3.44, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_picture_fit(s6, FIG_DIR / "fig_t1_secbert_transcendent.png", 0.58, 3.60, 12.17, 3.35)

    # =========================================================================
    # SLIDE 7: Methods for Risk 2 & Risk 3 (AnoGraph + SLADE)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "治风险 2（满厂乱扫）& 风险 3（真账号干坏事）：AnoGraph + SLADE",
               "快慢配合：边缘“极速车流计数器”拦高频乱扫 + 中台“记住活动圈的老保安”抓盗号与慢窃密",
               7, tag="风险 2&3 防护", tag_color=C_BLUE, tag_bg=C_SOFT_BLUE)

    add_rect(s7, 0.5, 1.18, 6.05, 2.25, C_WHITE, border_color=C_CYAN, border_pt=1.0, rounded=True)
    add_textbox(s7, 0.7, 1.25, 5.6, 0.32, "治风险 2：AnoEdge / AnoGraph-K（极速车流计数器）", font_size=12.8, bold=True, color=C_CYAN)
    add_bullets(s7, 0.68, 1.58, 5.7, 1.80, [
        ("用在哪：", "车间边缘网关，免 GPU、免训练，极小内存实时盯“谁在连谁、连得多密”。"),
        ("快到什么程度：", "455 万条真实连接(DARPA)实测每秒能扫 1,008 万条（0.1 微秒/条），综合区分度 0.96+。"),
        ("看关系图更准：", "在 96% 都是正常流量的 ISCX 里，单条看在 1% 误报线下只抓 5.9%，看整体子图飙升到 63.4%！"),
    ], font_size=10.6, space_after=4)

    add_rect(s7, 6.78, 1.18, 6.05, 2.25, C_SOFT_BLUE, border_color=C_BLUE, border_pt=1.0, rounded=True)
    add_textbox(s7, 6.98, 1.25, 5.6, 0.32, "治风险 3：SLADE（记住日常活动圈的老保安）", font_size=12.8, bold=True, color=C_NAVY2)
    add_bullets(s7, 6.96, 1.58, 5.7, 1.80, [
        ("用在哪：", "厂级 API 中台，不用提前给它看黑客样本，平时默默记住每个员工只碰哪条产线。"),
        ("不误伤正常换班：", "测试里有 15% 合法新接口轮换，老统计办法见新就瞎报(1%误报线抓 0 个)；SLADE 精准抓捕力高 3 倍+！"),
        ("两路信号互补：", "“短期突变”专抓越权乱扫和蚂蚁搬家，“圈子偏离”专抓工单过期后还继续跨线操作。"),
    ], font_size=10.6, space_after=4)

    add_rect(s7, 0.5, 3.56, 12.33, 3.44, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_picture_fit(s7, FIG_DIR / "fig_t2_anograph_darpa.png", 0.58, 3.60, 12.17, 3.35)

    # =========================================================================
    # SLIDE 8: Method for Risk 4 (NeuralLog vs DeepLog)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "治风险 4（跳步越权 + 发版改名就误报）：无解析器 NeuralLog",
               "通俗类比：不背死板编号、靠理解句意查流程的审计员",
               8, tag="风险 4 防护", tag_color=C_GREEN, tag_bg=C_SOFT_GREEN)

    add_rect(s8, 0.5, 1.18, 6.05, 2.25, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_textbox(s8, 0.7, 1.25, 5.6, 0.32, "用在哪 & 为什么比老办法强？", font_size=13.5, bold=True, color=C_GREEN)
    add_bullets(s8, 0.68, 1.58, 5.7, 1.80, [
        ("用在哪：", "工业云平台(K8s)审计、微服务审批链，核查“谁按什么顺序做了哪些操作”。"),
        ("老办法(DeepLog)痛点：", "必须先把日志死板翻译成编号，系统一升级改了两个字就不认识了，瞬间瞎报警。"),
        ("NeuralLog 怎么做：", "直接扔掉编号字典，让语义模型读懂原文意思再查前后顺序——换个近义词照样认得！"),
    ], font_size=10.8, space_after=4)

    add_rect(s8, 6.78, 1.18, 6.05, 2.25, C_SOFT_GREEN, border_color=C_GREEN, border_pt=1.0, rounded=True)
    add_textbox(s8, 6.98, 1.25, 5.6, 0.32, "实测数据怎么看（57.5万会话 & 真实 K8s 集群）", font_size=13.5, bold=True, color=C_NAVY)
    add_bullets(s8, 6.96, 1.58, 5.7, 1.80, [
        ("发版改名压测（改写3成日志）：", "老办法直接瘫痪(100% 瞎报警，精准度跌到 0.016)；NeuralLog 不用重训，精准度高出 45 倍！"),
        ("真实 K8s 零标注测试：", "只学正常操作且藏起结果码，仍能以 96% 区分度抓出真实 403 越权，抓提权准度远超老办法(0.80 vs 0.54)。"),
        ("诚实提醒：", "改版后排序虽稳但报警线会偏移，要配合动态校准；重复心跳轮询本身无顺序，不用它查。"),
    ], font_size=10.8, space_after=4)

    add_rect(s8, 0.5, 3.56, 12.33, 3.44, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_picture_fit(s8, FIG_DIR / "fig_t4_neurallog_vs_deeplog.png", 0.58, 3.60, 12.17, 3.35)

    # =========================================================================
    # SLIDE 9: Method for Risk 5 (TranAD & Leak-Fixed GDN)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "治风险 5（把机器改坏了 / 假仪表盘）：TranAD & 去泄漏 GDN",
               "通俗类比：懂车间物理规律的“写后质检员”——命令发下去，立刻核对温度/压力/液位对不对",
               9, tag="风险 5 防护", tag_color=C_AMBER, tag_bg=C_SOFT_AMBER)

    add_rect(s9, 0.5, 1.18, 6.05, 2.25, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_textbox(s9, 0.7, 1.25, 5.6, 0.32, "用在哪 & 怎么干活", font_size=13.5, bold=True, color=C_AMBER)
    add_bullets(s9, 0.68, 1.58, 5.7, 1.80, [
        ("用在哪：", "PLC 改参数与 SCADA 遥测下游。哪怕黑客偷了真权限，一违背物理守恒立刻露馅。"),
        ("两个好帮手：", "TranAD 擅盯锅炉/热工走势（极快 0.009ms/步）；GDN 懂阀门-流量-液位联动网，能直接指出哪个传感器有鬼。"),
        ("替工厂排了 3 个大坑：", "①修掉官方 GDN 偷看答案漏洞；②过滤停机常亮开关量防 100% 误报；③剔除被污染训练段。"),
    ], font_size=10.6, space_after=4)

    add_rect(s9, 6.78, 1.18, 6.05, 2.25, C_SOFT_AMBER, border_color=C_AMBER, border_pt=1.0, rounded=True)
    add_textbox(s9, 6.98, 1.25, 5.6, 0.32, "实测数据怎么看（热工系统 HAI & 供水管网 BATADAL）", font_size=13.5, bold=True, color=C_NAVY)
    add_bullets(s9, 6.96, 1.58, 5.7, 1.80, [
        ("热工系统(HAI)：", "TranAD 表现最好(区分度 0.81，准度 0.64)；加“不懂就复核”后放行区准度提至 0.80，漏报砍半以上。"),
        ("供水管网(BATADAL)：", "去泄漏 GDN 夺冠，5 次隐蔽攻击 100% 发现；边界模糊区交工程师复核(仅 6.8%)，精确率从 48% 跳到 67%！"),
        ("揭穿行业注水打分：", "弱模型 USAD 实际只抓到 6.8% 的异常时刻，套用学术界注水指标(PA-F1)竟能吹成 80 分——上线必出事！"),
    ], font_size=10.6, space_after=4)

    add_rect(s9, 0.5, 3.56, 12.33, 3.44, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_picture_fit(s9, FIG_DIR / "fig_t5_ics_hai_batadal.png", 0.58, 3.60, 12.17, 3.35)

    # =========================================================================
    # SLIDE 10: Method for Risk 6 (doxa + OPA)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "治风险 6（统一拍板 + 防洗白 + 安全锁红线）：doxa + OPA 五级联动",
               "通俗类比：懂权衡、会记仇、且手握一票否决权的总调度长",
               10, tag="风险 6 防护", tag_color=C_PURPLE, tag_bg=C_SOFT_PURPLE)

    add_rect(s10, 0.5, 1.18, 6.05, 2.25, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_textbox(s10, 0.7, 1.25, 5.6, 0.32, "总调度长靠哪 3 招管住全局？", font_size=13.5, bold=True, color=C_PURPLE)
    add_bullets(s10, 0.68, 1.58, 5.7, 1.80, [
        ("第 1 招 · 打架不瞎猜：", "把前 5 路结果转成“信任 / 风险 / 看不准”。模型意见打架时自动抬高“看不准”，弹窗要求二次认证！"),
        ("第 2 招 · 对坏行为记仇：", "好印象 3.5 分钟淡忘，坏印象 23 分钟才减半——防止黑客停手装乖几分钟就把坏记录洗白。"),
        ("第 3 招 · 硬红线一票否决：", "有没有工单、是不是本产线、安全锁合没合上写成铁律——破红线时，就算所有 AI 亮绿灯也直接拦死！"),
    ], font_size=10.8, space_after=4)

    add_rect(s10, 6.78, 1.18, 6.05, 2.25, C_SOFT_PURPLE, border_color=C_PURPLE, border_pt=1.0, rounded=True)
    add_textbox(s10, 6.98, 1.25, 5.6, 0.32, "实测 6 类工厂场景 100% 精准拍板（OPA 实机验证）", font_size=13.5, bold=True, color=C_NAVY)
    add_bullets(s10, 6.96, 1.58, 5.7, 1.80, [
        ("常规 vs 敏感读：", "全正常无感放行(L0)；读核心配方自动加全量审计留痕(L1)，不耽误干活。"),
        ("模型打架 & 新漏洞：", "模型打架时“看不准”飙到 64%（传统平均法误压到 15%），新漏洞举手告警，双双自动弹二次认证(L3)！"),
        ("防洗白 & 物理锁：", "攻击后静默 18 分钟始终保持强监管（老办法 5 分钟就忘了）；安全锁未就绪即便 AI 信任 97% 也强拦(L4)！"),
    ], font_size=10.8, space_after=4)

    add_rect(s10, 0.5, 3.56, 12.33, 3.44, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_picture_fit(s10, FIG_DIR / "fig_t6_zt_fusion_overview.png", 0.58, 3.60, 12.17, 3.35)

    # =========================================================================
    # SLIDE 11: Factory Deployment Architecture (4 Layers)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "落地到工厂长什么样？四层协同，既防黑客又不停产线",
               "快检查不拖慢生产、深检查抓隐蔽威胁、总调度长分 5 档温柔且坚决地处置", 11, tag="工厂落地架构")

    add_rect(s11, 0.5, 1.25, 12.33, 0.85, C_NAVY, rounded=True)
    add_textbox(
        s11, 0.7, 1.35, 11.9, 0.65,
        "第一层 · 统一入口网关：全厂业务 API、设备代理、集群接口的必经安检口\n"
        "先查明：你是谁 · 归哪条产线 · 有没有工单 · 令牌新不新 · 物理安全锁好没好",
        font_size=12, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER,
    )

    add_textbox(s11, 6.2, 2.10, 0.9, 0.30, "▼", font_size=16, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)

    lanes = [
        ("防乱扫快轨 (<1ms)", "治风险 2：满厂乱扫\nOPA 硬红线 + C++ 草图\n\n纯 CPU 每秒扫千万条\n绝不拖慢车间实时通信", C_CYAN, C_SOFT_CYAN),
        ("查毒代码旁路 (3.6ms)", "治风险 1：毒载荷/新漏洞\nSecBERT + Transcendent\n\n看懂隐藏注入黑话\n遇新花样主动举手复核", C_RED, C_SOFT_RED),
        ("盯圈子与顺序 (毫秒级)", "治风险 3&4：盗号/跳步/改版\nSLADE + 无解析器 NeuralLog\n\n记住工段习惯容忍换接口\n系统升级改名也不瞎报", C_GREEN, C_SOFT_GREEN),
        ("写后物理质检 (<0.1ms)", "治风险 5：把机器改坏\nTranAD + 去泄漏 GDN\n\n盯温度/压力/液位物理守恒\n模糊边界交工程师确认", C_AMBER, C_SOFT_AMBER),
    ]
    for i, (lt, ld, col, soft) in enumerate(lanes):
        x = 0.5 + i * 3.12
        add_rect(s11, x, 2.42, 2.96, 1.98, soft, border_color=col, border_pt=1.3, rounded=True)
        add_rect(s11, x, 2.42, 2.96, 0.38, col)
        add_textbox(s11, x + 0.08, 2.45, 2.80, 0.32, lt, font_size=11.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s11, x + 0.12, 2.88, 2.72, 1.45, ld, font_size=10.5, color=C_TEXT)

    add_textbox(s11, 6.2, 4.40, 0.9, 0.30, "▼", font_size=16, bold=True, color=C_PURPLE, align=PP_ALIGN.CENTER)

    add_rect(s11, 0.5, 4.72, 12.33, 0.82, C_SOFT_PURPLE, border_color=C_PURPLE, border_pt=1.4, rounded=True)
    add_textbox(
        s11, 0.7, 4.80, 11.9, 0.66,
        "第三层 · 总调度长（治风险 6）：doxa 主观逻辑汇总五路结果（打架转“看不准” + 坏印象慢衰减防洗白）\n"
        "→ 交给 OPA 策略引擎：先查工单/产线/安全锁硬红线，再按数据重要程度给出 5 档动作",
        font_size=12, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER,
    )

    add_textbox(s11, 6.2, 5.54, 0.9, 0.28, "▼", font_size=15, bold=True, color=C_RED, align=PP_ALIGN.CENTER)

    tiers = [
        ("L0 无感放行", "全绿低风险\n正常生产零打扰", C_GREEN, C_SOFT_GREEN),
        ("L1 加强留痕", "读核心配方\n放行+全量审计", C_CYAN, C_SOFT_CYAN),
        ("L2 限速脱敏", "轻度可疑\n降速+隐藏敏感字段", C_BLUE, C_SOFT_BLUE),
        ("L3 二次认证", "新攻击/模型打架\n弹 MFA 或工单复核", C_AMBER, C_SOFT_AMBER),
        ("L4 立刻拦死", "实锤攻击/破红线\n断链+吊销+锁PLC", C_RED, C_SOFT_RED),
    ]
    for i, (tt, td, col, soft) in enumerate(tiers):
        x = 0.5 + i * 2.50
        add_rect(s11, x, 5.84, 2.34, 1.08, soft, border_color=col, border_pt=1.2, rounded=True)
        add_rect(s11, x, 5.84, 2.34, 0.32, col)
        add_textbox(s11, x + 0.05, 5.86, 2.24, 0.28, tt, font_size=11, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s11, x + 0.08, 6.20, 2.18, 0.68, td, font_size=10, color=C_TEXT, align=PP_ALIGN.CENTER)

    # =========================================================================
    # SLIDE 12: Practical Selection & 4 Pitfalls (Summary + Closing)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "总结：按工厂算力怎么选 + 4 条实测避坑提醒",
               "拿来就能用的一句话选型对照，以及我们用真实实验踩出来的 4 条红线", 12, tag="总结与建议")

    add_rect(s12, 0.5, 1.25, 6.0, 5.05, C_WHITE, border_color=C_BLUE, border_pt=1.2, rounded=True)
    add_rect(s12, 0.5, 1.25, 6.0, 0.48, C_BLUE)
    add_textbox(s12, 0.7, 1.32, 5.6, 0.34, "一句话选型口诀（照着对号入座）", font_size=14.5, bold=True, color=C_WHITE)
    add_bullets(s12, 0.68, 1.85, 5.65, 4.35, [
        ("车间边缘网关（无 GPU）：", "上 OPA 硬红线 + C++ 草图 + 轻量 TranAD，低成本先守住物理锁、突发乱扫与明显越限。"),
        ("工厂云/中台（有 GPU）：", "全量开启 6 类防护联动，把“看不准的边界请求”接入二次认证与工单审批。"),
        ("怕夹带毒代码 / 新漏洞：", "用 SecBERT + Transcendent（不懂就举手）。"),
        ("怕满厂乱扫把网关打瘫：", "用 C++ AnoEdge-L / AnoGraph-K（每秒千万级）。"),
        ("怕真账号被盗 / 蚂蚁搬家：", "用 SLADE（记住日常工段圈子，不误杀换班）。"),
        ("怕跳步越权 / 发版改名瞎报：", "用无解析器 NeuralLog（直接读懂操作句意）。"),
        ("怕带载改参数改坏机器：", "热工选 TranAD，供水/管网强关联选去泄漏 GDN。"),
    ], font_size=11.0, space_after=6)

    add_rect(s12, 6.83, 1.25, 6.0, 5.05, C_WHITE, border_color=C_RED, border_pt=1.2, rounded=True)
    add_rect(s12, 6.83, 1.25, 6.0, 0.48, C_RED)
    add_textbox(s12, 7.03, 1.32, 5.6, 0.34, "4 条用真实实验踩出来的避坑提醒", font_size=14.5, bold=True, color=C_WHITE)
    add_bullets(s12, 7.01, 1.85, 5.65, 4.35, [
        ("避坑 1 · 绝不看“注水高分”验收：", "学术界常用的 PA-F1 会把只抓到 6.8% 的弱模型包装成 80 分！上线只认真实逐点检出率与误报率。"),
        ("避坑 2 · 上线前必清常亮开关量：", "平时一直不动的状态字（如 HAI 的 P2_SD01）一旦换季变化会让模型 100% 误报，必须自动过滤。"),
        ("避坑 3 · 工厂换季/换产品要分基线：", "不同产品和季节的正常温度/压力区间不同，需按工况模式分基线，不能一套死阈值用到底。"),
        ("避坑 4 · 遇新事物先核验、不硬封号：", "发版改名和未知攻击先走二次认证(L3)，既拦住风险又不停产线，核验通过后允许安全复位。"),
    ], font_size=11.2, space_after=9)

    add_rect(s12, 0.5, 6.42, 12.33, 0.56, C_NAVY, rounded=True)
    add_textbox(
        s12, 0.7, 6.50, 11.9, 0.38,
        "感谢聆听！  ·  完整技术报告、代码、OPA 策略与原始实测数据均已归档，欢迎随时交流与复现验证。",
        font_size=12.5, bold=True, color=C_CYAN, align=PP_ALIGN.CENTER,
    )

    prs.save(str(OUT_PPTX))
    print(f"Saved clean PPT OK: {OUT_PPTX} ({OUT_PPTX.stat().st_size} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build_ppt()
