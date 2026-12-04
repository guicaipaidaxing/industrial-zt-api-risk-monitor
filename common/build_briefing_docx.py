# -*- coding: utf-8 -*-
"""
Generate a clean, plain black-and-white formal Chinese Word document (3 chapters only):
  e:\API动态监测模型\零信任工业数据API动态风险监测_汇报文档.docx

Style:
- Pure black text on white background (no colored banners, no colored callout boxes)
- Classic Chinese formal typography: 黑体 for headings, 宋体 for body (Times New Roman for Latin/digits)
- Standard three-line tables (三线表) with clean spacing and repeating header rows
- Exactly 3 chapters:
    第一章 工业数据 API 的六种常见动态风险及示例
    第二章 对应防护方法与所用数据集介绍
    第三章 各方法实测结果分析
- Zero R01..R20 / Q1..Q6 / "赛道" jargon
"""
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "repro" / "outputs" / "tracks" / "figures"
OUT_DOCX = ROOT / "零信任工业数据API动态风险监测_汇报文档.docx"

FONT_BODY_CN = "宋体"
FONT_HEAD_CN = "黑体"
FONT_LATIN = "Times New Roman"
BLACK = RGBColor(0x00, 0x00, 0x00)


def set_run_font(run, size_pt=10.5, bold=False, cn_font=FONT_BODY_CN, latin_font=FONT_LATIN):
    run.font.name = latin_font
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = BLACK
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), latin_font)
    rFonts.set(qn("w:hAnsi"), latin_font)
    rFonts.set(qn("w:eastAsia"), cn_font)
    rFonts.set(qn("w:cs"), latin_font)


def add_field(paragraph, field_name):
    run = paragraph.add_run()
    set_run_font(run, size_pt=9.5, cn_font=FONT_BODY_CN)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls("w"), field_name))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def set_cell_margins(cell, top=75, bottom=75, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(old)
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(old)
    tcBorders = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        if spec is None:
            el.set(qn("w:val"), "none")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_row_cant_split(row):
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def set_row_header(row):
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def configure_doc():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(2.8)
    sec.right_margin = Cm(2.8)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_LATIN
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = BLACK
    rPr = normal.element.get_or_add_rPr()
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), FONT_LATIN)
    rFonts.set(qn("w:hAnsi"), FONT_LATIN)
    rFonts.set(qn("w:eastAsia"), FONT_BODY_CN)
    rFonts.set(qn("w:cs"), FONT_LATIN)
    rPr.insert(0, rFonts)

    # Simple centered page number in footer
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run("- ")
    set_run_font(r1, size_pt=9.5)
    add_field(fp, "PAGE")
    r2 = fp.add_run(" -")
    set_run_font(r2, size_pt=9.5)
    return doc


def add_doc_title(doc, title, subtitle=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(title)
    set_run_font(r, size_pt=18, bold=True, cn_font=FONT_HEAD_CN)
    if subtitle:
        p2 = doc.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_before = Pt(0)
        p2.paragraph_format.space_after = Pt(14)
        r2 = p2.add_run(subtitle)
        set_run_font(r2, size_pt=10.5, bold=False, cn_font=FONT_BODY_CN)


def add_h1(doc, text, page_break=False):
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if not page_break else 2)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=14, bold=True, cn_font=FONT_HEAD_CN)
    return p


def add_h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=12, bold=True, cn_font=FONT_HEAD_CN)
    return p


def add_para(doc, text, bold_prefix=None, indent=True, space_after=4):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.4
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    if indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        set_run_font(r0, size_pt=10.5, bold=True, cn_font=FONT_BODY_CN)
    r = p.add_run(text)
    set_run_font(r, size_pt=10.5, bold=False, cn_font=FONT_BODY_CN)
    return p


def add_three_line_table(doc, caption, headers, rows, col_widths_cm):
    if caption:
        pc = doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.space_before = Pt(6)
        pc.paragraph_format.space_after = Pt(3)
        pc.paragraph_format.keep_with_next = True
        rc = pc.add_run(caption)
        set_run_font(rc, size_pt=10, bold=True, cn_font=FONT_HEAD_CN)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Header row (thick top line 1.5pt=12, medium bottom line 0.75pt=6)
    hdr = tbl.rows[0]
    set_row_header(hdr)
    set_row_cant_split(hdr)
    for ci, h in enumerate(headers):
        cell = hdr.cells[ci]
        cell.width = Cm(col_widths_cm[ci])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        set_cell_borders(
            cell,
            top=("single", 12, "000000"),
            bottom=("single", 6, "000000"),
            left=None,
            right=None,
        )
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        set_run_font(r, size_pt=9.5, bold=True, cn_font=FONT_HEAD_CN)

    # Data rows (subtle inner lines, thick bottom line on last row)
    for ri, rvals in enumerate(rows):
        row = tbl.rows[ri + 1]
        set_row_cant_split(row)
        is_last = ri == len(rows) - 1
        for ci, val in enumerate(rvals):
            cell = row.cells[ci]
            cell.width = Cm(col_widths_cm[ci])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=70, bottom=70, left=80, right=80)
            set_cell_borders(
                cell,
                top=None,
                bottom=("single", 12, "000000") if is_last else ("single", 4, "BFBFBF"),
                left=None,
                right=None,
            )
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci > 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            set_run_font(r, size_pt=9.2, bold=(ci == 0), cn_font=FONT_BODY_CN)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def add_figure(doc, img_path, caption, width_cm=14.8):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    set_run_font(rc, size_pt=9.5, bold=False, cn_font=FONT_BODY_CN)


def build_doc():
    doc = configure_doc()
    add_doc_title(
        doc,
        "零信任工业数据 API 动态风险监测方案说明",
        "五类核心风险示例、防护方法、公开数据集与实测结果",
    )

    # =========================================================================
    # 第一章：工业数据 API 的五种常见动态风险及示例
    # =========================================================================
    add_h1(doc, "第一章  工业数据 API 的五种常见动态风险及示例")
    add_para(
        doc,
        "如果把工业互联网平台的数据接口（API）看作工厂里负责“查数据、改参数、发指令”的电子窗口，"
        "所谓“动态风险”是指：即便调用者持有真实账号、请求格式也合规，但随着时间、工单状态、操作顺序或设备运行工况的变化，"
        "同一条指令也可能瞬间变成高危操作。目前聚焦以下五种单类核心动态风险。",
    )

    add_h2(doc, "1.1 风险一：请求中“夹带毒代码”及从未见过的新型漏洞攻击")
    add_para(doc, "表面上是正常的查询或表单提交，实际在请求参数里暗藏恶意指令，企图穿透后台数据库或执行远程命令；同时黑客不断制造系统此前未学过的新漏洞变种。", bold_prefix="通俗解释：")
    add_para(doc, "调用“查询历史产量”接口时，正常应填入日期 2026-11-23，攻击者却填入 SQL 注入或 Log4j 远程执行代码，企图让后台直接导出整张账号密码表或控制服务器。", bold_prefix="工厂示例：")

    add_h2(doc, "1.2 风险二：高频并发冲击与“满厂乱扫”")
    add_para(doc, "短时间内发出海量请求将网关堵死，或单个节点密集试探全厂所有设备和接口，如同小偷混入厂区后挨个拧动每间办公室的门把手。", bold_prefix="通俗解释：")
    add_para(doc, "车间某台边缘采集盒子感染恶意程序，1 分钟内疯狂呼叫全厂数百台 PLC 接口，导致正常的生产控制指令被严重阻塞。", bold_prefix="工厂示例：")

    add_h2(doc, "1.3 风险三：“真账号干坏事”——盗号越界、工单过期与蚂蚁搬家")
    add_para(doc, "账号、密码与令牌全部真实有效，请求频率也不高，但访问范围与行为明显偏离该账号平时的工作圈子，传统防火墙难以察觉。", bold_prefix="通俗解释：")
    add_para(doc, "（1）A 产线员工账号被盗，深夜跑去读取 B 产线的核心工艺配方；（2）外包维修工单 10:30 到期，旧令牌 11:00 仍在修改设备参数；（3）持合法权限每天仅查 5 条配方，一个月内悄悄将全厂机密搬空。", bold_prefix="工厂示例：")

    add_h2(doc, "1.4 风险四：“办事不按流程”——跳步越权与系统发版改名导致误报")
    add_para(doc, "正常业务遵循固定先后步骤，攻击者故意跳过审批或越权调用管理接口；与此同时，研发升级经常修改接口或日志名称，依赖固定字典的传统审计工具一改名就会失效并大量误报。", bold_prefix="通俗解释：")
    add_para(doc, "（1）下发生产任务跳过“参数校验→主任审批”强行执行；（2）工业云平台（K8s）里普通监控服务突然去删除系统密钥；（3）系统发版把接口名从 secrets 改为 secret_objects，老规则瞬间满屏误报。", bold_prefix="工厂示例：")

    add_h2(doc, "1.5 风险五：“口令全合法，但把机器改坏了”——物理过程异常与假仪表盘")
    add_para(doc, "身份真实、工单有效、参数格式也无误，但控制命令下发后，车间的温度、压力、液位等物理量违背了正常的物理守恒与工艺规律，或传感器被篡改上报虚假正常读数。", bold_prefix="通俗解释：")
    add_para(doc, "（1）停机态才允许的调参命令在设备带载高速运转时下发；（2）每次仅微调 1% 均未超单次阈值，连续微调 20 次把锅炉顶爆；（3）被劫持的传感器持续回传旧的“正常温度”蒙蔽中控室。", bold_prefix="工厂示例：")

    # =========================================================================
    # 第二章：对应防护方法与所用数据集介绍
    # =========================================================================
    add_h1(doc, "第二章  对应防护方法与所用数据集介绍", page_break=True)
    add_para(
        doc,
        "针对上述五类单种风险，本方案分别选取了国际安全与工业界具有代表性的检测方法，并全部在权威公开数据集上完成了复现验证。"
        "表 1 给出了风险、方法与所用数据集的总体对应关系，随后逐一说明方法原理与数据集内容。",
    )

    add_three_line_table(
        doc,
        "表 1  五类风险、对应防护方法与实测数据集总览",
        ["对应风险", "所选防护方法", "生活化类比", "实测所用数据集"],
        [
            ("风险一\n毒代码与新漏洞", "SecBERT +\nTranscendent", "懂黑客黑话的安检员 +\n不懂就举手问领导", "ATRDF 2023\nECML-PKDD 2007"),
            ("风险二\n高频冲击与乱扫", "AnoEdge / AnoGraph-K\n（C++ 极速草图）", "高速路收费站上的\n极速车流计数器", "DARPA 网络连接流\nISCX IDS 2012"),
            ("风险三\n真账号干坏事", "SLADE\n（动态图记忆网络）", "记住每个员工日常\n活动圈的老保安", "工业多产线交互基准\n（含换班与越界）"),
            ("风险四\n跳步越权与改版", "NeuralLog\n（无解析器序列监测）", "不背死板编号、靠理解\n句意查流程的审计员", "HDFS_v1 系统日志\nKubernetes 审计集"),
            ("风险五\n把机器改坏了", "TranAD & 去泄漏 GDN\n（物理过程监测）", "懂车间物理规律的\n写后质检员", "HAI 20.07 热工集\nBATADAL 供水管网"),
        ],
        col_widths_cm=[2.8, 3.6, 4.3, 4.7],
    )

    add_h2(doc, "2.1 治风险一：SecBERT + Transcendent 及所用数据集")
    add_para(doc, "先清除请求中的随机流水号与时间戳防止死记硬背，再用经过网络安全语料预训练的 SecBERT 识别变形注入代码；同时引入 Transcendent 共形评估机制，为每条判断计算“把握度”，遇到从未见过的新攻击时主动“举手拒识”并转交二次认证或人工复核。", bold_prefix="方法原理：")
    add_para(doc, "（1）ATRDF 2023：包含 3,176 条去重后的真实 HTTP/API 请求（训练 1,906 / 验证 634 / 测试 636），涵盖正常流量及 SQL 注入、Cookie 注入、目录遍历、日志伪造、LOG4J、远程命令执行（RCE）6 类攻击；实验中刻意隐藏 LOG4J 与 RCE 作为“未知新漏洞”压测。（2）ECML-PKDD 2007：包含 23,892 条异构 Web/API 请求与攻击载荷，用于检验将 A 系统训练的模型直接迁移到 B 系统时是否会水土不服。", bold_prefix="所用数据集：")

    add_h2(doc, "2.2 治风险二：AnoEdge / AnoGraph-K 及所用数据集")
    add_para(doc, "基于 C++ 实现的高阶计数草图算法，免 GPU、免训练，仅占极小固定内存，实时统计“谁在连接谁、单位时间连接有多密集”，在车间边缘网关第一时间揪出突发洪泛与扎堆乱扫。", bold_prefix="方法原理：")
    add_para(doc, "（1）DARPA 网络连接流：包含 455.4 万条网络交互记录（含大量拒绝服务洪泛与扫描异常），用于压测纯 CPU 边缘扫描的极限速度与高强度拦截能力。（2）ISCX IDS 2012：包含 109.7 万条网络交互记录，其中约 95.8% 为正常流量、仅 4.2% 为攻击（划分为 2,751 个时间子图），贴近真实工厂绝大多数时间正常、偶尔混入乱扫的流量比例。", bold_prefix="所用数据集：")

    add_h2(doc, "2.3 治风险三：SLADE 动态图记忆网络及所用数据集")
    add_para(doc, "无需提前标注黑客样本，通过自监督方式长期记住每个员工或终端的日常工段活动圈，同时输出两路互补信号：“短期行为突变”专抓越权乱扫与蚂蚁搬家，“长期圈子偏离”专抓工单过期后跨产线操作，并能容忍同产线正常的接口轮换。", bold_prefix="方法原理：")
    add_para(doc, "工业多产线交互基准：按产线分群构建“员工/终端 → API 接口”时序调用图，在测试阶段专门混入 15% 的正常换班与同产线新接口轮换，同时注入盗号跨线、工单过期调用与低频慢窃密异常，专门检验模型能否“只抓坏人、不误伤正常换班”。", bold_prefix="所用数据集：")

    add_h2(doc, "2.4 治风险四：无解析器 NeuralLog 及所用数据集")
    add_para(doc, "彻底抛弃一改名就失效的传统日志模板编号字典（如 DeepLog 依赖的静态解析器），直接利用语义模型理解每条操作日志的字面含义，再检查操作序列的前后顺序是否反常，从而在软件发版改名时仍保持稳定识别。", bold_prefix="方法原理：")
    add_para(doc, "（1）HDFS_v1：包含 57.5 万个完整分布式系统运行会话（训练 34.5 万 / 验证 8.6 万 / 测试 14.4 万），实验中人为改写 30% 的日志措辞以模拟系统升级发版改名。（2）Kubernetes-Event-Dataset（IEEE TDSC 2024）：包含 16,564 条真实 K8s 集群审计事件（含 41 个真实 403 越权窗口），训练时只给模型看正常 2xx 操作且刻意隐藏状态码，检验其零标注抓捕真实越权与权限提升的能力。", bold_prefix="所用数据集：")

    add_h2(doc, "2.5 治风险五：TranAD 与去泄漏 GDN 及所用数据集")
    add_para(doc, "部署于 PLC 参数写入与 SCADA 遥测下游，作为“写后物理质检员”。TranAD 擅长高速监测热工过程走势，GDN 擅长学习阀门—水泵—流量—液位之间的跨传感器关联图并在异常时定位具体点位；本方案同时修复了官方 GDN 评估前偷看答案的数据泄漏问题，并自动剔除常亮不变的开关量通道。", bold_prefix="方法原理：")
    add_para(doc, "（1）HAI 20.07：硬件在环工业控制系统测试床采集的真实锅炉、汽轮机与供水回路多传感器时序数据（过滤 9 路恒定开关量后保留 50 路有效传感器），包含多种隐蔽的物理篡改攻击。（2）BATADAL：城市供水管网攻击竞赛数据集，包含 36 路水泵、阀门、流量与液位传感器时序，覆盖 5 次隐蔽的物理篡改与传感器读数伪造（假仪表盘）攻击。", bold_prefix="所用数据集：")

    # =========================================================================
    # 第三章：各方法实测结果分析
    # =========================================================================
    add_h1(doc, "第三章  各方法实测结果分析", page_break=True)

    add_h2(doc, "3.1 风险一实测结果（SecBERT + Transcendent）")
    add_para(doc, "在 ATRDF 常见毒代码测试集上，SecBERT 综合准度达到 98.95%，单条推理耗时仅 3.65 毫秒，几乎不误伤正常请求。在刻意隐藏 72 次 LOG4J/RCE 未知新漏洞的压测中，传统无拒识方法放跑了 50 次（漏报近七成）；引入 Transcendent“不懂就举手”机制后，漏报从 50 次骤降至 6 次（漏报降低 88%），放行区准度保持在 99.1%。跨系统迁移实验表明，将 ATRDF 模型直接用于 ECML 会水土不服（区分度降至 0.62），经少量目标域样本微调后即恢复至 0.97。", bold_prefix="实测结论：")
    add_figure(
        doc,
        FIG_DIR / "fig_t1_secbert_transcendent.png",
        "图 1  SecBERT + Transcendent 在 ATRDF 未知漏洞压测与 ECML 跨系统迁移上的实测结果",
    )

    add_h2(doc, "3.2 风险二与风险三实测结果（AnoGraph + SLADE）")
    add_para(doc, "在 455.4 万条 DARPA 网络交互流上，C++ 极速草图（AnoEdge-L）纯 CPU 吞吐达到每秒 1,008 万条（0.1 微秒/条），综合区分度超过 0.96。在 95.8% 为正常流量的 ISCX 数据集上，单边判断在 1% 误报线下仅抓到 5.9%，而改用子图级 AnoGraph-K 后抓捕率跃升至 63.4%。在工业多产线换班基准上，面对 15% 正常新接口轮换，传统统计基线在 1% 误报线下抓捕率为 0，SLADE 的精准抓捕能力高出 3 倍以上，兼顾“不误伤正常换班”与“精准发现跨线越界”。", bold_prefix="实测结论：")
    add_figure(
        doc,
        FIG_DIR / "fig_t2_anograph_darpa.png",
        "图 2  边缘 C++ 极速草图在 DARPA 与 ISCX 数据集上的吞吐速度与检测效果对比",
    )

    add_h2(doc, "3.3 风险四实测结果（无解析器 NeuralLog）")
    add_para(doc, "在 HDFS_v1 发版改名漂移压测（改写 30% 日志措辞）中，依赖静态模板字典的传统 DeepLog 直接瘫痪，误报率飙升至 100%，精准度跌至 0.016；无解析器 NeuralLog 无需重新训练，精准度高出 45 倍。在真实 Kubernetes 审计日志上，仅用正常 2xx 操作训练且藏起状态码时，NeuralLog 仍以 0.96 的区分度抓出真实 403 越权行为，权限提升场景准度明显优于传统方法（0.80 对比 0.54）。", bold_prefix="实测结论：")
    add_figure(
        doc,
        FIG_DIR / "fig_t4_neurallog_vs_deeplog.png",
        "图 3  HDFS_v1 发版改名漂移与真实 K8s 越权审计场景下 NeuralLog 与 DeepLog 实测对比",
    )

    add_h2(doc, "3.4 风险五实测结果（TranAD 与去泄漏 GDN）")
    add_para(doc, "在 HAI 20.07 热工系统上，TranAD 表现最优（区分度 0.81，准度 0.64，推理仅 0.009 毫秒/步）；加入模糊边界人工复核后，放行区准度提升至 0.80，漏报减半以上。在 BATADAL 供水管网上，修复数据泄漏后的 GDN 夺冠，5 次隐蔽物理攻击 100% 全部发现；仅将最模糊的 6.8% 边界段交工程师确认，精确率即从 48% 提升至 67%。同时实测揭露了学术界常用的点调整指标（PA-F1）存在严重“注水”——弱模型 USAD 实际逐点召回仅 6.8%，套用 PA-F1 却能虚高至 80 分，上线必须以真实逐点指标为准。", bold_prefix="实测结论：")
    add_figure(
        doc,
        FIG_DIR / "fig_t5_ics_hai_batadal.png",
        "图 4  HAI 20.07 热工系统与 BATADAL 供水管网上物理过程监测模型实测结果对比",
    )

    doc.save(str(OUT_DOCX))
    print(f"Saved plain B&W Word doc OK: {OUT_DOCX} ({OUT_DOCX.stat().st_size} bytes)")


if __name__ == "__main__":
    build_doc()
