#!/usr/bin/env python3
"""海事知识库公开 PDF 下载器（纯标准库，默认下载到项目 data/pdfs/）。

用法示例：
  python maritime_fetch.py                    # 下载优先清单 PDF 到 data/pdfs/
  python maritime_fetch.py --all              # 下载全部 49 份 PDF 到 data/pdfs/
  python maritime_fetch.py --verified         # 仅下载复查可读的 PDF
  python maritime_fetch.py --ids A01 E04 E17  # 按编号自选下载
  python maritime_fetch.py --list             # 列出全部可下载条目
  python maritime_fetch.py --all --workers 4  # 4 线程并发下载（同域名自动限速）

目录检索日期：2026-12-24。下载后请核对首页文号、适用范围与版本。
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data"
MAX_FILE_BYTES = 300 * 1024 * 1024
MIN_FREE_BYTES = 32 * 1024 * 1024
RETRY_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
LOG_FIELDS = (
    "id", "status", "title", "version", "code", "area",
    "lang", "path", "bytes", "sha256", "url", "more", "detail",
)

RECORDS: list[dict[str, Any]] = [
    {"id": "A01", "category": "国内近五年", "priority": 1, "status": "优先", "title": "船舶防台风指南（试行）", "version": "2024", "code": "海事局通告第8号", "issuer": "海事局", "kind": "技术指南", "area": "中国籍商船", "lang": "中文", "url": "https://picpolicy.mofcom.gov.cn/file/20240709/98891720509934262.pdf", "more": "https://www.msa.gov.cn/public/documents/document/mduz/nza3/~edisp/20240703053707338.pdf", "note": "防台部署、台风影响中与过境后措施、人员撤离。", "check": "复查读到 PDF"},
    {"id": "A04", "category": "国内近五年", "priority": 1, "status": "优先", "title": "船舶进出港报告管理办法", "version": "2026", "code": "2026年第15号公告", "issuer": "交通运输部海事局", "kind": "报告制度", "area": "国内航行等适用船舶", "lang": "中文", "url": "https://www.sd.msa.gov.cn/attach/0/63ed93f69d7742c49b729c201dafa8a6.pdf", "backup_pdf": "https://www.sd.msa.gov.cn/module/download/downfile.jsp?classid=0&filename=63ed93f69d7742c49b729c201dafa8a6.pdf&showname=%E8%88%B9%E8%88%B6%E8%BF%9B%E5%87%BA%E6%B8%AF%E6%8A%A5%E5%91%8A%E7%AE%A1%E7%90%86%E5%8A%9E%E6%B3%95.pdf", "more": "https://www.sh.msa.gov.cn/hsfg/content.jspx?cid=59DB55D923FB5C13E0630B4F0AC6E38D", "note": "2026-09-20 施行。核对报告主体、时间、方式和例外。", "check": "检索到 PDF 正文，直链复测受限"},
    {"id": "A05", "category": "国内近五年", "priority": 1, "status": "优先", "title": "中华人民共和国船舶安全监督规则", "version": "2022", "code": "2022年第27号令修正", "issuer": "交通运输部", "kind": "部门规章", "area": "中国管辖水域", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202210/W020230620603429610501.pdf", "more": "https://xxgk.mot.gov.cn/2020/gz/202210/t20221008_3691586.html", "note": "区分现场监督、安全检查、缺陷处理与复查。", "check": "复查读到 PDF"},
    {"id": "A06", "category": "国内近五年", "priority": 1, "status": "优先", "title": "船舶自主航行试验技术与检验暂行规则", "version": "2023", "code": "2023年第1号公告", "issuer": "海事局", "kind": "技术法规", "area": "自主航行试验", "lang": "中文", "url": "https://js.msa.gov.cn/module/download/downfile.jsp?classid=0&filename=1159830264ba4fdb91f8ef31a1f65e41.pdf", "more": "https://js.msa.gov.cn/art/2023/5/4/art_842_1421.html", "note": "2023-05-01 施行。将试验要求与 CCS 的入级检验指南对照阅读。", "check": "复查读到 PDF"},
    {"id": "A07", "category": "国内近五年", "priority": 1, "status": "优先", "title": "中华人民共和国海商法", "version": "2025", "code": "2025年修订 · 主席令第58号", "issuer": "全国人大常委会", "kind": "法律", "area": "海商法律关系", "lang": "中文", "url": "https://www.ssf.gov.cn/portal/rootfiles/2025/12/10/1767095839072960-1767095839080717.pdf", "more": "https://www.moe.gov.cn/jyb_xwfb/s6052/moe_838/202510/t20251029_1418432.html", "note": "2026-05-01 施行。适合碰撞责任、海上救助、运输合同与赔偿限额问答。", "check": "复查读到 PDF"},
    {"id": "A09", "category": "国内近五年", "priority": 3, "status": "核对版本", "title": "中华人民共和国船舶及其有关作业活动污染海洋环境防治管理规定", "version": "2026", "code": "2026年第17号令", "issuer": "交通运输部", "kind": "部门规章", "area": "中国海域", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202610/W020261008594040056566.pdf", "more": "https://xxgk.mot.gov.cn/2020/gz/202610/t20261008_4225536.html", "note": "2026-11-01 施行。先比对已有同名文件首页文号和施行时间。", "check": "复查读到 PDF"},
    {"id": "A10", "category": "国内近五年", "priority": 2, "status": "扩展", "title": "中华人民共和国海船船员适任考试和发证规则", "version": "2026", "code": "2026年第16号令修正", "issuer": "交通运输部", "kind": "部门规章", "area": "海船船员", "lang": "中文", "url": "https://xxgk.mot.gov.cn/2020/gz/202607/W020260715392098549921.pdf", "more": "https://xxgk.mot.gov.cn/2020/gz/202607/t20260715_4209691.html", "note": "适任证书等级、考试、签发、特免和再有效。与值班规则分开。", "check": "复查读到 PDF"},
    {"id": "A11", "category": "国内近五年", "priority": 2, "status": "扩展", "title": "中华人民共和国船员条例", "version": "2023", "code": "2023年第七次修订", "issuer": "国务院", "kind": "行政法规", "area": "中国船员管理", "lang": "中文", "url": "https://xzfg.moj.gov.cn/law/download?LawID=1691&t=1778441768473&type=pdf", "more": "", "note": "船员任职、培训、权益及服务机构义务。", "check": "复查读到 PDF"},
    {"id": "A12", "category": "国内近五年", "priority": 2, "status": "扩展", "title": "船舶能耗数据和碳强度管理办法", "version": "2022", "code": "海危防〔2022〕164号", "issuer": "海事局", "kind": "规范性文件", "area": "按航区与船舶类别适用", "lang": "中文", "url": "https://www.sh.msa.gov.cn/u/cms/www/202211/241108471669259327706.pdf", "more": "https://www.sh.msa.gov.cn/hsfg/content.jspx?cid=5ab557553ba54c84ba2d81f69877c1d0&key=", "note": "能耗报告、数据核验及营运碳强度管理，可与 IMO CII 文件对照。", "check": "复查读到 PDF"},
    {"id": "A13", "category": "国内近五年", "priority": 2, "status": "扩展", "title": "港口危险货物安全管理规定", "version": "2023", "code": "2023年第8号令修正", "issuer": "交通运输部", "kind": "部门规章", "area": "中国港口", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202308/W020230818581344571927.pdf", "more": "https://www.sh.msa.gov.cn/hsfg/content.jspx?cid=20F69C1DBEE73F69E06309580AC6B3FD", "note": "补充港口作业一侧的安全要求，和已有船舶载运危险货物规定配套。", "check": "复查读到 PDF"},
    {"id": "A14", "category": "国内近五年", "priority": 2, "status": "扩展", "title": "水上交通事故调查简易程序规定", "version": "2024", "code": "交海规〔2024〕3号", "issuer": "交通运输部", "kind": "规范性文件", "area": "海上与内河", "lang": "中文", "url": "https://xxgk.mot.gov.cn/2020/xzgfxwj/202404/W020240402521232062397.pdf", "more": "https://xxgk.mot.gov.cn/2020/xzgfxwj/202404/t20240402_4103800.html", "note": "2024-04-01 施行。重点查简易程序的适用条件和调查文书。", "check": "复查读到 PDF"},
    {"id": "A15", "category": "国内近五年", "priority": 2, "status": "扩展", "title": "中华人民共和国引航员管理办法", "version": "2024", "code": "2024年第13号令", "issuer": "交通运输部", "kind": "部门规章", "area": "中国引航员", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202501/W020250120575522091236.pdf", "more": "https://xxgk.mot.gov.cn/2020/gz/202501/t20250120_4162822.html", "note": "2025-03-01 施行。区分人员资质、培训、考试和船舶申请引航。", "check": "复查读到 PDF"},
    {"id": "A16", "category": "国内近五年", "priority": 2, "status": "扩展", "title": "船舶登记工作规程", "version": "2024", "code": "海船舶〔2024〕24号", "issuer": "海事局", "kind": "规范性文件", "area": "中国船舶登记", "lang": "中文", "url": "https://www.js.msa.gov.cn/module/download/downfile.jsp?classid=0&filename=f42a09ed17574b1eb999726d6bc22fed.pdf", "more": "https://www.sh.msa.gov.cn/hsfg/content.jspx?cid=13EC31CADDC67D01E06309580AC66683", "note": "核对船名、国籍、所有权与抵押权登记材料。", "check": "复查读到 PDF"},
    {"id": "A18", "category": "国内近五年", "priority": 2, "status": "扩展", "title": "中华人民共和国内河海事行政处罚规定", "version": "2022", "code": "2022年修正", "issuer": "交通运输部", "kind": "部门规章", "area": "内河", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202210/W020230620598036058386.pdf", "more": "", "note": "按内河场景检索，和海上海事处罚的适用水域分开。", "check": "复查读到 PDF"},
    {"id": "A20", "category": "国内近五年", "priority": 2, "status": "扩展", "title": "纯电池动力船舶技术与检验暂行规则", "version": "2025", "code": "2025年第6号公告", "issuer": "海事局", "kind": "技术法规", "area": "纯电池动力船舶", "lang": "中文", "url": "https://js.msa.gov.cn/module/download/downfile.jsp?classid=0&filename=bd0e291b65f54b9b9e6e52acf788ed74.pdf", "more": "https://js.msa.gov.cn/art/2025/4/9/art_842_1881.html", "note": "2025-03-01 施行。覆盖动力系统与检验，区别于运输锂电池货物。", "check": "复查读到 PDF"},
    {"id": "B04", "category": "区域指南", "priority": 2, "status": "扩展", "title": "江苏海事局船舶载运锂电池安全指南", "version": "2025", "code": "2025年3月", "issuer": "江苏海事局", "kind": "安全指南", "area": "江苏辖区", "lang": "中文", "url": "https://www.js.msa.gov.cn/module/download/downfile.jsp?classid=0&filename=6835386d52d54dba9039bedf6bf0d7ab.pdf", "more": "https://www.js.msa.gov.cn/art/2025/3/24/art_11434_1543296.html", "note": "锂电池货物的运输和安全管理，区分船舶动力电池。", "check": "复查读到 PDF"},
    {"id": "D01", "category": "国内经典", "priority": 1, "status": "优先", "title": "中华人民共和国船舶交通管理系统安全监督管理规则", "version": "1997", "code": "交通部令1997年第8号", "issuer": "交通部", "kind": "部门规章", "area": "中国 VTS 区域", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202112/W020220809526226953192.pdf", "more": "https://xxgk.mot.gov.cn/2020/gz/202112/t20211227_3633530.html", "note": "1998-01-01 施行。理解交通管理中心职能，具体频道和报告线要查当地规定。", "check": "复查读到 PDF"},
    {"id": "D02", "category": "国内经典", "priority": 2, "status": "扩展", "title": "船舶引航管理规定", "version": "2021", "code": "2021年修正", "issuer": "交通运输部", "kind": "部门规章", "area": "中国引航水域", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202112/W020211221580234641339.pdf", "more": "", "note": "船舶申请引航、引航机构与引航作业，和 A15 对照。", "check": "复查读到 PDF"},
    {"id": "D03", "category": "国内经典", "priority": 2, "status": "扩展", "title": "中华人民共和国水上水下作业和活动通航安全管理规定", "version": "2021", "code": "2021年第24号令", "issuer": "交通运输部", "kind": "部门规章", "area": "作业及通航水域", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202112/W020211221576894201000.pdf", "more": "https://xxgk.mot.gov.cn/jigou/fgs/202109/t20210910_3618356.html", "note": "区分作业许可、安全作业区及通航保障措施。", "check": "复查读到 PDF"},
    {"id": "D04", "category": "国内经典", "priority": 2, "status": "扩展", "title": "中华人民共和国船舶最低安全配员规则", "version": "2018", "code": "2018年修正", "issuer": "交通运输部", "kind": "部门规章", "area": "中国籍相关船舶", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202112/W020220809345583957311.pdf", "more": "https://xxgk.mot.gov.cn/2020/gz/202112/t20211224_3632873.html", "note": "配员表须保留表头与脚注，按船型、吨位、航区和功率区分。", "check": "复查读到 PDF"},
    {"id": "D05", "category": "国内经典", "priority": 2, "status": "扩展", "title": "中华人民共和国内河交通安全管理条例", "version": "2019", "code": "2019年第三次修订", "issuer": "国务院", "kind": "行政法规", "area": "中国内河通航水域", "lang": "中文", "url": "https://js.msa.gov.cn/module/download/downfile.jsp?classid=0&filename=c326d724c18c47699f1d24d3aa8f30bf.pdf", "more": "", "note": "内河航行、停泊、作业与事故处理，配合已有内河避碰规则。", "check": "复查读到 PDF"},
    {"id": "D08", "category": "国内经典", "priority": 2, "status": "扩展", "title": "中华人民共和国海上海事行政处罚规定", "version": "2021", "code": "2021年第27号令", "issuer": "交通运输部", "kind": "部门规章", "area": "海上海事执法", "lang": "中文", "url": "https://xxgk.mot.gov.cn/2020/gz/202112/W020220808594868194975.pdf", "more": "https://xxgk.mot.gov.cn/gz/202112/t20211221_3632281.html", "note": "违法情形与处罚依据，入库保留版本并与后续上位法核对。", "check": "复查读到 PDF"},
    {"id": "D09", "category": "国内经典", "priority": 2, "status": "扩展", "title": "防治船舶污染海洋环境管理条例", "version": "2018", "code": "2018年修订文本", "issuer": "国务院", "kind": "行政法规", "area": "海洋污染防治", "lang": "中文", "url": "https://xzfg.moj.gov.cn/law/download?LawID=298&type=pdf", "more": "https://www.mee.gov.cn/ywgz/fgbz/xzfg/201805/t20180516_440446.shtml", "note": "配合 A09 区分行政法规、部门规章与后续法律变化。", "check": "复查读到 PDF"},
    {"id": "D10", "category": "国内经典", "priority": 2, "status": "扩展", "title": "中华人民共和国船舶污染海洋环境应急防备和应急处置管理规定", "version": "2019", "code": "2019年修正文本", "issuer": "交通运输部", "kind": "部门规章", "area": "船舶污染事故", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202112/W020220809581130631371.pdf", "more": "https://xxgk.mot.gov.cn/2020/gz/202112/t20211224_3632777.html", "note": "应急预案、应急资源、清污与报告，和一般防污染要求分开。", "check": "复查读到 PDF"},
    {"id": "D11", "category": "国内经典", "priority": 2, "status": "扩展", "title": "中华人民共和国船员培训管理规则", "version": "2019", "code": "2019年修正文本", "issuer": "交通运输部", "kind": "部门规章", "area": "船员培训", "lang": "中文", "url": "https://xxgk.mot.gov.cn/gz/202112/W020240510394637120968.pdf", "more": "https://xxgk.mot.gov.cn/2020/gz/202112/t20211223_3632654.html", "note": "培训种类、培训机构与监督，用于补充适任考试发证规则。", "check": "复查读到 PDF"},
    {"id": "E04", "category": "国际规范", "priority": 1, "status": "优先", "title": "航次计划指南", "version": "1999", "code": "A.893(21) · Voyage Planning", "issuer": "IMO", "kind": "操作指南", "area": "国际航行", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/AssemblyDocuments/A.893%2821%29.pdf", "more": "", "note": "评估、计划、实施和监控四个阶段，可关联参考航线、航路偏离与计划调整。", "check": "复查读到 PDF"},
    {"id": "E05", "category": "国际规范", "priority": 1, "status": "优先", "title": "船舶交通服务指南", "version": "2021", "code": "A.1158(32) · VTS", "issuer": "IMO", "kind": "管理指南", "area": "国际 · VTS", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/AssemblyDocuments/A.1158%2832%29.pdf", "more": "", "note": "理解 VTS 服务目的、职责与参与船舶的关系，对照 D01 和区域报告制。", "check": "复查读到 PDF"},
    {"id": "E06", "category": "国际规范", "priority": 1, "status": "优先", "title": "恶劣天气和海况下避免危险局面的船长修订指南", "version": "2006", "code": "MSC.1/Circ.1228", "issuer": "IMO", "kind": "操作指南", "area": "国际 · 风浪", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/OurWork/Safety/Documents/Stability/MSC.1-CIRC.1228.pdf", "more": "", "note": "危险海况、遇浪方向和船舶运动，配合国内防台指南与完整稳性资料。", "check": "复查读到 PDF"},
    {"id": "E09", "category": "国际规范", "priority": 2, "status": "扩展", "title": "船舶定线制一般规定", "version": "1985", "code": "A.572(14) · 初始文本", "issuer": "IMO", "kind": "定线通则", "area": "国际 · 船舶定线", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/AssemblyDocuments/A.572%2814%29.pdf", "more": "", "note": "分道通航、推荐航路等概念。原始决议，须关联历次修正。", "check": "复查读到 PDF"},
    {"id": "E10", "category": "国际规范", "priority": 2, "status": "扩展", "title": "船舶定线制一般规定修正案", "version": "2016", "code": "MSC.419(97)", "issuer": "IMO", "kind": "修正案", "area": "国际 · 船舶定线", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MSCResolutions/MSC.419%2897%29.pdf", "more": "", "note": "与 E09 关联，仅为其中一次修改。", "check": "复查读到 PDF"},
    {"id": "E11", "category": "国际规范", "priority": 2, "status": "扩展", "title": "船舶报告系统一般原则及报告要求指南", "version": "1997", "code": "A.851(20) · 初始文本", "issuer": "IMO", "kind": "报告指南", "area": "国际 · 船舶报告", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/AssemblyDocuments/A.851%2820%29.pdf", "more": "", "note": "船舶报告标准格式、危险货物和污染事故报告，与 E12 关联。", "check": "复查读到 PDF"},
    {"id": "E12", "category": "国际规范", "priority": 2, "status": "扩展", "title": "船舶报告系统一般原则修正案", "version": "2005", "code": "MEPC.138(53)", "issuer": "IMO", "kind": "修正案", "area": "国际 · 船舶报告", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MEPCDocuments/MEPC.138%2853%29.pdf", "more": "", "note": "针对 A.851(20) 的修正。原文与变更保留同一文献组标识。", "check": "复查读到 PDF"},
    {"id": "E13", "category": "国际规范", "priority": 2, "status": "扩展", "title": "国际海事组织标准航海通信用语", "version": "2001", "code": "A.918(22) · SMCP", "issuer": "IMO", "kind": "通信标准", "area": "国际 · 英语通信", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/OurWork/Safety/Documents/A.918%2822%29.pdf", "more": "", "note": "船岸、船间和船内的标准通信用语，可做中英术语对照。", "check": "复查读到 PDF"},
    {"id": "E15", "category": "国际规范", "priority": 2, "status": "扩展", "title": "船载航行数据记录仪修订性能标准", "version": "2012", "code": "MSC.333(90) · VDR", "issuer": "IMO", "kind": "设备性能标准", "area": "国际 · 事故证据", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MSCResolutions/MSC.333%2890%29.pdf", "more": "", "note": "VDR 记录内容及回放标准，注意后续修正。", "check": "复查读到 PDF"},
    {"id": "E16", "category": "国际规范", "priority": 1, "status": "优先", "title": "电子海图与配备要求释义", "version": "2024", "code": "S-66 · 第2.0.0版", "issuer": "IHO", "kind": "技术手册", "area": "国际 · ECDIS", "lang": "英文", "url": "https://iho.int/uploads/user/pubs/standards/s-66/S-66%20Ed%202.0.0_Final.pdf", "more": "", "note": "分清 ENC、电子海图系统、更新和备份要求。", "check": "复查读到 PDF"},
    {"id": "E17", "category": "国际规范", "priority": 1, "status": "优先", "title": "海上自主水面船舶安全国际规则", "version": "2026", "code": "MSC.595(111) · MASS Code", "issuer": "IMO", "kind": "非强制规则", "area": "国际 · 自主船舶", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MSCResolutions/MSC.595%28111%29.pdf", "more": "https://www.imo.org/en/mediacentre/hottopics/pages/autonomous-shipping.aspx", "note": "2026-05-21 通过，2026-07-01 起生效，性质为非强制。与 A06 对照。", "check": "复查读到 PDF"},
    {"id": "E18", "category": "国际规范", "priority": 2, "status": "扩展", "title": "海上自主水面船舶试验临时指南", "version": "2019", "code": "MSC.1/Circ.1604", "issuer": "IMO", "kind": "试验指南", "area": "国际 · MASS 试验", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/MediaCentre/HotTopics/Documents/MSC.1-Circ.1604%20-%20Interim%20Guidelines%20For%20Mass%20Trials%20%28Secretariat%29.pdf", "more": "", "note": "试验范围、风险管理、人员资质与安全保障。与运行规则分开。", "check": "复查读到 PDF"},
    {"id": "E19", "category": "国际规范", "priority": 2, "status": "扩展", "title": "疲劳管理指南", "version": "2019", "code": "MSC.1/Circ.1598", "issuer": "IMO", "kind": "人员指南", "area": "国际 · 船员", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/OurWork/HumanElement/Documents/MSC.1-Circ.1598%20%282%29.pdf", "more": "", "note": "疲劳因素、公司和船员管理责任。补充已有的船员工作与休息资料。", "check": "复查读到 PDF"},
    {"id": "E20", "category": "国际规范", "priority": 2, "status": "扩展", "title": "港口国监督程序", "version": "2025", "code": "A.1206(34) · PSC 2025", "issuer": "IMO", "kind": "检查程序", "area": "国际 · 港口国监督", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/AssemblyDocuments/A.1206%2834%29%20%281%29.pdf", "more": "", "note": "港口国检查、缺陷与滞留程序，对照国内船舶安全监督规则。", "check": "复查读到 PDF"},
    {"id": "E21", "category": "国际规范", "priority": 2, "status": "扩展", "title": "海上事故或事件安全调查国际标准和建议做法规则", "version": "2008", "code": "MSC.255(84) · Casualty Investigation Code", "issuer": "IMO", "kind": "事故调查规则", "area": "国际 · 海事调查", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MSCResolutions/MSC.255%2884%29.pdf", "more": "", "note": "调查目的、报告和调查合作。原始决议应与 SOLAS 及适用修正配套。", "check": "复查读到 PDF"},
    {"id": "E22", "category": "国际规范", "priority": 2, "status": "扩展", "title": "国际海运危险货物规则第42-24修正案", "version": "2024", "code": "MSC.556(108) · IMDG Code", "issuer": "IMO", "kind": "危险货物规则", "area": "国际 · 危险货物", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MSCResolutions/MSC.556%28108%29.pdf", "more": "https://www.imo.org/en/publications/pages/imdg%20code.aspx", "note": "2026-01-01 起强制适用。按类别及 UN 编号分段，另核勘误。", "check": "检索到 PDF 正文，直链复测受限"},
    {"id": "E23", "category": "国际规范", "priority": 2, "status": "扩展", "title": "海事网络风险管理指南", "version": "2025", "code": "MSC-FAL.1/Circ.3/Rev.3", "issuer": "IMO", "kind": "风险指南", "area": "国际 · 船舶与岸基管理", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/OurWork/Security/Documents/MSC-FAL.1-Circ.3-Rev.3.pdf", "more": "", "note": "2025 年第 3 次修订，适合制度、风险识别和管理责任问答。", "check": "复查读到 PDF"},
    {"id": "E24", "category": "国际规范", "priority": 2, "status": "扩展", "title": "2023 年国际海事组织船舶温室气体减排战略", "version": "2023", "code": "MEPC.377(80)", "issuer": "IMO", "kind": "减排战略", "area": "国际 · 航运减排", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MEPCDocuments/MEPC.377%2880%29.pdf", "more": "", "note": "目标与政策框架，和单船能效要求、CII 计算规则分开。", "check": "复查读到 PDF"},
    {"id": "E25", "category": "国际规范", "priority": 2, "status": "扩展", "title": "营运碳强度指标及计算方法指南", "version": "2022", "code": "MEPC.352(78) · CII G1", "issuer": "IMO", "kind": "计算指南", "area": "国际 · 能效", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MEPCDocuments/MEPC.352%2878%29.pdf", "more": "", "note": "识别实际营运碳强度的计算变量和单位。", "check": "复查读到 PDF"},
    {"id": "E26", "category": "国际规范", "priority": 2, "status": "扩展", "title": "船舶能效管理计划制定导则", "version": "2024", "code": "MEPC.395(82) · SEEMP", "issuer": "IMO", "kind": "能效指南", "area": "国际 · 能效", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MEPCDocuments/MEPC.395%2882%29.pdf", "more": "", "note": "船舶能效管理计划的内容和结构，配合 E27 阅读。", "check": "复查读到 PDF"},
    {"id": "E27", "category": "国际规范", "priority": 2, "status": "扩展", "title": "2024 年船舶能效管理计划制定导则修正案", "version": "2025", "code": "MEPC.401(83)", "issuer": "IMO", "kind": "修正案", "area": "国际 · 能效", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/KnowledgeCentre/IndexofIMOResolutions/MEPCDocuments/MEPC.401%2883%29.pdf", "more": "", "note": "关联 E26，注意修订前后的表格和字段。", "check": "复查读到 PDF"},
    {"id": "E28", "category": "国际规范", "priority": 2, "status": "扩展", "title": "减轻船舶水下辐射噪声对海洋生物不利影响的修订指南", "version": "2024", "code": "MEPC.1/Circ.906/Rev.1", "issuer": "IMO", "kind": "环保指南", "area": "国际 · 海洋环境", "lang": "英文", "url": "https://wwwcdn.imo.org/localresources/en/MediaCentre/Documents/MEPC.1-Circ.906-Rev.1%20-%20Revised%20Guidelines%20For%20The%20Reduction%20Of%20Underwater%20Radiated.pdf", "more": "", "note": "船舶设计、运行管理与水下噪声减缓，作为专题资料收录。", "check": "复查读到 PDF"},
    {"id": "E29", "category": "国际规范", "priority": 1, "status": "优先", "title": "联合国海洋法公约", "version": "1982", "code": "UNCLOS · 中文文本", "issuer": "联合国", "kind": "国际公约", "area": "海域制度与管辖权", "lang": "中文", "url": "https://www.un.org/depts/los/convention_agreements/texts/unclos/unclos_c.pdf", "more": "https://www.fmprc.gov.cn/wjb_673085/zzjg_673183/bjhysws_674671/bhgjty/hyzhxdbty/202303/P020230320579130575969.pdf", "note": "领海、海峡通行、专属经济区、航行权和海洋环境保护。", "check": "检索到 PDF 正文，直链复测受限"},
    {"id": "E30", "category": "国际规范", "priority": 2, "status": "扩展", "title": "国际航标协会海上浮标制度", "version": "2023", "code": "R1001 · 第2.0版", "issuer": "IALA", "kind": "技术建议书", "area": "国际 · 助航标志", "lang": "英文", "url": "https://academy.iala.int/product/r1001/?download=true", "more": "https://academy.iala.int/product/r1001/", "note": "侧面标、方位标、孤立危险物标及区域差别。", "check": "复查读到 PDF"},
]

_HOST_LOCKS: dict[str, threading.Lock] = {}
_HOST_LAST_AT: dict[str, float] = {}
_META_LOCK = threading.Lock()


def _wait_host_slot(url: str, min_interval: float = 1.0) -> None:
    """对同一域名限速，避免并发下载触发政府/IMO 站点频控。"""
    host = (urlsplit(url).hostname or "").lower()
    with _META_LOCK:
        lock = _HOST_LOCKS.setdefault(host, threading.Lock())
    with lock:
        gap = min_interval - (time.monotonic() - _HOST_LAST_AT.get(host, 0.0))
        if gap > 0:
            time.sleep(gap)
        _HOST_LAST_AT[host] = time.monotonic()


def is_valid_pdf(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 128:
        return False
    with path.open("rb") as f:
        if not f.read(1024).lstrip().startswith(b"%PDF-"):
            return False
        f.seek(max(0, path.stat().st_size - 8192))
        return b"%%EOF" in f.read()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(131072), b""):
            h.update(block)
    return h.hexdigest()


def target_path(root: Path, record: dict[str, Any]) -> Path:
    section = f"{record['id'][0]}_{record['category']}"
    safe_title = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", record["title"])
    return root / "pdfs" / section / f"{record['id']}_{safe_title}_{record['version']}.pdf"


def candidate_urls(record: dict[str, Any]) -> list[str]:
    urls = [record["url"]]
    if backup := record.get("backup_pdf"):
        urls.append(backup)
    if (more := record.get("more", "")) and ".pdf" in more.lower():
        urls.append(more)
    return list(dict.fromkeys(urls))


def download_pdf(url: str, tmp: Path, *, timeout: int = 40) -> str:
    if urlsplit(url).scheme != "https":
        raise ValueError("仅接受 HTTPS 地址")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; MaritimeRAGFetcher/2.0)",
            "Accept": "application/pdf,*/*;q=0.2",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if urlsplit(resp.geturl()).scheme != "https":
            raise ValueError("非 HTTPS 跳转")
        if resp.status != 200:
            raise ValueError(f"HTTP {resp.status}")
        expected = int(resp.headers.get("Content-Length") or 0)
        if expected > MAX_FILE_BYTES:
            raise ValueError("文件超过 300 MiB，请手动获取")
        total = 0
        with tmp.open("wb") as dest:
            for block in iter(lambda: resp.read(131072), b""):
                if total == 0 and not block.lstrip().startswith(b"%PDF-"):
                    raise ValueError("返回内容不是 PDF（可能是网页或风控页）")
                total += len(block)
                if total > MAX_FILE_BYTES:
                    raise ValueError("文件超限")
                dest.write(block)
        if expected and total != expected:
            raise ValueError("响应长度不符")
        if not is_valid_pdf(tmp):
            raise ValueError("PDF 头或尾标记缺失")
        return resp.geturl()


def fetch_one(record: dict[str, Any], path: Path, *, timeout: int = 40) -> tuple[str, str]:
    if path.exists():
        if is_valid_pdf(path):
            return "已跳过", "目标位置已有合法同名 PDF"
        raise ValueError("同名文件已存在但未通过 PDF 校验，已保留原文件")

    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < MIN_FREE_BYTES:
        raise OSError("磁盘可用空间不足 32 MiB")

    issues: list[str] = []
    for url in candidate_urls(record):
        for attempt in range(2):
            _wait_host_slot(url)
            with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                tmp = Path(folder) / "incoming.part"
                try:
                    actual_url = download_pdf(url, tmp, timeout=timeout)
                except urllib.error.HTTPError as err:
                    issues.append(f"HTTP {err.code}")
                    if err.code not in RETRY_HTTP_CODES or attempt:
                        break
                except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as err:
                    issues.append(str(err))
                    if isinstance(err, ValueError) or attempt:
                        break
                else:
                    os.replace(tmp, path)
                    return "已下载", actual_url
            time.sleep(2.0)
    raise ValueError(" / ".join(issues)[:500] or "请手动获取")


def select_records(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[dict[str, Any]]:
    if args.ids:
        wanted = {x.upper() for x in args.ids}
        unknown = wanted - {r["id"] for r in RECORDS}
        if unknown:
            parser.error("未在清单中找到编号：" + " ".join(sorted(unknown)))
        return [r for r in RECORDS if r["id"] in wanted]
    if args.all:
        return RECORDS
    if args.verified:
        return [r for r in RECORDS if r["check"] == "复查读到 PDF"]
    return [r for r in RECORDS if r["priority"] == 1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help=f"尝试全部 {len(RECORDS)} 份 PDF")
    group.add_argument("--verified", action="store_true", help="仅尝试复查可读的 PDF")
    group.add_argument("--ids", nargs="+", help="按编号自选，例如 A01 E04 E17")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"数据根目录（默认 {DEFAULT_OUT}，PDF 写入其下的 pdfs/）")
    parser.add_argument("--workers", type=int, default=3, help="并发下载线程数（1~6，默认 3）")
    parser.add_argument("--timeout", type=int, default=40, help="单次请求超时秒数（默认 40）")
    parser.add_argument("--list", action="store_true", help="列出全部可下载条目后退出")
    args = parser.parse_args()

    if args.list:
        for r in RECORDS:
            print(f"{r['id']} | P{r['priority']} | {r['category']} | {r['title']} ({r['code']}) | {r['check']}")
        print(f"共 {len(RECORDS)} 份（优先 {sum(r['priority'] == 1 for r in RECORDS)} 份）")
        return 0

    selected = select_records(args, parser)
    workers = max(1, min(args.workers, 6))
    root = args.out.expanduser().resolve()
    log_dir = root / "fetch_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    stem = datetime.datetime.now().strftime("fetch_%Y%m%d_%H%M%S")
    logfile = log_dir / f"{stem}.csv"
    metafile = log_dir / f"{stem}.jsonl"
    print(f"PDF 输出目录：{root / 'pdfs'} | 计划处理：{len(selected)} 份 | 并发：{workers}")

    def run_item(record: dict[str, Any]) -> dict[str, Any]:
        path = target_path(root, record)
        result = dict(record)
        try:
            state, detail = fetch_one(record, path, timeout=args.timeout)
            result.update(
                status=state,
                detail=detail,
                path=path.relative_to(root).as_posix(),
                bytes=path.stat().st_size,
                sha256=sha256_file(path),
            )
        except Exception as exc:  # noqa: BLE001
            result.update(status="未取得", detail=str(exc)[:600])
        return result

    ok = failed = 0
    with logfile.open("w", encoding="utf-8-sig", newline="") as log_f, metafile.open("w", encoding="utf-8") as meta_f:
        writer = csv.DictWriter(log_f, fieldnames=LOG_FIELDS, extrasaction="ignore")
        writer.writeheader()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_item, r): r for r in selected}
            for done_idx, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                if res["status"] == "未取得":
                    failed += 1
                    print(f"[{done_idx}/{len(selected)}] {res['id']} {res['title']} -> 未取得：{res['detail']}", flush=True)
                else:
                    ok += 1
                    meta_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    meta_f.flush()
                    print(f"[{done_idx}/{len(selected)}] {res['id']} {res['title']} -> {res['status']}", flush=True)
                writer.writerow(res)
                log_f.flush()

    print(f"完成：成功/跳过 {ok} 份，未取得 {failed} 份 | 日志：{logfile}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
