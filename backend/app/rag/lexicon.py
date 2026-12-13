"""Patterns, stop words, and bilingual terminology for maritime search."""

import re

QUESTION_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "between",
        "by",
        "can",
        "compare",
        "comparison",
        "difference",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "use",
        "used",
        "uses",
        "versus",
        "vs",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)

CN_STOPWORD_SPLIT_RE = re.compile(
    r"(?:什么|多少|哪些|哪几|如何|怎么|怎样|是否|能否|可否|可以|应该|应当|必须|不得|不能|"
    r"关于|有关|对于|按照|根据|依据|规定|要求|内容|之间|区别|对比|比较|异同|不同|"
    r"里面|当中|其中|时候|情况|问题|以及|或者|还是|但是|如果|那么|请问|帮我|一下|"
    r"[的了呢吗啊吧和与及或在把被对从向由为之])+"
)

CN_GENERIC_BIGRAMS = frozenset(
    {
        "规定",
        "要求",
        "应当",
        "必须",
        "不得",
        "适用",
        "情况",
        "问题",
        "内容",
        "方式",
        "进行",
        "相关",
        "有关",
        "主要",
        "一般",
    }
)

IDENTIFIER_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9_.:/-]*|\d{4,}|\d+(?:[./:-][A-Za-z0-9]+)+"
)

CLAUSE_RE = re.compile(
    r"\b(?:rule|regulation|article|chapter|section|standard|guideline)\s+"
    r"[A-Z]?\d+(?:[./]\d+)*(?:\([a-z0-9]+\))*",
    re.IGNORECASE,
)

CN_CLAUSE_RE = re.compile(
    r"第\s*(?:[\d一二三四五六七八九十百千万]+)\s*(?:编|章|节|条|号令|部分)"
)

CN_DOC_NO_RE = re.compile(r"[\u4e00-\u9fff]{2,8}[〔\[（(]\d{4}[〕\]）)]\d+号")

REFERENCE_RE = re.compile(
    r"\b(?:[A-Z]+(?:\.\d+)?[/-])?Circ\.\s*\d+|\b[A-Z]\.\d+\(\d+\)|\bMGN\s*\d+|\bCL\.\d+",
    re.IGNORECASE,
)

BARE_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")

BROAD_TERMS = frozenset(
    {
        "imo",
        "rule",
        "rules",
        "regulation",
        "regulations",
        "article",
        "chapter",
        "section",
    }
)

BILINGUAL_TERMS = (
    (r"取代|替代|废止", ("supersedes", "replaces", "replaced", "superseded")),
    (
        r"航次计划|航行计划",
        ("voyage planning", "passage planning", "voyage plan", "passage plan"),
    ),
    (r"瞭望|了望", ("look-out", "lookout")),
    (r"安全航速", ("safe speed",)),
    (r"碰撞危险|碰撞风险", ("risk of collision", "collision risk")),
    (r"避碰行动", ("action to avoid collision",)),
    (r"能见度不良", ("restricted visibility",)),
    (r"船位", ("position",)),
    (r"监测|监控", ("monitoring", "monitor")),
    (r"评估|评价", ("appraisal", "assessment", "evaluate")),
    (r"进出港|引航水域", ("pilotage", "berth to berth")),
    (r"指定人员", ("designated person",)),
    (r"船舶垃圾|垃圾排放", ("garbage", "discharge provisions")),
    (r"塑料垃圾|塑料", ("plastics", "plastic")),
    (r"食品废弃物|食物垃圾", ("food wastes", "food waste")),
    (r"特殊区域", ("special areas", "special area")),
    (r"工作时间", ("hours of work",)),
    (r"休息时间", ("hours of rest",)),
    (r"最低年龄", ("minimum age",)),
    (r"碳减排|温室气体", ("greenhouse gas", "ghg", "gfi")),
    (r"海上保安", ("maritime security",)),
    (r"船员值班|驾驶值班", ("watchkeeping",)),
    (r"危险货物", ("dangerous goods",)),
    (r"安全管理体系", ("safety management system", "sms")),
)

BRACKETED_TAG_RE = re.compile(r"[（(【\[][^）)】\]]*[）)】\]]")
BOOK_TITLE_RE = re.compile(r"《([^》]+)》")

COMPARISON_RE = re.compile(
    r"比较|对比|区别|差异|异同|不同(?:点)?|相同(?:点)?|共同点|优劣|如何配合|相互|"
    r"\bvs\.?\b|versus|compare|comparison|difference",
    re.IGNORECASE,
)
